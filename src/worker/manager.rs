use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, Semaphore, mpsc};

use anyhow::Result;
use dashmap::DashMap;
use tracing::{debug, error, info, instrument, warn};

/// GPU 槽位池，用于管理每个 GPU 的并发槽位
pub struct GpuSlotPool {
    semaphore: Arc<Semaphore>,
    available_slots: Mutex<Vec<usize>>,
}

impl GpuSlotPool {
    pub fn new(concurrency: usize) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(concurrency)),
            available_slots: Mutex::new((0..concurrency).rev().collect()),
        }
    }

    pub async fn acquire(&self) -> (tokio::sync::OwnedSemaphorePermit, usize) {
        let permit = self.semaphore.clone().acquire_owned().await.unwrap();
        let mut slots = self.available_slots.lock().await;
        let slot_id = slots.pop().unwrap();
        (permit, slot_id)
    }

    pub async fn release(&self, slot_id: usize) {
        let mut slots = self.available_slots.lock().await;
        slots.push(slot_id);
    }
}

/// Worker管理器
pub struct WorkerManager {
    worker_id: String,
    config: WorkerConfig,
    gpu_monitor: Arc<GPUMonitor>,
    python_manager: Arc<PythonProcessManager>,
    shmem_manager: Arc<SharedMemoryManager>,
    processing_tasks: DashMap<String, ProcessingTask>,
    gpu_slot_pools: Vec<Arc<GpuSlotPool>>,
    stats: Arc<WorkerStats>,
    vad: Arc<Mutex<Silero>>,
}

/// 处理中的任务
#[derive(Debug, Clone)]
struct ProcessingTask {
    pub task_id: String,
    pub gpu_id: usize,
    pub slot_id: usize,
    pub python_pid: u32,
    pub start_time: Instant,
}

/// Worker统计 - 使用原子类型避免锁竞争
#[derive(Debug, Default)]
struct WorkerStats {
    pub total_tasks: AtomicU64,
    pub completed_tasks: AtomicU64,
    pub failed_tasks: AtomicU64,
    pub total_audio_ms: AtomicU64,
    pub total_processing_ms: AtomicU64,
}

impl WorkerManager {
    pub async fn new(
        worker_id: String,
        config: WorkerConfig,
        gpu_monitor: Arc<GPUMonitor>,
    ) -> Result<Arc<Self>> {
        info!("初始化Worker管理器: {}", worker_id);

        // 初始化共享内存管理器
        let shared_memory_config = SharedMemoryConfig::default();
        let shmem_manager = SharedMemoryManager::new(shared_memory_config)?;

        // 初始化Python进程管理器
        let python_manager =
            Arc::new(PythonProcessManager::new(config.clone(), shmem_manager.clone()).await?);

        // 启动Python进程
        python_manager.start_python_processes().await?;
        python_manager.clone().start_health_check();

        // 创建GPU槽位池（每个GPU对应一个并发池）
        let gpu_count = gpu_monitor.gpu_count();
        let gpu_slot_pools: Vec<_> = (0..gpu_count)
            .map(|_| Arc::new(GpuSlotPool::new(4))) // 每个 GPU 4 路并发
            .collect();

        let vad_path = "models/silero_vad.onnx";
        let vad = Arc::new(Mutex::new(Silero::new(SampleRate::SixteenkHz, vad_path)?));

        let manager = Arc::new(Self {
            worker_id,
            config,
            gpu_monitor,
            python_manager,
            shmem_manager,
            processing_tasks: DashMap::new(),
            gpu_slot_pools,
            stats: Arc::new(WorkerStats::default()),
            vad,
        });

        info!("Worker管理器初始化完成");

        Ok(manager)
    }

    #[instrument(skip(self, task))]
    pub async fn process_task(&self, task: STTTask) -> Result<mpsc::UnboundedReceiver<WorkerResponse>> {
        let start_time = Instant::now();
        
        // 原子计数，无锁更新
        self.stats.total_tasks.fetch_add(1, Ordering::Relaxed);

        info!(task_id = %task.task_id, "处理任务");

        // 1. 选择GPU
        let gpu_id = self.select_gpu_for_task(&task).await?;

        // 2. 准备音频数据 (包含 30s 快速路径)
        let prepared_task = self.prepare_task_data(&task, gpu_id).await?;

        // 3. 获取 GPU 槽位 (Slot 映射)
        let (permit, slot_id) = self.gpu_slot_pools[gpu_id].acquire().await;

        // 4. 获取流式结果接收器
        let mut python_rx = self
            .python_manager
            .process_task(&prepared_task, gpu_id, slot_id)
            .await?;

        let (tx, rx) = mpsc::unbounded_channel();
        let stats = Arc::clone(&self.stats);
        let gpu_slot_pool = Arc::clone(&self.gpu_slot_pools[gpu_id]);
        let task_id = task.task_id.clone();

        // 5. 启动转发协程，实现流式反馈
        tokio::spawn(async move {
            while let Some(response) = python_rx.recv().await {
                match &response {
                    WorkerResponse::TaskCompleted(_) => {
                        stats.completed_tasks.fetch_add(1, Ordering::Relaxed);
                        stats.total_processing_ms.fetch_add(start_time.elapsed().as_millis() as u64, Ordering::Relaxed);
                        let _ = tx.send(response);
                        info!(task_id = %task_id, duration_ms = start_time.elapsed().as_millis(), "任务最终处理完成");
                        break; 
                    }
                    WorkerResponse::Error(e) => {
                        stats.failed_tasks.fetch_add(1, Ordering::Relaxed);
                        error!(task_id = %task_id, error = %e, "任务处理失败");
                        let _ = tx.send(WorkerResponse::Error(e.clone()));
                        break;
                    }
                    WorkerResponse::TaskPartialResult(_) => {
                        // 转发局部结果给调用者
                        let _ = tx.send(response);
                    }
                    _ => {
                        let _ = tx.send(response);
                    }
                }
            }
            // 释放 Slot 资源
            gpu_slot_pool.release(slot_id).await;
            drop(permit);
        });

        Ok(rx)
    }

    async fn select_gpu_for_task(&self, task: &STTTask) -> Result<usize> {
        let gpu_status = self.gpu_monitor.get_gpu_status().await?;

        // 选择最佳GPU（目前简单返回0，后续可根据负载均衡逻辑扩展）
        let selected = gpu_status
            .iter()
            .enumerate()
            .filter(|(_, g)| g.state == GPUState::Idle)
            .max_by_key(|(_, g)| g.memory_free)
            .map(|(idx, _)| idx)
            .unwrap_or(0);

        Ok(selected)
    }

    async fn prepare_task_data(&self, task: &STTTask, gpu_id: usize) -> Result<PreparedTask> {
        // 解码音频文件
        let audio_data = self.decode_audio_file(&task.audio_path).await?;
        
        // IM 场景优化：99% 的语音小于 30s
        // 快速路径：短语音不走复杂分段逻辑
        let sample_rate = 16000;
        let thirty_seconds_samples = 30 * sample_rate;
        
        let segments = if audio_data.len() <= thirty_seconds_samples {
            vec![(0, audio_data.len())]
        } else {
            // 只有长语音才进行固定 30s 分段
            let mut s = Vec::new();
            let mut start = 0;
            while start < audio_data.len() {
                let end = (start + thirty_seconds_samples).min(audio_data.len());
                s.push((start, end));
                start = end;
            }
            info!(task_id = %task.task_id, segments = s.len(), "长语音分段处理");
            s
        };

        // 写入共享内存
        let shmem_refs = self.write_to_shared_memory(&audio_data, segments).await?;
        
        Ok(PreparedTask {
            task_id: task.task_id.clone(),
            audio_data,
            shmem_refs,
            language: task.language.clone(),
            metadata: task.metadata.clone(),
        })
    }

    async fn decode_audio_file(&self, path: &str) -> Result<Vec<f32>> {
        let (samples, sr) = read_wav_f32(Path::new(path))?;
        
        // 优化：如果是 16000 则直接返回，省掉重采样开销
        if sr == 16000 {
            return Ok(samples);
        }

        let channels = 1; 
        let resampled = resample_audio(&samples, sr.try_into().unwrap(), 16_000, channels)?;
        Ok(resampled)
    }

    async fn apply_vad(&self, audio_data: &[f32]) -> Result<Vec<(usize, usize)>> {
        if !self.config.enable_vad {
            return Ok(vec![(0, audio_data.len())]);
        }
        let start_vad_time = Instant::now();
        // 使用Silero VAD
        let mut vad_iter = VadIter::new(Arc::clone(&self.vad), VadParams::default());
        let samples_i16: Vec<i16> = audio_data.iter().map(|v| (v * 32767.0) as i16).collect();
        vad_iter.process(&samples_i16).await;
        info!(
            vad_ms = start_vad_time.elapsed().as_millis(),
            "vad处理完成"
        );
        let raw_segments: Vec<(usize, usize)> = vad_iter
            .speeches()
            .iter()
            .map(|s| (s.start as usize, s.end as usize))
            .collect();
        info!(
            vad2_ms = start_vad_time.elapsed().as_millis(),
            "vad处理完成"
        );
        // let segments = self.merge_short_segments(&raw_segments);
        // info!("merge 完成");
        Ok(raw_segments)
    }

    fn merge_short_segments(&self, segments: &[(usize, usize)]) -> Vec<(usize, usize)> {
        if segments.is_empty() {
            return vec![];
        }

        let min_gap_samples = self.config.min_gap_samples;
        let min_segment_samples = self.config.min_segment_samples;
        let max_segment_samples = self.config.max_segment_samples;
        let padding_samples = self.config.padding_samples;

        // -------------------- 1️⃣ 合并短间隔段 --------------------
        let mut merged = Vec::new();
        let mut current = segments[0];

        for &(next_start, next_end) in segments.iter().skip(1) {
            let gap = next_start.saturating_sub(current.1);
            if gap <= min_gap_samples && (current.1 - current.0 + gap + (next_end - next_start)) <= max_segment_samples {
                // 合并
                current.1 = next_end;
            } else {
                merged.push(current);
                current = (next_start, next_end);
            }
        }
        merged.push(current);

        // -------------------- 2️⃣ 切分过长段 + padding + 保证最小长度 --------------------
        let mut final_segments: Vec<(usize, usize)> = Vec::new();

        for (start, end) in merged {
            let mut s = start;

            while s < end {
                // 基于 max_segment_samples 计算结束位置
                let mut e = (s + max_segment_samples).min(end);

                // 加 padding，但不超过 end
                let start_pad = s.saturating_sub(padding_samples);
                let end_pad = (e + padding_samples).min(end);

                let mut seg_start = start_pad;
                let mut seg_end = end_pad;

                // 强制截断，保证不超过 max_segment_samples
                if seg_end - seg_start > max_segment_samples {
                    seg_end = seg_start + max_segment_samples;
                }

                // 如果段太短，尝试合并到上一段
                if seg_end - seg_start < min_segment_samples {
                    if let Some(last) = final_segments.last_mut() {
                        last.1 = seg_end;
                    } else {
                        final_segments.push((seg_start, seg_end));
                    }
                } else {
                    final_segments.push((seg_start, seg_end));
                }

                // 防止死循环
                if e <= s {
                    break;
                }

                s = e; // 下一段从 e 开始
            }
        }

        final_segments
    }


    async fn write_to_shared_memory(
        &self,
        audio_data: &[f32],
        segments: Vec<(usize, usize)>,
    ) -> Result<Vec<ShmemRef>> {
        let mut refs = Vec::new();

        for (start, end) in segments {
            let segment_data = &audio_data[start..end];

            // 写入共享内存
            let shmem_key = self.shmem_manager.write_audio(segment_data).await?;

            refs.push(ShmemRef {
                key: shmem_key,
                offset: 0,
                length: segment_data.len() * 4, // i16 = 2字节
                start_sample: start,
                end_sample: end,
            });
        }

        Ok(refs)
    }

    pub async fn cancel_task(&self, task_id: &str) {
        if let Some(task) = self.processing_tasks.get(task_id) {
            info!(task_id = task_id, "取消处理中的任务");

            // 通知Python进程取消
            self.python_manager
                .cancel_task(task_id, task.gpu_id)
                .await;

            // 移除处理状态
            self.processing_tasks.remove(task_id);
        }
    }

    pub async fn update_config(&self, new_config: WorkerConfig) {
        info!("更新Worker配置");

        // 更新配置
        // 这里需要实现配置的动态更新

        // 重启Python进程（如果必要）
        if new_config.model_path != self.config.model_path
            || new_config.compute_type != self.config.compute_type
        {
            warn!("模型或计算类型变更，需要重启Python进程");
            self.python_manager.restart_python_processes().await;
        }
    }

    pub async fn rebalance_tasks(&self) {
        info!("重新平衡任务");

        // 检查是否有GPU空闲但其他GPU繁忙
        let gpu_status = match self.gpu_monitor.get_gpu_status().await {
            Ok(status) => status,
            Err(e) => {
                error!("获取GPU状态失败: {}", e);
                return;
            }
        };

        let busy_gpus: Vec<_> = gpu_status
            .iter()
            .enumerate()
            .filter(|(_, g)| g.state == GPUState::Busy)
            .collect();

        let idle_gpus: Vec<_> = gpu_status
            .iter()
            .enumerate()
            .filter(|(_, g)| g.state == GPUState::Idle)
            .collect();

        if !busy_gpus.is_empty() && !idle_gpus.is_empty() {
            // 可以将部分任务从繁忙GPU迁移到空闲GPU
            // 实际实现需要考虑任务依赖和数据局部性
        }
    }

    pub async fn check_python_health(&self) {
        self.python_manager.check_health().await;
    }

    pub async fn shutdown(&self) -> Result<()> {
        info!("关闭Worker管理器");

        // 关闭Python进程
        self.python_manager.shutdown().await?;

        // 清理共享内存
        self.shmem_manager.cleanup_all().await?;

        info!("Worker管理器已关闭");

        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct PreparedBatch {
    pub batch_id: String,
    pub tasks: Vec<PreparedTask>,
    pub gpu_id: usize,
    pub config: WorkerConfig,
}

#[derive(Debug, Clone)]
pub struct PreparedTask {
    pub task_id: String,
    pub audio_data: Vec<f32>,
    pub shmem_refs: Vec<ShmemRef>,
    pub language: Option<String>,
    pub metadata: std::collections::HashMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct ShmemRef {
    pub key: String,
    pub offset: usize,
    pub length: usize,
    pub start_sample: usize,
    pub end_sample: usize,
}

fn read_wav_f32(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    let mut samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => {
            reader
                .samples::<f32>()
                .map(|s| s.map_err(|e| anyhow::anyhow!(e)))
                .collect::<Result<_>>()?
        }
        SampleFormat::Int => {
            let samples_max = match spec.bits_per_sample {
                8 => 128.0,
                16 => 32768.0,
                24 => 8_388_608.0,
                32 => 2_147_483_648.0,
                _ => return Err(anyhow::anyhow!("Unsupported bits per sample: {}", spec.bits_per_sample)),
            };
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / samples_max).map_err(|e| anyhow::anyhow!(e)))
                .collect::<Result<_>>()?
        }
    };

    // 转成单声道
    if spec.channels > 1 {
        let mut mono = vec![0f32; samples.len() / spec.channels as usize];
        for i in 0..mono.len() {
            let sum: f32 = samples[i * spec.channels as usize..(i + 1) * spec.channels as usize]
                .iter()
                .sum();
            mono[i] = sum / spec.channels as f32;
        }
        samples = mono;
    }

    Ok((samples, spec.sample_rate))
}


// fn resample_audio(samples: &[f32], src_sr: u32, tgt_sr: u32) -> Result<Vec<f32>> {
//     if src_sr == tgt_sr {
//         return Ok(samples.to_vec());
//     }

//     let ratio = tgt_sr as f64 / src_sr as f64;
//     let params = SincInterpolationParameters {
//         sinc_len: 256,
//         f_cutoff: 0.95,
//         interpolation: SincInterpolationType::Linear,
//         oversampling_factor: 256,
//         window: WindowFunction::BlackmanHarris2,
//     };
//     let mut resampler =
//         Async::<f32>::new_sinc(ratio, 2.0, &params, samples.len(), 1, FixedAsync::Input)?;
//     let input_adapter = InterleavedSlice::new(samples, 1, samples.len())?;
//     let out_len = resampler.process_all_needed_output_len(samples.len());
//     let mut outbuf = vec![0.0f32; out_len];
//     let mut output_adapter = InterleavedSlice::new_mut(&mut outbuf, 1, out_len)?;
//     resampler.process_into_buffer(&input_adapter, &mut output_adapter, None)?;
//     Ok(outbuf)
// }

use libsoxr::{Soxr, QualityFlags, QualityRecipe, QualitySpec, Result as SoxrResult};

/// 使用 libsoxr 重采样音频
/// 
/// # 参数
/// - `input`: 输入音频，f32 slice
/// - `src_sr`: 原始采样率
/// - `tgt_sr`: 目标采样率
/// - `channels`: 声道数
/// 
/// # 返回
/// 返回重采样后的 Vec<f32>
pub fn resample_audio(
    input: &[f32],
    src_sr: usize,
    tgt_sr: usize,
    channels: usize,
) -> SoxrResult<Vec<f32>> {

    // libsoxr 需要 u32
    let channels_u32 = channels.try_into().unwrap();

    // 高质量规格
    let spec = QualitySpec::new(&QualityRecipe::VeryHigh, QualityFlags::HI_PREC_CLOCK);

    // 创建 soxr 对象
    let mut soxr = Soxr::create(
        src_sr as f64,
        tgt_sr as f64,
        channels_u32,
        None,
        Some(&spec),
        None,
    )?;

    // 内部状态
    struct ResampleState<'a> {
        samples: &'a [f32],
        pos: usize,
        channels: u32,
    }

    fn input_fn(state: &mut ResampleState, buf: &mut [f32], req_samples: usize) -> SoxrResult<usize> {
        let start = state.pos;
        let end = (start + req_samples * state.channels as usize).min(state.samples.len());
        let n_samples = (end - start) / state.channels as usize;

        for (i, out) in buf.iter_mut().take(n_samples * state.channels as usize).enumerate() {
            *out = state.samples[start + i];
        }

        state.pos += n_samples * state.channels as usize;
        Ok(n_samples)
    }

    let mut state = ResampleState {
        samples: input,
        pos: 0,
        channels: channels_u32,
    };

    // 设置输入函数
    soxr.set_input(input_fn, Some(&mut state), 1024)?;

    // 输出缓冲区，初始大小为输入长度 * 比例 * 1.1 以防止不足
    let mut output_len = ((input.len() as f64) * (tgt_sr as f64 / src_sr as f64) * 1.1) as usize;
    let mut output = vec![0.0f32; output_len];

    // 收集输出
    let mut total_samples = 0;
    loop {
        let n = soxr.output(&mut output[total_samples..], 1024);
        total_samples += n * channels;
        if n == 0 {
            break;
        }
        // 自动扩容
        if total_samples + 1024 * channels > output.len() {
            output.resize(output.len() + 1024 * channels, 0.0);
        }
    }

    output.truncate(total_samples);
    Ok(output)
}
