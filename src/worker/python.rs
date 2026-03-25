use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use dashmap::DashMap;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{debug, error, info, instrument, warn};

use stt_pro_v2::common::types::{TaskResult, WorkerConfig, STTTask, WorkerResponse};

use crate::manager::PreparedTask;
use stt_pro_v2::shmem::SharedMemoryManager;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, mpsc, oneshot};

use std::sync::atomic::{AtomicBool, Ordering};
use tokio::io::ChildStderr;

use pyo3::prelude::*;
use pyo3::types::PyModule;

/// 嵌入的 Python 源码
static PYTHON_CODE: &str = include_str!("../../python/inference/worker.py");

/// 嵌入式 Python 运行入口
/// 此函数由子进程调用，通过 --mode python-worker 进入
pub fn run_embedded_python() -> Result<()> {
    info!("进入嵌入式 Python 运行环境");
    
    Python::with_gil(|py| {
        // 加载嵌入的源码作为模块
        let module = PyModule::from_code_bound(py, PYTHON_CODE, "worker.py", "worker")
            .map_err(|e| anyhow::anyhow!("加载 Python 源码失败: {:?}", e))?;
            
        // 运行 Python 的主循环 (假设 Python 端有一个 main 入口)
        // 实际上我们可以直接在 Python 侧解析命令行参数
        module.getattr("main")?
            .call0()
            .map_err(|e| {
                e.print_and_set_sys_last_vars(py);
                anyhow::anyhow!("Python 运行崩溃")
            })?;
            
        Ok(())
    })
}

/// 发送给 Python 进程的指令
enum ProcessCommand {
    /// 执行推理批次
    Batch {
        slot_id: usize,
        tasks: Vec<PreparedTask>,
        request_map: HashMap<String, mpsc::UnboundedSender<WorkerResponse>>,
    },
    /// 取消特定任务
    Cancel {
        task_id: String,
    },
    /// 关闭进程
    Shutdown {
        resp_tx: oneshot::Sender<()>,
    },
}

/// Python进程管理器
pub struct PythonProcessManager {
    config: WorkerConfig,
    shmem_manager: Arc<SharedMemoryManager>,
    process_status: DashMap<usize, ProcessStatus>,
    batch_senders: DashMap<(usize, usize), mpsc::Sender<MicroBatchRequest>>,
    command_txs: DashMap<usize, mpsc::Sender<ProcessCommand>>,
    gpu_busy_states: DashMap<usize, Arc<AtomicBool>>,
}

/// Python进程状态
#[derive(Debug, Clone)]
struct ProcessStatus {
    gpu_id: usize,
    is_busy: bool,
    tasks_processed: u64,
    last_heartbeat: Instant,
    memory_usage: f32,
    temperature: f32,
}

/// Python进程包装器
struct PythonProcess {
    gpu_id: usize,
    child: Child,
    stdin: tokio::process::ChildStdin,
    stdout: tokio::process::ChildStdout,
    // stderr: tokio::process::ChildStderr,
}

impl PythonProcessManager {
    pub async fn new(
        config: WorkerConfig,
        shmem_manager: Arc<SharedMemoryManager>,
    ) -> Result<Self> {
        info!("初始化Python进程管理器");

        Ok(Self {
            config,
            shmem_manager,
            process_status: DashMap::new(),
            batch_senders: DashMap::new(),
            command_txs: DashMap::new(),
            gpu_busy_states: DashMap::new(),
        })
    }

    #[instrument(skip(self))]
    pub async fn start_python_processes(self: Arc<Self>) -> Result<()> {
        let gpu_count = self.config.gpu_count;

        info!(gpu_count = gpu_count, "启动Python进程");

        for gpu_id in 0..gpu_count {
            match self.start_python_process(gpu_id).await {
                Ok(process) => {
                    // 创建指令 Channel
                    let (cmd_tx, cmd_rx) = mpsc::channel(100);
                    self.command_txs.insert(gpu_id, cmd_tx);
                    
                    // 初始化繁忙状态
                    let busy_state = Arc::new(AtomicBool::new(false));
                    self.gpu_busy_states.insert(gpu_id, Arc::clone(&busy_state));

                    self.process_status.insert(
                        gpu_id,
                        ProcessStatus {
                            gpu_id,
                            is_busy: false,
                            tasks_processed: 0,
                            last_heartbeat: Instant::now(),
                            memory_usage: 0.0,
                            temperature: 0.0,
                        },
                    );

                    // 启动 Process Actor 循环
                    let manager_actor = Arc::clone(&self);
                    tokio::spawn(async move {
                        manager_actor.run_process_loop(gpu_id, process, cmd_rx).await;
                    });

                    // 为每个槽位启动独立的微批次处理器
                    let concurrency = 4; // 每个 GPU 4 路并发
                    for slot_id in 0..concurrency {
                        let (tx, rx) = mpsc::channel(100);
                        self.batch_senders.insert((gpu_id, slot_id), tx);
                        
                        let manager_clone = Arc::clone(&self);
                        let busy_state_clone = Arc::clone(&busy_state);
                        tokio::spawn(async move {
                            manager_clone.run_micro_batcher(gpu_id, slot_id, rx, busy_state_clone).await;
                        });
                    }

                    info!(gpu_id = gpu_id, "Python进程启动成功并开启 Slot 映射微批处理器");
                }
                Err(e) => {
                    error!(gpu_id = gpu_id, error = %e, "Python进程启动失败");
                }
            }

            tokio::time::sleep(Duration::from_secs(2)).await;
        }

        info!("Python进程启动完成");

        Ok(())
    }

    /// Process Actor：持有 Python 进程所有权，按序处理指令
    async fn run_process_loop(
        &self,
        gpu_id: usize,
        mut process: PythonProcess,
        mut cmd_rx: mpsc::Receiver<ProcessCommand>,
    ) {
        info!(gpu_id = gpu_id, "启动 Process Actor 循环");
        
        while let Some(cmd) = cmd_rx.recv().await {
            match cmd {
                ProcessCommand::Batch { slot_id, tasks, request_map } => {
                    // 更新繁忙状态由 run_micro_batcher 统一管理
                    if let Err(e) = self.send_batch_to_process(&mut process, gpu_id, slot_id, tasks, &request_map).await {
                        error!(gpu_id = gpu_id, error = %e, "执行批次失败");
                        for (_, tx) in request_map {
                            let _ = tx.send(WorkerResponse::Error(e.to_string()));
                        }
                    }
                }
                ProcessCommand::Cancel { task_id } => {
                    let command = format!("CANCEL {}\n", task_id);
                    if let Err(e) = process.stdin.write_all(command.as_bytes()).await {
                        error!(gpu_id = gpu_id, task_id = %task_id, error = %e, "发送取消指令失败");
                    }
                    let _ = process.stdin.flush().await;
                }
                ProcessCommand::Shutdown { resp_tx } => {
                    info!(gpu_id = gpu_id, "收到关闭指令");
                    let _ = process.stdin.write_all(b"SHUTDOWN\n").await;
                    let _ = process.stdin.flush().await;
                    let _ = tokio::time::timeout(Duration::from_secs(5), process.child.wait()).await;
                    let _ = resp_tx.send(());
                    break;
                }
            }
        }
    }

    async fn run_micro_batcher(
        &self,
        gpu_id: usize,
        slot_id: usize,
        mut rx: mpsc::Receiver<MicroBatchRequest>,
        busy_state: Arc<AtomicBool>,
    ) {
        let max_batch_size = 10;
        let wait_duration = Duration::from_millis(20);

        loop {
            let mut requests = Vec::new();
            
            // 1. 等待第一个任务
            let first_req = match rx.recv().await {
                Some(req) => req,
                None => return, // Channel closed
            };
            requests.push(first_req);

            // 2. 快触发逻辑：如果 GPU 空闲，第一个任务直接发
            let is_busy = busy_state.load(Ordering::Acquire);
            if !is_busy {
                // 设置为繁忙并立即处理
                busy_state.store(true, Ordering::Release);
                self.dispatch_batch(gpu_id, slot_id, requests, Arc::clone(&busy_state)).await;
                continue;
            }

            // 3. 繁忙路径：等待 20ms 收集更多任务
            let mut deadline = Instant::now() + wait_duration;
            loop {
                let timeout = deadline.saturating_duration_since(Instant::now());
                if timeout.is_zero() { break; }

                match tokio::time::timeout(timeout, rx.recv()).await {
                    Ok(Some(req)) => {
                        requests.push(req);
                        if requests.len() >= max_batch_size {
                            break;
                        }
                    }
                    Ok(None) => break, // Channel closed
                    Err(_) => break,    // Timeout
                }
            }

            // 4. 发送批次给 Process Actor
            self.dispatch_batch(gpu_id, slot_id, requests, Arc::clone(&busy_state)).await;
        }
    }

    /// 辅助方法：将批次发送给 Process Actor
    async fn dispatch_batch(
        &self,
        gpu_id: usize,
        slot_id: usize,
        requests: Vec<MicroBatchRequest>,
        busy_state: Arc<AtomicBool>,
    ) {
        let mut request_map: HashMap<String, mpsc::UnboundedSender<WorkerResponse>> = HashMap::new();
        let mut tasks = Vec::new();
        for req in requests {
            request_map.insert(req.task.task_id.clone(), req.response_tx);
            tasks.push(req.task);
        }

        if let Some(cmd_tx) = self.command_txs.get(&gpu_id) {
            let busy_state_inner = Arc::clone(&busy_state);
            // 这里我们希望在批次真正完成后重置 busy_state
            // 方案：在 Actor 处理完 Batch 后重置，或者在 MicroBatcher 中包装回调
            // 为了简单，我们让 Actor 在 send_batch_to_process 返回后重置
            let _ = cmd_tx.send(ProcessCommand::Batch { 
                slot_id, 
                tasks, 
                request_map 
            }).await;
        } else {
            error!(gpu_id = gpu_id, "GPU 指令渠道未找到");
            for (_, tx) in request_map {
                let _ = tx.send(WorkerResponse::Error(format!("GPU {} 指令渠道未找到", gpu_id)));
            }
            busy_state.store(false, Ordering::Release);
        }
    }

    async fn send_batch_to_process(
        &self,
        process: &mut PythonProcess,
        gpu_id: usize,
        slot_id: usize,
        tasks: Vec<PreparedTask>,
        request_map: &HashMap<String, mpsc::UnboundedSender<WorkerResponse>>,
    ) -> Result<()> {
        let start_time = Instant::now();
        let input = self.prepare_batch_input(gpu_id, slot_id, tasks).await?;
        let input_json = serde_json::to_string(&input)?;
        let command = format!("BATCH {}\n", input_json);
        
        process.stdin.write_all(command.as_bytes()).await?;
        process.stdin.flush().await?;

        let mut stdout_reader = BufReader::new(&mut process.stdout);
        
        // 循环读取直到收到最终结果
        loop {
            let mut line = String::new();
            tokio::time::timeout(
                Duration::from_secs(60), 
                stdout_reader.read_line(&mut line),
            ).await??;

            let line = line.trim();
            if line.is_empty() { continue; }

            if let Some(json_str) = line.strip_prefix("STREAM_RESULT ") {
                if let Ok(partial_res) = serde_json::from_str::<TaskResult>(json_str) {
                    if let Some(tx) = request_map.get(&partial_res.task_id) {
                        let _ = tx.send(WorkerResponse::TaskPartialResult(partial_res));
                    }
                }
                continue;
            }

            if let Ok(final_results) = serde_json::from_str::<Vec<TaskResult>>(line) {
                info!(
                    gpu_id = gpu_id,
                    slot_id = slot_id,
                    batch_size = final_results.len(),
                    stt_ms = start_time.elapsed().as_millis(),
                    "微批次最终处理完成"
                );
                
                for res in final_results {
                    if let Some(tx) = request_map.get(&res.task_id) {
                        let _ = tx.send(WorkerResponse::TaskCompleted(res));
                    }
                }
                break;
            }
        }

        // 处理完成后，重置该 GPU 的繁忙状态
        if let Some(busy_state) = self.gpu_busy_states.get(&gpu_id) {
            busy_state.store(false, Ordering::Release);
        }

        Ok(())
    }

    async fn prepare_batch_input(&self, gpu_id: usize, slot_id: usize, tasks: Vec<PreparedTask>) -> Result<serde_json::Value> {
        let mut tasks_input = Vec::new();

        for task in tasks {
            let mut segments_input = Vec::new();
            for shmem_ref in task.shmem_refs {
                let shmem_path = self.shmem_manager.get_path(&shmem_ref.key).await?;
                segments_input.push(serde_json::json!({
                    "shmem_path": shmem_path,
                    "offset": shmem_ref.offset,
                    "length": shmem_ref.length,
                    "start": shmem_ref.start_sample,
                    "end": shmem_ref.end_sample,
                }));
            }

            tasks_input.push(serde_json::json!({
                "task_id": task.task_id,
                "segments": segments_input,
                "language": task.language,
                "metadata": task.metadata,
            }));
        }

        Ok(serde_json::json!({
            "tasks": tasks_input,
            "gpu_id": gpu_id,
            "slot_id": slot_id,
            "config": {
                "model_path": self.config.model_path,
                "compute_type": self.config.compute_type,
                "enable_vad": self.config.enable_vad,
                "language": self.config.language,
            },
            "timestamp": chrono::Utc::now().timestamp(),
        }))
    }

    /// 读取并打印 Python stderr
    fn spawn_stderr_logger(&self, stderr: ChildStderr, gpu_id: usize) {
        tokio::spawn(async move {
            let reader = BufReader::new(stderr);
            let mut lines = reader.lines();

            while let Ok(Some(line)) = lines.next_line().await {
                let line = line.trim();
                if line.is_empty() { continue; }

                // 尝试解析等级
                if let Some((level, msg)) = line.strip_prefix('[')
                                            .and_then(|s| s.split_once("] "))
                {
                    match level {
                        "INFO" => tracing::info!(gpu_id, "Python: {}", msg),
                        "WARN" => tracing::warn!(gpu_id, "Python: {}", msg),
                        "ERROR" => tracing::error!(gpu_id, "Python: {}", msg),
                        _ => tracing::debug!(gpu_id, "Python: {}", line),
                    }
                } else {
                    tracing::debug!(gpu_id, "Python: {}", line);
                }
            }
        });
    }


    #[instrument(skip(self))]
    async fn start_python_process(&self, gpu_id: usize) -> Result<PythonProcess> {
        let current_exe = std::env::current_exe()?;
        info!(gpu_id = gpu_id, exe = ?current_exe, "启动嵌入式 Python 进程副本");

        let mut command = Command::new(current_exe);
        
        command
            .arg("--mode")
            .arg("python-worker")
            .arg("--gpu-id")
            .arg(gpu_id.to_string())
            .arg("--model-path")
            .arg(&self.config.model_path)
            .arg("--batch-size")
            .arg(self.config.max_batch_size.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // 设置环境变量
        command.env("CUDA_VISIBLE_DEVICES", gpu_id.to_string());
        // command.env("PYTHONPATH", "python"); // 不再需要，源码已嵌入

        let mut child = command.spawn()?;

        let stdin = child.stdin.take().context("无法获取stdin")?;
        let stdout = child.stdout.take().context("无法获取stdout")?;
        let stderr = child.stderr.take().context("无法获取stderr")?;

        // 启动 stderr 日志读取
        self.spawn_stderr_logger(stderr, gpu_id);

        // 等待进程就绪
        tokio::time::sleep(Duration::from_secs(5)).await;

        Ok(PythonProcess {
            gpu_id,
            child,
            stdin,
            stdout,
        })
    }

    #[instrument(skip(self, task))]
    pub async fn process_task(
        &self,
        task: &PreparedTask,
        gpu_id: usize,
        slot_id: usize,
    ) -> Result<mpsc::UnboundedReceiver<WorkerResponse>> {
        let (tx, rx) = mpsc::unbounded_channel();
        
        let request = MicroBatchRequest {
            task: task.clone(),
            slot_id,
            response_tx: tx,
        };

        // 根据 gpu_id 和 slot_id 发送到对应的微批处理器
        if let Some(sender) = self.batch_senders.get(&(gpu_id, slot_id)) {
            sender.send(request).await.map_err(|_| anyhow::anyhow!("微批处理器渠道已关闭"))?;
        } else {
            return Err(anyhow::anyhow!("GPU {} Slot {} 批次发送器未找到", gpu_id, slot_id));
        }

        Ok(rx)
    }

    #[instrument(skip(self))]
    pub async fn cancel_task(&self, task_id: &str, gpu_id: usize) {
        if let Some(cmd_tx) = self.command_txs.get(&gpu_id) {
            let _ = cmd_tx.send(ProcessCommand::Cancel { 
                task_id: task_id.to_string() 
            }).await;
        }
    }

    pub async fn restart_python_processes(&self) {
        info!("重启所有Python进程 - 注意：此操作在 Actor 模式下需重新实现");
        // 在 Actor 模式下，重启通常通过先 Shutdown 再重新 Start 实现
        // 这里简化处理，实际生产环境建议通过 Actor 内部状态机实现
    }

    #[instrument(skip(self))]
    pub async fn check_health(&self) {
        // 健康检查逻辑可以保持现状，或者通过发送特殊的 Ping 指令给 Actor
        // 目前先保持简单
    }

    #[instrument(skip(self))]
    pub async fn shutdown(&self) -> Result<()> {
        info!("关闭所有Python进程");

        let mut wait_futs = Vec::new();

        for entry in self.command_txs.iter() {
            let gpu_id = *entry.key();
            let cmd_tx = entry.value();
            
            let (resp_tx, resp_rx) = oneshot::channel();
            let _ = cmd_tx.send(ProcessCommand::Shutdown { resp_tx }).await;
            wait_futs.push(resp_rx);
        }

        // 等待所有进程关闭
        for fut in wait_futs {
            let _ = tokio::time::timeout(Duration::from_secs(10), fut).await;
        }

        Ok(())
    }

    pub async fn start_health_check(self: Arc<Self>) {
        let manager = Arc::clone(&self);

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(30));
            loop {
                interval.tick().await;
                manager.check_health().await;
            }
        });
    }
}
