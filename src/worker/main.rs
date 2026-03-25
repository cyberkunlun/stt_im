use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Parser;
use tokio::sync::{Mutex, RwLock, mpsc};
use tokio::time;
use tracing::{debug, error, info, instrument, warn};

use stt_pro_v2::common::types::{
    SchedulerCommand, WorkerConfig, WorkerResponse, WorkerStatus, GPUState, STTTask, TaskResult
};
use stt_pro_v2::pb;

mod gpu;
mod grpc;
mod manager;
mod python;
mod silero;
mod utils;
mod vad_iter;

use manager::WorkerManager;
use grpc::{GrpcClient, convert_worker_status_to_pb};
use stt_pro_v2::stats::StatsManager;

/// 命令行参数
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// 调度器地址
    #[arg(short, long, default_value = "http://localhost:50051")]
    scheduler_url: String,

    /// Worker ID
    #[arg(long)]
    worker_id: Option<String>,

    /// 主机名
    #[arg(long)]
    hostname: Option<String>,

    /// 配置文件路径
    #[arg(short, long, default_value = "configs/worker.toml")]
    config_path: String,

    /// GPU数量（自动检测）
    #[arg(long)]
    gpu_count: Option<usize>,

    /// 模型路径
    #[arg(long, default_value = "large-v3")]
    model_path: String,

    /// 计算类型
    #[arg(long, default_value = "int8_float16")]
    compute_type: String,

    /// 最大批处理大小
    #[arg(long, default_value_t = 16)]
    max_batch_size: usize,

    /// 共享内存大小 (MB)
    #[arg(long, default_value_t = 512)]
    shmem_size_mb: usize,

    /// 运行模式 (worker 或 python-worker)
    #[arg(long, default_value = "worker")]
    mode: String,

    /// GPU ID (仅用于 python-worker 模式)
    #[arg(long)]
    gpu_id: Option<usize>,
}

/// Rust Worker主结构
struct RustWorker {
    worker_id: String,
    config: WorkerConfig,
    manager: Arc<WorkerManager>,
    event_tx: Option<mpsc::Sender<pb::WorkerEvent>>,
    command_rx: Option<mpsc::Receiver<SchedulerCommand>>,
    status: Arc<RwLock<WorkerStatus>>,
    stats: Arc<StatsManager>,
    is_running: Arc<Mutex<bool>>,
    gpu_monitor: Arc<gpu::GPUMonitor>,
}

impl RustWorker {
    async fn new(args: Args) -> Result<Self> {
        // 生成Worker ID
        let worker_id = args
            .worker_id
            .unwrap_or_else(|| format!("worker-{}", uuid::Uuid::new_v4()));

        // 获取主机名
        let hostname = args.hostname.unwrap_or_else(|| {
            hostname::get()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
            
        });

        // 加载配置
        let config = if !args.config_path.is_empty() {
             // Try loading from provided path, fallback if needed or just load
             if tokio::fs::try_exists(&args.config_path).await? {
                 load_config(&args.config_path).await?
             } else {
                 // Fallback or default
                 warn!("Config file not found at {}, using defaults/args", args.config_path);
                 // Create a default config based on args
                  WorkerConfig {
                    max_batch_size: args.max_batch_size,
                    max_queue_size: 100,
                    gpu_count: 1,
                    gpu_memory_threshold: 0.95,
                    enable_vad: true,
                    vad_threshold: 0.5,
                    model_path: args.model_path,
                    compute_type: args.compute_type,
                    language: None,
                    heartbeat_interval: Duration::from_secs(10),
                    min_gap_samples: 1000,
                    min_segment_samples: 1000,
                    max_segment_samples: 160000, // 10s
                    padding_samples: 1000,
                    retry_count: 3,
                    scheduler_url: args.scheduler_url,
                    python_executable: None,
                }
             }
        } else {
             // Should not happen due to default_value
             panic!("Config path is empty");
        };

        // 初始化GPU监控
        let gpu_count = args
            .gpu_count
            .unwrap_or_else(|| gpu::GPUMonitor::detect_gpu_count().max(1));

        let gpu_monitor = Arc::new(gpu::GPUMonitor::new(gpu_count));

        // 初始化Worker状态
        let gpu_status = gpu_monitor.get_gpu_status().await?;
        let available_gpus = gpu_status
            .iter()
            .filter(|g| g.state == GPUState::Idle)
            .count();

        let status = WorkerStatus {
            worker_id: worker_id.clone(),
            hostname,
            ip_address: get_local_ip().await.unwrap_or_default(),
            total_gpus: gpu_status.len(),
            available_gpus,
            gpus: gpu_status,
            cpu_usage: 0.0,
            memory_usage: 0.0,
            disk_usage: 0.0,
            queue_size: 0,
            tasks_processed: 0,
            avg_processing_time: 0.0,
            last_heartbeat: chrono::Utc::now().timestamp() as u64,
            version: env!("CARGO_PKG_VERSION").to_string(),
            capabilities: vec![
                "whisper-stt".to_string(),
                "batch-inference".to_string(),
                "vad".to_string(),
                "diarization".to_string(),
            ],
        };

        // 初始化Worker管理器
        let manager =
            WorkerManager::new(worker_id.clone(), config.clone(), gpu_monitor.clone()).await?;

        // 初始化统计
        let stats = Arc::new(StatsManager::new("worker", &worker_id)?);

        Ok(Self {
            worker_id,
            config,
            manager,
            event_tx: None,
            command_rx: None,
            status: Arc::new(RwLock::new(status)),
            stats,
            is_running: Arc::new(Mutex::new(true)),
            gpu_monitor,
        })
    }

    #[instrument(skip(self))]
    async fn connect_to_scheduler(&mut self, scheduler_url: &str) -> Result<()> {
        info!(url = scheduler_url, "连接到调度器 (gRPC)");

        // Connect via gRPC
        let mut client = GrpcClient::connect(scheduler_url.to_string()).await?;
        
        let (tx, rx) = mpsc::channel(100);
        self.event_tx = Some(tx);
        
        let cmd_rx = client.establish_stream(rx).await?;
        self.command_rx = Some(cmd_rx);

        // 发送注册消息
        self.register_with_scheduler().await?;

        info!("已连接到调度器");

        Ok(())
    }

    #[instrument(skip(self))]
    async fn register_with_scheduler(&self) -> Result<()> {
        let status = self.status.read().await;
        let req = pb::RegisterRequest {
            worker_id: self.worker_id.clone(),
            hostname: status.hostname.clone(),
            capabilities: status.capabilities.clone(),
        };
        
        let event = pb::WorkerEvent {
            event: Some(pb::worker_event::Event::Register(req)),
        };
        
        if let Some(tx) = &self.event_tx {
            tx.send(event).await.map_err(|e| anyhow::anyhow!("发送注册失败: {}", e))?;
            info!("发送注册请求成功");
        } else {
            return Err(anyhow::anyhow!("尚未连接到调度器"));
        }

        Ok(())
    }

    #[instrument(skip(self))]
    async fn run(&mut self) -> Result<()> {
        info!("启动Rust Worker: {}", self.worker_id);

        // 启动后台任务
        self.start_background_tasks().await?;

        let mut command_rx = self.command_rx.take().ok_or(anyhow::anyhow!("Command receiver not initialized"))?;

        // 主循环
        while *self.is_running.lock().await {
            tokio::select! {
                cmd_opt = command_rx.recv() => {
                    match cmd_opt {
                        Some(command) => {
                            self.handle_scheduler_command(command).await?;
                        }
                        None => {
                            error!("调度器连接断开");
                            break;
                        }
                    }
                }
                _ = time::sleep(Duration::from_millis(100)) => {
                    // 处理本地任务队列 (如果有)
                    self.process_local_queue().await?;
                }
            }
        }

        info!("Rust Worker已停止");

        Ok(())
    }

    async fn start_background_tasks(&self) -> Result<()> {
        // 1. 心跳任务
        let status_clone = self.status.clone();
        let event_tx_clone = self.event_tx.clone().ok_or(anyhow::anyhow!("Event TX not initialized"))?;

        tokio::spawn(async move {
            let mut interval = time::interval(Duration::from_secs(10));
            loop {
                interval.tick().await;
                Self::send_heartbeat(&status_clone, &event_tx_clone).await;
            }
        });

        // 2. GPU监控任务
        let gpu_monitor_clone = self.gpu_monitor.clone();
        let status_clone = self.status.clone();

        tokio::spawn(async move {
            let mut interval = time::interval(Duration::from_secs(5));
            loop {
                interval.tick().await;
                Self::update_gpu_status(&gpu_monitor_clone, &status_clone).await;
            }
        });

        // 3. 系统监控任务
        let status_clone = self.status.clone();

        tokio::spawn(async move {
            let mut interval = time::interval(Duration::from_secs(30));
            loop {
                interval.tick().await;
                Self::update_system_status(&status_clone).await;
            }
        });

        // 4. Python进程健康检查
        let manager_clone = self.manager.clone();

        tokio::spawn(async move {
            let mut interval = time::interval(Duration::from_secs(60));
            loop {
                interval.tick().await;
                manager_clone.check_python_health().await;
            }
        });

        Ok(())
    }

    #[instrument(skip(self))]
    async fn handle_scheduler_command(&self, command: SchedulerCommand) -> Result<()> {
        match command {
            SchedulerCommand::AssignTask(task) => {
                info!(task_id = %task.task_id, "收到任务");

                // 更新状态
                {
                    let mut status = self.status.write().await;
                    if status.queue_size + 1 > self.config.max_queue_size {
                        error!("队列已满，拒绝任务 {}", task.task_id);
                        self.send_response(WorkerResponse::TaskRejected(task.task_id, "队列已满".to_string())).await?;
                        return Ok(());
                    }

                    status.queue_size += 1;
                }

                // 处理任务 (流式反馈)
                match self.manager.process_task(task).await {
                    Ok(mut result_rx) => {
                        while let Some(response) = result_rx.recv().await {
                            // 发送响应给调度器
                            self.send_response(response.clone()).await?;

                            // 更新状态
                            match &response {
                                WorkerResponse::TaskCompleted(_) | WorkerResponse::Error(_) => {
                                    let mut status = self.status.write().await;
                                    status.queue_size = status.queue_size.saturating_sub(1);
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                    Err(e) => {
                        error!("处理任务失败: {}", e);
                        self.send_response(WorkerResponse::Error(e.to_string()))
                            .await?;
                        
                        // 失败也要减计数
                        {
                            let mut status = self.status.write().await;
                            status.queue_size = status.queue_size.saturating_sub(1);
                        }
                    }
                }
            }
            SchedulerCommand::CancelTask(task_id) => {
                info!(task_id = %task_id, "取消任务");
                self.manager.cancel_task(&task_id).await;
            }
            SchedulerCommand::UpdateConfig(new_config) => {
                info!("更新配置");
                self.manager.update_config(new_config).await;
            }
            SchedulerCommand::Heartbeat => {
                // 主动心跳请求
                if let Some(tx) = &self.event_tx {
                     Self::send_heartbeat(&self.status, tx).await;
                }
            }
            SchedulerCommand::Shutdown => {
                info!("收到关闭命令");
                *self.is_running.lock().await = false;
            }
            SchedulerCommand::Rebalance => {
                info!("收到重新平衡命令");
                self.manager.rebalance_tasks().await;
            }
            SchedulerCommand::NoOp => {
                // 什么也不做，心跳确认或注册 Ack 已处理
            }
        }

        Ok(())
    }

    async fn process_local_queue(&self) -> Result<()> {
        // 处理本地等待的任务
        Ok(())
    }

    async fn send_response(&self, response: WorkerResponse) -> Result<()> {
        if let Some(tx) = &self.event_tx {
             let event = match response {
                 WorkerResponse::TaskCompleted(result) | WorkerResponse::TaskPartialResult(result) => {
                     pb::WorkerEvent {
                        event: Some(pb::worker_event::Event::TaskResult(grpc::convert_task_result_to_pb(result)))
                     }
                 }
                 WorkerResponse::Heartbeat(status) => {
                     pb::WorkerEvent {
                         event: Some(pb::worker_event::Event::Heartbeat(convert_worker_status_to_pb(status)))
                     }
                 }
                 WorkerResponse::Error(e) => {
                     // Proto doesn't have explicit Error event at top level?
                     // Maybe log it or send a dummy heartbeat with error?
                     // For now just log
                     warn!("Cannot send error response via proto yet: {}", e);
                     return Ok(());
                 }
                 _ => {
                     warn!("Unsupported response type for proto: {:?}", response);
                     return Ok(());
                 }
             };
             
             tx.send(event).await.map_err(|e| anyhow::anyhow!("发送消息失败: {}", e))?;
        }

        Ok(())
    }

    async fn send_heartbeat(status: &Arc<RwLock<WorkerStatus>>, event_tx: &mpsc::Sender<pb::WorkerEvent>) {
        let status = status.read().await.clone();
        let pb_status = convert_worker_status_to_pb(status);
        
        let event = pb::WorkerEvent {
            event: Some(pb::worker_event::Event::Heartbeat(pb_status)),
        };

        if let Err(e) = event_tx.send(event).await {
            error!("心跳发送失败: {}", e);
        } else {
            debug!("心跳发送成功");
        }
    }

    async fn update_gpu_status(
        gpu_monitor: &Arc<gpu::GPUMonitor>,
        status: &Arc<RwLock<WorkerStatus>>,
    ) {
        match gpu_monitor.get_gpu_status().await {
            Ok(gpu_status) => {
                let available_gpus = gpu_status
                    .iter()
                    .filter(|g| g.state == GPUState::Idle)
                    .count();

                let mut status = status.write().await;
                status.gpus = gpu_status;
                status.available_gpus = available_gpus;
            }
            Err(e) => {
                error!("更新GPU状态失败: {}", e);
            }
        }
    }

    async fn update_system_status(status: &Arc<RwLock<WorkerStatus>>) {
        use sysinfo::System;

        let sys = System::new_all();

        let cpu_usage = sys.global_cpu_usage() as f32;
        let memory_usage = (sys.used_memory() as f32 / sys.total_memory() as f32) * 100.0;

        let mut status = status.write().await;
        status.cpu_usage = cpu_usage;
        status.memory_usage = memory_usage;
    }

    #[instrument(skip(self))]
    async fn shutdown(&self) -> Result<()> {
        info!("关闭Rust Worker");

        // 停止后台任务
        *self.is_running.lock().await = false;

        // 关闭Python进程
        self.manager.shutdown().await?;

        // gRPC stream will be closed when event_tx is dropped
        
        info!("Rust Worker已完全关闭");

        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter("info,distributed_stt=debug")
        .init();

    let args = Args::parse();

    // 检查运行模式
    if args.mode == "python-worker" {
        info!("以嵌入式 Python 模式启动子进程");
        // 调用 python.rs 中的嵌入式入口
        return python::run_embedded_python();
    }

    info!("启动分布式STT Worker");

    // 创建Worker
    let mut worker = RustWorker::new(args).await?;

    // 连接到调度器
    let scheduler_url = worker.config.scheduler_url.clone();
    if let Err(e) = worker.connect_to_scheduler(&scheduler_url).await {
        error!("无法连接到调度器: {}", e);
        return Err(e);
    }

    // 运行Worker
    match worker.run().await {
        Ok(_) => info!("Worker运行完成"),
        Err(e) => error!("Worker运行失败: {}", e),
    }

    // 优雅关闭
    worker.shutdown().await?;

    Ok(())
}

async fn load_config(path: &str) -> Result<WorkerConfig> {
    let content = tokio::fs::read_to_string(path).await?;
    let config: WorkerConfig = toml::from_str(&content)?;
    Ok(config)
}

async fn get_local_ip() -> Result<String> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0")?;
    socket.connect("8.8.8.8:80")?;
    let local_addr = socket.local_addr()?;
    Ok(local_addr.ip().to_string())
}
