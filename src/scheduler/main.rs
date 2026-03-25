use std::collections::{BinaryHeap, HashMap};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
};
use clap::Parser;
use dashmap::DashMap;
use futures::stream::FuturesUnordered;
use prometheus::{Encoder, Gauge, Histogram, IntCounter, IntGauge, Registry, TextEncoder};
use tokio::net::TcpListener;
use tokio::sync::RwLock;
use tokio::sync::{Semaphore, mpsc};
use tokio::time;
use tracing::{error, info, instrument, warn};

// use nng::Protocol;
// use nng::Socket;
use stt_pro_v2::common::types::{
    BatchResult, BatchTask, GPUStatus, LoadBalanceStrategy, STTTask, TaskPriority, TaskResult,
    TaskStatus, WorkerConfig, WorkerResponse, WorkerStatus,
};
use stt_pro_v2::types::SchedulerCommand;
mod api;
mod grpc;
mod state;
mod strategy;
mod webui;

use state::SchedulerState;
use strategy::LoadBalancer;
/// 命令行参数
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// 监听地址
    #[arg(short, long, default_value = "0.0.0.0:8081")]
    listen_addr: String,

    /// API密钥（可选）
    #[arg(long)]
    api_key: Option<String>,

    /// 配置文件路径
    #[arg(short, long, default_value = "configs/scheduler.toml")]
    config_path: String,

    /// 启用Web UI
    #[arg(long)]
    web_ui: bool,

    /// Web UI端口
    #[arg(long, default_value_t = 3001)]
    web_port: u16,

    /// 监控端口
    #[arg(long, default_value_t = 9091)]
    metrics_port: u16,

    /// GRPC端口
    #[arg(long, default_value_t = 50051)]
    grpc_port: u16,

    /// 启用集群模式
    #[arg(long)]
    cluster: bool,

    /// 集群节点地址（逗号分隔）
    #[arg(long)]
    cluster_nodes: Option<String>,
}

/// 中央调度器
pub struct CentralScheduler {
    pub state: Arc<SchedulerState>,
    pub load_balancer: Arc<LoadBalancer>,
    pub config: SchedulerConfig,
    pub task_queue: Arc<RwLock<BinaryHeap<QueuedTask>>>,
    pub completed_tasks: DashMap<String, TaskResult>,
    pub metrics: Metrics,
    pub cluster_manager: Option<ClusterManager>,
}

/// 调度器配置
#[derive(Debug, Clone, serde::Deserialize)]
struct SchedulerConfig {
    pub max_workers: usize,
    pub max_tasks_per_worker: usize,
    #[serde(with = "humantime_serde")]
    pub task_timeout: Duration,
    pub load_balance_strategy: LoadBalanceStrategy,
    pub enable_priority_queue: bool,
    pub auto_rebalance: bool,
    #[serde(with = "humantime_serde")]
    pub rebalance_interval: Duration,
    pub backup_scheduler: Option<String>,
    pub kafka_brokers: Vec<String>,
    pub redis_url: String,
    pub postgres_url: String,
}

/// 排队任务
#[derive(Debug, Clone)]
pub struct QueuedTask {
    pub task: STTTask,
    pub priority: TaskPriority,
    pub queued_at: Instant,
    pub retry_count: u32,
}

impl PartialEq for QueuedTask {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.queued_at == other.queued_at
    }
}

impl Eq for QueuedTask {}

impl PartialOrd for QueuedTask {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedTask {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match self.priority.cmp(&other.priority) {
            std::cmp::Ordering::Equal => other.queued_at.cmp(&self.queued_at),
            ord => ord,
        }
    }
}

/// 指标收集
#[derive(Debug, Clone)]
struct Metrics {
    registry: Registry,
    tasks_submitted: IntCounter,
    tasks_completed: IntCounter,
    tasks_failed: IntCounter,
    tasks_timeout: IntCounter,
    active_workers: IntGauge,
    queue_size: IntGauge,
    avg_processing_time: Histogram,
    gpu_utilization: Gauge,
    worker_cpu_usage: Gauge,
    scheduler_latency: Histogram,
}

impl Metrics {
    fn new() -> Result<Self> {
        let registry = Registry::new();

        let tasks_submitted = IntCounter::new(
            "scheduler_tasks_submitted_total",
            "Total number of tasks submitted",
        )?;

        let tasks_completed = IntCounter::new(
            "scheduler_tasks_completed_total",
            "Total number of tasks completed",
        )?;

        let tasks_failed = IntCounter::new(
            "scheduler_tasks_failed_total",
            "Total number of tasks failed",
        )?;

        let tasks_timeout = IntCounter::new(
            "scheduler_tasks_timeout_total",
            "Total number of tasks timeout",
        )?;

        let active_workers = IntGauge::new("scheduler_active_workers", "Number of active workers")?;

        let queue_size = IntGauge::new("scheduler_queue_size", "Number of tasks in queue")?;

        let avg_processing_time = Histogram::with_opts(
            prometheus::HistogramOpts::new(
                "scheduler_avg_processing_time_seconds",
                "Average processing time in seconds",
            )
            .buckets(vec![0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0]),
        )?;

        let gpu_utilization = Gauge::new(
            "scheduler_gpu_utilization_percent",
            "Average GPU utilization across all workers",
        )?;

        let worker_cpu_usage = Gauge::new(
            "scheduler_worker_cpu_usage_percent",
            "Average CPU usage across all workers",
        )?;

        let scheduler_latency = Histogram::with_opts(
            prometheus::HistogramOpts::new(
                "scheduler_latency_seconds",
                "Scheduler processing latency",
            )
            .buckets(vec![0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]),
        )?;

        registry.register(Box::new(tasks_submitted.clone()))?;
        registry.register(Box::new(tasks_completed.clone()))?;
        registry.register(Box::new(tasks_failed.clone()))?;
        registry.register(Box::new(tasks_timeout.clone()))?;
        registry.register(Box::new(active_workers.clone()))?;
        registry.register(Box::new(queue_size.clone()))?;
        registry.register(Box::new(avg_processing_time.clone()))?;
        registry.register(Box::new(gpu_utilization.clone()))?;
        registry.register(Box::new(worker_cpu_usage.clone()))?;
        registry.register(Box::new(scheduler_latency.clone()))?;

        Ok(Self {
            registry,
            tasks_submitted,
            tasks_completed,
            tasks_failed,
            tasks_timeout,
            active_workers,
            queue_size,
            avg_processing_time,
            gpu_utilization,
            worker_cpu_usage,
            scheduler_latency,
        })
    }

    fn gather_metrics(&self) -> String {
        let encoder = TextEncoder::new();
        let metric_families = self.registry.gather();
        let mut buffer = Vec::new();
        encoder.encode(&metric_families, &mut buffer).unwrap();
        String::from_utf8(buffer).unwrap()
    }
}

/// 集群管理器
struct ClusterManager {
    nodes: Vec<String>,
    leader: bool,
    election_timeout: Duration,
    heartbeat_interval: Duration,
}

impl ClusterManager {
    pub async fn new(nodes: Vec<String>) -> Result<Self> {
        let manager = Self {
            nodes,
            leader: false,
            election_timeout: Duration::from_secs(5),
            heartbeat_interval: Duration::from_secs(1),
        };

        // 启动领导者选举
        // tokio::spawn(manager.election_loop());

        Ok(manager)
    }

    async fn election_loop(&self) {
        // 实现Raft或Paxos算法
        // 简化实现：第一个节点成为leader
        // 实际项目中应该使用成熟的分布式共识算法
    }

    fn is_leader(&self) -> bool {
        self.leader
    }
}

impl CentralScheduler {
    async fn new(config: SchedulerConfig) -> Result<Arc<Self>> {
        let state = Arc::new(SchedulerState::new());
        let load_balancer = Arc::new(LoadBalancer::new(config.load_balance_strategy));
        let metrics = Metrics::new()?;

        let cluster_manager = if config.backup_scheduler.as_deref().unwrap_or("").is_empty() {
            // 单节点模式
            Some(ClusterManager {
                nodes: vec![],
                leader: true,
                election_timeout: Duration::from_secs(0),
                heartbeat_interval: Duration::from_secs(0),
            })
        } else {
            let nodes = vec![config.backup_scheduler.clone().unwrap()];
            Some(ClusterManager::new(nodes).await?)
        };


        let scheduler = Arc::new(Self {
            state: state.clone(),
            load_balancer,
            config,
            task_queue: Arc::new(RwLock::new(BinaryHeap::new())),
            completed_tasks: DashMap::new(),
            metrics,
            cluster_manager,
        });

        // 启动后台任务，不 move Arc
        scheduler.start_background_tasks().await?;

        let (schedule_tx, mut schedule_rx) = tokio::sync::mpsc::channel::<()>(1024);

        // 异步锁定 tokio::Mutex
        let mut guard = state.schedule_tx.lock().await;
        *guard = Some(schedule_tx.clone());

        // 启动调度 loop
        // scheduler 和 schedule_rx 都 move 进去
        let scheduler_clone = scheduler.clone();
        let mut schedule_rx = schedule_rx;

        tokio::spawn(async move {
            let semaphore = Arc::new(Semaphore::new(1));
            while let Some(_) = schedule_rx.recv().await {
                let _permit = semaphore.acquire().await.unwrap();
                if let Err(e) = scheduler_clone.schedule_tasks().await {
                    error!("调度失败: {:?}", e);
                }
            }
        });

        Ok(scheduler)
    }

    async fn start_background_tasks(self: &Arc<Self>) -> Result<()> {
        let state_clone = self.state.clone();
        let metrics_clone = self.metrics.clone();
        let task_queue_clone = self.task_queue.clone();
        let scheduler = self.clone(); // 整个 Arc<Self>

        // 1. 清理超时任务
        {
            let state = state_clone.clone();
            tokio::spawn(async move {
                let mut interval = time::interval(Duration::from_secs(30));
                loop {
                    interval.tick().await;
                    Self::cleanup_timeout_tasks(state.clone()).await;
                }
            });
        }

        // 2. 重新平衡
        if self.config.auto_rebalance {
            let scheduler_clone = scheduler.clone();
            let rebalance_interval = self.config.rebalance_interval;
            tokio::spawn(async move {
                let mut interval = time::interval(rebalance_interval);
                loop {
                    interval.tick().await;
                    scheduler_clone.rebalance_tasks().await;
                }
            });
        }

        // 3. 监控指标更新
        {
            let state = state_clone.clone();
            let metrics = metrics_clone.clone();
            tokio::spawn(async move {
                let mut interval = time::interval(Duration::from_secs(10));
                loop {
                    interval.tick().await;
                    Self::update_metrics(state.clone(), metrics.clone()).await;
                }
            });
        }

        // 4. 健康检查
        {
            let state = state_clone.clone();
            let queue = task_queue_clone.clone();
            tokio::spawn(async move {
                let mut interval = time::interval(Duration::from_secs(60));
                loop {
                    interval.tick().await;
                    Self::health_check(state.clone(), queue.clone()).await;
                }
            });
        }

        Ok(())
    }

    #[instrument(skip(self))]
    pub async fn submit_task(&self, task: STTTask) -> Result<String> {
        let start_time = Instant::now();

        self.metrics.tasks_submitted.inc();
        self.metrics.queue_size.inc();

        info!(task_id = %task.task_id, "提交新任务");

        // 检查集群状态
        if let Some(cluster) = &self.cluster_manager {
            if !cluster.is_leader() {
                return Err(anyhow::anyhow!("当前节点不是领导者"));
            }
        }

        // 添加到状态追踪（用于超时控制和故障恢复）
        self.state
            .add_pending_task(task.clone(), self.config.task_timeout)
            .await;

        // 添加到队列
        let queued_task = QueuedTask {
            task: task.clone(),
            priority: task.priority,
            queued_at: Instant::now(),
            retry_count: 0,
        };

        let mut queue = self.task_queue.write().await;
        queue.push(queued_task);

        // 立即尝试调度
        // self.schedule_tasks().await?;

        if let Some(tx) = self.state.schedule_tx.lock().await.as_ref() {
            let _ = tx.send(()).await;
        }

        let latency = start_time.elapsed();
        self.metrics
            .scheduler_latency
            .observe(latency.as_secs_f64());

        Ok(task.task_id)
    }

    #[instrument(skip(self))]
    async fn schedule_tasks(&self) -> Result<()> {
        let mut tasks_to_schedule = Vec::new();
        let mut queue = self.task_queue.write().await;

        // IM 场景：即到即发，限制单次分发数量以防突发流量淹没 Worker
        let max_dispatch = 8;
        while tasks_to_schedule.len() < max_dispatch {
            if let Some(task) = queue.pop() {
                tasks_to_schedule.push(task);
            } else {
                break;
            }
        }

        if tasks_to_schedule.is_empty() {
            return Ok(());
        }

        info!(task_count = tasks_to_schedule.len(), "开始调度任务");

        // 获取可用worker
        let available_workers = self.state.get_available_workers().await;
        if available_workers.is_empty() {
            // 没有可用worker，放回队列
            for task in tasks_to_schedule {
                queue.push(task);
            }
            warn!("没有可用worker");
            return Ok(());
        }

        // 直接分配任务给worker
        for task in tasks_to_schedule {
            match self.assign_task_to_worker(task.task).await {
                Ok(_) => {
                    // info!(task_id = %task.task_id, "任务分配成功");
                }
                Err(e) => {
                    error!(error = %e, "任务分配失败");
                    // 将失败的任务放回队列
                    queue.push(task);
                }
            }
        }

        self.metrics.queue_size.set(queue.len() as i64);

        Ok(())
    }

    #[instrument(skip(self, task))]
    async fn assign_task_to_worker(&self, task: STTTask) -> Result<()> {
        // 使用负载均衡器选择worker
        let selected_worker = self
            .load_balancer
            .select_worker(self.state.get_workers().await, &task)
            .await?;

        info!(
            task_id = %task.task_id,
            worker_id = %selected_worker.worker_id,
            "选择worker"
        );

        // 使用 gRPC Channel 发送任务
        if let Some(channel) = self.state.worker_channels.get(&selected_worker.worker_id) {
            let command = SchedulerCommand::AssignTask(task);
            channel
                .send(command)
                .await
                .map_err(|e| anyhow::anyhow!("发送任务失败: {:?}", e))?;
        } else {
            return Err(anyhow::anyhow!("Worker channel 不存在"));
        }

        Ok(())
    }

    pub async fn handle_batch_completed(&self, worker_id: &str, result: BatchResult) -> Result<()> {
        info!(batch_id = %result.batch_id, "批次完成");

        // 处理结果
        for task_result in &result.results {
            self.handle_task_result(task_result.clone()).await?;
        }

        // 更新worker状态
        self.state
            .update_worker_batch_completed(worker_id, &result)
            .await;
        Ok(())
    }

    #[instrument(skip(self))]
    pub async fn handle_task_result(&self, result: TaskResult) -> Result<()> {
        info!(
            task_id = %result.task_id,
            status = ?result.status,
            "处理任务结果"
        );

        // 存储结果
        self.completed_tasks
            .insert(result.task_id.clone(), result.clone());

        // 更新指标
        match result.status {
            TaskStatus::Completed => {
                self.metrics.tasks_completed.inc();
                self.metrics
                    .avg_processing_time
                    .observe(result.processing_time.as_secs_f64());
            }
            TaskStatus::Failed => {
                self.metrics.tasks_failed.inc();
            }
            TaskStatus::Timeout => {
                self.metrics.tasks_timeout.inc();
            }
            _ => {}
        }

        // 发送到Kafka（如果配置了）
        if !self.config.kafka_brokers.is_empty() {
            self.send_to_kafka(&result).await?;
        }

        // 调用回调URL
        // if let Some(callback_url) = &result.callback_url {
        //     self.call_callback(callback_url, &result).await?;
        // }

        Ok(())
    }

    async fn send_to_kafka(&self, result: &TaskResult) -> Result<()> {
        info!("result: {:?}", result);
        // 使用rdkafka发送结果
        todo!("实现Kafka生产者")
    }

    async fn call_callback(&self, url: &str, result: &TaskResult) -> Result<()> {
        let client = reqwest::Client::new();
        client.post(url).json(result).send().await?;

        Ok(())
    }

    async fn rebalance_tasks(&self) {
        info!("开始重新平衡任务");

        // 获取所有worker的状态
        let workers = self.state.get_workers().await;

        // 找出过载和空闲的worker
        let (overloaded, underloaded): (Vec<_>, Vec<_>) = workers
            .iter()
            .partition(|w| w.queue_size > self.config.max_tasks_per_worker);

        if overloaded.is_empty() || underloaded.is_empty() {
            return;
        }

        // 从过载worker迁移任务到空闲worker
        for from_worker in &overloaded {
            for to_worker in &underloaded {
                // 迁移部分任务
                self.migrate_tasks(from_worker, to_worker).await;
            }
        }
    }

    async fn migrate_tasks(&self, from: &WorkerStatus, to: &WorkerStatus) {
        // 实现任务迁移逻辑
        // 实际项目中需要考虑任务依赖、数据局部性等
    }

    async fn cleanup_timeout_tasks(state: Arc<SchedulerState>) {
        let timeout_tasks = state.get_timeout_tasks().await;

        for task_id in timeout_tasks {
            warn!(task_id = %task_id, "任务超时");
            state.mark_task_timeout(&task_id).await;
        }
    }

    async fn update_metrics(state: Arc<SchedulerState>, metrics: Metrics) {
        let workers = state.get_workers().await;

        // 更新worker数量
        metrics.active_workers.set(workers.len() as i64);

        // 计算平均GPU利用率和CPU使用率
        let total_gpus: usize = workers.iter().map(|w| w.gpus.len()).sum();
        let total_gpu_util: f64 = workers
            .iter()
            .flat_map(|w| &w.gpus)
            .map(|g| g.utilization as f64)
            .sum();
        let total_cpu_usage: f64 = workers.iter().map(|w| w.cpu_usage as f64).sum();

        if total_gpus > 0 {
            metrics
                .gpu_utilization
                .set(total_gpu_util / total_gpus as f64);
            metrics
                .worker_cpu_usage
                .set(total_cpu_usage / workers.len() as f64);
        }
    }

    async fn health_check(
        state: Arc<SchedulerState>,
        task_queue: Arc<RwLock<BinaryHeap<QueuedTask>>>,
    ) {
        let unhealthy_workers = state.get_unhealthy_workers().await;

        for worker_id in unhealthy_workers {
            warn!(worker_id = %worker_id, "Worker不健康");
            let recovered_tasks = state.mark_worker_offline(&worker_id).await;

            // 重新排队任务
            if !recovered_tasks.is_empty() {
                info!(count = recovered_tasks.len(), worker_id = %worker_id, "重新排队故障节点的任务");
                let mut queue = task_queue.write().await;
                for task in recovered_tasks {
                    queue.push(QueuedTask {
                        task: task.clone(),
                        priority: TaskPriority::High, // 故障恢复任务优先
                        queued_at: Instant::now(),
                        retry_count: 0,
                    });
                }
            }
        }
    }

    fn clone_for_task(&self) -> Self {
        Self {
            state: self.state.clone(),
            load_balancer: self.load_balancer.clone(),
            config: self.config.clone(),
            task_queue: self.task_queue.clone(),
            completed_tasks: self.completed_tasks.clone(),
            metrics: self.metrics.clone(),
            cluster_manager: None, // 后台任务不需要集群管理器
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    // 初始化日志
    tracing_subscriber::fmt()
        .with_env_filter("info,distributed_stt=debug")
        .init();

    let args = Args::parse();

    info!("启动中央调度器");

    // 加载配置
    let config = load_config(&args.config_path).await?;

    // 创建调度器
    let scheduler = CentralScheduler::new(config).await?;

    // 启动监听 Worker 响应 (GRPC)
    let grpc_scheduler = grpc::GrpcScheduler {
        scheduler: scheduler.clone(),
    };
    let grpc_port = args.grpc_port;
    tokio::spawn(async move {
        let addr = format!("0.0.0.0:{}", grpc_port).parse().unwrap();
        info!("GRPC服务器监听在 {}", addr);
        tonic::transport::Server::builder()
            .add_service(
                stt_pro_v2::pb::scheduler_service_server::SchedulerServiceServer::new(
                    grpc_scheduler,
                ),
            )
            .serve(addr)
            .await
            .unwrap();
    });

    // 启动HTTP服务器
    let app = Router::new()
        .route("/api/v1/tasks/:task_id", get(api::get_task))
        .route("/api/v1/tasks", post(api::submit_task))
        .route("/api/v1/workers", get(api::list_workers))
        .route("/api/v1/stats", get(api::get_stats))
        .route("/api/v1/health", get(api::health_check))
        .with_state(scheduler.clone());

    let listener = TcpListener::bind(&args.listen_addr).await?;
    info!("HTTP服务器监听在 {}", args.listen_addr);

    // 启动监控服务器
    if args.metrics_port > 0 {
        tokio::spawn(start_metrics_server(args.metrics_port, scheduler.clone()));
    }

    // 启动Web UI（可选）
    if args.web_ui {
        tokio::spawn(webui::start_web_ui(args.web_port, scheduler.clone()));
    }

    // 接受HTTP连接
    axum::serve(listener, app).await?;

    Ok(())
}
async fn start_metrics_server(port: u16, scheduler: Arc<CentralScheduler>) -> Result<()> {
    // 将 scheduler 克隆一份给闭包内部使用
    let s = scheduler.clone();

    let app = Router::new().route(
        "/metrics",
        // 使用 move 关键字，将 s 移动进闭包
        // 使用 async move，将捕获到的变量移动进异步块
        get(move || {
            let s_inner = s.clone();
            async move { s_inner.metrics.gather_metrics() }
        }),
    );

    let listener = TcpListener::bind(format!("0.0.0.0:{}", port)).await?;
    info!("监控服务器监听在端口 {}", port);

    axum::serve(listener, app).await?;
    Ok(())
}

async fn load_config(path: &str) -> Result<SchedulerConfig> {
    let content = tokio::fs::read_to_string(path).await?;
    let config: SchedulerConfig = toml::from_str(&content)?;
    Ok(config)
}
