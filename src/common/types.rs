use std::collections::HashMap;
use std::net::SocketAddr;
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize, Deserializer};


/// 任务优先级
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TaskPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Urgent = 3,
}

impl Default for TaskPriority {
    fn default() -> Self {
        Self::Normal
    }
}

/// 音频格式
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_depth: u16,
    pub codec: String,
}

/// STT任务
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct STTTask {
    pub task_id: String,
    pub audio_path: String,
    pub audio_format: AudioFormat,
    pub language: Option<String>,
    pub priority: TaskPriority,
    #[serde(with = "humantime_serde")]
    pub max_duration: Option<Duration>,
    pub created_at: u64,
    pub deadline: Option<u64>,
    pub metadata: HashMap<String, String>,
    pub callback_url: Option<String>,
}



/// 任务结果
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResult {
    pub task_id: String,
    pub status: TaskStatus,
    pub transcript: Option<String>,
    pub segments: Option<Vec<TranscriptSegment>>,
    pub language: Option<String>,
    pub confidence: Option<f32>,
    #[serde(rename = "processing_time")]
    #[serde(deserialize_with = "duration_from_seconds")]
    pub processing_time: Duration,
    pub error_message: Option<String>,
    pub completed_at: u64,
    pub worker_id: String,
    pub gpu_id: usize,
    #[serde(default = "default_true")]
    pub is_final: bool, // 是否是最终结果
}

fn default_true() -> bool {
    true
}


/// 反序列化 f64 秒为 Duration
pub fn duration_from_seconds<'de, D>(deserializer: D) -> Result<Duration, D::Error>
where
    D: Deserializer<'de>, // ✅ 关键约束
{
    let secs = f64::deserialize(deserializer)?;
    Ok(Duration::from_secs_f64(secs))
}

/// 任务状态
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum TaskStatus {
    Pending,
    Processing,
    Completed,
    Failed,
    Timeout,
    Cancelled,
}

/// 转录片段
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub words: Option<Vec<WordTiming>>,
    pub speaker: Option<String>,
}

/// 单词时间戳
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordTiming {
    pub word: String,
    pub start: f64,
    pub end: f64,
    pub confidence: f32,
}

/// GPU状态
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GPUStatus {
    pub gpu_id: usize,
    pub name: String,
    pub memory_total: u64, // bytes
    pub memory_used: u64,  // bytes
    pub memory_free: u64,  // bytes
    pub utilization: f32,  // percentage
    pub temperature: f32,  // celsius
    pub power_usage: f32,  // watts
    pub compute_capability: String,
    pub state: GPUState,
    pub last_update: u64,
}

/// GPU状态
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum GPUState {
    Idle,
    Busy,
    WarmingUp,
    CoolingDown,
    Error(String),
    Offline,
}

/// 工作节点状态
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerStatus {
    pub worker_id: String,
    pub hostname: String,
    pub ip_address: String,
    pub total_gpus: usize,
    pub available_gpus: usize,
    pub gpus: Vec<GPUStatus>,
    pub cpu_usage: f32,
    pub memory_usage: f32,
    pub disk_usage: f32,
    pub queue_size: usize,
    pub tasks_processed: u64,
    pub avg_processing_time: f64,
    pub last_heartbeat: u64,
    pub version: String,
    pub capabilities: Vec<String>,
}

/// 调度器命令
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SchedulerCommand {
    AssignTask(STTTask),
    CancelTask(String), // task_id
    UpdateConfig(WorkerConfig),
    Heartbeat,
    Shutdown,
    Rebalance,
    NoOp,
}

/// 工作节点响应
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WorkerResponse {
    TaskAccepted(String),
    TaskRejected(String, String),
    TaskPartialResult(TaskResult),
    TaskCompleted(TaskResult),
    Heartbeat(WorkerStatus),
    Error(String),
}

/// 工作节点配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerConfig {
    pub max_batch_size: usize,
    pub max_queue_size: usize,
    pub gpu_count: usize,
    pub gpu_memory_threshold: f32, // 0.0-1.0
    pub enable_vad: bool,
    pub vad_threshold: f32,
    pub model_path: String,
    pub compute_type: String,
    pub language: Option<String>,
    #[serde(with = "humantime_serde")]
    pub heartbeat_interval: Duration,
    pub min_gap_samples: usize,
    pub min_segment_samples: usize,
    pub max_segment_samples: usize,
    pub padding_samples: usize,
    pub retry_count: u32,
    pub scheduler_url: String,
    pub python_executable: Option<String>,
}

/// 负载均衡策略
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum LoadBalanceStrategy {
    RoundRobin,
    LeastLoaded,
    PowerOfTwoChoices,
    PriorityBased,
    LocalityAware,
}

/// 集群配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterConfig {
    pub scheduler_url: String,
    pub worker_count: usize,
    pub min_workers: usize,
    pub max_workers: usize,
    pub auto_scaling: bool,
    pub load_balance: LoadBalanceStrategy,
    pub task_timeout: Duration,
    pub max_retries: u32,
    pub enable_monitoring: bool,
    pub monitoring_port: u16,
}
