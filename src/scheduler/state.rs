use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use tokio::sync::mpsc::Sender;
use dashmap::DashMap;
use parking_lot::RwLock;
use tokio::sync::{mpsc, Mutex};
use stt_pro_v2::common::types::{
    BatchResult, STTTask, TaskResult, TaskStatus, WorkerStatus, SchedulerCommand,
};

/// 调度器状态管理
pub struct SchedulerState {
    pub workers: DashMap<String, WorkerStatus>,
    pub worker_tasks: DashMap<String, Vec<String>>, // worker_id -> task_ids
    pub task_assignments: DashMap<String, String>,  // task_id -> worker_id
    pub task_results: DashMap<String, TaskResult>,
    pub worker_channels: DashMap<String, mpsc::Sender<SchedulerCommand>>,
    pub pending_tasks: DashMap<String, (STTTask, u64)>, // task_id -> (task, deadline)
    pub unhealthy_workers: DashMap<String, u64>, // worker_id -> last_seen
    pub schedule_tx:  Mutex<Option<Sender<()>>>, 
}

impl SchedulerState {
    pub fn new() -> Self {
        Self {
            workers: DashMap::new(),
            worker_tasks: DashMap::new(),
            task_assignments: DashMap::new(),
            task_results: DashMap::new(),
            worker_channels: DashMap::new(),
            pending_tasks: DashMap::new(),
            unhealthy_workers: DashMap::new(),
            schedule_tx: Mutex::new(None),
        }
    }
    
    /// 注册worker
    pub async fn register_worker(
        &self,
        worker_id: String,
        status: WorkerStatus,
        channel: mpsc::Sender<SchedulerCommand>,
    ) {
        self.workers.insert(worker_id.clone(), status);
        self.worker_channels.insert(worker_id.clone(), channel);
        self.unhealthy_workers.remove(&worker_id);
    }
    
    /// 更新worker状态
    pub async fn update_worker_status(&self, status: WorkerStatus) {
        let worker_id = status.worker_id.clone();

        self.workers.insert(worker_id.clone(), status);
        self.unhealthy_workers.remove(&worker_id);
    }
    
    /// 更新worker批次完成
    pub async fn update_worker_batch_completed(&self, worker_id: &str, result: &BatchResult) {
        if let Some(mut worker) = self.workers.get_mut(worker_id) {
            worker.queue_size = worker.queue_size.saturating_sub(result.results.len());
            worker.tasks_processed += result.results.len() as u64;
            
            // 更新平均处理时间
            let total_time = result.total_duration.as_secs_f64();
            let count = result.results.len() as f64;
            worker.avg_processing_time = (worker.avg_processing_time * (worker.tasks_processed as f64 - count) 
                + total_time) / worker.tasks_processed as f64;
        }
        
        // 移除任务分配
        for task_result in &result.results {
            self.task_assignments.remove(&task_result.task_id);
            if let Some(mut tasks) = self.worker_tasks.get_mut(worker_id) {
                tasks.retain(|id| id != &task_result.task_id);
            }
        }
    }
    
    /// 添加待处理任务
    pub async fn add_pending_task(&self, task: STTTask, timeout: Duration) {
        let deadline = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_secs() + timeout.as_secs();
        self.pending_tasks.insert(task.task_id.clone(), (task, deadline));
    }

    /// 标记worker离线
    pub async fn mark_worker_offline(&self, worker_id: &str) -> Vec<STTTask> {
        self.workers.remove(worker_id);
        self.worker_channels.remove(worker_id);
        
        let mut recovered_tasks = Vec::new();

        // 重新分配该worker的任务
        if let Some(tasks) = self.worker_tasks.remove(worker_id) {
            for task_id in tasks.1 {
                self.task_assignments.remove(&task_id);
                // 尝试从pending_tasks中恢复任务信息
                if let Some(entry) = self.pending_tasks.get(&task_id) {
                    recovered_tasks.push(entry.value().0.clone());
                }
            }
        }
        
        recovered_tasks
    }
    
    /// 获取可用worker
    pub async fn get_available_workers(&self) -> Vec<WorkerStatus> {
        let max_queue_size = 100;      // 最大队列长度
        let reserved_for_gpu = 10;     // 预留给 GPU 的队列槽，即使 GPU 繁忙也可以排队 VAD
        self.workers.iter()
            .filter(|w| {
                let status = w.value();
                let cpu_ok = status.cpu_usage < 90.0;
                let mem_ok = status.memory_usage < 90.0;
                let queue_ok = status.queue_size < max_queue_size;
                let gpu_ok = status.available_gpus > 0 || status.queue_size < (max_queue_size - reserved_for_gpu);
                cpu_ok && mem_ok && queue_ok && gpu_ok
            })
            .map(|w| w.value().clone())
            .collect()
    }

    
    /// 获取所有worker
    pub async fn get_workers(&self) -> Vec<WorkerStatus> {
        self.workers.iter()
            .map(|w| w.value().clone())
            .collect()
    }
    
    /// 获取不健康的worker
    pub async fn get_unhealthy_workers(&self) -> Vec<String> {
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        
        self.unhealthy_workers.iter()
            .filter(|w| now - w.value() > 300) // 5分钟无心跳
            .map(|w| w.key().clone())
            .collect()
    }
    
    /// 获取超时任务
    pub async fn get_timeout_tasks(&self) -> Vec<String> {
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        
        self.pending_tasks.iter()
            .filter(|t| now > t.value().1)
            .map(|t| t.key().clone())
            .collect()
    }
    
    /// 标记任务超时
    pub async fn mark_task_timeout(&self, task_id: &str) {
        if let Some((_task, _)) = self.pending_tasks.remove(task_id) {
            let result = TaskResult {
                task_id: task_id.to_string(),
                status: TaskStatus::Timeout,
                transcript: None,
                segments: None,
                language: None,
                confidence: None,
                processing_time: Duration::from_secs(0),
                error_message: Some("Task timeout".to_string()),
                completed_at: chrono::Utc::now().timestamp() as u64,
                worker_id: "".to_string(),
                gpu_id: 0,
            };
            
            self.task_results.insert(task_id.to_string(), result);
        }
    }
}