use anyhow::Result;
use rand::Rng;

use stt_pro_v2::common::types::{BatchTask, LoadBalanceStrategy, TaskPriority, WorkerStatus};

/// 负载均衡器
pub struct LoadBalancer {
    strategy: LoadBalanceStrategy,
    last_worker_idx: std::sync::atomic::AtomicUsize,
}

impl LoadBalancer {
    pub fn new(strategy: LoadBalanceStrategy) -> Self {
        Self {
            strategy,
            last_worker_idx: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// 选择worker
    pub async fn select_worker(
        &self,
        workers: Vec<WorkerStatus>,
        batch: &BatchTask,
    ) -> Result<WorkerStatus> {
        if workers.is_empty() {
            return Err(anyhow::anyhow!("没有可用worker"));
        }

        let selected = match self.strategy {
            LoadBalanceStrategy::RoundRobin => self.round_robin(&workers),
            LoadBalanceStrategy::LeastLoaded => self.least_loaded(&workers),
            LoadBalanceStrategy::PowerOfTwoChoices => self.power_of_two_choices(&workers),
            LoadBalanceStrategy::PriorityBased => self.priority_based(&workers, batch),
            LoadBalanceStrategy::LocalityAware => self.locality_aware(&workers, batch),
        };

        Ok(selected)
    }

    fn round_robin(&self, workers: &[WorkerStatus]) -> WorkerStatus {
        let idx = self
            .last_worker_idx
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        workers[idx % workers.len()].clone()
    }

    fn least_loaded(&self, workers: &[WorkerStatus]) -> WorkerStatus {
        workers.iter().min_by_key(|w| w.queue_size).unwrap().clone()
    }

    fn power_of_two_choices(&self, workers: &[WorkerStatus]) -> WorkerStatus {
        let mut rng = rand::rng();

        if workers.len() <= 2 {
            return workers[rng.random_range(0..workers.len())].clone();
        }

        // 随机选择两个worker
        let idx1 = rng.random_range(0..workers.len());
        let idx2 = rng.random_range(0..workers.len());

        // 选择队列较小的那个
        if workers[idx1].queue_size <= workers[idx2].queue_size {
            workers[idx1].clone()
        } else {
            workers[idx2].clone()
        }
    }

    fn priority_based(&self, workers: &[WorkerStatus], batch: &BatchTask) -> WorkerStatus {
        // 高优先级任务分配给性能最好的GPU
        let is_high_priority = batch.tasks.iter().any(|t| t.priority >= TaskPriority::High);

        if is_high_priority {
            // 选择GPU内存最多的worker
            workers
                .iter()
                .max_by_key(|w| w.gpus.iter().map(|g| g.memory_total).max().unwrap_or(0))
                .unwrap()
                .clone()
        } else {
            self.least_loaded(workers)
        }
    }

    fn locality_aware(&self, workers: &[WorkerStatus], _task: &STTTask) -> WorkerStatus {
        // 简化实现：根据任务源IP选择最近的worker
        // 实际项目中可以根据网络延迟或地理位置选择

        // 如果没有位置信息，使用最少负载
        self.least_loaded(workers)
    }
}
