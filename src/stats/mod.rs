//! 统计和监控模块
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use prometheus::{
    Counter, Encoder, Gauge, GaugeVec, Histogram, HistogramOpts, HistogramVec, IntCounter,
    IntGauge, IntGaugeVec, Opts, Registry, TextEncoder,
};
use serde::{Deserialize, Serialize};

/// 统计管理器
pub struct StatsManager {
    registry: Registry,

    // 基础统计
    pub tasks_total: IntCounter,
    pub tasks_completed: IntCounter,
    pub tasks_failed: IntCounter,
    pub tasks_timeout: IntCounter,

    // 性能统计
    pub processing_time: HistogramVec,
    pub batch_size: Gauge,
    pub queue_size: IntGauge,
    pub throughput: Gauge,

    // 资源统计
    pub gpu_memory_used: GaugeVec,
    pub gpu_utilization: GaugeVec,
    pub cpu_usage: Gauge,
    pub memory_usage: Gauge,

    // 延迟统计
    pub scheduler_latency: Histogram,
    pub worker_latency: Histogram,
    pub network_latency: Histogram,

    // 自定义统计存储
    custom_stats: dashmap::DashMap<String, f64>,

    // 时间序列数据（用于图表）
    timeseries_data: dashmap::DashMap<String, VecDeque<(Instant, f64)>>,
}

/// 详细的统计信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailedStats {
    pub timestamp: u64,

    // 任务统计
    pub total_tasks: u64,
    pub completed_tasks: u64,
    pub failed_tasks: u64,
    pub pending_tasks: u64,
    pub processing_tasks: u64,

    // 性能统计
    pub avg_processing_time: f64,
    pub avg_batch_size: f64,
    pub throughput_per_minute: f64,
    pub total_audio_seconds: f64,

    // 资源统计
    pub total_gpus: usize,
    pub available_gpus: usize,
    pub avg_gpu_utilization: f64,
    pub avg_gpu_memory_usage: f64,
    pub avg_cpu_usage: f64,
    pub avg_memory_usage: f64,

    // 延迟统计
    pub avg_scheduler_latency: f64,
    pub avg_worker_latency: f64,
    pub avg_network_latency: f64,

    // 队列统计
    pub scheduler_queue_size: usize,
    pub worker_queue_sizes: Vec<usize>,

    // 错误统计
    pub error_counts: std::collections::HashMap<String, u64>,
}

impl StatsManager {
    /// 创建新的统计管理器
    pub fn new(component: &str, component_id: &str) -> Result<Self, prometheus::Error> {
        let registry = Registry::new();

        // 基础统计
        let tasks_total = IntCounter::with_opts(
            Opts::new(
                format!("{}_tasks_total", component),
                "Total number of tasks",
            )
            .const_label("component_id", component_id),
        )?;

        let tasks_completed = IntCounter::with_opts(
            Opts::new(
                format!("{}_tasks_completed_total", component),
                "Total number of completed tasks",
            )
            .const_label("component_id", component_id),
        )?;

        let tasks_failed = IntCounter::with_opts(
            Opts::new(
                format!("{}_tasks_failed_total", component),
                "Total number of failed tasks",
            )
            .const_label("component_id", component_id),
        )?;

        let tasks_timeout = IntCounter::with_opts(
            Opts::new(
                format!("{}_tasks_timeout_total", component),
                "Total number of timeout tasks",
            )
            .const_label("component_id", component_id),
        )?;

        // 性能统计
        let processing_time = HistogramVec::new(
            HistogramOpts::new(
                format!("{}_processing_time_seconds", component),
                "Task processing time in seconds",
            )
            .const_label("component_id", component_id)
            .buckets(vec![0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0]),
            &["task_type"],
        )?;

        let batch_size = Gauge::with_opts(
            Opts::new(format!("{}_batch_size", component), "Current batch size")
                .const_label("component_id", component_id),
        )?;

        let queue_size = IntGauge::with_opts(
            Opts::new(format!("{}_queue_size", component), "Current queue size")
                .const_label("component_id", component_id),
        )?;

        let throughput = Gauge::with_opts(
            Opts::new(
                format!("{}_throughput_minutes_per_minute", component),
                "Audio minutes processed per minute",
            )
            .const_label("component_id", component_id),
        )?;

        // 资源统计
        let gpu_memory_used = GaugeVec::new(
            Opts::new(
                format!("{}_gpu_memory_used_gb", component),
                "GPU memory used in GB",
            )
            .const_label("component_id", component_id),
            &["gpu_id"],
        )?;

        let gpu_utilization = GaugeVec::new(
            Opts::new(
                format!("{}_gpu_utilization_percent", component),
                "GPU utilization percentage",
            )
            .const_label("component_id", component_id),
            &["gpu_id"],
        )?;

        let cpu_usage = Gauge::with_opts(
            Opts::new(
                format!("{}_cpu_usage_percent", component),
                "CPU usage percentage",
            )
            .const_label("component_id", component_id),
        )?;

        let memory_usage = Gauge::with_opts(
            Opts::new(
                format!("{}_memory_usage_percent", component),
                "Memory usage percentage",
            )
            .const_label("component_id", component_id),
        )?;

        // 延迟统计
        let scheduler_latency = Histogram::with_opts(
            HistogramOpts::new(
                format!("{}_scheduler_latency_seconds", component),
                "Scheduler processing latency",
            )
            .const_label("component_id", component_id)
            .buckets(vec![0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]),
        )?;

        let worker_latency = Histogram::with_opts(
            HistogramOpts::new(
                format!("{}_worker_latency_seconds", component),
                "Worker processing latency",
            )
            .const_label("component_id", component_id)
            .buckets(vec![0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]),
        )?;

        let network_latency = Histogram::with_opts(
            HistogramOpts::new(
                format!("{}_network_latency_seconds", component),
                "Network latency",
            )
            .const_label("component_id", component_id)
            .buckets(vec![0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]),
        )?;

        // 注册所有指标
        registry.register(Box::new(tasks_total.clone()))?;
        registry.register(Box::new(tasks_completed.clone()))?;
        registry.register(Box::new(tasks_failed.clone()))?;
        registry.register(Box::new(tasks_timeout.clone()))?;
        registry.register(Box::new(processing_time.clone()))?;
        registry.register(Box::new(batch_size.clone()))?;
        registry.register(Box::new(queue_size.clone()))?;
        registry.register(Box::new(throughput.clone()))?;
        registry.register(Box::new(gpu_memory_used.clone()))?;
        registry.register(Box::new(gpu_utilization.clone()))?;
        registry.register(Box::new(cpu_usage.clone()))?;
        registry.register(Box::new(memory_usage.clone()))?;
        registry.register(Box::new(scheduler_latency.clone()))?;
        registry.register(Box::new(worker_latency.clone()))?;
        registry.register(Box::new(network_latency.clone()))?;

        Ok(Self {
            registry,
            tasks_total,
            tasks_completed,
            tasks_failed,
            tasks_timeout,
            processing_time,
            batch_size,
            queue_size,
            throughput,
            gpu_memory_used,
            gpu_utilization,
            cpu_usage,
            memory_usage,
            scheduler_latency,
            worker_latency,
            network_latency,
            custom_stats: dashmap::DashMap::new(),
            timeseries_data: dashmap::DashMap::new(),
        })
    }

    /// 记录任务完成
    pub fn record_task_completed(
        &self,
        processing_time: Duration,
        audio_duration: f64,
        task_type: &str,
    ) {
        self.tasks_completed.inc();
        self.processing_time
            .with_label_values(&[task_type])
            .observe(processing_time.as_secs_f64());

        // 更新吞吐量（指数移动平均）
        let current_throughput = audio_duration / processing_time.as_secs_f64() * 60.0;
        let old_value = self.throughput.get();
        let new_value = if old_value == 0.0 {
            current_throughput
        } else {
            old_value * 0.9 + current_throughput * 0.1 // EMA
        };
        self.throughput.set(new_value);

        // 记录时间序列数据
        self.record_timeseries("throughput", current_throughput);
        self.record_timeseries("processing_time", processing_time.as_secs_f64());
    }

    /// 记录任务失败
    pub fn record_task_failed(&self, error_type: &str) {
        self.tasks_failed.inc();
        self.increment_custom_counter(&format!("error_{}", error_type), 1.0);
    }

    /// 记录任务超时
    pub fn record_task_timeout(&self) {
        self.tasks_timeout.inc();
    }

    /// 更新批处理大小
    pub fn update_batch_size(&self, size: usize) {
        self.batch_size.set(size as f64);
    }

    /// 更新队列大小
    pub fn update_queue_size(&self, size: usize) {
        self.queue_size.set(size as i64);
    }

    /// 更新GPU统计
    pub fn update_gpu_stats(&self, gpu_id: usize, memory_used_gb: f64, utilization_percent: f64) {
        self.gpu_memory_used
            .with_label_values(&[&gpu_id.to_string()])
            .set(memory_used_gb);

        self.gpu_utilization
            .with_label_values(&[&gpu_id.to_string()])
            .set(utilization_percent);

        // 记录时间序列数据
        self.record_timeseries(&format!("gpu_{}_memory", gpu_id), memory_used_gb);
        self.record_timeseries(&format!("gpu_{}_utilization", gpu_id), utilization_percent);
    }

    /// 更新系统统计
    pub fn update_system_stats(&self, cpu_percent: f64, memory_percent: f64) {
        self.cpu_usage.set(cpu_percent);
        self.memory_usage.set(memory_percent);

        self.record_timeseries("cpu_usage", cpu_percent);
        self.record_timeseries("memory_usage", memory_percent);
    }

    /// 记录调度器延迟
    pub fn record_scheduler_latency(&self, latency: Duration) {
        self.scheduler_latency.observe(latency.as_secs_f64());
    }

    /// 记录Worker延迟
    pub fn record_worker_latency(&self, latency: Duration) {
        self.worker_latency.observe(latency.as_secs_f64());
    }

    /// 记录网络延迟
    pub fn record_network_latency(&self, latency: Duration) {
        self.network_latency.observe(latency.as_secs_f64());
    }

    /// 获取指标文本（用于Prometheus）
    pub fn gather_metrics(&self) -> String {
        let encoder = TextEncoder::new();
        let metric_families = self.registry.gather();
        let mut buffer = Vec::new();
        encoder.encode(&metric_families, &mut buffer).unwrap();
        String::from_utf8(buffer).unwrap()
    }

    /// 获取详细统计信息
    pub fn get_detailed_stats(&self) -> DetailedStats {
        // 这里应该从实际数据源获取，这里返回示例数据
        DetailedStats {
            timestamp: chrono::Utc::now().timestamp() as u64,
            total_tasks: self.tasks_total.get(),
            completed_tasks: self.tasks_completed.get(),
            failed_tasks: self.tasks_failed.get(),
            pending_tasks: 0,    // 需要从队列获取
            processing_tasks: 0, // 需要从队列获取
            avg_processing_time: self
                .processing_time
                .with_label_values(&["default"])
                .get_sample_sum()
                / self
                    .processing_time
                    .with_label_values(&["default"])
                    .get_sample_count() as f64,
            avg_batch_size: self.batch_size.get(),
            throughput_per_minute: self.throughput.get(),
            total_audio_seconds: 0.0, // 需要从任务统计获取
            total_gpus: 0,
            available_gpus: 0,
            avg_gpu_utilization: 0.0,
            avg_gpu_memory_usage: 0.0,
            avg_cpu_usage: self.cpu_usage.get(),
            avg_memory_usage: self.memory_usage.get(),
            avg_scheduler_latency: self.scheduler_latency.get_sample_sum()
                / self.scheduler_latency.get_sample_count() as f64,
            avg_worker_latency: self.worker_latency.get_sample_sum()
                / self.worker_latency.get_sample_count() as f64,
            avg_network_latency: self.network_latency.get_sample_sum()
                / self.network_latency.get_sample_count() as f64,
            scheduler_queue_size: self.queue_size.get() as usize,
            worker_queue_sizes: Vec::new(),
            error_counts: std::collections::HashMap::new(),
        }
    }

    /// 记录时间序列数据
    pub fn record_timeseries(&self, name: &str, value: f64) {
        let now = Instant::now();
        let mut data = self
            .timeseries_data
            .entry(name.to_string())
            .or_insert_with(|| VecDeque::with_capacity(1000));

        data.push_back((now, value));

        // 保留最近1000个点
        if data.len() > 1000 {
            data.pop_front();
        }
    }

    /// 获取时间序列数据
    pub fn get_timeseries(&self, name: &str, max_points: usize) -> Vec<(f64, f64)> {
        if let Some(data) = self.timeseries_data.get(name) {
            let now = Instant::now();
            data.iter()
                .rev()
                .take(max_points)
                .map(|(time, value)| {
                    let elapsed = now.duration_since(*time).as_secs_f64();
                    (elapsed, *value)
                })
                .collect()
        } else {
            Vec::new()
        }
    }

    /// 增加自定义计数器
    pub fn increment_custom_counter(&self, name: &str, value: f64) {
        *self.custom_stats.entry(name.to_string()).or_insert(0.0) += value;
    }

    /// 获取自定义统计
    pub fn get_custom_stats(&self) -> std::collections::HashMap<String, f64> {
        self.custom_stats
            .iter()
            .map(|entry| (entry.key().clone(), *entry.value()))
            .collect()
    }
}

/// 集群统计聚合器
pub struct ClusterStatsAggregator {
    scheduler_stats: Arc<StatsManager>,
    worker_stats: dashmap::DashMap<String, Arc<StatsManager>>,
    cluster_stats: StatsManager,
}

impl ClusterStatsAggregator {
    pub fn new() -> Result<Self, prometheus::Error> {
        Ok(Self {
            scheduler_stats: Arc::new(StatsManager::new("scheduler", "main")?),
            worker_stats: dashmap::DashMap::new(),
            cluster_stats: StatsManager::new("cluster", "main")?,
        })
    }

    /// 注册Worker统计
    pub fn register_worker(&self, worker_id: &str) -> Result<Arc<StatsManager>, prometheus::Error> {
        let stats = Arc::new(StatsManager::new("worker", worker_id)?);
        self.worker_stats
            .insert(worker_id.to_string(), stats.clone());
        Ok(stats)
    }

    /// 获取调度器统计
    pub fn scheduler_stats(&self) -> Arc<StatsManager> {
        self.scheduler_stats.clone()
    }

    /// 获取Worker统计
    pub fn worker_stats(&self, worker_id: &str) -> Option<Arc<StatsManager>> {
        self.worker_stats.get(worker_id).map(|s| s.clone())
    }

    /// 获取集群聚合统计
    pub fn get_cluster_stats(&self) -> ClusterStats {
        let mut total_gpus = 0;
        let mut available_gpus = 0;
        let mut total_gpu_utilization = 0.0;
        let mut total_cpu_usage = 0.0;
        let mut total_memory_usage = 0.0;

        let mut total_tasks = 0;
        let mut completed_tasks = 0;
        let mut failed_tasks = 0;
        let mut worker_count = 0;

        for entry in self.worker_stats.iter() {
            let worker_id = entry.key();
            let stats = entry.value();

            // 累加统计
            total_tasks += stats.tasks_total.get();
            completed_tasks += stats.tasks_completed.get();
            failed_tasks += stats.tasks_failed.get();

            worker_count += 1;
        }

        ClusterStats {
            timestamp: chrono::Utc::now().timestamp() as u64,
            worker_count,
            total_gpus,
            available_gpus,
            avg_gpu_utilization: if total_gpus > 0 {
                total_gpu_utilization / total_gpus as f64
            } else {
                0.0
            },
            avg_cpu_usage: if worker_count > 0 {
                total_cpu_usage / worker_count as f64
            } else {
                0.0
            },
            avg_memory_usage: if worker_count > 0 {
                total_memory_usage / worker_count as f64
            } else {
                0.0
            },
            total_tasks,
            completed_tasks,
            failed_tasks,
            scheduler_queue_size: self.scheduler_stats.queue_size.get() as usize,
            total_throughput: self.scheduler_stats.throughput.get(),
        }
    }
}

/// 集群统计
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterStats {
    pub timestamp: u64,
    pub worker_count: usize,
    pub total_gpus: usize,
    pub available_gpus: usize,
    pub avg_gpu_utilization: f64,
    pub avg_cpu_usage: f64,
    pub avg_memory_usage: f64,
    pub total_tasks: u64,
    pub completed_tasks: u64,
    pub failed_tasks: u64,
    pub scheduler_queue_size: usize,
    pub total_throughput: f64,
}

/// Python绑定
#[cfg(feature = "python")]
pub mod python {
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    use super::{DetailedStats, StatsManager};

    #[pyclass]
    pub struct PyStatsManager {
        manager: StatsManager,
    }

    #[pymethods]
    impl PyStatsManager {
        #[new]
        fn new(component: &str, component_id: &str) -> PyResult<Self> {
            let manager = StatsManager::new(component, component_id)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            Ok(Self { manager })
        }

        /// 记录任务完成
        fn record_task_completed(
            &self,
            processing_time_secs: f64,
            audio_duration_secs: f64,
            task_type: &str,
        ) {
            self.manager.record_task_completed(
                std::time::Duration::from_secs_f64(processing_time_secs),
                audio_duration_secs,
                task_type,
            );
        }

        /// 获取指标文本
        fn gather_metrics(&self) -> String {
            self.manager.gather_metrics()
        }

        /// 获取详细统计
        fn get_detailed_stats(&self) -> PyDetailedStats {
            let stats = self.manager.get_detailed_stats();
            PyDetailedStats::from(stats)
        }

        /// 更新GPU统计
        fn update_gpu_stats(&self, gpu_id: usize, memory_used_gb: f64, utilization_percent: f64) {
            self.manager
                .update_gpu_stats(gpu_id, memory_used_gb, utilization_percent);
        }

        /// 更新系统统计
        fn update_system_stats(&self, cpu_percent: f64, memory_percent: f64) {
            self.manager
                .update_system_stats(cpu_percent, memory_percent);
        }
    }

    #[pyclass]
    #[derive(Clone)]
    pub struct PyDetailedStats {
        #[pyo3(get)]
        pub timestamp: u64,
        #[pyo3(get)]
        pub total_tasks: u64,
        #[pyo3(get)]
        pub completed_tasks: u64,
        #[pyo3(get)]
        pub failed_tasks: u64,
        #[pyo3(get)]
        pub pending_tasks: u64,
        #[pyo3(get)]
        pub processing_tasks: u64,
        #[pyo3(get)]
        pub avg_processing_time: f64,
        #[pyo3(get)]
        pub avg_batch_size: f64,
        #[pyo3(get)]
        pub throughput_per_minute: f64,
        #[pyo3(get)]
        pub total_audio_seconds: f64,
        #[pyo3(get)]
        pub total_gpus: usize,
        #[pyo3(get)]
        pub available_gpus: usize,
        #[pyo3(get)]
        pub avg_gpu_utilization: f64,
        #[pyo3(get)]
        pub avg_gpu_memory_usage: f64,
        #[pyo3(get)]
        pub avg_cpu_usage: f64,
        #[pyo3(get)]
        pub avg_memory_usage: f64,
        #[pyo3(get)]
        pub avg_scheduler_latency: f64,
        #[pyo3(get)]
        pub avg_worker_latency: f64,
        #[pyo3(get)]
        pub avg_network_latency: f64,
        #[pyo3(get)]
        pub scheduler_queue_size: usize,
    }

    impl From<DetailedStats> for PyDetailedStats {
        fn from(stats: DetailedStats) -> Self {
            Self {
                timestamp: stats.timestamp,
                total_tasks: stats.total_tasks,
                completed_tasks: stats.completed_tasks,
                failed_tasks: stats.failed_tasks,
                pending_tasks: stats.pending_tasks,
                processing_tasks: stats.processing_tasks,
                avg_processing_time: stats.avg_processing_time,
                avg_batch_size: stats.avg_batch_size,
                throughput_per_minute: stats.throughput_per_minute,
                total_audio_seconds: stats.total_audio_seconds,
                total_gpus: stats.total_gpus,
                available_gpus: stats.available_gpus,
                avg_gpu_utilization: stats.avg_gpu_utilization,
                avg_gpu_memory_usage: stats.avg_gpu_memory_usage,
                avg_cpu_usage: stats.avg_cpu_usage,
                avg_memory_usage: stats.avg_memory_usage,
                avg_scheduler_latency: stats.avg_scheduler_latency,
                avg_worker_latency: stats.avg_worker_latency,
                avg_network_latency: stats.avg_network_latency,
                scheduler_queue_size: stats.scheduler_queue_size,
            }
        }
    }

    /// 注册Python模块
    pub fn register_stats_module(py: Python, m: &PyModule) -> PyResult<()> {
        m.add_class::<PyStatsManager>()?;
        m.add_class::<PyDetailedStats>()?;
        Ok(())
    }
}
