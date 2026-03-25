use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::Utc;
use nvml_wrapper::Nvml;
use tokio::sync::RwLock;
use tracing::{debug, warn};

use stt_pro_v2::common::types::{GPUState, GPUStatus};

/// GPU监控器
pub struct GPUMonitor {
    gpu_count: usize,
    nvml: Option<Arc<Nvml>>,
    last_update: Arc<RwLock<Instant>>,
    cache_duration: Duration,
}

impl GPUMonitor {
    pub fn new(gpu_count: usize) -> Self {
        // 尝试初始化 NVML
        let nvml = match Nvml::init() {
            Ok(n) => Some(Arc::new(n)),
            Err(e) => {
                warn!("NVML 初始化失败: {}", e);
                None
            }
        };

        Self {
            gpu_count,
            nvml,
            last_update: Arc::new(RwLock::new(Instant::now())),
            cache_duration: Duration::from_secs(5),
        }
    }

    /// 获取 GPU 数量
    pub fn gpu_count(&self) -> usize {
        self.gpu_count
    }

    /// 获取 GPU 状态
    pub async fn get_gpu_status(&self) -> Result<Vec<GPUStatus>> {
        let now = Instant::now();
        let last_update = *self.last_update.read().await;

        // 检查缓存是否过期
        if now.duration_since(last_update) > self.cache_duration {
            *self.last_update.write().await = now;
        }

        let mut gpu_status = Vec::new();

        if let Some(nvml) = &self.nvml {
            let device_count = nvml.device_count()?;
            for i in 0..device_count.min(self.gpu_count as u32) {
                match nvml.device_by_index(i) {
                    Ok(device) => {
                        gpu_status.push(self.convert_gpu_status(i as usize, &device)?);
                    }
                    Err(e) => {
                        warn!("获取 GPU {} 信息失败: {}", i, e);
                        gpu_status.push(self.simulated_gpu_status(i as usize));
                    }
                }
            }
        } else {
            // 模拟 GPU 状态
            for i in 0..self.gpu_count {
                gpu_status.push(self.simulated_gpu_status(i));
            }
        }

        Ok(gpu_status)
    }

    fn convert_gpu_status(
        &self,
        gpu_id: usize,
        device: &nvml_wrapper::device::Device,
    ) -> Result<GPUStatus> {
        let memory = device.memory_info()?;
        let utilization = device.utilization_rates()?;
        let temperature =
            device.temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu)?;
        let power_usage = device.power_usage()? as f32;

        let state = if utilization.gpu > 90 {
            GPUState::Busy
        } else if temperature > 85 {
            GPUState::CoolingDown
        } else {
            GPUState::Idle
        };

        Ok(GPUStatus {
            gpu_id,
            name: device.name()?,
            memory_total: memory.total,
            memory_used: memory.used,
            memory_free: memory.total - memory.used,
            utilization: utilization.gpu as f32,
            temperature: temperature as f32,
            power_usage,
            compute_capability: "8.0".to_string(), // NVML 获取不到的话先填固定值
            state,
            last_update: Utc::now().timestamp() as u64,
        })
    }

    fn simulated_gpu_status(&self, gpu_id: usize) -> GPUStatus {
        GPUStatus {
            gpu_id,
            name: format!("GPU {}", gpu_id),
            memory_total: 16 * 1024 * 1024 * 1024, // 16GB
            memory_used: 4 * 1024 * 1024 * 1024,   // 4GB
            memory_free: 12 * 1024 * 1024 * 1024,  // 12GB
            utilization: 30.0,
            temperature: 65.0,
            power_usage: 150.0,
            compute_capability: "8.0".to_string(),
            state: GPUState::Idle,
            last_update: Utc::now().timestamp() as u64,
        }
    }

    /// 检测 GPU 数量
    pub fn detect_gpu_count() -> usize {
        match Nvml::init() {
            Ok(nvml) => nvml.device_count().unwrap_or(0) as usize,
            Err(_) => 0,
        }
    }

    /// 预留 GPU 内存（仅检查可用性）
    pub async fn reserve_gpu_memory(&self, gpu_id: usize, size_bytes: u64) -> Result<bool> {
        let status = self.get_gpu_status().await?;
        if let Some(gpu) = status.get(gpu_id) {
            Ok(gpu.memory_free >= size_bytes && gpu.state == GPUState::Idle)
        } else {
            Err(anyhow::anyhow!("GPU {} 不存在", gpu_id))
        }
    }

    /// 释放 GPU 内存（仅日志记录）
    pub async fn release_gpu_memory(&self, gpu_id: usize, size_bytes: u64) -> Result<()> {
        debug!(gpu_id = gpu_id, size_bytes = size_bytes, "释放 GPU 内存");
        Ok(())
    }
}
