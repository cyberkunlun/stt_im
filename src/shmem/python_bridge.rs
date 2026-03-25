//! Python共享内存桥接
use std::ffi::CString;
use std::os::raw::c_char;

use anyhow::Result;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::shmem::SharedMemoryManager;

/// Python端的共享内存管理器包装
#[pyclass]
pub struct PySharedMemoryManager {
    manager: SharedMemoryManager,
}

#[pymethods]
impl PySharedMemoryManager {
    #[new]
    fn new(max_size_mb: usize) -> PyResult<Self> {
        let config = crate::shmem::SharedMemoryConfig {
            max_size: max_size_mb * 1024 * 1024,
            ..Default::default()
        };

        let manager = SharedMemoryManager::new(config)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        Ok(Self { manager })
    }

    /// 写入音频数据到共享内存
    fn write_audio(&self, audio_data: Vec<f32>) -> PyResult<String> {
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        rt.block_on(async {
            self.manager
                .write_audio(&audio_data)
                .await
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
        })
    }

    /// 从共享内存读取音频数据
    fn read_audio(&self, key: &str) -> PyResult<Vec<f32>> {
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        rt.block_on(async {
            self.manager
                .read_audio(key)
                .await
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
        })
    }

    /// 获取共享内存路径（用于Python mmap）
    fn get_path(&self, key: &str) -> PyResult<String> {
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        rt.block_on(async {
            self.manager
                .get_path(key)
                .await
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
        })
    }

    /// 释放共享内存
    fn free(&self, key: &str) -> PyResult<()> {
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        rt.block_on(async {
            self.manager
                .free(key)
                .await
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
        })
    }

    /// 获取统计信息
    fn get_stats(&self) -> PyResult<PySharedMemoryStats> {
        let stats = self.manager.get_stats();
        Ok(PySharedMemoryStats {
            allocations: stats.allocations,
            deallocations: stats.deallocations,
            total_bytes_allocated: stats.total_bytes_allocated,
            peak_memory_usage: stats.peak_memory_usage,
            hit_count: stats.hit_count,
            miss_count: stats.miss_count,
        })
    }
}

/// Python端的共享内存统计
#[pyclass]
#[derive(Clone)]
pub struct PySharedMemoryStats {
    pub allocations: u64,
    pub deallocations: u64,
    pub total_bytes_allocated: u64,
    pub peak_memory_usage: usize,
    pub hit_count: u64,
    pub miss_count: u64,
}

#[pymethods]
impl PySharedMemoryStats {
    #[getter]
    fn allocations(&self) -> u64 {
        self.allocations
    }

    #[getter]
    fn deallocations(&self) -> u64 {
        self.deallocations
    }

    #[getter]
    fn total_bytes_allocated(&self) -> u64 {
        self.total_bytes_allocated
    }

    #[getter]
    fn peak_memory_usage(&self) -> usize {
        self.peak_memory_usage
    }

    #[getter]
    fn hit_count(&self) -> u64 {
        self.hit_count
    }

    #[getter]
    fn miss_count(&self) -> u64 {
        self.miss_count
    }

    fn __repr__(&self) -> String {
        format!(
            "SharedMemoryStats(allocations={}, deallocations={}, total_bytes={}, peak_memory={}, hit_count={}, miss_count={})",
            self.allocations,
            self.deallocations,
            self.total_bytes_allocated,
            self.peak_memory_usage,
            self.hit_count,
            self.miss_count
        )
    }
}

/// 注册Python模块
pub fn register_shmem_module(py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PySharedMemoryManager>()?;
    m.add_class::<PySharedMemoryStats>()?;
    Ok(())
}
