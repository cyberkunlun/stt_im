//! 高性能共享内存管理模块
use std::fs::OpenOptions;
use std::path::Path;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use dashmap::DashMap;
use memmap2::{MmapMut, MmapOptions};
use shared_memory::{Shmem, ShmemConf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use tokio::sync::Semaphore;
use tracing::{debug, warn};

/// 共享内存配置
#[derive(Debug, Clone)]
pub struct SharedMemoryConfig {
    pub max_size: usize,
    pub max_chunk_size: usize,
    pub cleanup_interval_secs: u64,
    pub expiration_secs: u64,
    pub use_memory_mapped_files: bool,
    pub mmap_dir: String,
}

impl Default for SharedMemoryConfig {
    fn default() -> Self {
        Self {
            max_size: 1024 * 1024 * 1024,
            max_chunk_size: 100 * 1024 * 1024,
            cleanup_interval_secs: 300,
            expiration_secs: 3600,
            use_memory_mapped_files: true,
            mmap_dir: "/tmp/stt_shmem".to_string(),
        }
    }
}

/// 共享内存块
enum SharedMemoryChunk {
    PosixShmem(Shmem),
    MemoryMappedFile(MmapMut),
}

// ⚠️ 解决 Send/Sync 问题
unsafe impl Send for SharedMemoryChunk {}
unsafe impl Sync for SharedMemoryChunk {}

impl SharedMemoryChunk {
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::PosixShmem(shmem) => shmem.as_ptr(),
            Self::MemoryMappedFile(mmap) => mmap.as_ptr(),
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Self::PosixShmem(shmem) => shmem.as_ptr() as *mut u8,
            Self::MemoryMappedFile(mmap) => mmap.as_mut_ptr(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::PosixShmem(shmem) => shmem.len(),
            Self::MemoryMappedFile(mmap) => mmap.len(),
        }
    }
}

/// 共享内存项
struct SharedMemoryItem {
    chunk: SharedMemoryChunk,
    size: usize,
    created_at: Instant,
    last_accessed: Instant,
    access_count: u64,
}

// ⚠️ 解决 Send/Sync 问题
unsafe impl Send for SharedMemoryItem {}
unsafe impl Sync for SharedMemoryItem {}

/// 共享内存统计
#[derive(Debug, Default)]
pub struct SharedMemoryStats {
    pub allocations: AtomicU64,
    pub deallocations: AtomicU64,
    pub total_bytes_allocated: AtomicU64,
    pub peak_memory_usage: AtomicUsize,
    pub hit_count: AtomicU64,
    pub miss_count: AtomicU64,
}

impl Clone for SharedMemoryStats {
    fn clone(&self) -> Self {
        Self {
            allocations: AtomicU64::new(self.allocations.load(Ordering::Relaxed)),
            deallocations: AtomicU64::new(self.deallocations.load(Ordering::Relaxed)),
            total_bytes_allocated: AtomicU64::new(
                self.total_bytes_allocated.load(Ordering::Relaxed),
            ),
            peak_memory_usage: AtomicUsize::new(self.peak_memory_usage.load(Ordering::Relaxed)),
            hit_count: AtomicU64::new(self.hit_count.load(Ordering::Relaxed)),
            miss_count: AtomicU64::new(self.miss_count.load(Ordering::Relaxed)),
        }
    }
}

/// 共享内存管理器
pub struct SharedMemoryManager {
    pub config: SharedMemoryConfig,
    pub chunks: Arc<DashMap<String, SharedMemoryItem>>,
    pub total_used: AtomicUsize,
    pub semaphore: Arc<Semaphore>,
    pub mmap_files: Arc<DashMap<String, String>>,
    pub stats: Arc<SharedMemoryStats>,
}

impl SharedMemoryManager {
    pub fn new(config: SharedMemoryConfig) -> Result<Arc<Self>> {
        if config.use_memory_mapped_files {
            std::fs::create_dir_all(&config.mmap_dir)?;
        }

        let manager = Arc::new(Self {
            config,
            chunks: Arc::new(DashMap::new()),
            total_used: AtomicUsize::new(0),
            semaphore: Arc::new(Semaphore::new(100)),
            mmap_files: Arc::new(DashMap::new()),
            stats: Arc::new(SharedMemoryStats::default()),
        });

        manager.start_cleanup_task();
        Ok(manager)
    }

    pub async fn cleanup_all(&self) -> Result<()> {
        let keys: Vec<String> = self.chunks.iter().map(|e| e.key().clone()).collect();
        for key in keys {
            let _ = self.free(&key).await;
        }

        Ok(())
    }
    /// 释放共享内存块
    pub async fn free(&self, key: &str) -> Result<()> {
        if let Some((_, item)) = self.chunks.remove(key) {
            self.total_used.fetch_sub(item.size, Ordering::Relaxed);
            self.stats.deallocations.fetch_add(1, Ordering::Relaxed);

            debug!(key = key, size = item.size, "释放共享内存");
        }

        if self.config.use_memory_mapped_files {
            if let Some((_, file_path)) = self.mmap_files.remove(key) {
                let _ = std::fs::remove_file(&file_path);
            }
        }

        Ok(())
    }

    pub async fn get_path(&self, key: &str) -> Result<String> {
        if !self.config.use_memory_mapped_files {
            return Err(anyhow::anyhow!(
                "当前配置未启用 memory-mapped files，无法获取路径"
            ));
        }

        self.mmap_files
            .get(key)
            .map(|v| v.value().clone())
            .context("未找到对应的 mmap 文件路径")
    }

    fn clone_for_handle(&self) -> Self {
        Self {
            config: self.config.clone(),
            chunks: Arc::clone(&self.chunks),
            total_used: AtomicUsize::new(self.total_used.load(Ordering::Relaxed)),
            semaphore: Arc::clone(&self.semaphore),
            mmap_files: Arc::clone(&self.mmap_files),
            stats: Arc::clone(&self.stats),
        }
    }

    fn start_cleanup_task(&self) {
        let manager = self.clone_for_handle();
        tokio::spawn(async move {
            let mut interval =
                tokio::time::interval(Duration::from_secs(manager.config.cleanup_interval_secs));
            loop {
                interval.tick().await;
                manager.cleanup_expired().await;
            }
        });
    }

    pub async fn cleanup_expired(&self) {
        let now = Instant::now();
        let expiration = Duration::from_secs(self.config.expiration_secs);
        let mut to_remove = Vec::new();

        for entry in self.chunks.iter() {
            if now.duration_since(entry.value().last_accessed) > expiration {
                to_remove.push(entry.key().clone());
            }
        }

        for key in to_remove {
            warn!(key = %key, "清理过期共享内存");
            let _ = self.free(&key).await;
        }
    }

    async fn create_posix_shmem(&self, key: &str, size: usize) -> Result<SharedMemoryChunk> {
        let shmem_key = format!("/stt_{}_{}", key, uuid::Uuid::new_v4());
        let shmem = ShmemConf::new()
            .size(size)
            .os_id(&shmem_key)
            .create()
            .context("创建POSIX共享内存失败")?;
        Ok(SharedMemoryChunk::PosixShmem(shmem))
    }

    async fn create_memory_mapped_file(&self, key: &str, size: usize) -> Result<SharedMemoryChunk> {
        let file_path = Path::new(&self.config.mmap_dir).join(format!(
            "stt_{}_{}.mmap",
            key,
            uuid::Uuid::new_v4()
        ));

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&file_path)
            .context("创建内存映射文件失败")?;

        file.set_len(size as u64)?;

        let mmap = unsafe {
            MmapOptions::new()
                .len(size)
                .map_mut(&file)
                .context("创建内存映射失败")?
        };

        self.mmap_files
            .insert(key.to_string(), file_path.to_string_lossy().to_string());

        Ok(SharedMemoryChunk::MemoryMappedFile(mmap))
    }

    pub async fn allocate(&self, key: &str, size: usize) -> Result<SharedMemoryHandle> {
        if size > self.config.max_chunk_size {
            return Err(anyhow::anyhow!(
                "请求大小 {} 超过最大块大小 {}",
                size,
                self.config.max_chunk_size
            ));
        }

        let total_used = self.total_used.load(Ordering::Relaxed);
        if total_used + size > self.config.max_size {
            self.cleanup_expired().await;
            let total_used = self.total_used.load(Ordering::Relaxed);
            if total_used + size > self.config.max_size {
                return Err(anyhow::anyhow!(
                    "内存不足: 已使用 {}，请求 {}，最大 {}",
                    total_used,
                    size,
                    self.config.max_size
                ));
            }
        }

        let _permit = self.semaphore.acquire().await?;

        if self.chunks.contains_key(key) {
            self.stats.hit_count.fetch_add(1, Ordering::Relaxed);
            return Ok(SharedMemoryHandle {
                key: key.to_string(),
                manager: Arc::downgrade(&Arc::new(self.clone_for_handle())),
            });
        }

        self.stats.miss_count.fetch_add(1, Ordering::Relaxed);

        let chunk = if self.config.use_memory_mapped_files {
            self.create_memory_mapped_file(key, size).await?
        } else {
            self.create_posix_shmem(key, size).await?
        };

        let item = SharedMemoryItem {
            chunk,
            size,
            created_at: Instant::now(),
            last_accessed: Instant::now(),
            access_count: 0,
        };

        self.chunks.insert(key.to_string(), item);
        self.total_used.fetch_add(size, Ordering::Relaxed);

        self.stats.allocations.fetch_add(1, Ordering::Relaxed);
        self.stats
            .total_bytes_allocated
            .fetch_add(size as u64, Ordering::Relaxed);

        let current_used = self.total_used.load(Ordering::Relaxed);
        self.stats
            .peak_memory_usage
            .fetch_max(current_used, Ordering::Relaxed);

        debug!(key = key, size = size, "分配共享内存");

        Ok(SharedMemoryHandle {
            key: key.to_string(),
            manager: Arc::downgrade(&Arc::new(self.clone_for_handle())),
        })
    }

    pub async fn write_bytes(&self, key: &str, offset: usize, data: &[u8]) -> Result<()> {
        let _permit = self.semaphore.acquire().await?;
        let mut item = self.chunks.get_mut(key).context("共享内存不存在")?;
        if offset + data.len() > item.size {
            return Err(anyhow::anyhow!(
                "写入超出范围: offset={}, data_len={}, size={}",
                offset,
                data.len(),
                item.size
            ));
        }
        let ptr = item.chunk.as_mut_ptr();
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(offset), data.len()) };

        item.last_accessed = Instant::now();
        item.access_count += 1;
        Ok(())
    }

    pub async fn read_bytes(&self, key: &str, offset: usize, length: usize) -> Result<Vec<u8>> {
        let _permit = self.semaphore.acquire().await?;
        let item = self.chunks.get(key).context("共享内存不存在")?;
        if offset + length > item.size {
            return Err(anyhow::anyhow!(
                "读取超出范围: offset={}, length={}, size={}",
                offset,
                length,
                item.size
            ));
        }
        let ptr = item.chunk.as_ptr();
        let slice = unsafe { std::slice::from_raw_parts(ptr.add(offset), length) };
        Ok(slice.to_vec())
    }

    pub async fn write_audio(&self, audio_data: &[f32]) -> Result<String> {
        let key = format!("audio_{}", uuid::Uuid::new_v4());
        let audio_i16: Vec<i16> = audio_data
            .iter()
            .map(|&x| (x * 32767.0).clamp(-32768.0, 32767.0) as i16)
            .collect();
        let size = audio_i16.len() * 2;

        let _handle = self.allocate(&key, size).await?;

        let audio_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(audio_i16.as_ptr() as *const u8, audio_i16.len() * 2)
        };

        self.write_bytes(&key, 0, audio_bytes).await?;
        Ok(key)
    }

    pub async fn read_audio(&self, key: &str) -> Result<Vec<f32>> {
        let item = self.chunks.get(key).context("共享内存不存在")?;
        if let Some(mut item_mut) = self.chunks.get_mut(key) {
            item_mut.last_accessed = Instant::now();
            item_mut.access_count += 1;
        }

        let bytes = self.read_bytes(key, 0, item.size).await?;
        let audio_i16: &[i16] =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i16, bytes.len() / 2) };
        Ok(audio_i16.iter().map(|&x| x as f32 / 32768.0).collect())
    }
}

/// 共享内存句柄
#[derive(Debug)]
pub struct SharedMemoryHandle {
    pub key: String,
    pub manager: Weak<SharedMemoryManager>,
}

impl SharedMemoryHandle {
    pub fn key(&self) -> &str {
        &self.key
    }

    pub async fn write_bytes(&self, offset: usize, data: &[u8]) -> Result<()> {
        if let Some(manager) = self.manager.upgrade() {
            manager.write_bytes(&self.key, offset, data).await
        } else {
            Err(anyhow::anyhow!("共享内存管理器已销毁"))
        }
    }

    pub async fn read_bytes(&self, offset: usize, length: usize) -> Result<Vec<u8>> {
        if let Some(manager) = self.manager.upgrade() {
            manager.read_bytes(&self.key, offset, length).await
        } else {
            Err(anyhow::anyhow!("共享内存管理器已销毁"))
        }
    }
}
