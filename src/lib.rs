pub mod common;
pub mod shmem;
pub mod stats;

pub mod pb {
    tonic::include_proto!("stt_service");
}

// 重新导出常用类型
pub use common::*;
pub use shmem::*;
pub use stats::*;

/// 库版本信息
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const NAME: &str = "distributed-stt";
