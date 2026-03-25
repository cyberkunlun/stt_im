use std::sync::Arc;
use axum::{routing::get, Router};
use tokio::net::TcpListener;
use tracing::info;

use crate::CentralScheduler;

pub async fn start_web_ui(port: u16, _scheduler: Arc<CentralScheduler>) {
    let app = Router::new()
        .route("/", get(|| async { "STT Scheduler Web UI - Coming Soon" }));

    let addr = format!("0.0.0.0:{}", port);
    if let Ok(listener) = TcpListener::bind(&addr).await {
        info!("Web UI 监听在 {}", addr);
        let _ = axum::serve(listener, app).await;
    } else {
        tracing::error!("无法启动 Web UI，端口可能被占用: {}", port);
    }
}
