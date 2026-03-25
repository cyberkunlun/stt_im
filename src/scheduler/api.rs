use std::sync::Arc;

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
};
use serde_json::json;

use crate::CentralScheduler;
use stt_pro_v2::common::types::STTTask;

/// 提交任务
pub async fn submit_task(
    State(scheduler): State<Arc<CentralScheduler>>,
    Json(task): Json<STTTask>,
) -> impl IntoResponse {
    match scheduler.submit_task(task).await {
        Ok(task_id) => (StatusCode::OK, Json(json!({ "task_id": task_id }))),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        ),
    }
}

/// 获取任务状态
pub async fn get_task(
    State(scheduler): State<Arc<CentralScheduler>>,
    Path(task_id): Path<String>,
) -> impl IntoResponse {
    if let Some(result) = scheduler.completed_tasks.get(&task_id) {
        return (StatusCode::OK, Json(json!(result.value())));
    }

    if scheduler.state.pending_tasks.contains_key(&task_id) {
        return (
            StatusCode::OK,
            Json(json!({
                "status": "Pending/Processing",
                "task_id": task_id
            })),
        );
    }

    (
        StatusCode::NOT_FOUND,
        Json(json!({ "error": "Task not found" })),
    )
}

/// 获取Worker列表
pub async fn list_workers(State(scheduler): State<Arc<CentralScheduler>>) -> impl IntoResponse {
    let workers = scheduler.state.get_workers().await;
    Json(workers)
}

/// 获取统计信息
pub async fn get_stats(State(scheduler): State<Arc<CentralScheduler>>) -> impl IntoResponse {
    // 这里应该返回更详细的统计
    Json(json!({
        "active_workers": scheduler.state.get_workers().await.len(),
        "queue_size": scheduler.task_queue.read().await.len(),
    }))
}

/// 健康检查
pub async fn health_check() -> impl IntoResponse {
    (StatusCode::OK, "OK")
}
