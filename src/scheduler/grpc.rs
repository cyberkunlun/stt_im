use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};
use tracing::{error, info, warn};

use crate::CentralScheduler;
use stt_pro_v2::common::types::{
    AudioFormat, BatchResult, BatchTask, GPUState, GPUStatus, STTTask, SchedulerCommand,
    TaskPriority, TaskResult, TaskStatus, WorkerStatus,
};
use stt_pro_v2::pb::scheduler_service_server::SchedulerService;
use stt_pro_v2::pb::{SchedulerEvent, WorkerEvent};

pub struct GrpcScheduler {
    pub scheduler: Arc<CentralScheduler>,
}

#[tonic::async_trait]
impl SchedulerService for GrpcScheduler {
    type EstablishStreamStream = ReceiverStream<Result<SchedulerEvent, Status>>;

    async fn establish_stream(
        &self,
        request: Request<Streaming<WorkerEvent>>,
    ) -> Result<Response<Self::EstablishStreamStream>, Status> {
        let mut in_stream = request.into_inner();
        let (tx, rx) = mpsc::channel(128);

        let scheduler = self.scheduler.clone();

        tokio::spawn(async move {
            let mut worker_id: Option<String> = None;
            // 用于控制 command forwarder 的生命周期
            let (cmd_shutdown_tx, mut cmd_shutdown_rx) = mpsc::channel::<()>(1);

            loop {
                tokio::select! {
                    msg = in_stream.next() => {
                        match msg {
                            Some(Ok(event)) => {
                                match event.event {
                                    Some(stt_pro_v2::pb::worker_event::Event::Register(req)) => {
                                        let id = req.worker_id.clone();
                                        worker_id = Some(id.clone());
                                        info!("Worker registering: {}", id);

                                        let (command_tx, mut command_rx) = mpsc::channel::<SchedulerCommand>(100);

                                        let status = WorkerStatus {
                                            worker_id: id.clone(),
                                            hostname: req.hostname,
                                            ip_address: "".to_string(),
                                            capabilities: req.capabilities,
                                            total_gpus: 0,
                                            available_gpus: 0,
                                            gpus: vec![],
                                            cpu_usage: 0.0,
                                            memory_usage: 0.0,
                                            disk_usage: 0.0,
                                            queue_size: 0,
                                            tasks_processed: 0,
                                            avg_processing_time: 0.0,
                                            last_heartbeat: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
                                            version: "1.0".to_string(),
                                        };

                                        scheduler.state.register_worker(id.clone(), status, command_tx).await;

                                        let _ = tx.send(Ok(SchedulerEvent {
                                            event: Some(stt_pro_v2::pb::scheduler_event::Event::RegisterAck(true))
                                        })).await;

                                        // Start command forwarder
                                        let tx_clone = tx.clone();

                                        tokio::spawn(async move {
                                            while let Some(cmd) = command_rx.recv().await {
                                                let event = convert_command_to_event(cmd);
                                                if let Err(_) = tx_clone.send(Ok(event)).await {
                                                    break;
                                                }
                                            }
                                        });
                                    }
                                    Some(stt_pro_v2::pb::worker_event::Event::Heartbeat(status_pb)) => {
                                        if let Some(wid) = &worker_id {
                                            let common_status = convert_pb_worker_status(status_pb);
                                            scheduler.state.update_worker_status(common_status).await;

                                            if let Some(tx) = scheduler.state.schedule_tx.lock().await.as_ref() {
                                                let _ = tx.send(()).await;
                                            }

                                            let _ = tx.send(Ok(SchedulerEvent {
                                                event: Some(stt_pro_v2::pb::scheduler_event::Event::HeartbeatAck(true))
                                            })).await;
                                        }
                                    }
                                    Some(stt_pro_v2::pb::worker_event::Event::TaskResult(res)) => {
                                         // Update task result
                                         let common_res = convert_pb_task_result(res);
                                         // Need to call scheduler.handle_task_result, but it might be private.
                                         // Assuming we make it public.
                                         if let Err(e) = scheduler.handle_task_result(common_res).await {
                                             error!("Error handling task result: {}", e);
                                         }
                                    }
                                    Some(stt_pro_v2::pb::worker_event::Event::BatchResult(res)) => {
                                        if let Some(wid) = &worker_id {
                                            let common_res = convert_pb_batch_result(res);
                                            scheduler.handle_batch_completed(wid, common_res).await;
                                            if let Some(tx) = scheduler.state.schedule_tx.lock().await.as_ref() {
                                                let _ = tx.send(()).await;
                                            }

                                        }
                                    }
                                    None => {}
                                }
                            }
                            Some(Err(e)) => {
                                error!("Error receiving from worker: {}", e);
                                break;
                            }
                            None => {
                                info!("Client disconnected");
                                break;
                            }
                        }
                    }
                }
            }

            if let Some(wid) = worker_id {
                warn!("Worker disconnected: {}", wid);
                scheduler.state.mark_worker_offline(&wid).await;
            }
        });

        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

// Converters

fn convert_command_to_event(cmd: SchedulerCommand) -> SchedulerEvent {
    match cmd {
        SchedulerCommand::AssignBatch(batch) => {
            let pb_batch = convert_batch_task(batch);
            SchedulerEvent {
                event: Some(stt_pro_v2::pb::scheduler_event::Event::AssignBatch(
                    pb_batch,
                )),
            }
        }
        SchedulerCommand::CancelBatch(batch_id) => SchedulerEvent {
            event: Some(stt_pro_v2::pb::scheduler_event::Event::CancelBatch(
                batch_id,
            )),
        },
        SchedulerCommand::Shutdown => SchedulerEvent {
            event: Some(stt_pro_v2::pb::scheduler_event::Event::Shutdown(true)),
        },
        SchedulerCommand::Rebalance => SchedulerEvent {
            event: Some(stt_pro_v2::pb::scheduler_event::Event::Rebalance(true)),
        },
        _ => SchedulerEvent { event: None }, // Ignore others for now
    }
}

fn convert_batch_task(batch: BatchTask) -> stt_pro_v2::pb::BatchTask {
    stt_pro_v2::pb::BatchTask {
        batch_id: batch.batch_id,
        tasks: batch.tasks.into_iter().map(convert_stt_task).collect(),
        batch_size: batch.batch_size as u32,
        target_gpu_id: batch.target_gpu_id.map(|x| x as u32),
        created_at: batch.created_at,
    }
}

fn convert_stt_task(task: STTTask) -> stt_pro_v2::pb::SttTask {
    stt_pro_v2::pb::SttTask {
        task_id: task.task_id,
        audio_path: task.audio_path,
        audio_format: Some(stt_pro_v2::pb::AudioFormat {
            sample_rate: task.audio_format.sample_rate,
            channels: task.audio_format.channels as u32,
            bit_depth: task.audio_format.bit_depth as u32,
            codec: task.audio_format.codec,
        }),
        language: task.language,
        priority: task.priority as i32,
        created_at: task.created_at,
        deadline: task.deadline,
        metadata: task.metadata,
        callback_url: task.callback_url,
    }
}

fn convert_pb_worker_status(pb: stt_pro_v2::pb::WorkerStatus) -> WorkerStatus {
    WorkerStatus {
        worker_id: pb.worker_id,
        hostname: pb.hostname,
        ip_address: pb.ip_address,
        total_gpus: pb.total_gpus as usize,
        available_gpus: pb.available_gpus as usize,
        gpus: pb.gpus.into_iter().map(convert_pb_gpu_status).collect(),
        cpu_usage: pb.cpu_usage,
        memory_usage: pb.memory_usage,
        disk_usage: pb.disk_usage,
        queue_size: pb.queue_size as usize,
        tasks_processed: pb.tasks_processed,
        avg_processing_time: pb.avg_processing_time,
        last_heartbeat: pb.last_heartbeat,
        version: pb.version,
        capabilities: pb.capabilities,
    }
}

fn convert_pb_gpu_status(pb: stt_pro_v2::pb::GpuStatus) -> GPUStatus {
    GPUStatus {
        gpu_id: pb.gpu_id as usize,
        name: pb.name,
        memory_total: pb.memory_total,
        memory_used: pb.memory_used,
        memory_free: pb.memory_free,
        utilization: pb.utilization,
        temperature: pb.temperature,
        power_usage: pb.power_usage,
        compute_capability: pb.compute_capability,
        state: match pb.state {
            0 => GPUState::Idle,
            1 => GPUState::Busy,
            2 => GPUState::WarmingUp,
            3 => GPUState::CoolingDown,
            4 => GPUState::Error("Unknown".to_string()),
            5 => GPUState::Offline,
            _ => GPUState::Idle,
        },
        last_update: pb.last_update,
    }
}



fn convert_pb_task_result(pb: stt_pro_v2::pb::TaskResult) -> TaskResult {
    TaskResult {
        task_id: pb.task_id,
        status: match pb.status {
            0 => TaskStatus::Pending,
            1 => TaskStatus::Processing,
            2 => TaskStatus::Completed,
            3 => TaskStatus::Failed,
            4 => TaskStatus::Timeout,
            5 => TaskStatus::Cancelled,
            _ => TaskStatus::Failed,
        },
        transcript: pb.transcript,
        segments: Some(pb.segments.into_iter().map(convert_pb_segment).collect()),
        language: pb.language,
        confidence: pb.confidence,
        processing_time: std::time::Duration::from_millis(pb.processing_time_ms),
        error_message: pb.error_message,
        completed_at: pb.completed_at,
        worker_id: pb.worker_id,
        gpu_id: pb.gpu_id as usize,
    }
}

fn convert_pb_segment(
    pb: stt_pro_v2::pb::TranscriptSegment,
) -> stt_pro_v2::common::types::TranscriptSegment {
    stt_pro_v2::common::types::TranscriptSegment {
        start: pb.start,
        end: pb.end,
        text: pb.text,
        words: None, // Simplified for now
        speaker: pb.speaker,
    }
}
