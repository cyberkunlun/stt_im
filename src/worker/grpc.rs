use anyhow::Result;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Request;
use tonic::transport::Channel;
use tracing::{error, info};

use crate::pb;
use stt_pro_v2::common::types::{
    self, AudioFormat, GPUState, GPUStatus, STTTask, SchedulerCommand,
    TaskPriority, TaskResult, WorkerResponse, WorkerStatus,
};

pub struct GrpcClient {
    client: pb::scheduler_service_client::SchedulerServiceClient<Channel>,
}

impl GrpcClient {
    pub async fn connect(url: String) -> Result<Self> {
        let client = pb::scheduler_service_client::SchedulerServiceClient::connect(url).await?;
        Ok(Self { client })
    }

    pub async fn establish_stream(
        &mut self,
        mut event_rx: mpsc::Receiver<pb::WorkerEvent>,
    ) -> Result<mpsc::Receiver<SchedulerCommand>> {
        let (cmd_tx, cmd_rx) = mpsc::channel(100);

        // Create the request stream
        let request_stream = ReceiverStream::new(event_rx);

        // Call the RPC
        let response = self.client.establish_stream(request_stream).await?;
        let mut inbound = response.into_inner();

        // Spawn a task to handle incoming messages
        tokio::spawn(async move {
            while let Ok(Some(msg)) = inbound.message().await {
                if let Some(event) = msg.event {
                    let cmd = match convert_scheduler_event(event) {
                        Ok(cmd) => cmd,
                        Err(e) => {
                            error!("Failed to convert scheduler event: {}", e);
                            continue;
                        }
                    };

                    if let Err(e) = cmd_tx.send(cmd).await {
                        error!("Failed to send command to worker: {}", e);
                        break;
                    }
                }
            }
            info!("Stream closed by server");
        });

        Ok(cmd_rx)
    }
}

// Conversions

fn convert_scheduler_event(event: pb::scheduler_event::Event) -> Result<SchedulerCommand> {
    match event {
        pb::scheduler_event::Event::AssignTask(task) => {
            Ok(SchedulerCommand::AssignTask(convert_pb_stt_task(task)?))
        }
        pb::scheduler_event::Event::CancelTask(task_id) => {
            Ok(SchedulerCommand::CancelTask(task_id))
        }
        pb::scheduler_event::Event::HeartbeatAck(_) => {
             Ok(SchedulerCommand::NoOp)
        }
        pb::scheduler_event::Event::Shutdown(_) => Ok(SchedulerCommand::Shutdown),
        pb::scheduler_event::Event::Rebalance(_) => Ok(SchedulerCommand::Rebalance),
        pb::scheduler_event::Event::RegisterAck(_) => {
             Ok(SchedulerCommand::NoOp)
        }
    }
}



fn convert_pb_stt_task(task: pb::SttTask) -> Result<STTTask> {
    Ok(STTTask {
        task_id: task.task_id,
        audio_path: task.audio_path,
        audio_format: convert_pb_audio_format(
            task.audio_format
                .ok_or(anyhow::anyhow!("Missing audio format"))?,
        )?,
        language: task.language,
        priority: match task.priority {
            0 => TaskPriority::Low,
            1 => TaskPriority::Normal,
            2 => TaskPriority::High,
            3 => TaskPriority::Urgent,
            _ => TaskPriority::Normal,
        },
        max_duration: None, // Proto doesn't have max_duration? Check proto.
        created_at: task.created_at,
        deadline: task.deadline,
        metadata: task.metadata,
        callback_url: task.callback_url,
    })
}

fn convert_pb_audio_format(fmt: pb::AudioFormat) -> Result<AudioFormat> {
    Ok(AudioFormat {
        sample_rate: fmt.sample_rate,
        channels: fmt.channels as u16,
        bit_depth: fmt.bit_depth as u16,
        codec: fmt.codec,
    })
}

pub fn convert_worker_status_to_pb(status: WorkerStatus) -> pb::WorkerStatus {
    pb::WorkerStatus {
        worker_id: status.worker_id,
        hostname: status.hostname,
        ip_address: status.ip_address,
        total_gpus: status.total_gpus as u32,
        available_gpus: status.available_gpus as u32,
        gpus: status
            .gpus
            .into_iter()
            .map(convert_gpu_status_to_pb)
            .collect(),
        cpu_usage: status.cpu_usage,
        memory_usage: status.memory_usage,
        disk_usage: status.disk_usage,
        queue_size: status.queue_size as u32,
        tasks_processed: status.tasks_processed,
        avg_processing_time: status.avg_processing_time,
        last_heartbeat: status.last_heartbeat,
        version: status.version,
        capabilities: status.capabilities,
    }
}

fn convert_gpu_status_to_pb(status: GPUStatus) -> pb::GpuStatus {
    pb::GpuStatus {
        gpu_id: status.gpu_id as u32,
        name: status.name,
        memory_total: status.memory_total,
        memory_used: status.memory_used,
        memory_free: status.memory_free,
        utilization: status.utilization,
        temperature: status.temperature,
        power_usage: status.power_usage,
        compute_capability: status.compute_capability,
        state: match status.state {
            GPUState::Idle => 0,
            GPUState::Busy => 1,
            GPUState::WarmingUp => 2,
            GPUState::CoolingDown => 3,
            GPUState::Error(_) => 4, // Proto should probably have ErrorStr or separate field
            GPUState::Offline => 5,
        },
        last_update: status.last_update,
    }
}



pub fn convert_task_result_to_pb(result: TaskResult) -> pb::TaskResult {
    pb::TaskResult {
        task_id: result.task_id,
        status: match result.status {
            types::TaskStatus::Pending => 0,
            types::TaskStatus::Processing => 1,
            types::TaskStatus::Completed => 2,
            types::TaskStatus::Failed => 3,
            types::TaskStatus::Timeout => 4,
            types::TaskStatus::Cancelled => 5,
        },
        transcript: result.transcript,
        segments: result
            .segments
            .map(|s| s.into_iter().map(convert_segment_to_pb).collect())
            .unwrap_or_default(),
        language: result.language,
        confidence: result.confidence,
        processing_time_ms: result.processing_time.as_millis() as u64,
        error_message: result.error_message,
        completed_at: result.completed_at,
        worker_id: result.worker_id,
        gpu_id: result.gpu_id as u32,
        is_final: result.is_final,
    }
}

fn convert_segment_to_pb(segment: types::TranscriptSegment) -> pb::TranscriptSegment {
    pb::TranscriptSegment {
        start: segment.start,
        end: segment.end,
        text: segment.text,
        words: segment
            .words
            .map(|w| w.into_iter().map(convert_word_to_pb).collect())
            .unwrap_or_default(),
        speaker: segment.speaker,
    }
}

fn convert_word_to_pb(word: types::WordTiming) -> pb::WordTiming {
    pb::WordTiming {
        word: word.word,
        start: word.start,
        end: word.end,
        confidence: word.confidence,
    }
}
