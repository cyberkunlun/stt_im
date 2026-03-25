"""
Python GPU Worker - Faster Whisper + BatchedInferencePipeline
支持 Rust VAD 生成的 chunk，将多个 chunk 堆成 batch 送入 GPU
日志统一输出到 stderr，带等级，方便 Rust 捕获
"""
import argparse
import json
import mmap
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
import torch
import psutil
import select
import threading

from whisper_s2t import load_model

def chunked(lst, size):
    for i in range(0, len(lst), size):
        yield lst[i:i + size]
    
@dataclass
class WorkerConfig:
    gpu_id: int = 0
    model_path: str = "/home/fjh/3/d/models/converted_model_int8"
    language: Optional[str] = None
    batch_size: int = 16           # micro-batch size

class GPUWorkerFW:
    """GPU工作进程 - Faster Whisper"""
    def __init__(self, config: WorkerConfig):
        self.config = config
        self.model = None
        self.is_running = False
        self.stats = {
            "tasks_processed": 0,
            "total_audio_seconds": 0.0,
            "avg_processing_time": 0.0,
            "errors": 0,
        }

        # 设置 GPU
        if torch.cuda.is_available():
            # torch.cuda.set_device(config.gpu_id)
            torch.cuda.set_device(0)

        # 注册信号处理
        signal.signal(signal.SIGINT, self.handle_signal)
        signal.signal(signal.SIGTERM, self.handle_signal)

    def log(self, msg: str, level: str = "INFO"):
        print(f"[{level}] {msg}", file=sys.stderr, flush=True)

    def handle_signal(self, signum, frame):
        self.log(f"收到信号 {signum}，正在关闭...", "WARN")
        self.is_running = False

    # -------------------- 初始化 & GPU 预热 --------------------
    def initialize(self):
        self.log(f"初始化 Faster Whisper 模型，GPU ID: {self.config.gpu_id}", "INFO")
        try:
            # 优化 CTranslate2 后端参数，提升并发能力
            self.model = load_model(
                self.config.model_path,
                backend="CTranslate2",
                n_mels=128,
                device="cuda",
                device_index=0,  # 环境变量已控制可见性
                compute_type="int8_float16"
            )

            # 深度预热：模拟多 Slot 访问，确保 CUDA Context 彻底激活并分配好显存
            self.log("开始多槽位(Slot)深度预热...", "INFO")
            warmup_audio = np.zeros(16000 * 1, dtype=np.float32)
            for _ in range(4):
                self.model.transcribe([warmup_audio], chunk_start_ends=[[[0.0, 1.0]]], batch_size=1)

            self.log("模型初始化及 GPU 预热完成", "INFO")
        except Exception as e:
            self.log(f"模型初始化失败: {e}", "ERROR")
            traceback.print_exc(file=sys.stderr)
            sys.exit(1)

    # -------------------- 共享内存读取 --------------------
    def read_audio_from_shmem(self, shmem_path: str, offset: int, length: int) -> np.ndarray:
        try:
            with open(shmem_path, "r+b") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                mm.seek(offset)
                audio_bytes = mm.read(length)
                mm.close()
            audio_i16 = np.frombuffer(audio_bytes, dtype=np.int16)
            return audio_i16.astype(np.float32) / 32768.0
        except Exception as e:
            self.log(f"读取共享内存失败: {e}", "ERROR")
            raise

    # -------------------- 任务转录 --------------------
    def transcribe_task(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理来自 Rust 的单任务转录
        """
        start_time = time.time()
        task_id = task_data.get("task_id", "unknown")
        
        try:
            segments = task_data.get("segments", [])
            if not segments:
                return self._make_empty_result(task_id, "音频段为空", start_time)

            # IM 场景优化：通常只有一个 segment (整个音频)
            audio_signals = []
            chunk_start_ends = []
            
            for seg in segments:
                audio_data = self.read_audio_from_shmem(
                    seg["shmem_path"], seg["offset"], seg["length"]
                )
                audio_signals.append(audio_data)
                duration = len(audio_data) / 16000.0
                chunk_start_ends.append([[0.0, duration]])

            if not audio_signals:
                return self._make_empty_result(task_id, "无法读取音频数据", start_time)

            # 直接进行推理，不等待，不拼批
            raw_responses = self.model.transcribe(
                audio_signals=audio_signals,
                chunk_start_ends=chunk_start_ends,
                batch_size=1 # 单任务推理
            )

            # 合并结果
            task_segments = []
            all_texts = []
            for i, segments_output in enumerate(raw_responses):
                combined_text = "".join([s.get("text", "") for s in segments_output]).strip()
                task_segments.append({
                    "start": segments[i]["start"],
                    "end": segments[i]["end"],
                    "text": combined_text
                })
                all_texts.append(combined_text)

            full_transcript = " ".join(all_texts).strip()
            
            return {
                "task_id": task_id,
                "status": "Completed" if full_transcript else "Failed",
                "transcript": full_transcript,
                "segments": task_segments,
                "processing_time": time.time() - start_time,
                "completed_at": int(time.time()),
                "worker_id": "gpu_worker_fw",
                "gpu_id": self.config.gpu_id
            }

        except Exception as e:
            self.log(f"任务 {task_id} 处理崩溃: {e}", "ERROR")
            return self._make_empty_result(task_id, str(e), start_time)

    # -------------------- 批量转录 (微批次) --------------------
    def transcribe_batch(self, batch_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        处理来自 Rust 的微批次任务
        """
        start_time = time.time()
        tasks = batch_data.get("tasks", [])
        slot_id = batch_data.get("slot_id", -1)
        self.log(f"开始处理微批次 (Slot: {slot_id}), 任务数: {len(tasks)}", "INFO")

        audio_signals = []
        chunk_start_ends = []
        task_metadata = [] # 记录每个信号属于哪个 task_id 以及它的原始时间信息

        try:
            for task in tasks:
                t_id = task.get("task_id", "unknown")
                segments = task.get("segments", [])
                for seg in segments:
                    audio_data = self.read_audio_from_shmem(
                        seg["shmem_path"], seg["offset"], seg["length"]
                    )
                    audio_signals.append(audio_data)
                    duration = len(audio_data) / 16000.0
                    chunk_start_ends.append([[0.0, duration]])
                    task_metadata.append({
                        "task_id": t_id,
                        "start": seg["start"],
                        "end": seg["end"]
                    })

            if not audio_signals:
                return []

            # 执行批量推理
            raw_responses = self.model.transcribe(
                audio_signals=audio_signals,
                chunk_start_ends=chunk_start_ends,
                batch_size=len(audio_signals)
            )

            # 组织结果并流式上报局部结果
            results_map = {} # task_id -> {segments: [], texts: []}
            for i, segments_output in enumerate(raw_responses):
                meta = task_metadata[i]
                t_id = meta["task_id"]
                combined_text = "".join([s.get("text", "") for s in segments_output]).strip()
                
                # 构造局部结果并立即上报 (流式反馈)
                partial_res = {
                    "task_id": t_id,
                    "status": "Processing",
                    "transcript": combined_text,
                    "segments": [{
                        "start": meta["start"],
                        "end": meta["end"],
                        "text": combined_text
                    }],
                    "is_final": False,
                    "processing_time": time.time() - start_time,
                    "completed_at": int(time.time()),
                    "worker_id": "gpu_worker_fw",
                    "gpu_id": self.config.gpu_id
                }
                # 使用特殊的标记前缀，方便 Rust 区分
                print(f"STREAM_RESULT {json.dumps(partial_res, ensure_ascii=False)}")
                sys.stdout.flush()

                if t_id not in results_map:
                    results_map[t_id] = {"segments": [], "texts": []}
                
                results_map[t_id]["segments"].append({
                    "start": meta["start"],
                    "end": meta["end"],
                    "text": combined_text
                })
                results_map[t_id]["texts"].append(combined_text)

            # 构造最终返回列表 (is_final 默认为 True)
            final_results = []
            for t_id, data in results_map.items():
                full_transcript = " ".join(data["texts"]).strip()
                final_results.append({
                    "task_id": t_id,
                    "status": "Completed" if full_transcript else "Failed",
                    "transcript": full_transcript,
                    "segments": data["segments"],
                    "is_final": True,
                    "processing_time": time.time() - start_time,
                    "completed_at": int(time.time()),
                    "worker_id": "gpu_worker_fw",
                    "gpu_id": self.config.gpu_id
                })
            return final_results

        except Exception as e:
            self.log(f"微批次处理崩溃: {e}", "ERROR")
            return []

    def _make_empty_result(self, task_id, error_msg, start_time):
        return {
            "task_id": task_id,
            "status": "Failed",
            "transcript": None,
            "segments": None,
            "processing_time": time.time() - start_time,
            "error_message": error_msg,
            "completed_at": int(time.time()),
            "worker_id": "gpu_worker_fw",
            "gpu_id": self.config.gpu_id
        }


    # -------------------- GPU 状态 & 心跳 --------------------
    def get_gpu_stats(self) -> Dict[str, Any]:
        stats = {
            "gpu_id": self.config.gpu_id,
            "worker_stats": self.stats,
            "available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            stats.update({
                "memory_allocated": torch.cuda.memory_allocated(),
                "memory_reserved": torch.cuda.memory_reserved(),
            })
        stats["cpu_percent"] = psutil.cpu_percent()
        stats["memory_percent"] = psutil.virtual_memory().percent
        return stats

    def start_heartbeat(self, interval=1.0):
        def heartbeat():
            while self.is_running:
                stats = self.get_gpu_stats()
                print(json.dumps({"heartbeat": True, "stats": stats}))
                sys.stdout.flush()
                time.sleep(interval)
        t = threading.Thread(target=heartbeat, daemon=True)
        t.start()

    # -------------------- 主循环 --------------------
    def run(self):
        self.is_running = True
        self.initialize()
        self.log("GPU Worker Faster Whisper 启动，等待输入...", "INFO")

        try:
            while self.is_running:
                ready, _, _ = select.select([sys.stdin], [], [], 0.05)
                if ready:
                    line = sys.stdin.readline().strip()
                    if not line:
                        continue

                    parts = line.split(maxsplit=1)
                    command = parts[0]

                    if command == "TASK" and len(parts) > 1:
                        task_data = json.loads(parts[1])
                        self.log(f"处理任务 {task_data.get('task_id')}", "INFO")
                        result = self.transcribe_task(task_data)
                        self.log(f"任务 {task_data.get('task_id')} 处理完成", "INFO")
                        print(json.dumps(result, ensure_ascii=False))
                        sys.stdout.flush()

                    elif command == "BATCH" and len(parts) > 1:
                        batch_data = json.loads(parts[1])
                        self.log(f"处理微批次", "INFO")
                        results = self.transcribe_batch(batch_data)
                        self.log(f"微批次处理完成，返回 {len(results)} 条结果", "INFO")
                        print(json.dumps(results, ensure_ascii=False))
                        sys.stdout.flush()

                    elif command == "STATUS":
                        stats = self.get_gpu_stats()
                        print(json.dumps(stats))
                        sys.stdout.flush()

                    elif command == "SHUTDOWN":
                        self.log("收到关闭命令", "INFO")
                        break
                    else:
                        self.log(f"未知命令: {command}", "WARN")
        except KeyboardInterrupt:
            self.log("被用户中断", "WARN")
        except Exception as e:
            self.log(f"Worker运行错误: {e}", "ERROR")
            traceback.print_exc()

# -------------------- 入口 --------------------
def main():
    parser = argparse.ArgumentParser(description="GPU STT Worker Faster Whisper")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--model-path", type=str, default="/home/fjh/3/d/models/converted_model_int8")
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    config = WorkerConfig(
        gpu_id=args.gpu_id,
        model_path=args.model_path,
        language=args.language,
        batch_size=args.batch_size
    )
    worker = GPUWorkerFW(config)
    worker.run()

if __name__ == "__main__":
    main()
