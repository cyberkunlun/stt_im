#!/usr/bin/env python3
"""
Python GPU Worker - IFW版本
支持从共享内存或文件读取VAD chunk，将多个chunk堆成batch送入pipeline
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
from transformers import pipeline
import psutil
import select
import threading

def chunked(lst, size):
    for i in range(0, len(lst), size):
        yield lst[i:i + size]


@dataclass
class WorkerConfig:
    """Worker配置"""
    gpu_id: int = 0
    model_path: str = "/home/admin1/huggingface/rwork/asr_model"
    language: Optional[str] = None
    batch_size: int = 24            # batch堆多少chunk
    chunk_length_s: int = 30        # IFW推荐30秒
    word_timestamps: bool = True

class GPUWorkerIFW:
    """GPU工作进程 - IFW版本"""
    def __init__(self, config: WorkerConfig):
        self.config = config
        self.pipe = None
        self.is_running = False
        self.current_batch_id: Optional[str] = None
        self.stats = {
            "tasks_processed": 0,
            "total_audio_seconds": 0.0,
            "avg_processing_time": 0.0,
            "errors": 0,
        }

        # 设置GPU
        if torch.cuda.is_available():
            torch.cuda.set_device(config.gpu_id)
        
        # 注册信号处理
        signal.signal(signal.SIGINT, self.handle_signal)
        signal.signal(signal.SIGTERM, self.handle_signal)

    # -------------------- 日志方法 --------------------
    def log(self, msg: str, level: str = "INFO"):
        """统一日志输出到 stderr，带等级"""
        print(f"[{level}] {msg}", file=sys.stderr, flush=True)

    # -------------------- 信号处理 --------------------
    def handle_signal(self, signum, frame):
        self.log(f"收到信号 {signum}，正在关闭...", "WARN")
        self.is_running = False

    # -------------------- 初始化 --------------------
    def initialize(self):
        """初始化IFW Pipeline"""
        self.log(f"初始化IFW Pipeline，GPU ID: {self.config.gpu_id}", "INFO")
        try:
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.config.model_path,
                torch_dtype=torch.float16,
                device=self.config.gpu_id,
                model_kwargs={"attn_implementation": "flash_attention_2"}
            )
            # 预热
            warmup_audio = np.random.randn(16000 * 5).astype(np.float32) * 0.01
            self.pipe(warmup_audio, chunk_length_s=self.config.chunk_length_s, batch_size=1)
            self.log("Pipeline初始化完成", "INFO")
        except Exception as e:
            self.log(f"Pipeline初始化失败: {e}", "ERROR")
            traceback.print_exc(file=sys.stderr)
            sys.exit(1)

    # -------------------- 共享内存读取 --------------------
    def read_audio_from_shmem(self, shmem_path: str, offset: int, length: int) -> np.ndarray:
        """从共享内存读取音频"""
        try:
            with open(shmem_path, "r+b") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                mm.seek(offset)
                audio_bytes = mm.read(length)
                mm.close()
            audio_i16 = np.frombuffer(audio_bytes, dtype=np.int16)
            audio_f32 = audio_i16.astype(np.float32) / 32768.0
            return audio_f32
        except Exception as e:
            self.log(f"读取共享内存失败: {e}", "ERROR")
            raise

    # -------------------- 批量转录 --------------------
    def transcribe_batch(self, batch_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """批量转录 chunk → batch送入pipeline，同时保留Rust VAD时间戳"""
        start_time = time.time()
        results = []
        tasks = batch_data.get("tasks", [])
        batch_id = batch_data.get("batch_id", "unknown")
        self.current_batch_id = batch_id

        self.log(f"处理批次 {batch_id}, 任务数: {len(tasks)}", "INFO")

        try:
            # 收集所有chunk audio和metadata
            batch_audio_list = []
            metadata_list = []

            for task in tasks:
                task_id = task.get("task_id", "unknown")
                segments = task.get("segments", [])
                if not segments:
                    # 没有chunk直接失败
                    results.append({
                        "task_id": task_id,
                        "status": "Failed",
                        "transcript": None,
                        "segments": None,
                        "language": None,
                        "confidence": None,
                        "processing_time": time.time() - start_time,
                        "error_message": "音频为空",
                        "completed_at": int(time.time()),
                        "worker_id": "gpu_worker_ifw",
                        "gpu_id": self.config.gpu_id
                    })
                    continue

                for seg in segments:
                    audio_data = self.read_audio_from_shmem(
                        seg["shmem_path"], seg["offset"], seg["length"]
                    )
                    batch_audio_list.append(audio_data)
                    metadata_list.append({
                        "task_id": task_id,
                        "start_sample": seg["start"],
                        "end_sample": seg["end"]
                    })

            if not batch_audio_list:
                return results

            # 批量调用 pipeline
            # batch_outputs = self.pipe(
            #     batch_audio_list,
            #     chunk_length_s=self.config.chunk_length_s,
            #     batch_size=len(batch_audio_list),
            #     return_timestamps=False,
            #     generate_kwargs={"task": "transcribe"}
            # )
            all_outputs = []
            micro_bs = self.config.batch_size 
            self.log(f"使用 segment micro-batch_size={micro_bs}", "INFO")
            for audio_chunk in chunked(batch_audio_list, micro_bs):
                outputs = self.pipe(
                    audio_chunk,
                    chunk_length_s=self.config.chunk_length_s,
                    batch_size=len(audio_chunk),   # <= micro-batch
                    return_timestamps=False,
                    generate_kwargs={"task": "transcribe"}
                )
                all_outputs.extend(outputs)
            batch_outputs = all_outputs


            # 组装结果
            results_by_task: Dict[str, List[Dict[str, Any]]] = {}
            transcripts_by_task: Dict[str, str] = {}

            for meta, output in zip(metadata_list, batch_outputs):
                task_id = meta["task_id"]
                text = output.get("text", "")

                # 每个chunk
                segment_entry = {
                    "start": meta["start_sample"],  # Rust VAD原始sample
                    "end": meta["end_sample"],
                    "text": text
                }

                results_by_task.setdefault(task_id, []).append(segment_entry)
                transcripts_by_task.setdefault(task_id, "")
                transcripts_by_task[task_id] += text + " "

            # 输出每个task结果
            for task in tasks:
                task_id = task.get("task_id", "unknown")
                task_segments = results_by_task.get(task_id, [])
                transcript = transcripts_by_task.get(task_id, "").strip()
                results.append({
                    "task_id": task_id,
                    "status": "Completed" if task_segments else "Failed",
                    "transcript": None,
                    "segments": task_segments if task_segments else None,
                    "language": None,
                    "confidence": None,
                    "processing_time": time.time() - start_time,
                    "error_message": None if task_segments else "转写失败",
                    "completed_at": int(time.time()),
                    "worker_id": "gpu_worker_ifw",
                    "gpu_id": self.config.gpu_id
                })

            return results

        except Exception as e:
            self.log(f"批次处理失败: {e}", "ERROR")
            return [
                {
                    "task_id": task.get("task_id", "unknown"),
                    "status": "Failed",
                    "transcript": None,
                    "segments": None,
                    "language": None,
                    "confidence": None,
                    "processing_time": time.time() - start_time,
                    "error_message": str(e),
                    "completed_at": int(time.time()),
                    "worker_id": "gpu_worker_ifw",
                    "gpu_id": self.config.gpu_id
                }
                for task in tasks
            ]

        finally:
            self.current_batch_id = None



    # -------------------- GPU状态 --------------------
    def get_gpu_stats(self) -> Dict[str, Any]:
        """GPU状态"""
        stats = {
            "gpu_id": self.config.gpu_id,
            "worker_stats": self.stats,
            "batch_id": self.current_batch_id,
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

    # -------------------- 心跳 --------------------
    def start_heartbeat(self, interval=1.0):
        """定时打印心跳，供调度器检测"""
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
        """Worker主循环"""
        self.is_running = True
        self.initialize()
        self.log("GPU Worker IFW启动，等待输入...", "INFO")

        try:
            while self.is_running:
                # 非阻塞读取 stdin
                ready, _, _ = select.select([sys.stdin], [], [], 0.05)
                if ready:
                    line = sys.stdin.readline().strip()
                    if not line:
                        continue

                    self.log(f"接收任务: {line}", "INFO")
                    parts = line.split(maxsplit=1)
                    command = parts[0]

                    if command == "BATCH" and len(parts) > 1:
                        batch_data = json.loads(parts[1])
                        self.log(f"处理批次 {batch_data.get('batch_id')}, 任务数: {len(batch_data.get('tasks', []))}", "INFO")
                        
                        # 转录
                        results = self.transcribe_batch(batch_data)
                        
                        # 输出日志，但返回给 Rust 只返回 results 数组
                        self.log(f"批次 {batch_data.get('batch_id')} 处理完成，返回 {len(results)} 条结果", "INFO")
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
    parser = argparse.ArgumentParser(description="GPU STT Worker IFW")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--model-path", type=str, default="/home/admin1/huggingface/rwork/asr_model")
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=24)

    args = parser.parse_args()
    config = WorkerConfig(
        gpu_id=args.gpu_id,
        model_path=args.model_path,
        language=args.language,
        batch_size=args.batch_size
    )

    worker = GPUWorkerIFW(config)
    worker.run()

if __name__ == "__main__":
    main()
