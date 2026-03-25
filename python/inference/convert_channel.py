import soundfile as sf
import numpy as np

audio, sr = sf.read("/home/admin1/huggingface/calls/1763999880942061898/0eafd4b8-794d-441d-87e0-e05c97904c90_Asip_20251124235901_61898_000000_one.wav")

if audio.ndim == 2:  # 双通道
    audio = audio.mean(axis=1)  # 转成单通道

sf.write("/home/admin1/huggingface/calls/1763999880942061898/mono.wav", audio, sr)
