import time
import numpy as np
import librosa  # 或 torchaudio
from whisper_s2t import load_model

# 加载模型
model = load_model(
    model_identifier="/home/fjh/3/d/models/converted_model_int8",
    backend='CTranslate2',
    n_mels=128
)

# 读取音频到 numpy array
audio_files = [
    librosa.load('/home/fjh/2/19.wav', sr=16000)[0]  # shape=(samples,)
]

lang_codes = ['ar']
tasks = ['transcribe']
initial_prompts = [None]

# 记录开始时间
start_time = time.time()

# 转写（直接传 numpy 数组，不穿文件路径）
out = model.transcribe_with_vad(
    audio_files,
    lang_codes=lang_codes,
    tasks=tasks,
    initial_prompts=initial_prompts,
    batch_size=32
)

# 记录结束时间
end_time = time.time()

# 输出转写结果
print(out)

# 输出总耗时
elapsed = end_time - start_time
print(f"Transcription time: {elapsed:.2f} seconds")
