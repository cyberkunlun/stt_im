import time
import whisper_s2t

# 加载模型
model = whisper_s2t.load_model(
    model_identifier="/home/fjh/3/d/models/converted_model_int8",
    backend='CTranslate2',
    n_mels=128
)

files = ['/home/fjh/2/out20.wav'
]
lang_codes = ['ar']
tasks = ['transcribe']
initial_prompts = [None]

# 记录开始时间
start_time = time.time()

# 转写
out = model.transcribe_with_vad(
    files,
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
