import torch
import nemo.collections.asr as nemo_asr
import os

# 路径
nemo_path = "/home/admin1/huggingface/rwork/stt_pro_v2/models/vad_multilingual_frame_marblenet.nemo"
onnx_path = "/home/admin1/huggingface/rwork/stt_pro_v2/models/frame_vad_model.onnx"

# 1. 加载 NeMo 模型
vad_model = nemo_asr.models.EncDecClassificationModel.restore_from(restore_path=nemo_path)
vad_model.eval()

# 2. 构造示例输入（batch=1, length=frame_samples）
sample_rate = 16000
frame_size = 0.02  # 20ms
frame_samples = int(sample_rate * frame_size)
example_input = torch.randn(1, frame_samples)

# 3. 导出 ONNX
torch.onnx.export(
    vad_model,
    example_input,
    onnx_path,
    input_names=["audio_frame"],
    output_names=["logits"],
    dynamic_axes={
        "audio_frame": {1: "frame_len"},  # 动态长度
        "logits": {1: "frame_len"}
    },
    opset_version=16
)

print(f"ONNX 导出完成: {onnx_path}")
