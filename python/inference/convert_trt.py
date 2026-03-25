from optimum.exporters.onnx import export

# 模型路径
model_name_or_path = "asr_model"
output_dir = "onnx_model"

export(
    model_name_or_path=model_name_or_path,
    output=output_dir,
    opset=17,                # 推荐 opset
    feature="automatic-speech-recognition",
    framework="pt",
)
