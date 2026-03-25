import torch
from ctranslate2.converters import TransformersConverter

source_model = "./asr_model"
output_dir = "./converted_model_int8_80"

converter = TransformersConverter(
    source_model,
    copy_files=[
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "normalizer.json",
        "added_tokens.json",
        "special_tokens_map.json",
        "preprocessor_config.json"
    ],
    feature_size=80  # ⚠️ 指定生成 80 Mel 通道
)

# 执行量化转换
converter.convert(
    output_dir,
    quantization="int8_float16",  # INT8量化
    force=True
)

print(f"INT8 模型转换成功！保存在: {output_dir}")
