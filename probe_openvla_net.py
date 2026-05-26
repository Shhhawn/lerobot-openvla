import os
import torch
from transformers import AutoProcessor

MODEL_PATH = "D:/Project/models/openvla-7b"
print("🔍 开始进行 OpenVLA 底层接口与词表拓扑硬核刺探...")

# 1. 测试 Processor 传参规范
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer = processor.tokenizer
vocab_size = tokenizer.vocab_size
print(f"🟢 [探测结果] 当前模型的系统总词表大小 (vocab_size): {vocab_size}")

# 2. 刺探动作 Token 的真实物理排列（正序还是倒序）
# 我们直接提取词表最后几位和 256 位前的真实文本解码，看清特殊 Token 的真面目
try:
    token_last_0 = tokenizer.decode([vocab_size - 1])
    token_last_255 = tokenizer.decode([vocab_size - 256])
    print(f"🟢 [探测结果] 词表最后一节边界窥探:")
    print(f"   - 绝对位置 {vocab_size - 256} 处的 Token 解码为: '{token_last_255}'")
    print(f"   - 绝对位置 {vocab_size - 1} 处的 Token 解码为: '{token_last_0}'")
    
    # 自动输出你的 OpenVLA 应该使用的精确量化公式
    if "000" in token_last_255 or "action_0" in token_last_255.lower():
        print("\n🎯 【金标结论】你的 OpenVLA 词表是标准【正序排列】！")
        print("    👉 完美的映射公式应为: action_tokens = (vocab_size - 256) + action_bins")
    else:
        print("\n🎯 【金标结论】你的 OpenVLA 词表是【倒序排列】！")
        print("    👉 完美的映射公式应为: action_tokens = vocab_size - 1 - action_bins")
except Exception as e:
    print(f"❌ 词表刺探失败，原因为: {e}")

# 3. 刺探 Processor 返回字典的标准 Keys
try:
    from PIL import Image
    fake_img = Image.new("RGB", (640, 480), color="orange")
    fake_prompt = "In: What action should the robot take to Pick up the orange block?\nOut:"
    # 使用标准显式 kwargs 调用
    outputs = processor(text=fake_prompt, images=fake_img, return_tensors="pt")
    print(f"\n🟢 [探测结果] Processor 显式调用成功！吐出的标准标准字典 Keys 为:")
    print(f"    {list(outputs.keys())}")
except Exception as e:
    print(f"❌ Processor 签名探测失败，原因为: {e}")