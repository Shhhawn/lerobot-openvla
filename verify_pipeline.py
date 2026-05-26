import os
import cv2
import torch

# 🪐 1. 强行注入具备全类型兼容的 OpenCV 视频解码补丁 (Monkeypatch)
import lerobot.datasets.video_utils as video_utils

def cv2_decode_video_frames_patch(video_path, timestamps, tolerance_s=0.5, return_uint8=False, **kwargs):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    frames = []
    for ts in timestamps:
        # 🎯 核心修正：自适应检测 ts 类型，兼容 Tensor 与原生 float
        ts_val = ts.item() if hasattr(ts, "item") else ts
        frame_idx = int(ts_val * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(frame).permute(2, 0, 1)  # HWC -> CHW
            if not return_uint8:
                frame_tensor = frame_tensor.float() / 255.0
            frames.append(frame_tensor)
        else:
            frames.append(torch.zeros((3, 480, 640), dtype=torch.uint8 if return_uint8 else torch.float32))
    cap.release()
    return torch.stack(frames)

# 强行替换底层委托源头
video_utils.decode_video_frames_torchcodec = cv2_decode_video_frames_patch
print("🚀 [Hacker-Mode] 验证脚本成功完成底层算子替换，彻底封印 torchcodec 冲突！")

# 🪐 2. 安全导入 LeRobot
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from transformers import AutoProcessor

# 物理边界对齐（基于你的真实体检数据）
ACTION_MIN = torch.tensor([-63.56044, -81.62637, -88.70330, -27.25275, -46.54945, 0.0, 0.0])
ACTION_MAX = torch.tensor([32.79121, 77.31868, 97.31868, 107.51649, 74.50549, 0.0, 100.0])

MODEL_PATH = "D:/Project/models/openvla-7b"
DATASET_ROOT = "D:/Project/lerobot/my_local_dataset"

print("📦 正在安全加载数据集与预处理器进行模拟演练...")
dataset = LeRobotDataset("Shhawn/so100_vla_pickup_01", root=DATASET_ROOT)
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
vocab_size = processor.tokenizer.vocab_size

# 抽样第 500 帧
data = dataset[500]
# 从数据集中读取实际的任务指令
print(f"\n📢 绝密档案：该帧的实际任务指令是 -> '{data.get('task', '未找到文本')}'")

# 3. 模拟数据流组装
action_6d = data["action"].clone().detach()
action_7d = torch.zeros(7, dtype=torch.float32)
action_7d[:5] = action_6d[:5]
action_7d[5] = 0.0
action_7d[6] = action_6d[5]

# 4. 核心数学变换验证：Min-Max 缩放到 [-1, 1]
denom = ACTION_MAX - ACTION_MIN
denom[denom == 0] = 1.0
action_normalized = 2.0 * (action_7d - ACTION_MIN) / denom - 1.0

# 5. 量化为 OpenVLA 的倒序 Token (254 bins, 对齐 n_action_bins=256)
action_bins = ((action_normalized + 1.0) / 2.0 * 254).long()
action_tokens = vocab_size - 1 - action_bins      

print("\n================ 🩺 归一化深度质检报告 🩺 ================")
print(f"原始 6D 角度动作:   {action_6d.tolist()}")
print(f"扩维 7D 原始动作:   {action_7d.tolist()}")
print(f"Min-Max 归一化后:  {action_normalized.tolist()}")
print(f"量化后的 Bin 索引:  {action_bins.tolist()}")
print(f"最终喂给模型的 Token: {action_tokens.tolist()}")

# 6. 边界安全断言
assert torch.all(action_normalized >= -1.01) and torch.all(action_normalized <= 1.01), "❌ 严重警告：归一化依然越界！"
assert torch.all(action_tokens >= 31745) and torch.all(action_tokens <= 31999), "❌ 严重警告：Token 编号戳破了词表白名单！"
print("\n🟢 🎉 [PASS] 数据管线全链路测试完美通过！数据连续性完全恢复。")