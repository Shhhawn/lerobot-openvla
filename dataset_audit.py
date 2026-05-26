import os
import cv2
import torch

# 1. 强行注入 OpenCV 视频解码补丁（防止 Windows 平台下的 torchcodec 崩溃）
import lerobot.datasets.video_utils as video_utils
def cv2_decode_video_frames_patch(video_path, timestamps, tolerance_s=0.5, return_uint8=False, **kwargs):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    for ts in timestamps:
        ts_val = ts.item() if hasattr(ts, "item") else ts
        frame_idx = int(ts_val * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(frame).permute(2, 0, 1)
            if not return_uint8:
                frame_tensor = frame_tensor.float() / 255.0
            frames.append(frame_tensor)
        else:
            frames.append(torch.zeros((3, 480, 640), dtype=torch.uint8 if return_uint8 else torch.float32))
    cap.release()
    return torch.stack(frames)
video_utils.decode_video_frames_torchcodec = cv2_decode_video_frames_patch

# 2. 加载新数据集
from lerobot.datasets.lerobot_dataset import LeRobotDataset
NEW_DATASET_PATH = "D:/Project/lerobot/my_local_dataset"

print("="*25 + " 🩺 新录制数据集深度体检中心 " + "="*25)
try:
    ds = LeRobotDataset("Shhawn/so100_vla_pickup_01", root=NEW_DATASET_PATH)
except Exception as e:
    print(f"❌ 严重错误：数据集加载失败，请检查路径！错误信息: {e}")
    exit()

# 检查项 A：基本宏观数据
print(f"📊 [检查项 A] 数据总帧数: {len(ds)} 帧")
print(f"📊 [检查项 A] 成功录制的 Episode 总数: {ds.meta.total_episodes} 个")

# 检查项 B：暗号（语言指令）注入校验
print("\n🔍 [检查项 B] 正在全域检索语言暗号注入状态...")
first_frame = ds[0]
instruction_in_frame = first_frame.get("language_instruction")

if instruction_in_frame:
    print(f"  🟢 恭喜！逐帧字典内成功捕获语言暗号 -> '{instruction_in_frame}'")
else:
    print("  ⚠️  未在逐帧字典中直接发现暗号，正在穿透至元数据任务层...")
    if hasattr(ds.meta, "episodes") and len(ds.meta.episodes) > 0:
        task_in_meta = ds.meta.episodes[0].get("tasks", "未找到任务键")
        print(f"  💡 穿透结果：元数据中记录的任务文本为 -> '{task_in_meta}'")
    else:
        print("  ❌ 严重警告：全域未发现任何语言指令！大模型将无法进行条件微调。")

# 检查项 C：动作空间维度与多模态键名校验
print("\n⛓️ [检查项 C] 正在提取张量空间拓扑结构...")
print(f"  💡 当前数据集包含的所有键名: {list(first_frame.keys())}")
if "action" in first_frame:
    action_dim = first_frame["action"].shape[0]
    print(f"  🟢 物理动作空间维度: {action_dim} 维 (SO-100 标准应为 6 维)")
    print(f"  📊 当前帧动作原始数值: {first_frame['action'].tolist()}")
else:
    print("  ❌ 严重错误：数据集中缺失关键控制键 'action'！")

# 检查项 D：摄像头图像通道完整性校验
print("\n👁️ [检查项 D] 正在强行调动 OpenCV 抽检视频帧，排除视频死锁...")
try:
    img_key = "observation.images.front"
    if img_key in first_frame:
        img_shape = first_frame[img_key].shape
        print(f"  🟢 摄像头画面张量截取成功！Shape: {img_shape} (标准应为 [3, 480, 640])")
    else:
        print(f"  ❌ 严重错误：未找到摄像头键名 '{img_key}'，请检查命令中的摄像头名称设置！")
except Exception as img_err:
    print(f"  ❌ 严重错误：视频流解码崩溃！FFmpeg DLL 冲突未被成功拦截。原因: {img_err}")

print("\n" + "="*25 + " 🏁 体检流程结束 " + "="*25)