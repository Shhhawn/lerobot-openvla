"""快速检查某个 episode 的录制质量
用法:
    python check_episode.py              # 检查最新 episode
    python check_episode.py 5            # 检查第 5 个 episode (0-indexed)
    python check_episode.py --all        # 列出所有 episode 概览
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import sys
import cv2
import torch
import numpy as np

# Monkeypatch
import lerobot.datasets.video_utils as video_utils

def cv2_decode_patch(*args, **kwargs):
    video_path = args[0] if len(args) > 0 else kwargs.get("video_path")
    timestamps = args[1] if len(args) > 1 else kwargs.get("timestamps")
    return_uint8 = kwargs.get("return_uint8", False)
    if not return_uint8 and len(args) >= 5:
        return_uint8 = args[4]
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    ts_list = timestamps.tolist() if torch.is_tensor(timestamps) else timestamps
    for ts in ts_list:
        frame_idx = int(ts * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            frame = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame).permute(2, 0, 1)
        if not return_uint8:
            frame_tensor = frame_tensor.float() / 255.0
        frames.append(frame_tensor)
    cap.release()
    return torch.stack(frames)

video_utils.decode_video_frames = cv2_decode_patch
video_utils.decode_video_frames_torchcodec = cv2_decode_patch

try:
    import lerobot.datasets.dataset_reader as dataset_reader
    dataset_reader.decode_video_frames = cv2_decode_patch
except ImportError:
    pass

from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO_ID = "Shhawn/so100_vla_v2"
ROOT = "D:/Project/lerobot/my_dataset_v2"

ds = LeRobotDataset(REPO_ID, root=ROOT)
total_ep = ds.meta.total_episodes

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
PHYSICAL_BOUNDS = {
    "shoulder_pan": (-100, 60), "shoulder_lift": (-110, 100),
    "elbow_flex": (-110, 120), "wrist_flex": (-50, 130),
    "wrist_roll": (-70, 100), "gripper": (0, 100),
}

if "--all" in sys.argv:
    print(f"{'Ep':>4s} {'帧数':>6s} {'Task':<50s} {'action min':>8s} {'action max':>8s} {'图像':>6s}")
    print("-" * 90)
    for ep_idx in range(total_ep):
        ep = ds.meta.episodes[ep_idx]
        f0, ft = ep["dataset_from_index"], ep["dataset_to_index"]
        d = ds[f0]
        img_ok = "OK" if d["observation.images.front"].max() > 0.01 else "BLACK!"
        task = d["task"][:48]
        print(f"{ep_idx:>4d} {ft-f0:>6d} {task:<50s} {d['action'].min().item():>8.1f} {d['action'].max().item():>8.1f} {img_ok:>6s}")
else:
    arg = [a for a in sys.argv[1:] if not a.startswith("-")] if len(sys.argv) > 1 else []
    ep_idx = int(arg[0]) if arg else total_ep - 1

    if ep_idx >= total_ep:
        print(f"❌ Episode {ep_idx} 不存在，总共只有 {total_ep} 个 (0~{total_ep-1})")
        sys.exit(1)

    ep = ds.meta.episodes[ep_idx]
    f0, ft = ep["dataset_from_index"], ep["dataset_to_index"]
    n_frames = ft - f0

    print(f"\n{'='*60}")
    print(f"Ep {ep_idx} / {total_ep-1}  │  帧 [{f0} ~ {ft-1}]  │  共 {n_frames} 帧")
    print(f"{'='*60}")

    first = ds[f0]
    last = ds[ft - 1]
    mid = ds[(f0 + ft) // 2]

    print(f"Task: \"{first['task']}\"")

    # 图像检查
    print(f"\n📷 图像:")
    for label, data in [("首帧", first), ("中帧", mid), ("末帧", last)]:
        img = data["observation.images.front"]
        black = "❌ 全黑!" if img.max() < 0.01 else f"✅ max={img.max():.3f}"
        print(f"  {label}: shape={list(img.shape)}, {black}")

    # 动作检查
    print(f"\n🏋️ 动作:")
    for label, data in [("首帧", first), ("中帧", mid), ("末帧", last)]:
        action = data["action"]
        parts = []
        for i, name in enumerate(MOTOR_NAMES):
            val = action[i].item()
            lo, hi = PHYSICAL_BOUNDS[name]
            flag = "⚠️" if val < lo or val > hi else ""
            parts.append(f"{name}={val:.1f}{flag}")
        print(f"  {label}: {', '.join(parts)}")

    # 全 episode 动作范围
    all_actions = torch.stack([ds[i]["action"] for i in range(f0, ft, max(1, n_frames // 50))])
    print(f"\n📊 全 episode 动作范围 (抽样 {all_actions.shape[0]} 帧):")
    for i, name in enumerate(MOTOR_NAMES):
        col = all_actions[:, i]
        lo, hi = PHYSICAL_BOUNDS[name]
        in_range = ((col >= lo) & (col <= hi)).float().mean()
        status = "✅" if in_range > 0.9 else ("⚠️" if in_range > 0.5 else "❌")
        print(f"  {status} {name}: min={col.min():.1f}, max={col.max():.1f}  [{lo}, {hi}] 覆盖={in_range*100:.0f}%")
