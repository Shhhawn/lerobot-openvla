"""
分阶段验证脚本 — 录制后、训练前、训练后各跑一次，每次 1-2 分钟即可确认无误。
用法:
    python validate_all.py stage1   # 录制后立即验证数据集
    python validate_all.py stage2   # 训练前验证数据管线
    python validate_all.py stage3   # 训练后验证模型推理
    python validate_all.py all      # 一键全跑

    # 云端指定路径
    python validate_all.py stage3 --model_path ./openvla-7b \\
        --dataset_root ./my_dataset_v2 --checkpoint ./vla_so100_checkpoints/checkpoint-500 --bf16
"""

import os
import sys
import glob
import argparse

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import cv2
import torch
import numpy as np
from pathlib import Path

# ==================== Monkeypatch ====================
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

# ==================== Constants (overridable via CLI) ====================
# 默认值指向本地 Windows 路径，云端通过 --model_path / --dataset_root / --checkpoint 覆盖
MODEL_PATH = "D:/Project/models/openvla-7b"
REPO_ID = "Shhawn/so100_vla_v2"
DATASET_ROOT = "D:/Project/lerobot/my_dataset_v2"
CHECKPOINT_DIR = "D:/Project/lerobot/vla_so100_checkpoints"
USE_BF16 = False  # True = BF16 加载 (云端训练), False = 4-bit 加载 (本地训练)

ACTION_MIN = torch.tensor([-101.17363, -93.84615, -106.49230, -83.38461, -94.20219, 0.0, -5.0])
ACTION_MAX = torch.tensor([84.20660, 89.89011, 106.93186, 116.79121, 112.83956, 0.0, 105.0])

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

PHYSICAL_BOUNDS = {
    "shoulder_pan": (-100, 60),
    "shoulder_lift": (-110, 100),
    "elbow_flex": (-110, 120),
    "wrist_flex": (-50, 130),
    "wrist_roll": (-70, 100),
    "gripper": (0, 100),
}


def check(condition, msg):
    if not condition:
        print(f"  ❌ 失败: {msg}")
        sys.exit(1)
    print(f"  ✅ {msg}")


def _find_latest_checkpoint(specific=None):
    """自动发现训练输出目录下最新的 checkpoint，或使用 --checkpoint 指定的路径。"""
    if specific:
        return specific
    pattern = os.path.join(CHECKPOINT_DIR, "checkpoint-*")
    matches = glob.glob(pattern)
    if not matches:
        return None
    # 按 step 号排序取最大
    def step_num(p):
        try:
            return int(os.path.basename(p).split("-")[-1])
        except ValueError:
            return 0
    matches.sort(key=step_num)
    return matches[-1]


# ================================================================
# Stage 1: 录制后数据集完整性
# ================================================================
def stage1_validate_dataset():
    print("\n" + "=" * 60)
    print("🔬 Stage 1: 数据集基础完整性验证")
    print("=" * 60)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print("\n📦 1.1 加载数据集...")
    root = Path(DATASET_ROOT)
    check(root.exists(), f"数据集根目录存在: {root}")

    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    total_ep = ds.meta.total_episodes
    total_frames = len(ds)
    check(total_ep > 0, f"Episode 数量 > 0 (实际: {total_ep})")
    check(total_frames > 10, f"总帧数 > 10 (实际: {total_frames})")

    print(f"\n🎯 1.2 逐 Episode 检查 task / 帧数 / 图像 / 动作维度 ({total_ep} episodes)...")
    task_episodes = {}  # task → [ep_idx, ...]
    for ep_idx in range(total_ep):
        ep_meta = ds.meta.episodes[ep_idx]
        from_idx = ep_meta["dataset_from_index"]
        to_idx = ep_meta["dataset_to_index"]
        n_frames = to_idx - from_idx
        check(n_frames > 5, f"Ep {ep_idx}: 帧数 > 5 (实际: {n_frames})")

        first_frame = ds[from_idx]
        last_frame = ds[to_idx - 1]

        task = first_frame.get("task", "")
        check(len(task) > 0, f"Ep {ep_idx}: task 非空 → '{task}'")
        task_episodes.setdefault(task, []).append(ep_idx)

        action = first_frame["action"]
        check(action.shape[0] == 6, f"Ep {ep_idx}: action 维度 = 6 (实际: {action.shape[0]})")

        img = first_frame["observation.images.front"]
        check(
            img.shape == torch.Size([3, 480, 640]),
            f"Ep {ep_idx}: 图像 shape = [3, 480, 640] (实际: {list(img.shape)})",
        )
        check(img.max() > 0.01, f"Ep {ep_idx}: 图像非全黑 (max={img.max():.3f})")

        # 首尾帧 task 一致性
        last_task = last_frame.get("task", "")
        check(
            first_frame["task"] == last_task,
            f"Ep {ep_idx}: 首尾帧 task 一致 ('{task}' vs '{last_task}')",
        )

    # 任务分布汇总
    print(f"\n  📋 任务分布:")
    for task_name, ep_list in task_episodes.items():
        print(f"     [{len(ep_list):3d} episodes] {task_name}")

    if len(task_episodes) > 1:
        print(f"  ⚠️  多任务数据集 ({len(task_episodes)} 个任务) — vla_dataset.py 必须使用 data['task'] 而非硬编码")
    else:
        print(f"  🟢 单任务数据集 — 干净无污染")

    # 1.3 动作物理范围
    print(f"\n🏋️ 1.3 动作物理范围检查...")
    all_actions = []
    for ep_idx in range(total_ep):
        ep_meta = ds.meta.episodes[ep_idx]
        from_idx = ep_meta["dataset_from_index"]
        to_idx = ep_meta["dataset_to_index"]
        for idx in range(from_idx, to_idx, 10):
            all_actions.append(ds[idx]["action"])

    all_actions = torch.stack(all_actions)
    for i, name in enumerate(MOTOR_NAMES):
        col = all_actions[:, i]
        lo, hi = PHYSICAL_BOUNDS[name]
        in_range = ((col >= lo) & (col <= hi)).float().mean()
        check(
            in_range > 0.90,
            f"{name}: {in_range*100:.0f}% 在合理范围 [{lo}, {hi}] 内 (min={col.min():.1f}, max={col.max():.1f})",
        )

    # 1.4 跨任务动作分布差异检测（防止所有任务动作雷同）
    if len(task_episodes) > 1:
        print(f"\n🔀 1.4 跨任务动作分布差异检测...")
        task_action_means = {}
        for task_name, ep_list in task_episodes.items():
            samples = []
            for ep_idx in ep_list[:5]:  # 每任务取前5个 episode
                ep_meta = ds.meta.episodes[ep_idx]
                for idx in range(ep_meta["dataset_from_index"], ep_meta["dataset_to_index"], 10):
                    samples.append(ds[idx]["action"])
            task_action_means[task_name] = torch.stack(samples).mean(dim=0)

        tasks_list = list(task_action_means.keys())
        all_distinct = True
        for i in range(len(tasks_list)):
            for j in range(i + 1, len(tasks_list)):
                diff = (task_action_means[tasks_list[i]] - task_action_means[tasks_list[j]]).abs().mean().item()
                if diff < 2.0:
                    all_distinct = False
                    print(f"  ⚠️ '{tasks_list[i]}' vs '{tasks_list[j]}': 平均动作差仅 {diff:.1f}° — 可能太相似")
                else:
                    print(f"  ✅ '{tasks_list[i]}' vs '{tasks_list[j]}': 平均动作差 {diff:.1f}° — 有明显区分")
        if not all_distinct:
            print(f"  ⚠️ 部分任务动作分布雷同，模型可能难以区分！考虑增大任务差异。")

    print(f"\n🎉 Stage 1 全部通过！数据集可以放心使用。")


# ================================================================
# Stage 2: 训练前数据管线
# ================================================================
def stage2_validate_pipeline():
    print("\n" + "=" * 60)
    print("🔬 Stage 2: 训练数据管线全链路验证")
    print("=" * 60)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from transformers import AutoProcessor
    from vla_dataset import SO100_VLADataset

    # 2.1 Processor
    print("\n🧠 2.1 加载 OpenVLA Processor...")
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    vocab_size = processor.tokenizer.vocab_size
    check(vocab_size == 32000, f"vocab_size = 32000 (实际: {vocab_size})")

    # 2.2 归一化可逆性
    print(f"\n🔄 2.2 归一化/Token 映射可逆性验证...")
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    n_test = min(20, len(ds))
    max_error = 0.0
    for idx in range(0, len(ds), len(ds) // n_test)[:n_test]:
        data = ds[idx]
        original_6d = data["action"]

        # Forward（训练路径）
        action_7d = torch.zeros(7, dtype=torch.float32)
        action_7d[:5] = original_6d[:5]
        action_7d[6] = original_6d[5]
        denom = ACTION_MAX - ACTION_MIN
        denom[denom == 0] = 1.0
        normalized = 2.0 * (action_7d - ACTION_MIN) / denom - 1.0
        normalized = torch.clamp(normalized, -1.0, 1.0)
        bins = ((normalized + 1.0) / 2.0 * 254).long()
        tokens = vocab_size - 1 - bins

        # Reverse（推理路径）
        bins_rev = vocab_size - 1 - tokens
        normalized_rev = (bins_rev.float() / 254.0) * 2.0 - 1.0
        normalized_rev = torch.clamp(normalized_rev, -1.0, 1.0)
        action_fleshed = (normalized_rev + 1.0) / 2.0 * denom + ACTION_MIN
        recovered_6d = torch.zeros(6)
        recovered_6d[:5] = action_fleshed[:5]
        recovered_6d[5] = action_fleshed[6]

        error = (original_6d - recovered_6d).abs().max().item()
        max_error = max(max_error, error)

    check(max_error < 1.5, f"归一化可逆性: max误差 = {max_error:.3f}° (阈值 1.5°, 254-bin 量化理论极限约 0.53°)")

    # 2.3 Token 范围
    print(f"\n🎫 2.3 Token ID 范围验证...")
    all_tokens_ok = True
    for idx in range(0, len(ds), len(ds) // n_test)[:n_test]:
        data = ds[idx]
        action_7d = torch.zeros(7)
        action_7d[:5] = data["action"][:5]
        action_7d[6] = data["action"][5]
        denom = ACTION_MAX - ACTION_MIN
        denom[denom == 0] = 1.0
        normalized = 2.0 * (action_7d - ACTION_MIN) / denom - 1.0
        bins = ((torch.clamp(normalized, -1.0, 1.0) + 1.0) / 2.0 * 254).long()
        tokens = vocab_size - 1 - bins
        if not (tokens.min() >= 31745 and tokens.max() <= 31999):
            all_tokens_ok = False
            print(f"  ⚠️ 帧 {idx}: token 越界 [{tokens.min()}, {tokens.max()}]")
            break
    check(all_tokens_ok, "所有 token 在 [31745, 31999] 合法范围内")

    # 2.4 vla_dataset 遍历 + prompt 正确性
    print(f"\n📦 2.4 VLA Dataset 遍历 +  prompt 验证...")
    vla_ds = SO100_VLADataset(REPO_ID, DATASET_ROOT, MODEL_PATH)
    prompts_seen = set()

    # 验证构造的 prompt 里嵌入了正确的 task 文本
    raw_ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    n_samples = min(10, len(vla_ds))
    for i in range(n_samples):
        sample = vla_ds[i]
        check("pixel_values" in sample, f"Sample {i}: pixel_values 存在")
        check("input_ids" in sample, f"Sample {i}: input_ids 存在")
        check("attention_mask" in sample, f"Sample {i}: attention_mask 存在")
        check("labels" in sample, f"Sample {i}: labels 存在")

        # 验证 labels 中恰好有 7 个 action token（其余为 -100）
        action_mask = sample["labels"] != -100
        n_action_tokens = action_mask.sum().item()
        check(n_action_tokens == 7, f"Sample {i}: 7 个 action token (实际: {n_action_tokens})")

        # 验证 action labels token 范围
        action_labels = sample["labels"][action_mask]
        check(
            action_labels.min() >= 31745 and action_labels.max() <= 31999,
            f"Sample {i}: action labels 在 [31745, 31999] 内 (实际: [{action_labels.min()}, {action_labels.max()}])",
        )

        # 验证 pixel_values 的 patch 数 = 6（OpenVLA 将 480×640 切成 6 个 patch）
        check(
            sample["pixel_values"].shape[0] == 6,
            f"Sample {i}: pixel_values patches = 6 (实际: {sample['pixel_values'].shape[0]})",
        )

        # 反向解码 prompt 确认 task 文本正确嵌入
        decoded = vla_ds.processor.tokenizer.decode(sample["input_ids"], skip_special_tokens=True)
        raw_task = raw_ds[i]["task"]
        prompts_seen.add(raw_task)
        check(
            raw_task.lower() in decoded.lower(),
            f"Sample {i}: prompt 包含 task 文本 '{raw_task}'",
        )

    print(f"  📋 验证了 {len(prompts_seen)} 个不同任务的 prompt:")
    for t in sorted(prompts_seen):
        print(f"     - {t}")

    # 2.5 action_mask / attention_mask 一致性
    print(f"\n🔗 2.5 attention_mask 与 labels 对齐检查...")
    for i in range(n_samples):
        sample = vla_ds[i]
        check(
            sample["attention_mask"].sum().item() == len(sample["input_ids"]),
            f"Sample {i}: attention_mask 全 1 (实际 {sample['attention_mask'].sum().item()} / {len(sample['input_ids'])})",
        )
        check(
            sample["input_ids"].shape == sample["labels"].shape,
            f"Sample {i}: input_ids 与 labels 长度一致 ({sample['input_ids'].shape[0]})",
        )
        check(
            sample["input_ids"].shape == sample["attention_mask"].shape,
            f"Sample {i}: input_ids 与 attention_mask 长度一致",
        )

    print(f"\n🎉 Stage 2 全部通过！可以开始训练。")


# ================================================================
# Stage 3: 训练后模型推理
# ================================================================
def stage3_validate_inference():
    print("\n" + "=" * 60)
    print("🔬 Stage 3: 训练后模型推理验证")
    print("=" * 60)

    from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
    from peft import PeftModel
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import torchvision.transforms.functional as TF

    lora_ckpt = _find_latest_checkpoint(USER_CHECKPOINT)
    if lora_ckpt is None:
        print(f"  ❌ 未找到 checkpoint，请确认 {CHECKPOINT_DIR} 下有 checkpoint-* 目录")
        print(f"  如果刚训练完，检查 train_qlora.py 的 output_dir 是否正确。")
        print(f"  云端请用 --checkpoint 直接指定路径")
        sys.exit(1)
    print(f"  📁 使用 checkpoint: {lora_ckpt}")
    check(Path(lora_ckpt).exists(), f"LoRA checkpoint 存在: {lora_ckpt}")

    # 3.1 加载模型
    print("\n🧠 3.1 加载模型...")
    if USE_BF16:
        print("  模式: BF16 (云端训练)")
        base_model = AutoModelForVision2Seq.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        print("  模式: 4-bit 量化 (本地训练)")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForVision2Seq.from_pretrained(
            MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    model = PeftModel.from_pretrained(base_model, lora_ckpt)
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    vocab_size = processor.tokenizer.vocab_size
    model.eval()
    print("  ✅ 模型加载成功")

    # 3.2 按任务分组推理对比
    print(f"\n🎯 3.2 训练集样本推理对比（按任务分组）...")
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)

    # 收集每任务的样本
    task_samples = {}  # task → [(global_idx, gt_6d), ...]
    for ep_idx in range(ds.meta.total_episodes):
        ep_meta = ds.meta.episodes[ep_idx]
        mid = (ep_meta["dataset_from_index"] + ep_meta["dataset_to_index"]) // 2
        data = ds[mid]
        task = data["task"]
        task_samples.setdefault(task, []).append((mid, data["action"].clone()))

    # 每任务最多测 5 帧
    per_task_errors = {}
    total_angle_errors = []
    total_grip_errors = []

    for task, samples in task_samples.items():
        # 均匀取最多 5 个
        step = max(1, len(samples) // 5)
        selected = samples[::step][:5]

        task_angle_errs = []
        task_grip_errs = []
        for global_idx, gt_6d in selected:
            data = ds[global_idx]
            prompt = f"In: What action should the robot take to {task}?\nOut:"
            img_pil = TF.to_pil_image(data["observation.images.front"])

            inputs = processor(text=prompt, images=img_pil, return_tensors="pt").to("cuda")
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs, max_new_tokens=7, do_sample=False, use_cache=True
                )

            action_tokens = generated_ids[0, -7:].cpu()
            bins = vocab_size - 1 - action_tokens
            action_7d = (bins.float() / 254.0) * 2.0 - 1.0
            action_7d = torch.clamp(action_7d, -1.0, 1.0)
            denom = ACTION_MAX - ACTION_MIN
            denom[denom == 0] = 1.0
            action_fleshed = (action_7d + 1.0) / 2.0 * denom + ACTION_MIN
            pred_6d = torch.zeros(6)
            pred_6d[:5] = action_fleshed[:5]
            pred_6d[5] = action_fleshed[6]

            angle_err = (gt_6d[:5] - pred_6d[:5]).abs().mean().item()
            grip_err = (gt_6d[5] - pred_6d[5]).abs().item()
            task_angle_errs.append(angle_err)
            task_grip_errs.append(grip_err)

        avg_angle = sum(task_angle_errs) / len(task_angle_errs)
        avg_grip = sum(task_grip_errs) / len(task_grip_errs)
        per_task_errors[task] = (avg_angle, avg_grip)
        total_angle_errors.extend(task_angle_errs)
        total_grip_errors.extend(task_grip_errs)

    # 打印按任务结果
    print(f"\n  📊 按任务误差:")
    print(f"  {'Task':<50s} {'角度误差':>10s} {'夹爪误差':>10s} {'判定':>8s}")
    print(f"  {'-'*78}")
    all_ok = True
    for task, (ang, grp) in sorted(per_task_errors.items()):
        status = "✅" if ang < 5.0 else ("⚠️" if ang < 15.0 else "❌")
        if ang >= 15.0:
            all_ok = False
        display_task = task[:48] + ".." if len(task) > 50 else task
        print(f"  {display_task:<50s} {ang:>8.2f}° {grp:>8.1f}% {status:>8s}")

    overall_angle = sum(total_angle_errors) / len(total_angle_errors)
    overall_grip = sum(total_grip_errors) / len(total_grip_errors)
    print(f"  {'─'*78}")
    print(f"  {'综合平均':<50s} {overall_angle:>8.2f}° {overall_grip:>8.1f}%")

    # 3.3 物理合理性
    print(f"\n🏋️ 3.3 预测动作物理合理性...")
    preds_ok = True
    for task, samples in task_samples.items():
        mid_idx = samples[len(samples)//2][0]
        data = ds[mid_idx]
        prompt = f"In: What action should the robot take to {task}?\nOut:"
        img_pil = TF.to_pil_image(data["observation.images.front"])
        inputs = processor(text=prompt, images=img_pil, return_tensors="pt").to("cuda")
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs, max_new_tokens=7, do_sample=False, use_cache=True
            )
        action_tokens = generated_ids[0, -7:].cpu()
        bins = vocab_size - 1 - action_tokens
        action_7d = (bins.float() / 254.0) * 2.0 - 1.0
        action_7d = torch.clamp(action_7d, -1.0, 1.0)
        denom = ACTION_MAX - ACTION_MIN
        denom[denom == 0] = 1.0
        pred = (action_7d + 1.0) / 2.0 * denom + ACTION_MIN

        for i, name in enumerate(MOTOR_NAMES):
            val = pred[i].item() if i < 5 else pred[6].item()
            lo, hi = PHYSICAL_BOUNDS[name]
            if val < lo - 10 or val > hi + 10:
                preds_ok = False
                print(f"  ⚠️ [{task}] {name}: 预测值 {val:.1f} 超出物理范围 [{lo}, {hi}]")

    if preds_ok:
        print("  ✅ 所有预测动作在物理合理范围内")

    # 最终判定
    print(f"\n{'='*60}")
    if all_ok and overall_angle < 5.0:
        print(f"🎉 Stage 3 通过！综合角度误差 {overall_angle:.2f}° < 5°")
        print(f"  所有任务均已学会，可以部署到实机。")
    elif overall_angle < 15.0:
        print(f"⚠️  综合角度误差 {overall_angle:.2f}° — 部分任务效果一般")
        if any(e[0] >= 15.0 for e in per_task_errors.values()):
            bad_tasks = [t for t, (a, _) in per_task_errors.items() if a >= 15.0]
            print(f"  以下任务误差较大: {bad_tasks}")
            print(f"  建议: 检查这些任务的 episode 数量是否足够，或追加录制更多数据")
    else:
        print(f"❌ 综合角度误差 {overall_angle:.2f}° — 训练可能失败")
        print(f"  请检查:")
        print(f"  1. Stage 1 & 2 是否全部通过")
        print(f"  2. 训练 loss 是否从 ~2.0+ 降到 ~0.3 以下")
        print(f"  3. checkpoint 步数是否足够 (> 2000 steps)")
        print(f"  4. 查看 checkpoint 目录下的 trainer_state.json 确认最终 loss")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SO-100 VLA 三阶段验证")
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["stage1", "stage2", "stage3", "all"])
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="LoRA checkpoint 路径 (不传则自动搜索 CHECKPOINT_DIR)")
    parser.add_argument("--bf16", action="store_true", default=USE_BF16,
                        help="BF16 模式加载模型 (云端训练)")
    cli = parser.parse_args()

    # Override globals from CLI
    MODEL_PATH = cli.model_path
    DATASET_ROOT = cli.dataset_root
    USER_CHECKPOINT = cli.checkpoint  # None = auto-search; str = use directly
    USE_BF16 = cli.bf16

    stage = cli.stage

    if stage in ("stage1", "all"):
        stage1_validate_dataset()
    if stage in ("stage2", "all"):
        stage2_validate_pipeline()
    if stage in ("stage3", "all"):
        stage3_validate_inference()
