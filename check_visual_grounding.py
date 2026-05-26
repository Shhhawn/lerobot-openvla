"""
视觉-语言接地检查：验证模型是否在用"眼睛"和"耳朵"

核心思路：
  - 同一张图，不同指令 → 动作必须不同 (语言接地)
  - 不同图，同一指令 → 动作必须不同 (视觉接地)
  - 如果以上任一失败 → 常量坍塌，训练方向有问题

用法:
  # 云端 quick_test 500 步后立即检查
  python check_visual_grounding.py \
      --model_path /root/models/openvla-7b \
      --checkpoint ./vla_so100_checkpoints/checkpoint-500 \
      --dataset_root /root/lerobot/my_dataset_v2

  # 本地检查训练好的模型
  python check_visual_grounding.py \
      --model_path D:/Project/models/openvla-7b \
      --checkpoint D:/Project/lerobot/vla_so100_checkpoints/checkpoint-7224 \
      --dataset_root D:/Project/lerobot/my_dataset_v2
"""

import os
import argparse
import torch
import numpy as np

# ==================== OpenCV 软解码补丁 (全平台) ====================
import cv2
def cv2_decode_patch(*args, **kwargs):
    video_path = args[0] if len(args) > 0 else kwargs.get("video_path")
    timestamps = args[1] if len(args) > 1 else kwargs.get("timestamps")
    return_uint8 = kwargs.get("return_uint8", False)
    if not return_uint8 and len(args) >= 5: return_uint8 = args[4]
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    ts_list = timestamps.tolist() if torch.is_tensor(timestamps) else timestamps
    for ts in ts_list:
        frame_idx = int(ts * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame).permute(2, 0, 1)
        if not return_uint8: frame_tensor = frame_tensor.float() / 255.0
        frames.append(frame_tensor)
    cap.release()
    return torch.stack(frames)
import lerobot.datasets.video_utils as video_utils
import lerobot.datasets.dataset_reader as dataset_reader
video_utils.decode_video_frames = cv2_decode_patch
video_utils.decode_video_frames_torchcodec = cv2_decode_patch
dataset_reader.decode_video_frames = cv2_decode_patch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel
from PIL import Image
import torchvision.transforms.functional as F

# ==================== 校准数据 (与 vla_dataset.py / vla_deploy.py 一致) ====================
ACTION_MIN = torch.tensor([-101.17363, -93.84615, -106.49230, -83.38461, -94.20219, 0.0, -5.0])
ACTION_MAX = torch.tensor([84.20660, 89.89011, 106.93186, 116.79121, 112.83956, 0.0, 105.0])
MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "padding", "gripper"]


def load_model(model_path, checkpoint_path):
    """加载 BF16 基座 + LoRA adapter"""
    print(f"Loading base model: {model_path}")
    base_model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    print(f"Loading LoRA checkpoint: {checkpoint_path}")
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return model, processor


def decode_action(action_tokens, vocab_size):
    """将模型输出的 7 个离散 token 解码为 6D 物理角度向量"""
    action_bins = vocab_size - 1 - action_tokens
    action_7d = (action_bins.float() / 254.0) * 2.0 - 1.0
    action_7d = torch.clamp(action_7d, -1.0, 1.0)
    denom = ACTION_MAX - ACTION_MIN
    denom[denom == 0] = 1.0
    action_7d = (action_7d + 1.0) / 2.0 * denom + ACTION_MIN
    # 7D → 6D
    action_6d = torch.zeros(6, dtype=torch.float32)
    action_6d[:5] = action_7d[:5]
    action_6d[5] = action_7d[6]
    return action_6d


def run_inference(model, processor, image_pil, prompt, vocab_size):
    """单次自回归推理，返回 6D 物理角度"""
    inputs = processor(text=prompt, images=image_pil, return_tensors="pt").to(model.device)
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=7,
            do_sample=False,
            use_cache=True,
        )

    action_tokens = generated_ids[0, -7:].cpu()
    return decode_action(action_tokens, vocab_size)


def sample_test_images(dataset, tasks, images_per_task=3):
    """
    为每个任务采样图像:
    - 从该任务的 episode 中均匀取首/中/末帧
    - 返回 [(task_name, pil_image, frame_info), ...]
    """
    task_to_eps = {}
    for ep_idx in range(dataset.meta.total_episodes):
        ep_meta = dataset.meta.episodes[ep_idx]
        from_idx = ep_meta["dataset_from_index"]
        task = dataset[from_idx]["task"]
        if task not in task_to_eps:
            task_to_eps[task] = []
        task_to_eps[task].append((ep_idx, from_idx, ep_meta["dataset_to_index"]))

    samples = []
    for task_name in tasks:
        if task_name not in task_to_eps:
            print(f"  WARNING: task '{task_name}' not found in dataset, using any available")
            eps = task_to_eps.get(list(task_to_eps.keys())[0], [])
        else:
            eps = task_to_eps[task_name]

        # 取第一个匹配 episode 的首/中/末帧
        ep_idx, f0, ft = eps[0]
        positions = [f0, (f0 + ft) // 2, ft - 1]
        labels = ["early", "mid", "late"]

        for pos, label in zip(positions, labels):
            data = dataset[pos]
            img_tensor = data["observation.images.front"]
            img_pil = F.to_pil_image(img_tensor)
            actual_task = data["task"]
            samples.append((actual_task, label, img_pil))

    return samples


def main():
    parser = argparse.ArgumentParser(description="Visual-Language Grounding Check")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset_root", type=str, default="/root/lerobot/my_dataset_v2")
    parser.add_argument("--repo_id", type=str, default="Shhawn/so100_vla_v2")
    parser.add_argument("--samples_per_task", type=int, default=3)
    args = parser.parse_args()

    # 1. 加载模型
    model, processor = load_model(args.model_path, args.checkpoint)
    vocab_size = processor.tokenizer.vocab_size

    # 2. 加载数据集, 采样图像
    print(f"\nLoading dataset: {args.repo_id}")
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)

    tasks = list(dict.fromkeys(  # 保持插入顺序, 去重
        [ds[ds.meta.episodes[ep_idx]["dataset_from_index"]]["task"]
         for ep_idx in range(ds.meta.total_episodes)]
    ))
    print(f"Detected tasks: {tasks}")

    samples = sample_test_images(ds, tasks, args.samples_per_task)
    print(f"Sampled {len(samples)} images for testing\n")

    # 3. 对每个样本, 用所有 task prompt 分别推理
    print("=" * 80)
    print("  VISUAL-LANGUAGE GROUNDING CHECK")
    print("=" * 80)

    # 存储所有结果: results[(task, label)] = {prompt: action_6d}
    results = {}
    for task_name, label, img_pil in samples:
        key = (task_name, label)
        results[key] = {}
        for prompt_task in tasks:
            prompt = f"In: What action should the robot take to {prompt_task}?\nOut:"
            action = run_inference(model, processor, img_pil, prompt, vocab_size)
            results[key][prompt_task] = action

    # 4. 分析
    # --- Test A: 语言接地 (同一张图, 不同指令 → 动作必须不同) ---
    print("\n" + "-" * 60)
    print("TEST A: Language Grounding (same image, different prompts)")
    print("  同一张图切换指令, 相邻关节平均偏差应 > 3°")
    print("-" * 60)

    lang_diffs = []
    for key, prompt_actions in results.items():
        task_names = list(prompt_actions.keys())
        for i in range(len(task_names)):
            for j in range(i + 1, len(task_names)):
                diff = (prompt_actions[task_names[i]] - prompt_actions[task_names[j]]).abs().mean().item()
                lang_diffs.append(diff)

    avg_lang_diff = np.mean(lang_diffs)
    lang_pass = avg_lang_diff > 3.0
    status = "PASS" if lang_pass else "FAIL - model ignoring language!"
    print(f"  Average cross-prompt joint diff: {avg_lang_diff:.2f} deg  [{status}]")

    # 详细展示一个样本
    sample_key = list(results.keys())[0]
    print(f"\n  Example ({sample_key[0]}, {sample_key[1]} frame):")
    for prompt_task, action in results[sample_key].items():
        parts = [f"{name}={action[i].item():.1f}" for i, name in enumerate(MOTOR_NAMES[:5])]
        parts.append(f"gripper={action[5].item():.1f}")
        print(f"    Prompt '{prompt_task}':")
        print(f"      {', '.join(parts)}")

    # --- Test B: 视觉接地 (同一指令, 不同图 → 动作必须不同) ---
    print("\n" + "-" * 60)
    print("TEST B: Visual Grounding (same prompt, different images)")
    print("  同一指令不同图像, 相邻关节平均偏差应 > 2°")
    print("-" * 60)

    vis_diffs_by_task = {}
    for prompt_task in tasks:
        actions_for_task = []
        for key, prompt_actions in results.items():
            actions_for_task.append(prompt_actions[prompt_task])

        diffs = []
        for i in range(len(actions_for_task)):
            for j in range(i + 1, len(actions_for_task)):
                diff = (actions_for_task[i] - actions_for_task[j]).abs().mean().item()
                diffs.append(diff)

        avg_diff = np.mean(diffs) if diffs else 0.0
        vis_diffs_by_task[prompt_task] = avg_diff
        vis_pass = avg_diff > 2.0
        status = "PASS" if vis_pass else "FAIL - model not using vision!"
        print(f"  Task '{prompt_task}': avg cross-image diff = {avg_diff:.2f} deg  [{status}]")

    all_vis_pass = all(d > 2.0 for d in vis_diffs_by_task.values())

    # --- Test C: 常量坍塌检测 ---
    print("\n" + "-" * 60)
    print("TEST C: Constant Collapse Check")
    print("  所有输出是否陷入单一固定值?")
    print("-" * 60)

    all_actions = []
    for key, prompt_actions in results.items():
        for prompt_task, action in prompt_actions.items():
            all_actions.append(action)

    all_actions = torch.stack(all_actions)
    joint_std = all_actions.std(dim=0)  # 每个关节的标准差
    print(f"  Joint-wise std across all samples:")
    collapse_detected = False
    for i, name in enumerate(MOTOR_NAMES[:5]):
        std_val = joint_std[i].item()
        flag = "CONSTANT!" if std_val < 0.5 else "OK"
        if std_val < 0.5:
            collapse_detected = True
        print(f"    {name}: std={std_val:.2f} deg  [{flag}]")
    gripper_std = joint_std[5].item()  # gripper is index 5 in 6D
    gflag = "CONSTANT!" if gripper_std < 0.3 else "OK"
    if gripper_std < 0.3:
        collapse_detected = True
    print(f"    gripper: std={gripper_std:.2f} deg  [{gflag}]")

    # --- 综合判定 ---
    print("\n" + "=" * 80)
    print("  VERDICT")
    print("=" * 80)

    all_pass = lang_pass and all_vis_pass and not collapse_detected
    if all_pass:
        print("  ALL CHECKS PASSED - Model is visually and linguistically grounded.")
        print("  Proceed to full training.")
    else:
        print("  ISSUES DETECTED:")
        if not lang_pass:
            print("    - Language grounding FAILED: same image different prompts → same action")
        if not all_vis_pass:
            print("    - Visual grounding FAILED: different images same prompt → same action")
            for t, d in vis_diffs_by_task.items():
                if d <= 2.0:
                    print(f"        Task '{t}': cross-image diff = {d:.2f} deg")
        if collapse_detected:
            print("    - Constant collapse: model outputs nearly fixed values regardless of input")
        print("\n  DO NOT proceed to full training until these are resolved.")
        print("  Possible causes:")
        print("    1. Dataset too small or biased (e.g., all images look similar)")
        print("    2. Learning rate too high (model collapsed to a local minimum)")
        print("    3. LoRA rank too low (r=64 should be fine, but try r=128)")
        print("    4. Need more epochs / steps")
        print("    5. Vision encoder not being trained (check target_modules includes fc1/fc2/fc3)")

    print("=" * 80)


if __name__ == "__main__":
    main()
