import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
import numpy as np
from torch.utils.data import Dataset
import torchvision.transforms.functional as F

# ==================== OpenCV 软解码补丁 (全平台) ====================
# torchcodec 需要 FFmpeg 系统库，cv2 更可靠，全平台统一使用
import cv2

def cv2_decode_video_frames_patch(*args, **kwargs):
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
            h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            frame = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame).permute(2, 0, 1)
        if not return_uint8: frame_tensor = frame_tensor.float() / 255.0
        frames.append(frame_tensor)
    cap.release()
    return torch.stack(frames)

import lerobot.datasets.video_utils as video_utils
import lerobot.datasets.dataset_reader as dataset_reader
video_utils.decode_video_frames = cv2_decode_video_frames_patch
video_utils.decode_video_frames_torchcodec = cv2_decode_video_frames_patch
dataset_reader.decode_video_frames = cv2_decode_video_frames_patch
# =========================================================================

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from transformers import AutoProcessor

class SO100_VLADataset(Dataset):
    def __init__(self, lerobot_repo_id, lerobot_root, vla_model_path, exclude_episodes=None):
        print(f"📦 正在挂载纯净本地数据池: {lerobot_repo_id}")
        self.dataset = LeRobotDataset(lerobot_repo_id, root=lerobot_root)

        # 构建需排除的帧索引集合
        excluded_frames = set()
        if exclude_episodes:
            for ep_id in exclude_episodes:
                ep_meta = self.dataset.meta.episodes[ep_id]
                for f_idx in range(ep_meta["dataset_from_index"], ep_meta["dataset_to_index"]):
                    excluded_frames.add(f_idx)
            print(f"🚫 已排除 {len(exclude_episodes)} 个 episode，跳过 {len(excluded_frames)} 帧")

        # 构建有效帧映射
        self.valid_indices = [i for i in range(len(self.dataset)) if i not in excluded_frames]
        print(f"📊 有效训练帧数: {len(self.valid_indices)} / {len(self.dataset)}")

        self.frame_to_ep_end = {}
        print("🧮 正在计算时间物理边界防护墙...")
        for ep_id in range(self.dataset.meta.total_episodes):
            if exclude_episodes and ep_id in exclude_episodes:
                continue
            ep_meta = self.dataset.meta.episodes[ep_id]
            from_idx = ep_meta["dataset_from_index"]
            to_idx = ep_meta["dataset_to_index"]
            for f_idx in range(from_idx, to_idx):
                # 边界防护墙指向的是原始全局索引，需要检查是否是排除帧
                self.frame_to_ep_end[f_idx] = to_idx - 1

        print("🧠 正在挂载 OpenVLA 预处理器...")
        self.processor = AutoProcessor.from_pretrained(vla_model_path, trust_remote_code=True)
        self.ACTION_MIN = torch.tensor([-101.17363, -93.84615, -106.49230, -83.38461, -94.20219, 0.0, -5.0])
        self.ACTION_MAX = torch.tensor([84.20660, 89.89011, 106.93186, 116.79121, 112.83956, 0.0, 105.0])

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        data = self.dataset[real_idx]

        # 🎯 从数据集中读取每帧的真实任务指令（修复多任务数据污染）
        current_task = data["task"]
        vla_prompt = f"In: What action should the robot take to {current_task}?\nOut:"
        
        img_tensor = data["observation.images.front"]
        img_pil = F.to_pil_image(img_tensor)
        
        # 前瞻跳帧边界防护
        lookahead_steps = 15
        current_ep_end = self.frame_to_ep_end[real_idx]
        future_idx = min(real_idx + lookahead_steps, current_ep_end)
        future_data = self.dataset[future_idx]
        
        action_6d = future_data["action"].clone().detach()
        
        action_7d = torch.zeros(7, dtype=torch.float32)
        action_7d[:5] = action_6d[:5]   
        action_7d[5] = 0.0              
        action_7d[6] = action_6d[5]     

        # Min-Max 归一化
        denom = self.ACTION_MAX - self.ACTION_MIN
        denom[denom == 0] = 1.0 
        action_normalized = 2.0 * (action_7d - self.ACTION_MIN) / denom - 1.0
        action_normalized = torch.clamp(action_normalized, -1.0, 1.0)

        # Bin 量化 (255 bins, 对齐 OpenVLA n_action_bins=256 → bin_centers=255)
        action_bins = ((action_normalized + 1.0) / 2.0 * 254).long()
        vocab_size = self.processor.tokenizer.vocab_size  
        
        # 🎯 根据探测脚本的结果，在此锁定公式！
        # 如果探测结果提示是【正序】，请将下面这一行换成：action_tokens = (vocab_size - 256) + action_bins
        action_tokens = vocab_size - 1 - action_bins  

        # 🎯 显式使用关键字参数传参，100% 稳健
        inputs = self.processor(text=vla_prompt, images=img_pil, return_tensors="pt")
        prompt_ids = inputs["input_ids"].squeeze(0)
        prompt_attention_mask = inputs["attention_mask"].squeeze(0)
        
        # 构建完整的自回归 input_ids
        full_input_ids = torch.cat([prompt_ids, action_tokens], dim=0)
        
        # 🎯 🔥 核心修复：动态构建完整的 attention_mask，右侧动作槽全补成 1
        action_attention_mask = torch.ones(action_tokens.shape, dtype=torch.long)
        full_attention_mask = torch.cat([prompt_attention_mask, action_attention_mask], dim=0)
        
        # 构建 labels（文本区域为 -100 不计梯度）
        prompt_labels = torch.full(prompt_ids.shape, -100, dtype=torch.long)
        full_labels = torch.cat([prompt_labels, action_tokens], dim=0)
        
        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "input_ids": full_input_ids,
            "attention_mask": full_attention_mask, # 补全缺失的拼图
            "labels": full_labels
        }


class SO100_VLADatasetCached(SO100_VLADataset):
    """Dataset variant that loads precomputed vision backbone features from disk.

    Instead of loading raw images and running them through the processor + vision_backbone,
    this class reads precomputed vision features (output of vision_backbone) from a
    memory-mapped file. The projector (fc1/fc2/fc3) stays trainable.

    Requires precompute_features.py to have been run first.
    """

    def __init__(self, lerobot_repo_id, lerobot_root, vla_model_path,
                 cached_features_dir, exclude_episodes=None):
        # Run the base class __init__ to set up self.dataset, self.valid_indices,
        # self.frame_to_ep_end, self.ACTION_MIN, self.ACTION_MAX
        super().__init__(lerobot_repo_id, lerobot_root, vla_model_path,
                         exclude_episodes=exclude_episodes)

        # Open memory-mapped feature file
        import json as _json
        index_path = os.path.join(cached_features_dir, "index.json")
        with open(index_path, "r") as f:
            self._feat_index = _json.load(f)

        mmap_path = os.path.join(cached_features_dir, self._feat_index["file"])
        storage_dtype = np.float16  # memmap stored as float16
        self._features_mmap = np.memmap(
            mmap_path, dtype=storage_dtype, mode="r",
            shape=(self._feat_index["n_frames"], self._feat_index["n_patches"], self._feat_index["feat_dim"]),
        )
        print(f"Mounted cached features: {mmap_path} "
              f"({self._feat_index['n_frames']} frames, "
              f"{self._feat_index['n_patches']} patches, "
              f"{self._feat_index['feat_dim']} dims)")

        # We only need the tokenizer, not the full processor
        self.tokenizer = self.processor.tokenizer
        self.pad_token_id = self.tokenizer.pad_token_id or 0

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        data = self.dataset[real_idx]

        # Task prompt (same as base class)
        current_task = data["task"]
        vla_prompt = f"In: What action should the robot take to {current_task}?\nOut:"

        # Lookahead action target (same as base class)
        lookahead_steps = 15
        current_ep_end = self.frame_to_ep_end[real_idx]
        future_idx = min(real_idx + lookahead_steps, current_ep_end)
        future_data = self.dataset[future_idx]

        action_6d = future_data["action"].clone().detach()
        action_7d = torch.zeros(7, dtype=torch.float32)
        action_7d[:5] = action_6d[:5]
        action_7d[5] = 0.0
        action_7d[6] = action_6d[5]

        # Min-Max normalize and discretize (same as base class)
        denom = self.ACTION_MAX - self.ACTION_MIN
        denom[denom == 0] = 1.0
        action_normalized = 2.0 * (action_7d - self.ACTION_MIN) / denom - 1.0
        action_normalized = torch.clamp(action_normalized, -1.0, 1.0)
        action_bins = ((action_normalized + 1.0) / 2.0 * 254).long()
        vocab_size = self.processor.tokenizer.vocab_size
        action_tokens = vocab_size - 1 - action_bins

        # Text tokenization (no image — use tokenizer directly)
        text_inputs = self.tokenizer(vla_prompt, return_tensors="pt")
        prompt_ids = text_inputs["input_ids"].squeeze(0)
        prompt_attention_mask = text_inputs["attention_mask"].squeeze(0)

        # Build full input_ids, attention_mask, labels
        full_input_ids = torch.cat([prompt_ids, action_tokens], dim=0)
        action_attention_mask = torch.ones(action_tokens.shape, dtype=torch.long)
        full_attention_mask = torch.cat([prompt_attention_mask, action_attention_mask], dim=0)
        prompt_labels = torch.full(prompt_ids.shape, -100, dtype=torch.long)
        full_labels = torch.cat([prompt_labels, action_tokens], dim=0)

        # Load precomputed vision feature (NOT pixel_values)
        # Stored as fp16 in memmap; convert to bf16 for model dtype compatibility
        vision_features = torch.from_numpy(
            self._features_mmap[real_idx].copy()
        ).to(torch.bfloat16)

        return {
            "pixel_values": vision_features,  # hijack: contains vision backbone output, not pixels
            "input_ids": full_input_ids,
            "attention_mask": full_attention_mask,
            "labels": full_labels,
        }