"""
Offline batch precomputation of fused vision backbone features (DINOv2 + SigLIP).
Saves all dataset frames through the frozen vision encoder → memory-mapped file.
One-time cost (~20 min on 5090), then training skips vision encoder entirely.

Usage:
  python precompute_features.py --model_path ./openvla-7b \
      --dataset_root ./my_dataset_v2 \
      --output_dir ./cached_vision_features
"""

import os
os.environ["WANDB_DISABLED"] = "true"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import sys

# Block broken wandb residue that crashes importlib.util.find_spec.
# Py3.12 meta_path finders can hit a corrupted namespace package for "wandb"
# and raise ValueError before checking sys.modules. Patch find_spec directly.
import importlib.util as _iu
_iu_find_spec = _iu.find_spec
def _safe_find_spec(name, package=None):
    try:
        return _iu_find_spec(name, package)
    except (ValueError, ModuleNotFoundError):
        return None
_iu.find_spec = _safe_find_spec

import json
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torchvision.transforms.functional as TVF

# ==================== cv2 monkeypatch (same as vla_dataset.py) ====================
import cv2

def _cv2_decode_frames(*args, **kwargs):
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

import lerobot.datasets.video_utils as video_utils
import lerobot.datasets.dataset_reader as dataset_reader
video_utils.decode_video_frames = _cv2_decode_frames
video_utils.decode_video_frames_torchcodec = _cv2_decode_frames
dataset_reader.decode_video_frames = _cv2_decode_frames
# ================================================================================

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader
from transformers import AutoModelForVision2Seq


def main():
    parser = argparse.ArgumentParser(description="Precompute vision backbone features for all frames")
    parser.add_argument("--model_path", type=str, default="./openvla-7b")
    parser.add_argument("--repo_id", type=str, default="Shhawn/so100_vla_v2")
    parser.add_argument("--dataset_root", type=str, default="./my_dataset_v2")
    parser.add_argument("--output_dir", type=str, default="./cached_vision_features")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Number of frames per GPU forward pass")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers for parallel video decoding")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "bfloat16"],
                        help="Storage dtype (float16 = 2 bytes/element, recommended)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model first (its from_pretrained handles local paths correctly)
    print("Loading vision backbone...")
    model = AutoModelForVision2Seq.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()
    vision_backbone = model.vision_backbone

    # Load image processor by reading preprocessor_config.json directly
    # (bypass AutoProcessor hub validation which is broken in transformers 4.45 + hub 0.36)
    print("Loading image processor...")
    sys.path.insert(0, args.model_path)
    import json as _json
    pp_config_path = os.path.join(args.model_path, "preprocessor_config.json")
    with open(pp_config_path, "r") as f:
        pp_cfg = _json.load(f)

    from processing_prismatic import PrismaticImageProcessor
    image_processor = PrismaticImageProcessor(**pp_cfg)

    # Load dataset
    print("Loading dataset...")
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root)
    n_frames = len(dataset)

    # Probe feature shape with a single sample
    print("Probing feature shape...")
    sample_data = dataset[0]
    sample_img = TVF.to_pil_image(sample_data["observation.images.front"])
    sample_pv = image_processor([sample_img], return_tensors="pt")["pixel_values"]
    sample_pv = sample_pv.to(model.device, dtype=torch.bfloat16)
    with torch.no_grad():
        sample_feat = vision_backbone(sample_pv)
    n_patches = sample_feat.shape[1]
    feat_dim = sample_feat.shape[2]
    del sample_feat, sample_pv

    bytes_per_elem = 2 if args.dtype == "float16" else 2  # both fp16 and bf16 = 2 bytes
    file_size_gb = n_frames * n_patches * feat_dim * bytes_per_elem / 1024**3
    print(f"Frames: {n_frames}")
    print(f"Feature shape per frame: ({n_patches}, {feat_dim})")
    print(f"Output file size: {file_size_gb:.1f} GB ({args.dtype})")

    # Create memory-mapped file
    mmap_path = os.path.join(args.output_dir, "vision_features.dat")
    storage_dtype = np.float16  # memmap uses numpy dtypes
    features_mmap = np.memmap(
        mmap_path, dtype=storage_dtype, mode="w+",
        shape=(n_frames, n_patches, feat_dim),
    )

    # Compute features in batches using DataLoader for parallel video decoding
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    def collate_frames(batch):
        """Extract frame indices and image tensors from LeRobot items."""
        indices = []
        images = []
        for item in batch:
            indices.append(item["index"])
            img_tensor = item["observation.images.front"]
            images.append(img_tensor)
        return indices, images

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_frames,
        pin_memory=True, prefetch_factor=2,
    )

    n_batches = (n_frames + args.batch_size - 1) // args.batch_size
    print(f"\nPrecomputing features → {mmap_path}")
    print(f"Workers: {args.num_workers} | Batch: {args.batch_size} | "
          f"{n_batches} batches, {n_frames} frames")

    for batch_idx, (indices, images) in enumerate(tqdm(loader, desc="Vision features", unit="batch")):
        # Convert tensors to PIL (needed by image_processor)
        pil_images = [TVF.to_pil_image(t) for t in images]

        # Image processor forward (resize, normalize, stack for fused backbone)
        pixel_values = image_processor(pil_images, return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.to(device=model.device, dtype=torch.bfloat16)

        # Vision backbone forward
        with torch.no_grad():
            features = vision_backbone(pixel_values)

        # Save to memmap (batches are contiguous with shuffle=False)
        start = indices[0]
        end = indices[-1] + 1
        features_mmap[start:end] = features.cpu().to(torch_dtype).numpy()

        # Flush every 50 batches for crash safety
        if (batch_idx + 1) % 50 == 0:
            features_mmap.flush()

    features_mmap.flush()
    print("Features written to disk.")

    # Save metadata
    index = {
        "n_frames": n_frames,
        "n_patches": n_patches,
        "feat_dim": feat_dim,
        "dtype": args.dtype,
        "file": "vision_features.dat",
        "dataset_repo": args.repo_id,
    }
    index_path = os.path.join(args.output_dir, "index.json")
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    print(f"\nDone! Index: {index_path}")
    print(f"To train with cached features, use:")
    print(f"  python train_qlora_cloud.py --use_cached_features --cached_features_dir {args.output_dir}")


if __name__ == "__main__":
    main()
