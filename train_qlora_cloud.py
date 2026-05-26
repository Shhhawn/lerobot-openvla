"""
OpenVLA QLoRA 云端训练脚本 (RTX 5090 32GB 优化版)

与本地 train_qlora.py 的核心区别:
  1. 无 4-bit 量化 — 32GB 显存足够跑全精度 BF16，训练质量更高
  2. 关闭 gradient_checkpointing — 显存充裕，省下 20% 重计算开销
  3. 大 batch — per_device=8, grad_accum=2 (有效 batch=16, 本地=8)
  4. DataLoader 多进程 — num_workers=4, 不饿着 GPU
  5. SDPA 注意力 — PyTorch 原生加速, 无需额外装 flash-attn
  6. --quick_test 模式 — 500 步快速验证方向正确性

用法:
  # 快速验证 (30-60 分钟)
  python train_qlora_cloud.py --quick_test

  # 完整训练 (3-4 小时)
  python train_qlora_cloud.py

  # 完整训练 + torch.compile 加速
  python train_qlora_cloud.py --compile
"""

import os
os.environ["WANDB_DISABLED"] = "true"  # 禁用 wandb, 避免 protobuf 版本冲突

import sys
import argparse
import torch
import numpy as np
from transformers import AutoModelForVision2Seq, AutoProcessor, TrainingArguments, Trainer, TrainerCallback
from peft import LoraConfig, get_peft_model
from vla_dataset import SO100_VLADataset, SO100_VLADatasetCached


class SanityCheckCallback(TrainerCallback):
    def __init__(self, trainer_ref):
        self.trainer = trainer_ref
        self.loss_history = []
        self.first_batch_checked = False

    def on_train_begin(self, args, state, control, **kwargs):
        print("\n" + "=" * 50)
        print("Preflight check: first batch forward pass...")
        print("=" * 50)
        model = kwargs.get("model", self.trainer.model)
        model.eval()
        try:
            batch = next(iter(self.trainer.get_train_dataloader()))
            batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss.item()
            ok = not np.isnan(loss) and not np.isinf(loss) and loss < 25.0
            if ok:
                print(f"  OK forward pass, loss = {loss:.4f}")
                print(f"  batch keys: {list(batch.keys())}")
                print(f"  input_ids shape: {batch['input_ids'].shape}")
                print(f"  action tokens in labels: {(batch['labels'] != -100).sum().item()}")
            else:
                print(f"  FAILED! loss = {loss}")
                raise RuntimeError(f"Preflight check failed: loss={loss}")
        except Exception as e:
            print(f"  CRASHED: {e}")
            raise
        finally:
            model.train()
        self.first_batch_checked = True
        print("=" * 50 + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.loss_history.append(logs["loss"])
            n = len(self.loss_history)

            if n % 50 == 0 and n >= 50:
                recent = self.loss_history[-50:]
                early = self.loss_history[:50]
                trend = np.mean(recent) - np.mean(early)
                print(f"  Step {state.global_step}: loss={logs['loss']:.4f} | "
                      f"recent_50_avg={np.mean(recent):.3f} | "
                      f"trend={'DOWN' if trend < -0.05 else 'FLAT' if abs(trend) < 0.05 else 'UP(!)'}")

            if logs["loss"] > 5.0 and n > 10:
                print(f"  WARNING Step {state.global_step}: loss={logs['loss']:.2f} high! "
                      f"If sustained >2.0 beyond 200 steps, consider interrupting.")

            if n == 200 and np.mean(self.loss_history[-50:]) > np.mean(self.loss_history[:50]) * 0.9:
                print(f"  WARNING 200 steps, no significant loss drop "
                      f"(early={np.mean(self.loss_history[:50]):.3f}, recent={np.mean(self.loss_history[-50:]):.3f})")

    def on_save(self, args, state, control, **kwargs):
        print(f"  Checkpoint saved @ step {state.global_step}")


def train(args):
    MODEL_PATH = args.model_path
    REPO_ID = args.repo_id
    DATASET_ROOT = args.dataset_root

    # ==================== 1. 加载模型 (无量化, BF16) ====================
    attn_impl = args.attn if args.attn else ("flash_attention_2" if args.flash_attn else "sdpa")
    print(f"Loading OpenVLA-7b in BF16 (attn={attn_impl})...")

    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=attn_impl,
    )

    # 5090 32GB 显存充裕, 关闭 gradient checkpointing 换取 20% 加速
    # (如果需要更大 batch, 可以重新开启)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing: ON (lower VRAM, slower)")
    else:
        print("Gradient checkpointing: OFF (higher VRAM, faster)")

    if args.compile:
        print("Enabling torch.compile (may take a few minutes on first run)...")
        model = torch.compile(model, mode="reduce-overhead")

    # ==================== 2. LoRA 配置 ====================
    print("Attaching LoRA adapters (r=64)...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "v_proj", "k_proj", "output_proj",
            "fc1", "fc2", "fc3",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ==================== 2b. 可选：替换 vision_backbone 为缓存特征直通 ====================
    if args.use_cached_features:
        import types
        def _identity_vision(self, pixel_values):
            return pixel_values
        model.vision_backbone.forward = types.MethodType(_identity_vision, model.vision_backbone)
        print("Vision backbone: REPLACED with identity (using precomputed cached features)")

    # ==================== 3. 数据集 ====================
    DatasetCls = SO100_VLADatasetCached if args.use_cached_features else SO100_VLADataset
    dataset_kwargs = dict(lerobot_repo_id=REPO_ID, lerobot_root=DATASET_ROOT,
                          vla_model_path=MODEL_PATH)
    if args.use_cached_features:
        dataset_kwargs["cached_features_dir"] = args.cached_features_dir

    # 训练时排除 bad episodes + held-out validation episodes
    train_exclude = list(args.exclude_episodes) if args.exclude_episodes else []
    if args.val_episodes:
        train_exclude.extend(args.val_episodes)
    train_dataset = DatasetCls(
        **dataset_kwargs,
        exclude_episodes=train_exclude if train_exclude else None,
    )

    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    pad_token_id = processor.tokenizer.pad_token_id or 0

    def collate_fn(batch):
        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids_list, attention_mask_list, labels_list, pixel_values_list = [], [], [], []
        for item in batch:
            pad_len = max_len - item["input_ids"].shape[0]
            input_ids_list.append(torch.nn.functional.pad(item["input_ids"], (0, pad_len), value=pad_token_id))
            attention_mask_list.append(torch.nn.functional.pad(item["attention_mask"], (0, pad_len), value=0))
            labels_list.append(torch.nn.functional.pad(item["labels"], (0, pad_len), value=-100))
            pixel_values_list.append(item["pixel_values"])
        return {
            "pixel_values": torch.stack(pixel_values_list),
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "labels": torch.stack(labels_list),
        }

    # ==================== 4. 验证集 (可选, 用于追踪最优 checkpoint) ====================
    eval_dataset = None
    if args.val_episodes:
        print(f"Holding out {len(args.val_episodes)} episode(s) for validation: {args.val_episodes}")
        eval_dataset = DatasetCls(
            **dataset_kwargs,
            exclude_episodes=None,
        )
        # 让 eval_dataset 只包含被 held-out 的 episode 的帧
        val_frames = set()
        for ep_id in args.val_episodes:
            ep_meta = eval_dataset.dataset.meta.episodes[ep_id]
            for f_idx in range(ep_meta["dataset_from_index"], ep_meta["dataset_to_index"]):
                val_frames.add(f_idx)
        eval_dataset.valid_indices = sorted(val_frames)
        # 重建 frame_to_ep_end (只含 val episodes)
        eval_dataset.frame_to_ep_end = {}
        for ep_id in args.val_episodes:
            ep_meta = eval_dataset.dataset.meta.episodes[ep_id]
            to_idx = ep_meta["dataset_to_index"]
            for f_idx in range(ep_meta["dataset_from_index"], to_idx):
                eval_dataset.frame_to_ep_end[f_idx] = to_idx - 1
        print(f"  Validation frames: {len(eval_dataset)}")

    # ==================== 5. 训练参数 ====================
    if args.quick_test:
        print("\n" + "=" * 60)
        print("  QUICK TEST MODE: 500 steps for direction validation")
        print("=" * 60 + "\n")
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            max_steps=500,
            bf16=True,
            save_strategy="steps",
            save_steps=500,
            save_total_limit=2,
            logging_steps=5,
            weight_decay=0.0,
            warmup_ratio=0.03,
            logging_nan_inf_filter=True,
            remove_unused_columns=False,
            dataloader_num_workers=args.num_workers,
            optim="adamw_8bit",
            report_to="none",
        )
    else:
        print("\n" + "=" * 60)
        print("  FULL TRAINING MODE")
        print("=" * 60 + "\n")
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            bf16=True,
            save_strategy="steps",
            save_steps=500,
            save_total_limit=5,
            logging_steps=10,
            eval_strategy="steps" if eval_dataset else "no",
            eval_steps=500 if eval_dataset else None,
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_loss" if eval_dataset else None,
            greater_is_better=False,
            weight_decay=0.0,
            warmup_ratio=0.03,
            logging_nan_inf_filter=True,
            remove_unused_columns=False,
            dataloader_num_workers=args.num_workers,
            optim="adamw_8bit",
            report_to="none",
        )

    effective_batch = args.batch_size * args.grad_accum
    total_steps_est = (len(train_dataset) // effective_batch) * args.epochs
    print(f"Batch: {args.batch_size} x {args.grad_accum} = {effective_batch} effective")
    print(f"Workers: {args.num_workers}")
    print(f"Estimated steps/epoch: ~{len(train_dataset) // effective_batch}")
    print(f"Estimated total steps: ~{total_steps_est}")

    # ==================== 6. 断点续训 ====================
    resume_from = None
    if args.resume:
        import glob
        ckpt_dirs = sorted(glob.glob(os.path.join(args.output_dir, "checkpoint-*")))
        if ckpt_dirs:
            resume_from = ckpt_dirs[-1]
            print(f"Resuming from checkpoint: {resume_from}")
        else:
            print("No existing checkpoint found, starting from scratch.")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
    )
    trainer.add_callback(SanityCheckCallback(trainer))

    print("\nStarting training...")
    trainer.train(resume_from_checkpoint=resume_from)

    if args.quick_test:
        print(f"\nQuick test done! Checkpoint saved to: {args.output_dir}")
        print("Next: run validate_all.py stage3 on this checkpoint.")
        print("If stage3 errors < 5° and loss consistently dropped, start full training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenVLA QLoRA Cloud Training (5090 32GB)")
    parser.add_argument("--model_path", type=str, default="/root/models/openvla-7b")
    parser.add_argument("--repo_id", type=str, default="Shhawn/so100_vla_v2")
    parser.add_argument("--dataset_root", type=str, default="/root/lerobot/my_dataset_v2")
    parser.add_argument("--output_dir", type=str, default="./vla_so100_checkpoints")
    parser.add_argument("--quick_test", action="store_true",
                        help="500-step validation run to verify pipeline (30-60 min)")
    parser.add_argument("--compile", action="store_true",
                        help="Enable torch.compile (10-20%% speedup, experimental)")
    parser.add_argument("--flash_attn", action="store_true",
                        help="Use flash_attention_2 (requires pip install flash-attn)")
    parser.add_argument("--attn", type=str, default=None,
                        help="Attention implementation override (sdpa, flash_attention_2, eager)")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Enable gradient checkpointing (save VRAM, lose speed)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--exclude_episodes", type=int, nargs="*", default=None,
                        help="Episode indices to exclude from training")
    parser.add_argument("--val_episodes", type=int, nargs="*", default=None,
                        help="Episode indices to hold out for validation (track best model)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest checkpoint in output_dir")
    parser.add_argument("--use_cached_features", action="store_true",
                        help="Use precomputed vision backbone features (run precompute_features.py first)")
    parser.add_argument("--cached_features_dir", type=str, default="./cached_vision_features",
                        help="Directory containing cached vision features")
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0
    print(f"GPU: {gpu_name} ({vram_gb:.0f}GB VRAM)")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")

    train(args)
