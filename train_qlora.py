import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
import numpy as np
from transformers import AutoModelForVision2Seq, TrainingArguments, Trainer, TrainerCallback
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
from vla_dataset import SO100_VLADataset


class SanityCheckCallback(TrainerCallback):
    """训练前验证 + 训练中异常检测"""

    def __init__(self, trainer_ref):
        self.trainer = trainer_ref
        self.loss_history = []
        self.first_batch_checked = False

    def on_train_begin(self, args, state, control, **kwargs):
        print("\n" + "=" * 50)
        print("🩺 训练前首 batch 管线检查...")
        print("=" * 50)
        model = kwargs.get("model", self.trainer.model)
        model.eval()
        try:
            batch = next(iter(self.trainer.get_train_dataloader()))
            batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss.item()
            check_ok = not np.isnan(loss) and not np.isinf(loss) and loss < 25.0
            if check_ok:
                print(f"  ✅ 首 batch 前向传播成功, loss = {loss:.4f}")
                print(f"  📊 batch keys: {list(batch.keys())}")
                print(f"  📊 input_ids shape: {batch['input_ids'].shape}")
                print(f"  📊 labels 中 action token 数: {(batch['labels'] != -100).sum().item()}")
            else:
                print(f"  ❌ 首 batch 异常! loss = {loss}")
                print(f"  请检查: 1) dataset 数据格式 2) MODEL_PATH 正确 3) 版本兼容")
                raise RuntimeError(f"训练前检查失败: loss={loss}")
        except Exception as e:
            print(f"  ❌ 首 batch 检查崩溃: {e}")
            raise
        finally:
            model.train()
        self.first_batch_checked = True
        print("=" * 50 + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.loss_history.append(logs["loss"])
            n = len(self.loss_history)

            # 每 50 步输出趋势
            if n % 50 == 0 and n >= 50:
                recent = self.loss_history[-50:]
                early = self.loss_history[:50]
                trend = np.mean(recent) - np.mean(early)
                print(f"  📈 Step {state.global_step}: loss={logs['loss']:.4f} | "
                      f"近50步均值={np.mean(recent):.3f} | 趋势={'↓下降' if trend < -0.05 else '→平稳' if abs(trend) < 0.05 else '↑上升(异常!)'}")

            # 检测 loss 爆炸
            if logs["loss"] > 5.0 and n > 10:
                print(f"  ⚠️  Step {state.global_step}: loss={logs['loss']:.2f} 偏高! "
                      f"如果持续 > 2.0 超过 200 步，建议中断检查。")

            # 检测 loss 不降
            if n == 200 and np.mean(self.loss_history[-50:]) > np.mean(self.loss_history[:50]) * 0.9:
                print(f"  ⚠️  200 步后 loss 未显著下降 (初期={np.mean(self.loss_history[:50]):.3f}, "
                      f"近期={np.mean(self.loss_history[-50:]):.3f})")

    def on_save(self, args, state, control, **kwargs):
        print(f"  💾 Checkpoint 已保存 @ step {state.global_step}")


def train():
    MODEL_PATH = "D:/Project/models/openvla-7b"
    REPO_ID = "Shhawn/so100_vla_v2"
    DATASET_ROOT = "D:/Project/lerobot/my_dataset_v2"

    print("💎 正在配置 4-bit 量化压缩策略...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("🧠 正在安全载入 7B 基座模型到 5060 Ti...")
    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    print("🦾 正在将低秩矩阵 (LoRA) 外挂到注意力层 + 视觉投影层 + FFN...")
    lora_config = LoraConfig(
        r=64,
        lora_alpha=32,
        target_modules=[
            # 自注意力层
            "q_proj", "v_proj", "k_proj", "output_proj",
            # 视觉投影层 (领域相关，必须抓！)
            "fc1", "fc2", "fc3",
            # FFN 层 (增加容量)
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 加载已注入边界隔离与 Mask 保护的数据集
    train_dataset = SO100_VLADataset(REPO_ID, DATASET_ROOT, MODEL_PATH)

    from transformers import AutoProcessor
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

    print("⚙️ 正在配置微调超参数...")
    training_args = TrainingArguments(
        output_dir="./vla_so100_checkpoints",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        logging_steps=5,
        learning_rate=2e-4,
        num_train_epochs=3,
        bf16=True,
        save_strategy="steps",
        save_steps=50,
        weight_decay=0.0,
        warmup_ratio=0.03,
        logging_nan_inf_filter=True,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate_fn,
    )
    trainer.add_callback(SanityCheckCallback(trainer))

    print("🔥 诸神就位！正式启动 OpenVLA 端到端行为克隆微调...")
    trainer.train()


if __name__ == "__main__":
    train()