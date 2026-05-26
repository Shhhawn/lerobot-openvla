# OpenVLA QLoRA 微调 SO-100 机械臂 — 项目文档

> 最后更新: 2026-05-27

---

## 一、项目概述

在 SO-100 桌面级机械臂上，通过遥操作录制多任务示教数据，使用 QLoRA 微调 OpenVLA-7b 视觉-语言-动作大模型，实现端到端的行为克隆与实时推理部署。

**核心流程：** 数据采集 → 预计算视觉特征 → quick_test 验证 → 接地检查 → 完整训练 → 上机部署

**硬件链路：** Leader 臂(示教) → LeRobot 录制 → 数据集 → GPU 训练 → Follower 臂(执行)

---

## 二、硬件与环境

### 2.1 硬件

| 组件 | 型号/规格 | 用途 |
|------|-----------|------|
| 机械臂 | SO-100 (6-DOF + 夹爪) × 2 | Leader 示教 + Follower 执行 |
| 串行总线 | Dynamixel TTL (COM4/COM5) | 手臂通信 |
| 摄像头 | USB 640×480 @30fps | 前置偏左俯拍 |
| 本地 GPU | RTX 5060 Ti 16GB | 推理部署 |
| 云端 GPU | RTX 5090 32GB | BF16 训练 + 预计算特征 |

### 2.2 软件环境

两个独立 conda 环境：

| 环境 | Python | 关键依赖 | 用途 |
|------|--------|----------|------|
| `openvla_record` | **3.10** | lerobot>=1.0, transformers>=5.4.0, hub>=1.0 | 数据录制 |
| `openvla_train` | 3.12 | transformers==4.45.0, hub==0.36.2, peft, bitsandbytes | 训练+推理 |

> **为什么分两个环境：** huggingface-hub 版本死锁 — lerobot 要求 >=1.0，transformers 4.45 (OpenVLA 唯一兼容版本) 要求 <1.0。录制不需要 transformers 4.45，训练不需要 lerobot 的 hub 功能。

---

## 三、数据采集

### 3.1 录制命令

```bash
# 单任务录制（首次）
lerobot-record \
    --robot.type=so100_follower --robot.port=COM4 --robot.id=follower_arm \
    --teleop.type=so100_leader --teleop.port=COM5 --teleop.id=leader_arm \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30} }" \
    --display_data=true \
    --dataset.repo_id=Shhawn/so100_vla_v2 \
    --dataset.root=D:/Project/lerobot/my_dataset_v2 \
    --dataset.single_task="Pick up the orange block" \
    --dataset.num_episodes=60 --dataset.episode_time_s=20 --dataset.reset_time_s=10 \
    --dataset.push_to_hub=false --dataset.streaming_encoding=false \
    --dataset.vcodec=h264_nvenc --play_sounds=false

# 追加其他任务（关键：--resume=true）
lerobot-record ... --dataset.single_task="Push the orange block to the left" --resume=true
lerobot-record ... --dataset.single_task="Move the arm to the rest position" --resume=true
```

### 3.2 数据集结构

```
my_dataset_v2/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet    # 元数据
│       ├── episode_000000.mp4        # 分片视频 (H.264)
│       └── ...
├── meta/
│   └── info.json                    # 数据集索引
└── videos/                          # 视频源文件
```

### 3.3 当前数据集 (v2)

| 任务 | Episode 范围 | Episode 数 | 帧数 |
|------|:---------:|:---------:|:----:|
| Pick up the orange block | 0~99, 250~299 | 150 | ~36k |
| Push the orange block to the left | 100~149, 200~249 | 100 | ~24k |
| Move the arm to the rest position | 150~199 | 50 | ~12k |
| **总计** | — | **300** | **~72,679** |

### 3.4 Episode 划分策略

| 用途 | Episode | 说明 |
|------|---------|------|
| 排除 (exclude) | 75, 290 | 75=录制质量差的 Pick up 片段；290=数据异常 |
| 验证集 (val) | 49, 99, 149, 199, 249, 299 | 每 50 个 episode 抽 1 个，均匀覆盖 3 个任务 |
| 训练集 | 其余 292 个 | 排除和验证集之外的所有数据 |

---

## 四、模型架构

### 4.1 OpenVLA-7b (Prismatic)

```
摄像头图像 (640×480)
    → Processor: resize 384×384, 切 patches
    → DINOv2 + SigLIP 融合视觉 backbone (~800M, 冻结)
    → fc1 → fc2 → fc3 (视觉投影器, 3层MLP, LoRA 可训练)
    → 518 个 visual tokens (261 DINOv2 + 257 SigLIP)

任务指令 ("Pick up the orange block")
    → Tokenizer → text tokens (~25 tokens)

[visual_tokens | text_tokens] concat
    → Llama-2 7B (32层, hidden=4096, 32 heads, LoRA 可训练)
    → 自回归生成 7 个 action tokens
```

### 4.2 动作表示：完整的数学链

```
物理 6D 动作:
  [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]

    ↓ 6D → 7D
  [joint×5, padding=0, gripper]

    ↓ Min-Max 归一化到 [-1, 1]
  normalized = 2.0 × (action_7d - MIN) / (MAX - MIN) - 1.0

    ↓ 离散化为 255 bins
  bin = round((normalized + 1.0) / 2.0 × 254)     # 0 ~ 254

    ↓ 倒序映射为 token ID
  action_token = vocab_size - 1 - bin              # 31999 ~ 31745
```

校准值 (从 v2 数据集 5000 帧采样，加 5% margin):

```
ACTION_MIN = [-101.2, -93.8, -106.5, -83.4, -94.2, 0.0, -5.0]
ACTION_MAX = [ 84.2,  89.9,  106.9, 116.8, 112.8, 0.0, 105.0]
```

---

## 五、完整训练流程

### 5.1 流程图

```
┌────────────────────────────┐
│ Step 0: 预计算视觉特征       │  ~20 分钟（一次性，后续训练跳过）
│ precompute_features.py     │
└────────────┬───────────────┘
             ↓
┌────────────────────────────┐
│ Step 1: quick_test 500 步  │  ~30-60 分钟
│ 验证管线方向正确性           │
└────────────┬───────────────┘
             ↓
┌────────────────────────────┐
│ Step 2: 接地检查            │  ~2 分钟
│ check_visual_grounding.py  │  一票否决：三项全过才能继续
└────────────┬───────────────┘
             ↓
┌────────────────────────────┐
│ Step 3: Stage3 误差评估     │  ~5 分钟
│ validate_all.py stage3     │  各任务误差 < 5° 才能进阶段二
└────────────┬───────────────┘
             ↓
┌────────────────────────────┐
│ Step 4: 完整训练 3 epochs   │  ~3-4 小时
│ 每 500 步保存 checkpoint    │
└────────────┬───────────────┘
             ↓
┌────────────────────────────┐
│ Step 5: 最终验证            │  ~5 分钟
│ validate_all.py stage3     │  留出验证集误差
└────────────┬───────────────┘
             ↓
┌────────────────────────────┐
│ Step 6: 上机部署            │  下载 adapter 权重到本地
│ vla_deploy.py              │
└────────────────────────────┘
```

### 5.2 QLoRA 配置

| 参数 | 值 | 说明 |
|------|-----|------|
| LoRA rank | r=64 | 可训练参数 ~180M (占总 2.3%) |
| LoRA alpha | 32 | 缩放系数 |
| 目标模块 | q_proj, v_proj, k_proj, output_proj | 自注意力层 |
| | fc1, fc2, fc3 | **视觉投影器 (关键!)** |
| | gate_proj, up_proj, down_proj | FFN 层 |
| 优化器 | AdamW 8-bit | 省显存 |
| 学习率 | 2e-4 | warmup 3% 步数 |
| 前瞻帧数 | 15 (0.5s @30fps) | 当前帧→0.5s后动作 |

### 5.3 本地 vs 云端

| 参数 | 本地 (train_qlora.py) | 云端 (train_qlora_cloud.py) |
|------|:---:|:---:|
| 模型精度 | 4-bit NF4 | BF16 |
| 有效 batch | 8 | 16 |
| gradient ckpt | 开启 | 关闭 |
| attn 实现 | eager | SDPA |
| workers | 0 | 4 |
| 数据集 | 200 eps, 47k 帧 | 300 eps, 72k 帧 |

---

### 5.4 Step 0: 预计算视觉特征（一次性）

在训练前一次性将所有帧通过冻结的视觉 backbone，缓存输出特征到磁盘。
训练时直接读取缓存特征，跳过视觉 backbone 前向，节省 ~15-25% 训练时间。

```bash
python precompute_features.py \
    --model_path ./openvla-7b \
    `# OpenVLA-7b 模型路径（本地目录，包含 config.json 和模型权重）` \
    --dataset_root ./my_dataset_v2 \
    `# LeRobot 数据集根目录（包含 data/ 和 meta/ 子目录）` \
    --repo_id Shhawn/so100_vla_v2 \
    `# HuggingFace 数据集 repo ID（用于 LeRobot 加载）` \
    --output_dir ./cached_vision_features \
    `# 缓存输出目录，将生成 vision_features.dat (~100GB) 和 index.json` \
    --batch_size 16 \
    `# 每批帧数，16 在 32GB 显存上安全（仅跑 vision backbone 前向）` \
    --num_workers 4 \
    `# DataLoader 工作进程数，并行解码 MP4 视频，CPU 密集型` \
    --dtype float16
    `# 存储精度：float16 = 2 字节/元素，平衡精度和磁盘占用`
```

输出文件：
```
cached_vision_features/
├── vision_features.dat    # memmap 文件，shape=(72679, 518, 2176), dtype=fp16, ~150GB
└── index.json             # 元数据：帧数、特征维度、dtype、数据集信息
```

### 5.5 Step 1: quick_test 快速验证（500 步）

验证整个训练管线能否正常工作，目标不是收敛，而是确认 loss 在下降、没有 NaN/爆炸。

```bash
python train_qlora_cloud.py \
    --quick_test \
    `# 启用快速验证模式：只跑 500 步（覆盖 500 步内的保存和日志）` \
    --model_path ./openvla-7b \
    `# 模型路径，与预计算使用同一个目录` \
    --dataset_root ./my_dataset_v2 \
    `# 数据集根目录` \
    --use_cached_features \
    `# 使用预计算的视觉特征（跳过 vision backbone 前向）` \
    --cached_features_dir ./cached_vision_features \
    `# 预计算特征的目录（Step 0 的输出）` \
    --exclude_episodes 75 290 \
    `# 排除的 episode：75=录制质量差，290=数据异常` \
    --val_episodes 49 99 149 199 249 299 \
    `# 留出验证集：每 50 个 episode 抽 1 个，均匀覆盖 3 个任务` \
    --batch_size 4 \
    `# 每 GPU 的 batch size，4 在 32GB + BF16 下安全（~23GB 显存）` \
    --grad_accum 4 \
    `# 梯度累积步数，有效 batch = batch_size × grad_accum = 16` \
    --num_workers 4
    `# DataLoader 工作进程，并行视频解码（使用缓存时影响较小）`
```

### 5.6 Step 2: 接地检查（一票否决）

验证模型是否真正在"看"图像和"听"指令。三项全过才能继续，任一挂掉说明训练方向有问题。

```bash
python check_visual_grounding.py \
    --model_path ./openvla-7b \
    `# 原始 OpenVLA-7b 模型路径` \
    --checkpoint ./vla_so100_checkpoints/checkpoint-500 \
    `# quick_test 输出的 LoRA checkpoint 目录` \
    --dataset_root ./my_dataset_v2
    `# 数据集根目录`
```

通过标准：
- **视觉接地**：同一指令 + 不同图像 → 输出动作不同（说明模型在"看"）
- **语言接地**：同一图像 + 不同指令 → 输出动作不同（说明模型在"听"）
- 以上两项全部满足才算通过

### 5.7 Step 3: Stage3 推理误差评估

在多个任务上评估模型的动作预测误差，确认 500 步 checkpoint 已有初步能力。

```bash
python validate_all.py stage3 \
    --model_path ./openvla-7b \
    `# 原始模型路径` \
    --dataset_root ./my_dataset_v2 \
    `# 数据集根目录` \
    --checkpoint ./vla_so100_checkpoints/checkpoint-500 \
    `# 要评估的 LoRA checkpoint 路径` \
    --bf16
    `# 使用 BF16 推理（云端 5090 支持）`
```

决策标准：各任务 stage3 误差 < 5° → 进完整训练。否则排查原因（数据、超参、模型配置）。

### 5.8 Step 4: 完整训练（3 epochs）

```bash
python train_qlora_cloud.py \
    --model_path ./openvla-7b \
    `# OpenVLA-7b 模型路径` \
    --dataset_root ./my_dataset_v2 \
    `# 数据集根目录` \
    --use_cached_features \
    `# 使用预计算的视觉特征` \
    --cached_features_dir ./cached_vision_features \
    `# 预计算特征目录` \
    --exclude_episodes 75 290 \
    `# 排除录制质量差的 episode` \
    --val_episodes 49 99 149 199 249 299 \
    `# 留出验证集：每 50 个 episode 抽 1 个` \
    --batch_size 4 \
    `# per_device batch size，BF16 训练在 32GB 上的安全值` \
    --grad_accum 4 \
    `# 梯度累积 → 有效 batch = 4 × 4 = 16` \
    --num_workers 4 \
    `# DataLoader 并行进程数` \
    --epochs 3 \
    `# 训练轮数，300 eps × 3 = ~9000 步` \
    --lr 2e-4 \
    `# 学习率，OpenVLA QLoRA 的标准值` \
    --lora_r 64 \
    `# LoRA rank，越大表达能力越强但参数越多` \
    --lora_alpha 32
    `# LoRA alpha 缩放系数，r=64 + alpha=32 → scaling=0.5`
```

训练过程中监控：
- **loss 趋势**：每 10 步 log，每 50 步报告近期平均值和趋势方向
- **checkpoint**：每 500 步保存一次（`vla_so100_checkpoints/checkpoint-{step}/`）
- **验证集**：每 500 步在留出的 6 个 episode 上评估 eval_loss
- **最佳模型**：自动追踪 eval_loss 最低的 checkpoint（`--load_best_model_at_end`）

训练中可另开终端抽检任意 checkpoint：

```bash
python check_visual_grounding.py \
    --model_path ./openvla-7b \
    --checkpoint ./vla_so100_checkpoints/checkpoint-2000 \
    --dataset_root ./my_dataset_v2
```

### 5.9 Step 5: 断点续训

训练中断后从最新 checkpoint 恢复：

```bash
python train_qlora_cloud.py \
    --resume \
    `# 自动查找 output_dir 下最新的 checkpoint-* 目录并恢复` \
    --model_path ./openvla-7b \
    --dataset_root ./my_dataset_v2 \
    --use_cached_features \
    --cached_features_dir ./cached_vision_features \
    --exclude_episodes 75 290 \
    --val_episodes 49 99 149 199 249 299 \
    --batch_size 4 --grad_accum 4 --num_workers 4
```

### 5.10 Step 6: 最终验证 + 上机部署

```bash
# 在云端评估最终 checkpoint
python validate_all.py stage3 \
    --model_path ./openvla-7b \
    --dataset_root ./my_dataset_v2 \
    --checkpoint ./vla_so100_checkpoints/checkpoint-9000 \
    --bf16
```

下载 LoRA 权重到本地 Windows（只需两个文件）：

```
vla_so100_checkpoints/checkpoint-XXXX/
├── adapter_model.safetensors    # LoRA 权重
└── adapter_config.json          # LoRA 配置
```

修改 `vla_deploy.py` 中的 checkpoint 路径后运行：

```bash
python vla_deploy.py
```

### 5.11 不使用缓存特征的训练命令

如果需要调试或缓存文件损坏，可以回退到标准训练（每步包含 vision backbone 前向）：

```bash
python train_qlora_cloud.py \
    --model_path ./openvla-7b \
    --dataset_root ./my_dataset_v2 \
    --exclude_episodes 75 290 \
    --val_episodes 49 99 149 199 249 299 \
    --batch_size 4 --grad_accum 4 --num_workers 4
    # 不加 --use_cached_features，使用原始图像 + vision backbone 前向
```

---

## 六、部署推理

### 6.1 推理循环 (vla_deploy.py)

```
摄像头采集 → BGR→RGB→PIL → Processor(text+image)
  → 模型自回归生成 7 tokens (do_sample=False, greedy)
  → GPU 全链路解码 (token→bin→normalized→物理角度→6D)
  → EMA 平滑 → 边界裁剪 → 串口下发 (Dynamixel 总线)
```

### 6.2 配置切换

修改 `vla_deploy.py` 顶部的 `current_task`:

```python
current_task = "Pick up the orange block"
# current_task = "Push the orange block to the left"
# current_task = "Move the arm to the rest position"
```

### 6.3 性能

| 指标 | 当前值 | 备注 |
|------|--------|------|
| 推理时间 | ~850ms/帧 | 4-bit on 5060 Ti (16GB) |
| 有效 FPS | ~1.2 | 含摄像头+解码+串口 |
| 瓶颈 | 100% 推理 | 7 token 自回归过程 |

---

## 七、文件清单

| 文件 | 职责 |
|------|------|
| `vla_dataset.py` | PyTorch Dataset 类（含 SO100_VLADatasetCached）、cv2 monkeypatch、6D/7D/token 转换 |
| `train_qlora.py` | 本地训练 (4-bit, 5060 Ti) |
| `train_qlora_cloud.py` | 云端训练 (BF16, 5090, resume/val/缓存特征支持) |
| `vla_deploy.py` | 实时推理部署 (摄像头→推理→机械臂) |
| `validate_all.py` | 三阶段验证 (数据→管线→推理), 支持 CLI 参数覆盖 |
| `check_visual_grounding.py` | 视觉/语言接地检测（一票否决） |
| `check_episode.py` | 单 episode 调试 |
| `precompute_features.py` | 离线预计算 vision backbone 特征 (一次性, ~20min, DataLoader 并行) |
| `requirements_cloud_train.txt` | 云端依赖清单 + 分步安装说明 |

---

## 八、Bug 记录

> 格式: **现象** → **根因** → **解决方案** → **状态**

---

### BUG-001: 训练后模型常量坍塌 (2026-05-20)

**现象:** Loss 从 16 降到 3，但部署时机械臂无意义摆动，无论输入什么图像和指令，输出接近固定的一组关节角度。

**根因:** (1) 视觉投影器 fc1/fc2/fc3 未加入 LoRA target_modules，视觉特征无法通过微调传递到 LLM；(2) 数据集仅 71 episode，任务多样性不足。

**解决:** LoRA target_modules 加入 fc1/fc2/fc3 + gate_proj/up_proj/down_proj；数据集扩充到 300 episode (3 任务)。

**状态:** ✅ 已解决

---

### BUG-002: Batch Collation 错误 (2026-05-21)

**现象:** `RuntimeError: stack expects each tensor to be equal size, but got [29] at entry 0 and [28] at entry 1`

**根因:** 不同任务指令长度不同，Tokenizer 输出 token 数量不等，默认 collate_fn 无法 batch。

**解决:** 自定义 collate_fn，pad 到 batch 内最大长度 (input_ids→pad_token_id, attention_mask→0, labels→-100)。

**状态:** ✅ 已解决

---

### BUG-003: 首 Batch 前向 Loss 异常 (2026-05-21)

**现象:** SanityCheck 报告 loss=16.5，被阈值 10.0 拒绝。

**根因:** 未微调模型初始交叉熵约 16-18 (均匀分布 ≈ ln(256) ≈ 5.5 加上文本部分)，阈值 10.0 过严。

**解决:** 阈值提升到 25.0。

**状态:** ✅ 已解决

---

### BUG-004: 归一化可逆性误差 14.5° (2026-05-22)

**现象:** validate_all.py stage2 报告 max误差=14.505° (阈值 1.5°)。

**根因:** ACTION_MIN/MAX 用旧数据集标定，新数据集 v2 关节范围远宽，导致边界附近的动作被 clamp 失精度。

**解决:** 从 v2 采样 5000 帧重新计算 MIN/MAX + 5% margin；更新所有文件中的 ACTION_MIN/MAX。

**状态:** ✅ 已解决

---

### BUG-005: attention_mask 错误 (2026-05-22)

**现象:** 训练不收敛，loss 震荡。

**根因:** attention_mask 使用 tokenizer 默认输出 (文本后置 0)，导致动作 token 在自注意力中被遮罩。

**解决:** 显式构建 attention_mask：文本部分保留原始 mask，动作 token 强制设为 1。

**状态:** ✅ 已解决

---

### BUG-006: torchcodec 不可用 — Windows (2026-05-20)

**现象:** `ModuleNotFoundError: No module named 'torchcodec'` — Windows 无 pytorch 官方 torchcodec 二进制。

**根因:** LeRobot 依赖 torchcodec 做硬件视频解码，Windows 不支持。

**解决:** 用 OpenCV VideoCapture (cv2) monkeypatch 替换三个符号。在导入 lerobot 后立刻注入。

**状态:** ✅ 已解决

---

### BUG-007: torchcodec 不可用 — Linux 云端 (2026-05-26)

**现象:** Linux 云端 `libavutil.so.XX: cannot open shared object file` — torchcodec 编译时链接了 FFmpeg 动态库但系统未安装。

**根因:** 云端 AutoDL 镜像未预装 FFmpeg。

**解决:** 将 cv2 monkeypatch 从 `if sys.platform == "win32"` 改为全平台生效，完全绕过 torchcodec。

**状态:** ✅ 已解决

---

### BUG-008: huggingface-hub 版本冲突 (2026-05-26)

**现象:** `ERROR: Cannot install lerobot>=0.5.0 and transformers==4.45.0` — pip 依赖解析失败。

**根因:** lerobot 要求 `huggingface-hub>=1.0`，transformers==4.45.0 要求 `<1.0`。pip 无法同时满足。

**解决:** 分步安装 — (1) `pip install torch ... peft bitsandbytes accelerate` (2) `pip install lerobot` (3) `pip install transformers==4.45.0`。降级后 lerobot 的 LeRobotDataset 功能不受影响。

**状态:** ✅ 已解决

---

### BUG-009: timm 版本不兼容 (2026-05-26)

**现象:** `NotImplementedError: TIMM Version must be >= 0.9.10 and < 1.0.0`

**根因:** 云端 pip install 时解析到了 timm>=1.0，API 有 breaking changes。

**解决:** `pip install timm==0.9.16` 锁定兼容版本。

**状态:** ✅ 已解决

---

### BUG-010: wandb/protobuf 导入错误 (2026-05-26)

**现象:** `ImportError: cannot import name 'Imports' from 'wandb.proto.wandb_telemetry_pb2'`

**根因:** wandb 安装但其 protobuf 依赖版本不匹配。

**解决:** (1) 脚本中 `os.environ["WANDB_DISABLED"] = "true"` (2) TrainingArguments 加 `report_to="none"`。

**状态:** ✅ 已解决

---

### BUG-011: CUDA OOM 在 5090 32GB 云端训练 (2026-05-26)

**现象:** `torch.OutOfMemoryError: CUDA out of memory` — BF16 训练第一个 batch 就 OOM。

**根因:** BF16 模型 ~14GB + batch_size=8 的激活值 ~16GB + optimizer 状态 = 超出 32GB。

**解决:** 调整为 `--batch_size 4 --grad_accum 4` (有效 batch 仍为 16，显存 ~23GB)。

**状态:** ✅ 已解决

---

### BUG-012: deployment dtype 不匹配 (2026-05-27)

**现象:** `Input type and bias type should be the same` — 两种方向（fp16→bf16, bf16→fp16）都出错。

**根因:** pixel_values 手动转换为固定 dtype，但 vision encoder 的实际权重 dtype 取决于模型加载方式（非确定性）。

**解决:** 从加载后的模型中动态读取 vision encoder 参数 dtype: `VISION_DTYPE = next(base_model.vision_backbone.parameters()).dtype`。

**状态:** ✅ 已解决

---

### BUG-013: bitsandbytes 4-bit 在 RTX 5060 Ti 上推理极慢 (2026-05-27)

**现象:** 4-bit 模型推理 7 个 token 耗时 3128ms (447ms/token)，FPS 仅 0.3。

**根因:** bitsandbytes 旧版本的 4-bit CUDA kernel 未对 Blackwell 架构 (RTX 50 系) 做优化。

**解决:** `pip install --upgrade bitsandbytes`。更新后 infer 降至 ~850ms (120ms/token)，FPS 提升到 1.2。

**状态:** ⚠️ 部分解决 (1.2 FPS 对静止物体可用，但对动态任务仍偏低)

---

### BUG-014: BF16 推理在 16GB 上 OOM 交换 (2026-05-27)

**现象:** BF16 推理 infer=12442ms (12.4 秒)，FPS=0.1，比 4-bit 还慢 4 倍。

**根因:** BF16 模型 ~14GB + KV cache + 激活值超出 16GB 显存，触发 GPU↔系统内存 swap。

**解决:** 退回 4-bit。16GB 显存仅够推理 4-bit 量化模型，BF16 需要 ≥24GB。

**状态:** ⚠️ 硬件限制，不可在 16GB 上解决

---

### BUG-015: precompute_features.py 本地路径校验失败 (2026-05-27)

**现象:** `OSError: Incorrect path_or_model_id` — `from_pretrained` 报 repo_id 格式错误。

**根因:** (1) 默认路径在云上不存在，回退到 Hub 校验；(2) `AutoProcessor.from_pretrained` 在 transformers 4.45 + hub 0.36.2 下先校验 repo_id 格式再检查本地文件。

**解决:** (1) 默认路径改为 `./openvla-7b`；(2) 模型用 `AutoModelForVision2Seq.from_pretrained` 先加载；(3) image processor 改为直接读 `preprocessor_config.json` + `PrismaticImageProcessor(**pp_cfg)` 手动构造。

**状态:** ✅ 已解决

---

### BUG-016: PrismaticImageProcessor 手动构造参数缺失 (2026-05-27)

**现象:** `TypeError: 'NoneType' object is not subscriptable` 在 `self.interpolations[idx]`

**根因:** `config.json` 不含 processor 专用参数 `interpolations`、`input_sizes`、`means`、`stds`。

**解决:** 改为读 `preprocessor_config.json`（HuggingFace 标准的 processor 配置文件）。

**状态:** ✅ 已解决

---

### BUG-017: wandb 残留导致 importlib.find_spec 崩溃 (2026-05-27)

**现象:** `ValueError: wandb.__spec__ is None` — `from transformers import AutoModelForVision2Seq` 时崩溃。`pip uninstall wandb` 显示未安装，`find` 也找不到任何 wandb 文件。

**根因:** Python 3.12 的 `importlib.util.find_spec("wandb")` 在遍历 `sys.meta_path` 时命中了损坏的 namespace package 残留（可能来自 pip 的不完整卸载），find_spec 抛出 ValueError 而非返回 None。accelerate 库在 import 时调用 `is_wandb_available()` → `find_spec("wandb")` → 崩溃。

**解决:** 在 transformers import 之前 monkey-patch `importlib.util.find_spec`，捕获 `ValueError` 和 `ModuleNotFoundError` 后返回 None。

**状态:** ✅ 已解决

---

### BUG-018: cv2 monkeypatch 函数签名不匹配 (2026-05-27)

**现象:** `TypeError: _cv2_decode_frames() takes from 2 to 3 positional arguments but 4 were given`

**根因:** precompute 脚本的 monkeypatch 固定了 2 个位置参数，但 LeRobot 在某些路径下传 4 个位置参数。

**解决:** 改为 `_cv2_decode_frames(*args, **kwargs)` 并从 args/kwargs 中按位置/键名提取参数。

**状态:** ✅ 已解决

---

### BUG-019: 缓存特征训练 BF16 OOM (2026-05-27)

**现象:** 启用 `--use_cached_features` 后第一训练步就 OOM (30.31 GiB / 31.36 GiB)。

**根因:** 与缓存特征无关——是 BF16 训练 batch_size=8 的已知问题 (同 BUG-011)。缓存特征省的是 vision backbone forward 的 3GB 激活值，不够填 8 vs 4 的差距。

**解决:** 将 `--batch_size` 默认值从 8 降到 4，`--grad_accum` 从 2 升到 4。

**状态:** ✅ 已解决

---

### BUG-020: validate_all.py FLAGS 变量未定义 (2026-05-27)

**现象:** `NameError: name 'FLAGS' is not defined` — validate_all.py 参考了不存在的 FLAGS 对象。

**根因:** 代码注释说"可通过 CLI 覆盖"，但 argparse 从未实现。

**解决:** 在 `__main__` 中添加 argparse，支持 `--model_path`、`--dataset_root`、`--checkpoint`、`--bf16` 参数。

**状态:** ✅ 已解决

---

### BUG-021: gradient_checkpointing 开启反而更慢 (2026-05-27)

**现象:** 开启 gradient_checkpointing 后，显存仅 20.9/32.6 GB 但训练速度明显下降。

**根因:** gradient_checkpointing 用重计算换显存，但 5090 32GB 跑 batch_size=4 本就只占 ~23GB，有大量空闲显存。开启后徒增 20% 重计算开销，无任何收益。

**解决:** 关闭 `--gradient_checkpointing`（当前默认值），让 BF16 训练全速运行。

**状态:** ✅ 已解决

---

## 九、性能优化

### OPT-001: 预计算视觉特征加速训练 (2026-05-27)

**动机:** SigLIP+DINOv2 融合视觉 backbone (~800M 参数) 在 LoRA 训练中被冻结，每个 batch 都要对相同图像做重复前向计算。3 epochs × 73k 帧 ≈ 219k 次 vision backbone 前向，浪费 ~30% 训练时间。

**方案:** 在训练前一次性跑完全数据集通过 vision backbone，将特征保存到 memory-mapped 文件，训练时直接读取缓存特征 + monkey-patch `vision_backbone.forward` 为恒等函数。

**实现:**
- `precompute_features.py`: DataLoader + num_workers 并行解码 MP4 → image_processor → vision_backbone → memmap (fp16, ~150GB for 73k frames)
- `SO100_VLADatasetCached` (vla_dataset.py): 从 memmap 读取特征替代 pixel_values，tokenizer 直接编码文本
- `train_qlora_cloud.py --use_cached_features`: monkey-patch `model.vision_backbone.forward` 为 identity，投影器 fc1/fc2/fc3 保持 LoRA 可训练

**效果:** 训练每步跳过 vision backbone 前向 (~30ms/step)，每 epoch 省 ~15-25% 时间。

**代价:** 云端 ~150GB 磁盘（memmap 文件），预计算一次性 ~20 分钟（含 DataLoader 并行视频解码）。

---

## 十、待验证 / 待解决问题

- [ ] 上机验证完整 3-epoch 训练的 checkpoint 执行拾取效果
- [ ] bitsandbytes 对 Blackwell 的持续性能优化 (关注新版本)
- [ ] 预计算完成后删除 vision_backbone 权重以进一步释放显存 (当前仅 monkey-patch forward，参数仍在 GPU)
- [ ] 多任务模型在单一任务上的表现是否退化

---

## 十一、版本历史

| 日期 | 事件 |
|------|------|
| 2026-05-20 | 第一版训练完成 (71ep, 旧数据集) — 模型常量坍塌 |
| 2026-05-21 | 修复 LoRA target_modules, 重录 v2 数据集 (200ep) |
| 2026-05-22 | 修复 ACTION_MIN/MAX 标定, attention_mask 对齐 |
| 2026-05-25 | 完成本地 4-bit 训练, 部署验证失败 (loss 下降但无效) |
| 2026-05-26 | 上云 (5090 32GB), train_qlora_cloud.py 完成 BF16 训练 |
| 2026-05-26 | quick_test (500步) 三项接地检查通过, stage3 9.65° |
| 2026-05-27 | vla_deploy.py 优化 (去 print, GPU 解码), dtype 匹配修复 |
| 2026-05-27 | bitsandbytes 升级, FPS 从 0.3 提升到 1.2 |
| 2026-05-27 | 实现 precompute_features.py + 缓存特征训练方案 (OPT-001) |
| 2026-05-27 | 修复 BUG-015~019 (预计算管线: 路径校验、processor 构造、wandb 残留、cv2 签名、batch OOM) |
| 2026-05-27 | DataLoader 并行化预计算视频解码, 解决 5090 预计算比 5060 慢的问题 |
| 2026-05-27 | 数据集扩充到 300 episodes (72,679 帧), 修复 validate_all.py CLI 参数 (BUG-020) |
| 2026-05-27 | 关闭 gradient_checkpointing 提速训练 (BUG-021), 确定 batch_size=4 + grad_accum=4 最优配置 |
| 2026-05-27 | 确定 episode 划分策略: exclude=[75,290], val=[49,99,149,199,249,299] |
