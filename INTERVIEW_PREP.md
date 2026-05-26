# SO-100 机械臂 VLA 微调项目 — 面试技术详解

---

## 一、项目一句话总结

**用 LoRA 微调 OpenVLA-7b（视觉-语言-动作大模型），在自建 SO-100 机械臂数据集上实现多任务端到端行为克隆，从数据采集到训练验证再到实时部署的完整闭环。**

---

## 二、硬件架构

| 组件 | 型号 | 角色 |
|------|------|------|
| 主臂 (Follower) | SO-100 6-DOF + 夹爪 | 执行推理输出的动作 |
| 从臂 (Leader) | SO-100 6-DOF + 夹爪 | 遥操作示教录制 |
| 摄像头 | USB 640×480 30fps | 前置偏左俯拍视角 |
| 本地 GPU | RTX 5060 Ti 16GB | 部署推理 |
| 云端 GPU | RTX 5090 32GB | 训练（BF16 全精度）|

---

## 三、数据采集

### 3.1 录制工具链

LeRobot 框架，通过 Dynamixel 串行总线同时连接 Leader（COM5）和 Follower（COM4）。Leader 由人手动拖动示教，Follower 同步复现。每帧记录图像 + 6 维关节角度。

```
lerobot-record --robot.type=so100_follower --robot.port=COM4 --robot.id=follower_arm
    --teleop.type=so100_leader --teleop.port=COM5 --teleop.id=leader_arm
    --dataset.single_task="Pick up the orange block"
    --dataset.episode_time_s=20 --dataset.reset_time_s=10
    --dataset.root=D:/Project/lerobot/my_dataset_v2
```
- LeRobot 使用相机时间戳嵌入 MP4 视频流，读取时按时间戳定位帧
- Windows 无 torchcodec（FFMPEG 硬件解码器），用 OpenCV VideoCapture 替代
- 录制环境：Python 3.10，huggingface-hub>=1.0，transformers>=5.4.0
- vcodec=h264_nvenc（硬件编码），streaming_encoding=false（非流式更稳定）

### 3.2 数据集规模

最终版本 v2（200 个 episode，~47,579 帧，~53MB 纯元数据+视频）：

| 任务 | Episode 数 | 描述 |
|------|:---------:|------|
| Pick up the orange block | 100 | 抓起橙色方块 |
| Push the orange block to the left | 50 | 把方块往左推 |
| Move the arm to the rest position | 50 | 归位 |

### 3.3 数据格式

LeRobot 格式 (0.5.x)：parquet 元数据 + 分片 MP4 视频。每个 episode 连续录制 20 秒动作 + 10 秒重置间隔，30fps → 约 600 帧/ep。

---

## 四、模型架构：OpenVLA-7b

### 4.1 核心架构（Prismatic）

```
┌──────────────┐   ┌──────────────────┐
│ SigLIP ViT   │   │ Llama-2 7B (LLM) │
│ (视觉编码器)  │   │ (语言+动作解码)   │
│ ~400M params │   │ ~7B params       │
└──────┬───────┘   └────────┬─────────┘
       │ fc1→fc2→fc3         │
       │ (视觉投影器)         │
       └──────────┬──────────┘
                  │ concat(visual_tokens, text_tokens)
                  ▼
          [Transformer Decoder]
                  │
                  ▼
          action_tokens × 7
```

- **视觉编码器**：SigLIP ViT-SO400M，输入 384×384 图像，输出 256 个 visual token
- **投影器**：3 层 MLP (fc1/fc2/fc3)，将视觉特征映射到 LLM 的 embedding 空间
- **语言模型**：Llama-2 7B 架构（32 层，hidden=4096，32 attention heads）
- **动作输出**：7 个离散 token（对应 7 维动作空间），从 LLM 词表末尾的 256 个专用 token 中选取

### 4.2 为什么用 VLA（视觉-语言-动作）而不是纯视觉 BC？

纯行为克隆只学到了画面→动作的映射，无法响应自然语言任务指令。OpenVLA 的视觉 token 和语言 token 在 LLM 内部做 cross-attention，使得模型可以根据语言指令切换行为（同一个画面+不同指令→不同动作）。

---

## 五、动作表示：6D→7D→Token 的完整数学链

这是面试中最核心的技术细节。

### 5.1 物理动作空间（6D）

SO-100 机械臂 6 个自由度，范围差异巨大：

```
[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
   ±100°         ±100°         ±110°       ±100°       ±100°       0~100%
```

### 5.2 转 7D（OpenVLA 内部格式）

训练前 6D 转 7D：前 5 维保持，第 6 位填 0（padding），夹爪移到第 7 位。

```python
action_7d[:5] = action_6d[:5]   # 关节角度
action_7d[5]  = 0.0              # padding
action_7d[6]  = action_6d[5]     # gripper 移到末尾
```

部署时 7D 逆映射回 6D：取 [0,1,2,3,4,6]。

### 5.3 Min-Max 归一化到 [-1, 1]

参数从全数据集采样 5000 帧计算，加 5% margin 防止边界溢出：

```
新数据集标定值:
ACTION_MIN = [-101.2, -93.8, -106.5, -83.4, -94.2, 0.0, -5.0]
ACTION_MAX = [84.2, 89.9, 106.9, 116.8, 112.8, 0.0, 105.0]
```

```python
normalized = 2.0 * (action_7d - ACTION_MIN) / (ACTION_MAX - ACTION_MIN) - 1.0
clamp(normalized, -1.0, 1.0)
```

### 5.4 离散化为 Token (255 bins)

OpenVLA 将连续 [-1, 1] 量化为 255 个离散 bin：

- `n_action_bins = 256`（端点数），生成 255 个 bin_center
- bin_centers = np.linspace(-1, 1, 256) 的相邻均值

```python
# 连续值 → bin 索引 (0~254)
action_bins = ((normalized + 1.0) / 2.0 * 254).long()
```

### 5.5 Bin → Token ID

LLM 词表大小 32,000。最后 256 个 token (31744~31999) 预留给动作。映射公式：

```python
action_tokens = vocab_size - 1 - action_bins  # 倒序映射
# action_bins=0   → token=31999
# action_bins=127 → token=31872
# action_bins=254 → token=31745
```

**倒序是关键**：如果不倒序，词表映射会出错。这是通过探测脚本（检查 OpenVLA 源码中的 `modeling_prismatic.py` 第 523 行 `discretized_actions - 1`）才确认的。

---

## 六、训练方法：QLoRA 微调

### 6.1 QLoRA 技术栈（4-bit + 低秩适配）

| 组件 | 选择 | 原因 |
|------|------|------|
| 基座模型精度 | 本地 4-bit NF4 / 云端 BF16 | 显存约束 vs 训练质量 |
| LoRA rank | r=64, alpha=32 | 平衡容量与过拟合 |
| 目标模块 | Q/K/V/O/FFN/gate/up/down + fc1/fc2/fc3 | 覆盖注意力+FFN+视觉投影 |
| 优化器 | AdamW 8-bit | 省显存 |
| 学习率 | 2e-4 | 标准 LoRA 学习率 |
| 调度 | warmup_ratio=0.03 + 常数 | 前 3% 步数线性升温 |
| 批次 | 有效 batch=16 (8×2 或 4×4) | 按显存调整 |

### 6.2 为什么 fc1/fc2/fc3（视觉投影器）必须训练？

第一次训练翻车的核心教训。如果不训练投影器，视觉 token 无法有效对齐 LLM 的内部表示，模型变成"盲的" — 忽略图像，只输出训练数据中出现频率最高的动作（常量坍塌）。

### 6.3 自回归训练格式

```python
input_ids  = [text_prompt | action_token_0 | ... | action_token_6]
labels     = [-100 × len(text) | action_token_0 | ... | action_token_6]
# -100 = ignore_index, 文本部分不计算 loss, 只监督动作 token
attention_mask = [1 × total_length]  # 全 1, 包括动作 token
```

关键修复：最初使用 tokenizer 默认 attention_mask（文本后全 0），导致动作 token 被遮罩，loss 计算错误。改为显式将动作 token 的 mask 设为 1。

### 6.4 DataLoader 细节

- 不同任务的 prompt 长度不同 →
- 自定义 collate_fn，左侧 padding 到 batch 内最大长度
- pad_token_id=0, label padding=-100

### 6.5 前瞻跳帧 (Lookahead)

```python
lookahead_steps = 15   # 当前帧 → 15 帧后 (0.5s@30fps) 的动作
future_idx = min(current_idx + 15, episode_end_idx)
target = dataset[future_idx]["action"]
```

为什么需要：防止模型学到"看一眼立刻反应"的无关模式。0.5 秒前瞻让模型有时间规划下一步。

---

## 七、训练策略

### 7.1 验证漏斗

```
quick_test (500步, ~30min)
  → check_visual_grounding (语言/视觉接地)
    → validate_all.py stage3 (各任务误差)
      → 全部通过 → 完整训练 (3 epochs, ~3-4h)
```

### 7.2 验证接管检测

| 检测 | 逻辑 | 通过标准 |
|------|------|----------|
| 语言接地 | 同一张图 + 3 种不同指令 → 3 个动作 | 两两差异 > 3° |
| 视觉接地 | 同一指令 + 不同图像 → 不同动作 | 两两差异 > 2° |
| 常量坍塌 | 所有输出联合标准差 | 每关节 std > 0.5° |

### 7.3 Loss 分析的陷阱

**Loss 下降 ≠ 模型好用。** 第一次训练 loss 从 16→3，但 deployment 模型完全无效。原因：模型学会了输出数据集中最常见的动作（回归均值），而非根据视觉输入做决策。必须配合接地检测和留出集误差评估。

### 7.4 留出验证（Hold-out）

训练时排除部分 episode（通过 `--exclude_episodes`），训完在留出数据上测 stage3。留出误差才是最接近上机表现的指标。训练集误差低但留出误差高 = 过拟合。

---

## 八、关键技术挑战与解决方案

### 8.1 torchcodec 不可用（Windows + Linux）

- **问题**：LeRobot 依赖 torchcodec 做硬件视频解码，Windows 无 pytorch 官方 torchcodec 二进制，Linux 缺 FFmpeg 系统库
- **解决**：全平台用 OpenCV VideoCapture monkeypatch，在导入 lerobot 之前注入，替换 `decode_video_frames` / `decode_video_frames_torchcodec` / `dataset_reader.decode_video_frames` 三个符号

### 8.2 huggingface-hub 版本死锁

- **问题**：lerobot 要求 `huggingface-hub>=1.0`，transformers==4.45（OpenVLA 兼容版本）要求 `<1.0`
- **解决**：分步安装 — 先装 lerobot 拉上 hub>=1.0，再装 transformers 4.45 自动降级。降级后 lerobot 的 LeRobotDataset 功能实际不受影响

### 8.3 bitsandbytes 4-bit 在 RTX 50 系上的性能灾难

- **问题**：5060 Ti 上用 4-bit 量化跑推理，token 生成速度 447ms/token（正常应 30-60ms）
- **原因**：bitsandbytes 的 4-bit CUDA 内核未适配 Blackwell 架构（SM 120），走了极慢的 CPU fallback
- **解决**：16GB 显存足够放 BF16 7B 模型（~14GB），去掉量化直接用 BF16 推理

### 8.4 动作范围校准（ACTION_MIN/MAX）

- **问题**：第一次训练用旧数据集的归一化参数，新数据集关节范围宽得多，导致 14.5° 量化误差
- **解决**：`_recalibrate.py` 采样全数据集重新计算 min/max + 5% margin，误差降到 0.787°

### 8.5 lerobot-edit-dataset 的 Bug

- **问题**：`delete_episodes` 命令修改了 metadata 但不会重命名磁盘上的视频分片目录
- **解决**：用 `exclude_episodes` 在 Dataset 层逻辑排除，不修改原始数据

### 8.6 Python 版本兼容性

- 录制环境：Python 3.10（lerobot 的 groot_n1.py dataclass 继承与 3.12 不兼容）
- 训练环境：Python 3.12（transformers 4.45 / bitsandbytes 需要较新依赖）

---

## 九、验证体系 (validate_all.py 三阶段)

### Stage 1：数据集完整性
- 检查 parquet 文件存在性、episode 数量、帧数分布
- 检查每个 episode 的图像是否可读、非全黑
- 检查动作值是否在物理合理范围内
- 检查任务描述（task）是否一致

### Stage 2：训练数据管线
- vocab_size 验证（必须 = 32000）
- 归一化可逆性（max 误差 < 1.5°）
- Token 范围检查（[31745, 31999]）
- VLA Dataset 遍历（10 样本 × 5 项检查）
- attention_mask 对齐

### Stage 3：推理评估
- 按任务分组计算预测误差（角度 MAE + 夹爪偏差比）
- 物理合理性（动作在标定范围外则标记）

---

## 十、部署推理

### 10.1 流程

```
摄像头(640×480) → 预处理(BGR→RGB→PIL)
  → Processor(prompt+image) → [vision_tokens | text_tokens]
  → model.generate(max_new_tokens=7, do_sample=False)
  → GPU 全链路解码(7 token → bin → normalized → 物理角度 → 6D)
  → EMA 平滑 → 边界裁剪 → 串口下发
```

### 10.2 Prompt 格式（与训练严格一致）

```python
vla_prompt = f"In: What action should the robot take to {current_task}?\nOut:"
```

### 10.3 性能优化细节

- 预计算 DENOM / CLAMP_MIN / CLAMP_MAX / IDX_6D 到 GPU，避免热循环内重复 tensor 操作
- EMA 平滑（SMOOTHING_FACTOR=1.0 → 无平滑，每帧独立预测）
- 边界裁剪：关节 ±2° margin，夹爪无 margin
- `ATTN_IMPLEMENTATION=sdpa`（PyTorch 原生，无需装 flash-attn）
- BF16 推理（非 4-bit），Blackwell 原生支持

---

## 十一、文件清单与职责

| 文件 | 职责 |
|------|------|
| `vla_dataset.py` | PyTorch Dataset，cv2 monkeypatch，6D/7D 转换，token 化 |
| `train_qlora.py` | 本地训练脚本（4-bit 版，5060 Ti 用）|
| `train_qlora_cloud.py` | 云端训练脚本（BF16 版，5090 32GB，支持 resume/val/holdout）|
| `vla_deploy.py` | 部署推理脚本（摄像头→推理→串口控制）|
| `validate_all.py` | 三阶段验证（数据→管线→推理）|
| `check_visual_grounding.py` | 视觉/语言接地检测（反常量坍塌）|
| `check_episode.py` | 单 episode 调试检查 |
| `_recalibrate.py` | 动作范围重标定（临时文件）|

---

## 十二、面试高频问题速答

**Q: 为什么用 LoRA 而不是全量微调？**
全量 7B 需要 ~56GB 显存（BF16+optimizer）。LoRA 只训练 180M 参数（2.3%），32GB GPU 即可，且保留了基座模型的通用视觉语言能力。

**Q: 为什么 6D 动作要转成 token 而不是直接回归？**
OpenVLA 将动作离散化成 token，利用了 LLM 预训练的分类头（而不是另起一个回归头）。这样整个 pipeline 统一为 token 序列，可以用标准的交叉熵损失，且 LLM 的多模态推理能力（attention）直接作用在动作决策上。

**Q: 训练数据和部署图像分布不一致怎么办？**
我们使用了相同的摄像头、相同的安装位置和相同的桌面布局录制数据。图像 domain gap 很小。如果后续更换场景，方案是在新场景录少量数据继续微调（增量学习），或对推理图像做 domain randomization。

**Q: 模型如何理解"Pick up"和"Push left"的区别？**
OpenVLA 的 Prismatic 架构中，视觉 token（来自 SigLIP）和语言 token（来自任务指令）concat 后进入 LLM。LLM 内部的 cross-attention 让模型学会根据不同的 text prefix 输出不同的 action token 分布。这通过 grounding check 验证：同一张图 + 不同指令 → 15° 以上的关节差异。

**Q: LeRobot 数据集为什么不直接用图片序列而是用 MP4？**
MP4 有高效的帧间压缩（H.264），存储体积远小于图片序列（53MB vs 预计 1-2GB）。但代价是需要视频解码器在训练/推理时提取帧。时间戳嵌入 MP4 流中，帧索引 = timestamp × fps，支持随机访问。

**Q: 第一次训练为什么失败？**
两个原因：(1) 视觉投影器 fc1/fc2/fc3 没有加入 LoRA target_modules，导致视觉特征无法通过微调传递到 LLM；(2) 数据集太小（只有老数据集的 71 个 episode），任务多样性不足。模型退化为"回归均值" — 输出无论什么输入都接近 rest position。
