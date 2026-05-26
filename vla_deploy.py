import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import time
import torch
import cv2
import numpy as np
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import PeftModel
from PIL import Image

# ==================== 配置 ====================
current_task = "Pick up the orange block"
# current_task = "Push the orange block to the left"
# current_task = "Move the arm to the rest position"
vla_prompt = f"In: What action should the robot take to {current_task}?\nOut:"

MODEL_PATH = "D:/Project/models/openvla-7b"
LORA_CHECKPOINT = "D:/Project/lerobot/vla_so100_checkpoints/checkpoint-3000"

ACTION_MIN = torch.tensor([-101.17363, -93.84615, -106.49230, -83.38461, -94.20219, 0.0, -5.0])
ACTION_MAX = torch.tensor([84.20660, 89.89011, 106.93186, 116.79121, 112.83956, 0.0, 105.0])

SHOW_DISPLAY = False  # True = 显示画面 (轻微降帧率)
VERBOSE = False       # True = 每帧打印审计信息 (大幅降帧率)
PROFILE = True        # True = 输出各段耗时，定位瓶颈
SMOOTHING_FACTOR = 1.0

# ==================== 模型加载 ====================
print("Loading OpenVLA-7b (4-bit NF4)...")
from transformers import BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
base_model = AutoModelForVision2Seq.from_pretrained(
    MODEL_PATH, quantization_config=bnb_config, device_map="auto",
    attn_implementation="sdpa", trust_remote_code=True)
model = PeftModel.from_pretrained(base_model, LORA_CHECKPOINT)
model.eval()
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
vocab_size = processor.tokenizer.vocab_size
print(f"VRAM allocated: {torch.cuda.memory_allocated()/1024**3:.1f}GB")
# 动态探测 vision encoder 的实际 dtype, 避免 conv/bias 类型不匹配
_vp = next(base_model.vision_backbone.parameters())
VISION_DTYPE = _vp.dtype
print(f"Vision backbone dtype: {VISION_DTYPE}")

# ==================== 机器人连接 ====================
print("Connecting to SO-100 follower arm...")
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
robot_cfg = SO100FollowerConfig(port="COM4", id="follower_arm")
robot = SO100Follower(robot_cfg)
robot.connect()

if hasattr(robot, "bus") and hasattr(robot.bus, "motors"):
    motor_names = list(robot.bus.motors.keys())
else:
    motor_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
print(f"Motors: {motor_names}")

# ==================== 预计算 (移出热循环) ====================
DENOM = (ACTION_MAX - ACTION_MIN).to("cuda")
DENOM[DENOM == 0] = 1.0
ACTION_MIN_GPU = ACTION_MIN.to("cuda")
IDX_6D = torch.tensor([0, 1, 2, 3, 4, 6], dtype=torch.long, device="cuda")

CLAMP_MIN = torch.tensor([
    ACTION_MIN[0].item() + 2.0,
    ACTION_MIN[1].item() + 2.0,
    ACTION_MIN[2].item() + 2.0,
    ACTION_MIN[3].item() + 2.0,
    ACTION_MIN[4].item() + 2.0,
    ACTION_MIN[6].item(),
], device="cuda")
CLAMP_MAX = torch.tensor([
    ACTION_MAX[0].item() - 2.0,
    ACTION_MAX[1].item() - 2.0,
    ACTION_MAX[2].item() - 2.0,
    ACTION_MAX[3].item() - 2.0,
    ACTION_MAX[4].item() - 2.0,
    ACTION_MAX[6].item(),
], device="cuda")

# ==================== 摄像头 ====================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ==================== 主循环 ====================
print(f"\nDeploying task: '{current_task}'")
print("Press Ctrl+C to stop.\n")

last_action_6d = None
frame_times = []
profile_log = {"cam": [], "proc": [], "infer": [], "decode": [], "serial": []}

try:
    while True:
        t_cam_start = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            continue
        t_cam = time.perf_counter()

        if SHOW_DISPLAY:
            cv2.imshow("VLA Perception", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # 预处理
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        inputs = processor(vla_prompt, img_pil, return_tensors="pt").to("cuda")
        inputs["pixel_values"] = inputs["pixel_values"].to(VISION_DTYPE)
        t_proc = time.perf_counter()

        # 自回归推理
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, max_new_tokens=7, do_sample=False, use_cache=True)
        t_infer = time.perf_counter()

        # 全 GPU 解码
        action_tokens = generated_ids[0, -7:]
        action_bins = (vocab_size - 1 - action_tokens).float()
        action_7d = (action_bins / 254.0) * 2.0 - 1.0
        action_7d = torch.clamp(action_7d, -1.0, 1.0)
        action_fleshed = (action_7d + 1.0) / 2.0 * DENOM + ACTION_MIN_GPU
        target_action_6d = action_fleshed[IDX_6D]
        target_action_6d = torch.clamp(target_action_6d, CLAMP_MIN, CLAMP_MAX)

        if last_action_6d is None:
            last_action_6d = target_action_6d
        else:
            last_action_6d = SMOOTHING_FACTOR * target_action_6d + (1.0 - SMOOTHING_FACTOR) * last_action_6d

        result = last_action_6d.cpu()
        t_decode = time.perf_counter()

        if VERBOSE:
            print(f"[tokens] {action_tokens.tolist()}  "
                  f"[bins] {action_bins.int().tolist()}  "
                  f"[angles] {[f'{result[i].item():.1f}' for i in range(6)]}")

        action_dict = {f"{motor_names[i]}.pos": result[i].item() for i in range(6)}
        robot.send_action(action_dict)
        t_serial = time.perf_counter()

        # 耗时统计
        if PROFILE:
            profile_log["cam"].append((t_cam - t_cam_start) * 1000)
            profile_log["proc"].append((t_proc - t_cam) * 1000)
            profile_log["infer"].append((t_infer - t_proc) * 1000)
            profile_log["decode"].append((t_decode - t_infer) * 1000)
            profile_log["serial"].append((t_serial - t_decode) * 1000)

        dt = time.perf_counter() - t_cam_start
        frame_times.append(dt)
        if len(frame_times) % 10 == 0:
            avg_fps = 1.0 / (sum(frame_times[-10:]) / 10)
            parts = []
            if PROFILE:
                for k in ["cam", "proc", "infer", "decode", "serial"]:
                    avg_ms = sum(profile_log[k][-10:]) / len(profile_log[k][-10:])
                    parts.append(f"{k}={avg_ms:.0f}ms")
            print(f"  FPS: {avg_fps:.1f}  |  {'  '.join(parts)}")

except KeyboardInterrupt:
    print("\nEmergency stop triggered.")
finally:
    cap.release()
    cv2.destroyAllWindows()
    robot.disconnect()
    print("Arm safely disconnected.")
