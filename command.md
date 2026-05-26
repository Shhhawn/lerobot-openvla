windows 命令提示符（管理员打开）查看、绑定 usb 设备，并附加到 WSL2：
``` bash
# 查看所有usb
usbipd list

# 绑定usb设备
usbipd bind --busid <BUSID> # 如4-1

# 附加到WSL2
usbipd attach --wsl --busid <BUSID>
```


leader 臂控制 follower 臂
```bash
lerobot-teleoperate \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM1 \
    --robot.id=follower_arm \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM0 \
    --teleop.id=leader_arm
```

录制数据，任务：捡起橙色方块，放入灰色盒子中：
``` bash
lerobot-record \
   --robot.type=so100_follower \
   --robot.port=/dev/ttyACM1 \
   --robot.id=follower_arm \
   --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
   --teleop.type=so100_leader \
   --teleop.port=/dev/ttyACM0 \
   --teleop.id=leader_arm \
   --display_data=false \
   --dataset.repo_id=Shhawn/so100_pick_place_50 \
   --dataset.num_episodes=50 \
   --dataset.single_task="Grab the orange block and place it in the gray box" \
   --dataset.episode_time_s=20 \
   --dataset.reset_time_s=10 \
   --dataset.streaming_encoding=true \
   --play_sounds=false
```
> [!note] Windows CMD
> ``` bash
> lerobot-record --robot.type=so100_follower --robot.port=COM4 --robot.id=follower_arm --robot.cameras="{ front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" --teleop.type=so100_leader --teleop.port=COM5 --teleop.id=leader_arm --display_data=false --dataset.repo_id=Shhawn/so100_pick_place_two_cameras_50 --dataset.push_to_hub=false --dataset.root=../my_local_dataset --dataset.num_episodes=50 --dataset.single_task="Grab the orange block and place it in the gray box" --dataset.episode_time_s=20 --dataset.reset_time_s=10 --dataset.streaming_encoding=false --dataset.vcodec=h264_nvenc --play_sounds=false
> ```

接着上次录制的数据集继续录制：
``` bash
lerobot-record  \
   --robot.type=so100_follower  \
   --robot.port=/dev/ttyACM1  \
   --robot.id=follower_arm  \
   --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}"  \
   --teleop.type=so100_leader  \
   --teleop.port=/dev/ttyACM0  \
   --teleop.id=leader_arm  \
   --display_data=false  \
   --dataset.repo_id=Shhawn/so100_pick_place_50  \
   --dataset.root=/home/shhhawn/.cache/huggingface/lerobot/Shhawn/so100_pick_place_50  \
   --dataset.single_task="Grab the orange block and place it in the gray box"  \
   --dataset.num_episodes=50  \
   --dataset.episode_time_s=20  \
   --dataset.reset_time_s=10  \
   --dataset.streaming_encoding=true  \
   --dataset.push_to_hub=False  \
   --play_sounds=false  \
   --resume=true
```
> [!note] Windows CMD
> ``` bash
> lerobot-record --robot.type=so100_follower --robot.port=COM4 --robot.id=follower_arm --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30} }" --teleop.type=so100_leader --teleop.port=COM5 --teleop.id=leader_arm --display_data=true --dataset.repo_id=Shhawn/so100_vla_v2 --dataset.push_to_hub=false --dataset.root=D:/Project/lerobot/my_dataset_v2 --dataset.num_episodes=50 --dataset.episode_time_s=20 --dataset.reset_time_s=10 --dataset.streaming_encoding=false --dataset.vcodec=h264_nvenc --play_sounds=false --dataset.single_task="Push the orange block to the left" --resume=true
> ```


使用 ACT 进行训练：
``` bash
lerobot-train \
  --policy.type=act \
  --dataset.repo_id=Shhawn/so100_pick_place_50 \
  --policy.repo_id=Shhawn/so100_act_policy \
  --policy.push_to_hub=false \
  --steps=40000 \
  --save_freq=10000 \
  --eval_freq=10000 \
  --wandb.enable=false
```


测试
``` bash
lerobot-rollout \
 --strategy.type=base \
 --policy.path=/home/shhhawn/projects/lerobot/lerobot/outputs/train/2026-05-12/16-57-50_act/checkpoints/last/pretrained_model \
 --robot.type=so100_follower \
 --robot.id=follower_arm \
 --robot.port=/dev/ttyACM1 \
 --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
 --task="Grab the orange block and place it in the gray box" \
 --duration=30
```
> [!note] Windows CMD
> ``` bash
> lerobot-rollout --strategy.type=base --policy.path=D:\Project\lerobot\lerobot\my_policy\pretrained_model --robot.type=so100_follower --robot.id=follower_arm --robot.port=COM4 --robot.cameras="{ front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, side: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" --task="Grab the orange block and place it in the gray box" --duration=60 
> ```

导出 episode0 的可视化数据：
``` bash
lerobot-dataset-viz \
  --repo-id=Shhawn/so100_pick_place_50 \
  --root=/home/shhhawn/.cache/huggingface/lerobot/Shhawn/so100_pick_place_50 \
  --episode-index=0 \
  --save 1 \
  --output-dir episode0.rrd
```
在浏览器中打开https://app.rerun.io/，将当前目录下生成的 episode0.rrd 文件拖入其中即可看到数据集的可视化
![[lerobot复现_可视化数据集.png]]
修改代码中的 `--episode-index=0` 可以查看其他 episode 的数据，`--output-dir` 也要记得改

|任务名|episode|视频|
|---|---|---|
|Pick up the orange block |0~99 250~299|0~5、9|
|Push the orange block to the left |100~149 200~249 |6、8|
|Move the arm to the rest position |150~199 |7|



transformers version:

Version: 4.45.2



完整训练流程
阶段一：快速验方向（约 1 小时）

# Step 1: 500 步快速训练测试
python train_qlora_cloud.py \
    --model_path ./openvla-7b \
    --dataset_root ./my_dataset_v2 \
    --quick_test \
    --gradient_checkpointing \
    --batch_size 4 \
    --grad_accum 4

# Step 2: 接地检查（一票否决）
python check_visual_grounding.py \
    --model_path ./openvla-7b \
    --checkpoint ./vla_so100_checkpoints/checkpoint-500 \
    --dataset_root ./my_dataset_v2

# Step 3: 各任务误差评估
python validate_all.py stage3
决策点： 接地检查三项全过 + stage3 各任务误差 < 5° → 进阶段二。任一挂了 → 排查原因，不浪费几小时。

阶段二：完整训练（约 3-4 小时）

python train_qlora_cloud.py \
    --model_path ./openvla-7b \
    --dataset_root ./my_dataset_v2
每 200 步保存 checkpoint，训练中可另开终端抽检：


python check_visual_grounding.py \
    --model_path ./openvla-7b \
    --checkpoint ./vla_so100_checkpoints/checkpoint-XXXX \
    --dataset_root ./my_dataset_v2
阶段三：上机验证
下载最终 checkpoint 到本地 Windows，只取这两个文件：


vla_so100_checkpoints/checkpoint-XXXX/
├── adapter_model.safetensors
└── adapter_config.json
然后修改 vla_deploy.py：


LORA_CHECKPOINT = "D:/Project/lerobot/vla_so100_checkpoints/checkpoint-XXXX"

python vla_deploy.py
完整时间线

装依赖 (5分) → quick_test (30-60分) → 接地+stage3检查 (5分)
    ├─ 不过 → 排查
    └─ 通过 → 完整训练 (3-4小时) → 下载 → 上机部署
最快 1 小时就能上机看 500 步 checkpoint 的效果，验证基本反应后再跑完整训练。