import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# 加载你的数据集
ds = LeRobotDataset("Shhawn/so100_vla_pickup_01", root="D:/Project/lerobot/my_local_dataset")

print("📍 数据集元数据对象 Class:", type(ds.meta))
print("\n🔍 1. 正在全域检索元数据对象中可能包含【episode/数量】的属性名...")
for attr in dir(ds.meta):
    if not attr.startswith("_"):
        attr_lower = attr.lower()
        if "ep" in attr_lower or "num" in attr_lower or "count" in attr_lower or "total" in attr_lower:
            try:
                val = getattr(ds.meta, attr)
                # 过滤掉普通的方法函数，只打印数值或列表结构
                if not callable(val):
                    print(f" 💡 发现属性 ds.meta.{attr} = {val}")
            except Exception:
                continue

print("\n🔍 2. 正在越过元数据，直接探测底层索引映射表 (episode_data_index) 的真实键值...")
if hasattr(ds, "episode_data_index") and ds.episode_data_index is not None:
    print(f" 💡 episode_data_index 包含的键: {list(ds.episode_data_index.keys())}")
    
    # 动态获取当前数据集里到底包含多少个物理切片（Episode）
    if "episode_index" in ds.episode_data_index:
        ep_tensor = ds.episode_data_index["episode_index"]
        unique_eps = torch.unique(ep_tensor).tolist()
        print(f" 💡 物理总线上检测到的真实 Episode 编号列表 (共 {len(unique_eps)} 个):")
        print(f"    {unique_eps}")
        
        # 统计每一个 Episode 分别占用了多少帧，方便你对号入座
        print("\n📊 3. 正在为你逆向解析每个 Episode 的帧数区间...")
        for ep in unique_eps:
            mask = (ep_tensor == ep)
            indices = torch.nonzero(mask).flatten()
            start_f = indices[0].item()
            end_f = indices[-1].item()
            count_f = len(indices)
            print(f" 📦 Episode {ep}: 帧索引 {start_f} -> {end_f} (包含 {count_f} 帧数据)")
else:
    print(" ❌ 未在 ds 上发现 episode_data_index 属性。")