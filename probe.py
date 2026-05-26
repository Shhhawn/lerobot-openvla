import lerobot
import os
import pkgutil
import importlib

print(f"📍 当前 conda 环境中实际起效的 LeRobot 安装路径:\n{lerobot.__path__[0]}\n")
print("🔍 正在为你全域检索所有与【机器人、硬件、驱动、SO-100】相关的可用模块...")

modules_to_check = []
for item in pkgutil.walk_packages(lerobot.__path__, lerobot.__name__ + "."):
    name_lower = item.name.lower()
    # 筛选所有可能潜伏着机器人控制器的命名空间
    if any(k in name_lower for k in ["robot", "device", "so100", "follower", "manipulator"]):
        print(f" 📦 发现潜在模块: {item.name}")
        modules_to_check.append(item.name)

print("\n⚡ 正在尝试透视这些模块内部暴露的 Class 属性...")
for mod_name in modules_to_check:
    try:
        mod = importlib.import_module(mod_name)
        classes = [attr for attr in dir(mod) if attr[0].isupper() and not attr.startswith("_")]
        if classes:
            print(f" 💡 {mod_name} 内部包含的可用类: {classes}")
    except Exception:
        continue

print("\n📂 如果上述检索太浅，以下是 LeRobot 顶层核心目录结构:")
print(os.listdir(lerobot.__path__[0]))