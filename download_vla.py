import os

# 必须放在最前面！确保所有子线程、子模块启动前都强制走镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

# 配置下载参数
REPO_ID = "openvla/openvla-7b"
LOCAL_DIR = r"D:\Project\models\openvla-7b"

print(f"🚀 开始通过镜像源下载 {REPO_ID} ...")
print(f"📂 目标保存路径: {LOCAL_DIR}")
print("⏱️ 大模型体积约 14GB，正在建立多线程连接，请稍候...")

try:
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
        local_dir_use_symlinks=False,  # 彻底断绝软链接，直接下载真实实体文件文件，方便 WSL2 读取
        resume_download=True           # 支持断点续传，断网也不怕
    )
    print("\n🎉 【大功告成】模型已完美下载到 Windows 本地！")
    print("现在你可以回到 WSL2 里，毫无顾虑地跑起 vla_server.py 了！")

except Exception as e:
    print(f"\n❌ 下载发生异常: {e}")