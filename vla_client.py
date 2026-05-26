import cv2
import requests
import time

# 根据你之前测试的结果，前置摄像头大概率是 1
CAMERA_INDEX = 1 
SERVER_URL = "http://localhost:8000/predict"
# 你想让 VLA 执行的任务指令 (英文)
TASK_INSTRUCTION = "Grab the orange block" 

def main():
    print(f"📷 正在打开摄像头 {CAMERA_INDEX}...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("❌ 无法打开摄像头！")
        return

    print("✅ 摄像头已就绪。按下 'q' 键退出。")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法获取画面！")
                break

            # 在屏幕上显示摄像头当前看到的画面
            cv2.imshow("VLA Eye", frame)
            
            # 将 OpenCV 的 BGR 画面压缩编码为 JPG 字节流
            _, buffer = cv2.imencode('.jpg', frame)
            
            # 准备发送给大脑的数据包
            files = {'file': ('frame.jpg', buffer.tobytes(), 'image/jpeg')}
            data = {'prompt': TASK_INSTRUCTION}
            
            print(f"\n📡 正在发送请求: '{TASK_INSTRUCTION}'...")
            start_time = time.time()
            
            # 向 WSL2 发送 POST 请求
            try:
                response = requests.post(SERVER_URL, files=files, data=data, timeout=5)
                result = response.json()
                latency = time.time() - start_time
                
                print(f"🎯 大脑返回指令 (耗时 {latency:.2f}s):")
                # 打印出模型输出的 7D 坐标张量
                print(result['predicted_action_7D'])
                
            except requests.exceptions.RequestException as e:
                print(f"⚠️ 网络通信失败: {e}")

            # 为了防止把你显卡烧了或者请求堵塞，我们每 2 秒才让大脑思考一次
            time.sleep(2)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()