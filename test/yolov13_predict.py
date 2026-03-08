# from ultralytics import YOLO
#
# model = YOLO('yolov13n.pt')  # Replace with the desired model scale
# source = 'cat.jpg'  # 更改为自己的图片路径
# model.predict(source, save=True)  # 运行推理，并附加参数

from ultralytics import YOLO
import cv2
import torch

# 检查GPU是否可用并设置设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"使用设备: {device}")
# 加载YOLOv13n模型并启用GPU加速
model = YOLO('../yolov13n.pt')
model.to(device)
# 打开摄像头
cap = cv2.VideoCapture(0)  # 0表示默认摄像头
# 检查摄像头是否成功打开
if not cap.isOpened():
    print("无法打开摄像头")
    exit()
print("开始实时检测，按'q'键退出...")
while True:
    # 读取摄像头帧
    ret, frame = cap.read()

    if not ret:
        print("无法读取摄像头帧")
        break

    # 使用YOLO模型进行检测
    results = model(frame, device=device, verbose=False)

    # 在帧上绘制检测结果
    annotated_frame = results[0].plot()

    resized_frame = cv2.resize(annotated_frame, (800, 600))
    # 显示结果
    cv2.imshow('YOLOv13 实时检测', resized_frame)

    # 按'q'键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
# 释放资源
cap.release()
cv2.destroyAllWindows()
print("检测结束")
