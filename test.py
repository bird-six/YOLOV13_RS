from ultralytics import YOLO

# 加载最佳模型
model = YOLO('runs/detect/train/weights/best.pt')

# 对测试图像进行预测
results = model.predict(
    source='VEDAI/images/test',  # 测试图像路径
    imgsz=512,
    conf=0.25,  # 置信度阈值
    save=True  # 保存预测结果
)