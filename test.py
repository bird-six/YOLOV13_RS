from ultralytics import YOLO
import torch

if __name__ == '__main__':
    # 检查是否有可用的GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 加载模型配置文件
    model = YOLO('ultralytics/cfg/models/v13/yolov13-CAFMAttention-CGDown-DSC3k2_DConv2Formers.yaml')

    # 加载预训练权重
    model.load('yolov13n.pt')  # 加载预训练权重

    # 训练模型
    results = model.train(
        data='vedai.yaml',  # 数据集配置文件
        epochs=200,          # 训练轮数
        imgsz=512,          # 输入图像大小
        batch=8,           # 批次大小
        device=device,       # 使用的设备
        workers=4,          # 数据加载的工作线程数
        optimizer='SGD',     # 优化器
        lr0=0.01,           # 初始学习率
        momentum=0.937,      # 动量
        weight_decay=0.0005,  # 权重衰减
        verbose=True         # 打印详细信息
    )

    print("Training completed!")
