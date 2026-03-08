import os

# 定义labels目录路径
labels_dir = r"F:\PythonFiles\yolov13\VEDAI\labels"

# 遍历目录中的所有文件
for filename in os.listdir(labels_dir):
    # 检查是否是.txt文件
    if filename.endswith('.txt'):
        # 构建新文件名
        name_without_ext = os.path.splitext(filename)[0]
        new_filename = f"{name_without_ext}_co.txt"

        # 构建旧路径和新路径
        old_path = os.path.join(labels_dir, filename)
        new_path = os.path.join(labels_dir, new_filename)

        # 重命名文件
        os.rename(old_path, new_path)
        print(f"重命名: {filename} → {new_filename}")

print("所有文件重命名完成！")