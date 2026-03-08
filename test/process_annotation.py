# 处理annotation512.txt文件，提取每行的倒数第三个数字并进行集合统计

file_path = 'F:\\PythonFiles\\yolov13\\annotation512.txt'

# 存储倒数第三个数字的集合
third_last_numbers = set()

# 读取文件并处理每一行
with open(file_path, 'r', encoding='utf-8') as file:
    for line in file:
        # 分割行中的数据
        parts = line.strip().split()
        if len(parts) >= 3:  # 确保行有足够的数据
            # 提取倒数第三个数字
            third_last = parts[-3]
            print(third_last)
            third_last_numbers.add(third_last)

# 打印结果
print("倒数第三个数字的集合:")
print(sorted(third_last_numbers))
print(f"集合大小: {len(third_last_numbers)}")