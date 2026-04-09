import pandas as pd
import os
import yaml
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def load_results(csv_path):
    """加载训练结果CSV文件"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"文件 {csv_path} 不存在")
    return pd.read_csv(csv_path)


def load_args(yaml_path):
    """加载训练参数yaml文件"""
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"文件 {yaml_path} 不存在")
    with open(yaml_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def extract_key_metrics(df):
    """提取关键训练指标"""
    metrics = {}

    # 最终验证集指标
    final_epoch = df.iloc[-1]
    metrics['mAP@0.5'] = final_epoch['metrics/mAP50(B)']
    metrics['mAP@0.5:0.95'] = final_epoch['metrics/mAP50-95(B)']
    metrics['box_loss'] = final_epoch['val/box_loss']
    metrics['cls_loss'] = final_epoch['val/cls_loss']
    metrics['dfl_loss'] = final_epoch['val/dfl_loss']

    # 训练过程中的最低损失
    metrics['最低box_loss'] = df['train/box_loss'].min()
    metrics['最低cls_loss'] = df['train/cls_loss'].min()
    metrics['最低dfl_loss'] = df['train/dfl_loss'].min()

    # 平均学习率（使用实际列名lr/pg0）
    metrics['平均学习率'] = df['lr/pg0'].mean()

    return metrics


def compare_multiple_results(train_dirs):
    """对比多个训练结果"""
    all_metrics = {}
    all_dfs = {}
    all_args = {}

    # 加载所有训练结果
    for train_name, train_path in train_dirs.items():
        # 加载结果CSV
        csv_path = os.path.join(train_path, 'results.csv')
        if not os.path.exists(csv_path):
            print(f"警告: {train_name} 中未找到 results.csv 文件")
            continue
        df = load_results(csv_path)
        all_dfs[train_name] = df

        # 提取指标
        metrics = extract_key_metrics(df)
        all_metrics[train_name] = metrics

        # 加载args.yaml
        yaml_path = os.path.join(train_path, 'args.yaml')
        if os.path.exists(yaml_path):
            args = load_args(yaml_path)
            all_args[train_name] = args
            # 添加模型信息到指标
            if 'model' in args:
                metrics['模型'] = args['model']
        else:
            metrics['模型'] = '未知'

    # 创建对比表格
    compare_df = pd.DataFrame(all_metrics).T
    compare_df.index.name = '训练名称'

    return compare_df, all_dfs, all_args


def plot_all_metrics(all_dfs):
    """将所有指标绘制在一张图片中"""
    fig = plt.figure(figsize=(24, 18))
    gs = GridSpec(3, 2, figure=fig)

    # 定义要绘制的指标
    metrics = [
        ('metrics/mAP50(B)', 'mAP@0.5对比'),
        ('metrics/mAP50-95(B)', 'mAP@0.5:0.95对比'),
        ('val/box_loss', '验证集box_loss对比'),
        ('val/cls_loss', '验证集cls_loss对比'),
        ('val/dfl_loss', '验证集dfl_loss对比'),
        ('train/box_loss', '训练集box_loss对比')
    ]

    # 绘制子图
    for i, (metric_name, title) in enumerate(metrics):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        for train_name, df in all_dfs.items():
            if metric_name in df.columns:
                ax.plot(df['epoch'], df[metric_name], label=train_name, linewidth=0.7)
        ax.set_title(title, fontsize=16)
        ax.set_xlabel('训练轮数', fontsize=14)
        ax.set_ylabel(metric_name, fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    # 调整布局
    plt.tight_layout()
    plt.savefig('多训练结果对比图.png', dpi=300, bbox_inches='tight')
    print("图表已保存为: 多训练结果对比图.png")
    plt.close()


if __name__ == '__main__':
    # 结果目录 - train7到train14
    train_dirs = {
        'train7': 'runs\\detect\\train7',
        'train8': 'runs\\detect\\train8',
        'train9': 'runs\\detect\\train9',
        'train10': 'runs\\detect\\train10',
        'train11': 'runs\\detect\\train16',
        'train12': 'runs\\detect\\train17',
        'train13': 'runs\\detect\\train18',
        'train14': 'runs\\detect\\train19'
    }

    try:
        # 对比多个结果
        compare_df, all_dfs, all_args = compare_multiple_results(train_dirs)

        # 打印对比表格
        print("=== 多训练结果对比表 ===")
        print(compare_df.to_string())

        # 保存对比表格
        compare_df.to_csv('多训练结果对比.csv', encoding='utf-8-sig')
        print("\n对比表格已保存为: 多训练结果对比.csv")

        # 绘制所有指标对比图
        if all_dfs:
            plot_all_metrics(all_dfs)
        else:
            print("未找到任何有效的训练结果CSV文件")

    except Exception as e:
        print(f"错误: {e}")
        import traceback

        traceback.print_exc()