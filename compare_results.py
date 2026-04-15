import pandas as pd
import os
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

def compare_results(train1_path, train2_path):
    """对比两个训练结果"""
    # 加载结果
    df1 = load_results(os.path.join(train1_path, 'results.csv'))
    df2 = load_results(os.path.join(train2_path, 'results.csv'))
    
    # 提取指标
    metrics1 = extract_key_metrics(df1)
    metrics2 = extract_key_metrics(df2)
    
    # 创建对比表格
    compare_df = pd.DataFrame({
        '指标名称': list(metrics1.keys()),
        'train结果': list(metrics1.values()),
        'train2结果': list(metrics2.values())
    })
    
    # 计算差异
    compare_df['差异(train2 - train)'] = compare_df['train2结果'] - compare_df['train结果']
    
    return compare_df, df1, df2

def plot_all_metrics(df1, df2):
    """将所有指标绘制在一张图片中"""
    fig = plt.figure(figsize=(20, 15))
    gs = GridSpec(2, 2, figure=fig)
    
    # 定义要绘制的指标
    metrics = [
        ('metrics/mAP50(B)', 'mAP@0.5对比'),
        ('metrics/mAP50-95(B)', 'mAP@0.5:0.95对比'),
        ('val/box_loss', '验证集box_loss对比'),
        ('val/cls_loss', '验证集cls_loss对比')
    ]
    
    # 绘制子图
    for i, (metric_name, title) in enumerate(metrics):
        ax = fig.add_subplot(gs[i//2, i%2])
        ax.plot(df1['epoch'], df1[metric_name], label='train', linewidth=2)
        ax.plot(df2['epoch'], df2[metric_name], label='train2', linewidth=2)
        ax.set_title(title, fontsize=16)
        ax.set_xlabel('训练轮数', fontsize=14)
        ax.set_ylabel(metric_name, fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
    
    # 调整布局
    plt.tight_layout()
    plt.savefig('训练结果对比图.png', dpi=300, bbox_inches='tight')
    print("图表已保存为: 训练结果对比图.png")
    plt.close()

if __name__ == '__main__':
    # 结果目录
    train1_dir = 'runs\\detect\\train9'
    train2_dir = 'runs\\detect\\train20'
    
    try:
        # 对比结果
        compare_df, df1, df2 = compare_results(train1_dir, train2_dir)
        
        # 打印对比表格
        print("=== 训练结果对比表 ===")
        print(compare_df.to_string(index=False))
        
        # 保存对比表格
        compare_df.to_csv('训练结果对比.csv', index=False, encoding='utf-8-sig')
        print("\n对比表格已保存为: 训练结果对比.csv")
        
        # 绘制所有指标对比图
        plot_all_metrics(df1, df2)
        
    except Exception as e:
        print(f"错误: {e}")