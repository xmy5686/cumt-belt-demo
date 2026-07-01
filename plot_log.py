import numpy as np
import matplotlib.pyplot as plt


def plot_training_curves(epochs, train_acc, val_acc, l_total, l_task, l_decouple, output_name="training_curves.png"):
    # 设置全局绘图风格，适合学术论文
    plt.style.use('seaborn-v0_8-paper')
    # 高度从 6 增加到 7，为底部的图例腾出空间
    fig, ax1 = plt.subplots(figsize=(10, 7), dpi=300)

    # 第一根 Y 轴：绘制 Loss (左侧)
    color_total, color_task, color_dec = '#e63946', '#f4a261', '#e76f51'
    ax1.set_xlabel('Epochs', fontweight='bold')
    ax1.set_ylabel('Loss', color='black', fontweight='bold')
    
    # 提高数据线的层级 (zorder)
    l1 = ax1.plot(epochs, l_total, color=color_total, linestyle='-', linewidth=2, label='L_total (Total Loss)', zorder=3)
    l2 = ax1.plot(epochs, l_task, color=color_task, linestyle='--', linewidth=2, label='L_task (Classification)', zorder=3)
    l3 = ax1.plot(epochs, l_decouple, color=color_dec, linestyle=':', linewidth=2, label='L_decouple (Orthogonal)', zorder=3)
    ax1.tick_params(axis='y', labelcolor='black')
    
    # 网格线压到底层
    ax1.grid(True, linestyle='--', alpha=0.5, zorder=0)

    # 第二根 Y 轴：绘制 Accuracy (右侧)
    ax2 = ax1.twinx()
    color_train_acc, color_val_acc = '#2a9d8f', '#264653'
    ax2.set_ylabel('Accuracy', color='black', fontweight='bold')
    
    l4 = ax2.plot(epochs, train_acc, color=color_train_acc, linestyle='-', linewidth=2, marker='o', markersize=4, label='Train Accuracy', zorder=4)
    l5 = ax2.plot(epochs, val_acc, color=color_val_acc, linestyle='-', linewidth=2, marker='s', markersize=4, label='Validation Accuracy', zorder=4)
    ax2.tick_params(axis='y', labelcolor='black')

    # 标记最佳模型截断点 (Early Stopping)
    best_epoch_idx = np.argmax(val_acc)
    best_epoch = epochs[best_epoch_idx]
    best_val = val_acc[best_epoch_idx]
    
    # 垂直虚线压到底层
    ax2.axvline(x=best_epoch, color='gray', linestyle='-.', alpha=0.7, zorder=1)
    
    # 【核心修改 1】使用带箭头的气泡框，将文字移动到左下方空白区域
    ax2.annotate(f'Best Model\n(Epoch {best_epoch})', 
                 xy=(best_epoch, best_val),              # 箭头尖端对准最高点
                 xytext=(best_epoch - 6, best_val - 0.08), # 文字框所在坐标 (向左偏，向下偏)
                 arrowprops=dict(arrowstyle="->", color='#264653', lw=1.5, connectionstyle="arc3,rad=-0.2"),
                 horizontalalignment='center', color='#264653', fontweight='bold',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.85), # 白色半透明底框
                 zorder=5)

    # 【核心修改 2】合并图例并移到图表正下方
    lines = l1 + l2 + l3 + l4 + l5
    labels = [l.get_label() for l in lines]
    
    # bbox_to_anchor 的 y 设置为负数，ncol=3 分三列排布
    ax1.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.12), 
               ncol=3, frameon=True, shadow=True, borderpad=1)

    plt.title('Training Dynamics: Robust Decoupling Loss on CUMT-BeLT Dataset', fontweight='bold', pad=15)
    
    # 自动紧凑布局，并手动给底部留出 20% 的空白给图例
    fig.tight_layout()
    plt.subplots_adjust(bottom=0.22) 
    
    # 保存高分辨率图片
    plt.savefig(output_name)
    print(f"✅ 图表已成功生成并保存为: {output_name}")
    plt.show()


if __name__ == "__main__":
    # ============ 示例数据（用于测试） ============
    # 如果你有真实的训练日志，可以在这里替换为加载逻辑
    
    num_epochs = 50
    epochs = np.arange(1, num_epochs + 1)
    
    # 训练精度：从 0.5 逐渐升至 0.95
    train_acc = 0.5 + 0.45 * (1 - np.exp(-epochs / 10)) + np.random.randn(num_epochs) * 0.01
    train_acc = np.clip(train_acc, 0, 1)
    
    # 验证精度：略低于训练精度，在第 30 个 epoch 达到最佳
    val_acc = 0.45 + 0.40 * (1 - np.exp(-epochs / 10)) + np.random.randn(num_epochs) * 0.015
    val_acc = np.clip(val_acc, 0, 1)
    
    # 总损失：从 2.0 逐渐下降至 0.3
    l_total = 2.0 * np.exp(-epochs / 15) + 0.3 + np.random.randn(num_epochs) * 0.05
    
    # 任务损失：跟随总损失
    l_task = 1.5 * np.exp(-epochs / 15) + 0.2 + np.random.randn(num_epochs) * 0.03
    
    # 解耦损失：从 0.5 逐渐下降至 0.1
    l_decouple = 0.5 * np.exp(-epochs / 12) + 0.1 + np.random.randn(num_epochs) * 0.02
    
    # 绘制图表
    plot_training_curves(
        epochs=epochs,
        train_acc=train_acc,
        val_acc=val_acc,
        l_total=l_total,
        l_task=l_task,
        l_decouple=l_decouple,
        output_name="training_curves.png"
    )