import matplotlib.pyplot as plt
import numpy as np

# 实验数据
alpha_values = ['0.01', '0.05', '0.10', '0.50']
accuracies = [62.96, 73.89, 67.48, 65.19]
std_devs = [7.58, 4.61, 1.54, 3.34]

# 设置学术图表样式
plt.style.use('seaborn-v0_8-paper')
fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

x_pos = np.arange(len(alpha_values))

# 绘制带误差棒的折线图
# 使用醒目的颜色，突出 0.05 的最高点
ax.errorbar(x_pos, accuracies, yerr=std_devs, 
            fmt='-o', color='#2a9d8f', linewidth=2.5, capsize=6, capthick=2, 
            markersize=10, markerfacecolor='#e76f51', markeredgecolor='#e76f51',
            label='Validation Accuracy')

# 高亮最佳点
best_idx = 1
ax.annotate('Optimal Peak\n(73.89%)', 
            xy=(x_pos[best_idx], accuracies[best_idx]),
            xytext=(x_pos[best_idx] + 0.1, accuracies[best_idx] + 2.5),
            color='#e76f51', fontweight='bold', fontsize=12,
            arrowprops=dict(arrowstyle="->", color='#e76f51', lw=1.5))

# 坐标轴和标签设置
ax.set_xticks(x_pos)
ax.set_xticklabels(alpha_values, fontweight='bold', fontsize=12)
ax.set_xlabel(r'Decoupling Weight ($\alpha$)', fontweight='bold', fontsize=13)
ax.set_ylabel('Accuracy (%)', fontweight='bold', fontsize=13)

# 动态调整Y轴使得图表饱满
ax.set_ylim(50, 85)

# 优化网格与边框
ax.grid(True, linestyle='--', alpha=0.6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.title('Sensitivity Analysis of Decoupling Weight', fontweight='bold', fontsize=14, pad=15)

plt.tight_layout()
plt.savefig('alpha_sensitivity.png', bbox_inches='tight')
print("✅ Alpha 敏感度折线图已成功生成：alpha_sensitivity.png")
plt.show()