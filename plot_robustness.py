import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 请在这里填入你跑出来的真实实验数据！
# ==========================================
x_labels = ['1-Shot', '3-Shot', '5-Shot', '10-Shot', 'Full']

# Baseline 的 均值 和 标准差
baseline_mean = [51.00, 59.04, 61.78, 72.22, 89.74]  # 替换0.0为你跑出的真实均值
baseline_std  = [12.79, 0.88, 4.92,  7.00, 1.39]  # 替换0.0为你跑出的标准差

# Proposed (解耦损失) 的 均值 和 标准差
proposed_mean = [52.81, 53.81, 73.89, 78.48, 90.59]  # 替换0.0为你跑出的真实均值
proposed_std  = [14.04, 4.40, 4.61,  3.40, 0.55]  # 替换0.0为你跑出的标准差

# ==========================================
# 画图逻辑 (学术期刊配色与风格)
# ==========================================
plt.style.use('seaborn-v0_8-paper')
fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

x_pos = np.arange(len(x_labels))

# 画带误差棒的折线图 (Errorbar)
# 你的方法：用醒目的暖色，实线
ax.errorbar(x_pos, proposed_mean, yerr=proposed_std, 
            fmt='-o', color='#e63946', linewidth=2.5, capsize=5, capthick=2, 
            markersize=8, label='Proposed (Robust Decoupling)')

# 对照组：用冷色，虚线
ax.errorbar(x_pos, baseline_mean, yerr=baseline_std, 
            fmt='--s', color='#457b9d', linewidth=2.5, capsize=5, capthick=2, 
            markersize=8, label='Baseline (Cross Entropy)')

# 设置坐标轴和网格
ax.set_xticks(x_pos)
ax.set_xticklabels(x_labels, fontweight='bold', fontsize=11)
ax.set_ylabel('Validation Accuracy (%)', fontweight='bold', fontsize=12)
ax.set_xlabel('Amount of Training Data', fontweight='bold', fontsize=12)
ax.set_ylim(30, 100) # 根据你的实际数据最低值调整这里

ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='lower right', fontsize=11, frameon=True, shadow=True)
plt.title('Robustness Comparison under Data Scarcity', fontweight='bold', fontsize=14, pad=15)

plt.tight_layout()
plt.savefig("robustness_curve.png")
print("✅ 鲁棒性折线图已生成：robustness_curve.png")
plt.show()