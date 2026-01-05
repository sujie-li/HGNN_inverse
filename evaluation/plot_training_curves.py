#!/usr/bin/env python
"""
plot_training_curves.py
- 可视化训练历史：损失、RMSE、R²曲线
- 自动适配分缸数据格式

用法：
python evaluation/plot_training_curves.py
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

# 从脚本位置找文件（无论从哪里运行都能找到）
SCRIPT_DIR = Path(__file__).parent.parent.absolute()
history_path = SCRIPT_DIR / "checkpoints" / "training_history.json"
plots_dir = SCRIPT_DIR / "checkpoints" / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("训练曲线可视化")
print("=" * 70)

# 加载训练历史
if not history_path.exists():
    print(f"❌ 找不到训练历史文件: {history_path}")
    print("   请先运行训练脚本生成 training_history.json")
    sys.exit(1)

with open(history_path, "r") as f:
    history = json.load(f)

print(f"✓ 加载训练历史: {history_path}")

# 检查数据格式
train_loss = history.get('train_loss', [])
val_loss = history.get('val_loss', [])

if len(train_loss) == 0:
    print("❌ 训练历史为空")
    sys.exit(1)

epochs = list(range(1, len(train_loss) + 1))
print(f"✓ 训练轮数: {len(epochs)}")

# 找出最佳验证损失
best_epoch = np.argmin(val_loss) + 1
best_val_loss = min(val_loss)
print(f"✓ 最佳Epoch: {best_epoch}, Val Loss: {best_val_loss:.6f}")

# 创建画布
fig = plt.figure(figsize=(16, 10))

# ============================================================================
# 1. 总损失曲线（左上）
# ============================================================================
ax1 = plt.subplot(2, 3, 1)
ax1.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2, alpha=0.8)
ax1.plot(epochs, val_loss, 'r-', label='Val Loss', linewidth=2, alpha=0.8)
ax1.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5, label=f'Best Epoch {best_epoch}')
ax1.set_xlabel('Epoch', fontsize=11)
ax1.set_ylabel('Total Loss', fontsize=11)
ax1.set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
ax1.legend(loc='best', fontsize=9)
ax1.grid(True, alpha=0.3)

# 计算并显示gap ratio
final_gap = train_loss[-1] / val_loss[-1] if val_loss[-1] > 1e-8 else float('inf')
gap_text = f"Final Gap: {final_gap:.2f}x"
ax1.text(0.05, 0.95, gap_text, transform=ax1.transAxes, 
         fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# ============================================================================
# 2. RMSE曲线 - Pa（右上）
# ============================================================================
ax2 = plt.subplot(2, 3, 2)
train_rmse_Pa = history.get('train_rmse_Pa_mpa', [])
val_rmse_Pa = history.get('val_rmse_Pa_mpa', [])

# 检查是否为分缸格式（列表的列表）
if len(train_rmse_Pa) > 0:
    if isinstance(train_rmse_Pa[0], list):
        # 分缸数据：绘制3条曲线
        train_rmse_Pa = np.array(train_rmse_Pa)  # shape: [epochs, 3]
        val_rmse_Pa = np.array(val_rmse_Pa)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝、橙、绿
        for i in range(3):
            ax2.plot(epochs, train_rmse_Pa[:, i], color=colors[i], linestyle='-', 
                     label=f'Train Cyl{i+1}', linewidth=1.5, alpha=0.7)
            ax2.plot(epochs, val_rmse_Pa[:, i], color=colors[i], linestyle='--', 
                     label=f'Val Cyl{i+1}', linewidth=1.5, alpha=0.7)
    else:
        # 非分缸数据：单条曲线
        ax2.plot(epochs, train_rmse_Pa, 'b-', label='Train', linewidth=2, alpha=0.8)
        ax2.plot(epochs, val_rmse_Pa, 'r--', label='Val', linewidth=2, alpha=0.8)

ax2.axvline(x=best_epoch, color='g', linestyle=':', alpha=0.5)
ax2.set_xlabel('Epoch', fontsize=11)
ax2.set_ylabel('RMSE (MPa)', fontsize=11)
ax2.set_title('RMSE - Pa (Rod-side Pressure)', fontsize=13, fontweight='bold')
ax2.legend(loc='best', fontsize=8, ncol=2)
ax2.grid(True, alpha=0.3)

# ============================================================================
# 3. RMSE曲线 - Pb（中上）
# ============================================================================
ax3 = plt.subplot(2, 3, 3)
train_rmse_Pb = history.get('train_rmse_Pb_mpa', [])
val_rmse_Pb = history.get('val_rmse_Pb_mpa', [])

if len(train_rmse_Pb) > 0:
    if isinstance(train_rmse_Pb[0], list):
        train_rmse_Pb = np.array(train_rmse_Pb)
        val_rmse_Pb = np.array(val_rmse_Pb)
        
        for i in range(3):
            ax3.plot(epochs, train_rmse_Pb[:, i], color=colors[i], linestyle='-', 
                     label=f'Train Cyl{i+1}', linewidth=1.5, alpha=0.7)
            ax3.plot(epochs, val_rmse_Pb[:, i], color=colors[i], linestyle='--', 
                     label=f'Val Cyl{i+1}', linewidth=1.5, alpha=0.7)
    else:
        ax3.plot(epochs, train_rmse_Pb, 'b-', label='Train', linewidth=2, alpha=0.8)
        ax3.plot(epochs, val_rmse_Pb, 'r--', label='Val', linewidth=2, alpha=0.8)

ax3.axvline(x=best_epoch, color='g', linestyle=':', alpha=0.5)
ax3.set_xlabel('Epoch', fontsize=11)
ax3.set_ylabel('RMSE (MPa)', fontsize=11)
ax3.set_title('RMSE - Pb (Piston-side Pressure)', fontsize=13, fontweight='bold')
ax3.legend(loc='best', fontsize=8, ncol=2)
ax3.grid(True, alpha=0.3)

# ============================================================================
# 4. R²曲线 - Pa（左下）
# ============================================================================
ax4 = plt.subplot(2, 3, 4)
train_r2_Pa = history.get('train_r2_Pa', [])
val_r2_Pa = history.get('val_r2_Pa', [])

if len(train_r2_Pa) > 0:
    if isinstance(train_r2_Pa[0], list):
        train_r2_Pa = np.array(train_r2_Pa)
        val_r2_Pa = np.array(val_r2_Pa)
        
        for i in range(3):
            ax4.plot(epochs, train_r2_Pa[:, i], color=colors[i], linestyle='-', 
                     label=f'Train Cyl{i+1}', linewidth=1.5, alpha=0.7)
            ax4.plot(epochs, val_r2_Pa[:, i], color=colors[i], linestyle='--', 
                     label=f'Val Cyl{i+1}', linewidth=1.5, alpha=0.7)
    else:
        ax4.plot(epochs, train_r2_Pa, 'b-', label='Train', linewidth=2, alpha=0.8)
        ax4.plot(epochs, val_r2_Pa, 'r--', label='Val', linewidth=2, alpha=0.8)

ax4.axvline(x=best_epoch, color='g', linestyle=':', alpha=0.5)
ax4.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
ax4.set_xlabel('Epoch', fontsize=11)
ax4.set_ylabel('R² Score', fontsize=11)
ax4.set_title('R² Score - Pa', fontsize=13, fontweight='bold')
ax4.legend(loc='best', fontsize=8, ncol=2)
ax4.grid(True, alpha=0.3)
ax4.set_ylim([max(0, ax4.get_ylim()[0]), 1.05])

# ============================================================================
# 5. R²曲线 - Pb（右下）
# ============================================================================
ax5 = plt.subplot(2, 3, 5)
train_r2_Pb = history.get('train_r2_Pb', [])
val_r2_Pb = history.get('val_r2_Pb', [])

if len(train_r2_Pb) > 0:
    if isinstance(train_r2_Pb[0], list):
        train_r2_Pb = np.array(train_r2_Pb)
        val_r2_Pb = np.array(val_r2_Pb)
        
        for i in range(3):
            ax5.plot(epochs, train_r2_Pb[:, i], color=colors[i], linestyle='-', 
                     label=f'Train Cyl{i+1}', linewidth=1.5, alpha=0.7)
            ax5.plot(epochs, val_r2_Pb[:, i], color=colors[i], linestyle='--', 
                     label=f'Val Cyl{i+1}', linewidth=1.5, alpha=0.7)
    else:
        ax5.plot(epochs, train_r2_Pb, 'b-', label='Train', linewidth=2, alpha=0.8)
        ax5.plot(epochs, val_r2_Pb, 'r--', label='Val', linewidth=2, alpha=0.8)

ax5.axvline(x=best_epoch, color='g', linestyle=':', alpha=0.5)
ax5.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
ax5.set_xlabel('Epoch', fontsize=11)
ax5.set_ylabel('R² Score', fontsize=11)
ax5.set_title('R² Score - Pb', fontsize=13, fontweight='bold')
ax5.legend(loc='best', fontsize=8, ncol=2)
ax5.grid(True, alpha=0.3)
ax5.set_ylim([max(0, ax5.get_ylim()[0]), 1.05])

# ============================================================================
# 6. 学习率曲线（中下）
# ============================================================================
ax6 = plt.subplot(2, 3, 6)
learning_rate = history.get('learning_rate', [])

if len(learning_rate) > 0:
    ax6.plot(epochs, learning_rate, 'purple', linewidth=2, marker='o', markersize=3)
    ax6.axvline(x=best_epoch, color='g', linestyle=':', alpha=0.5)
    ax6.set_xlabel('Epoch', fontsize=11)
    ax6.set_ylabel('Learning Rate', fontsize=11)
    ax6.set_title('Learning Rate Schedule', fontsize=13, fontweight='bold')
    ax6.set_yscale('log')
    ax6.grid(True, alpha=0.3)
    
    # 显示初始和最终学习率
    lr_text = f"Initial: {learning_rate[0]:.2e}\nFinal: {learning_rate[-1]:.2e}"
    ax6.text(0.95, 0.95, lr_text, transform=ax6.transAxes, 
             fontsize=9, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='lavender', alpha=0.5))
else:
    ax6.text(0.5, 0.5, 'Learning Rate\nNot Recorded', 
             transform=ax6.transAxes, ha='center', va='center',
             fontsize=12, color='gray')
    ax6.set_xlabel('Epoch', fontsize=11)
    ax6.set_ylabel('Learning Rate', fontsize=11)
    ax6.set_title('Learning Rate Schedule', fontsize=13, fontweight='bold')

# ============================================================================
# 总体标题和布局
# ============================================================================
fig.suptitle(f'Training History - Best Val Loss at Epoch {best_epoch}', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0.03, 1, 0.97])

# 保存图片
save_path = plots_dir / "training_curves.png"
plt.savefig(save_path, dpi=200, bbox_inches='tight')
print(f"\n✓ 训练曲线已保存至: {save_path}")

# ============================================================================
# 打印训练统计
# ============================================================================
print("\n" + "=" * 70)
print("训练统计")
print("=" * 70)
print(f"总轮数:         {len(epochs)}")
print(f"最佳Epoch:      {best_epoch}")
print(f"最佳Val Loss:   {best_val_loss:.6f}")
print(f"最终Train Loss: {train_loss[-1]:.6f}")
print(f"最终Val Loss:   {val_loss[-1]:.6f}")
print(f"最终Gap:        {final_gap:.2f}x")

if final_gap < 0.9:
    print("  → 状态: ✓ 轻微过拟合（可控）")
elif final_gap < 1.1:
    print("  → 状态: ✓ 良好拟合")
elif final_gap < 1.3:
    print("  → 状态: ⚠️  注意过拟合")
else:
    print("  → 状态: ❌ 严重过拟合（需要调整正则化）")

# 最终RMSE统计（如果是分缸数据，显示平均值）
if len(val_rmse_Pa) > 0:
    if isinstance(val_rmse_Pa[-1], list):
        final_rmse_Pa_avg = np.mean(val_rmse_Pa[-1])
        final_rmse_Pb_avg = np.mean(val_rmse_Pb[-1])
        print(f"\n最终RMSE (MPa, 平均):")
        print(f"  Pa: {final_rmse_Pa_avg:.4f} (缸1={val_rmse_Pa[-1][0]:.4f}, 缸2={val_rmse_Pa[-1][1]:.4f}, 缸3={val_rmse_Pa[-1][2]:.4f})")
        print(f"  Pb: {final_rmse_Pb_avg:.4f} (缸1={val_rmse_Pb[-1][0]:.4f}, 缸2={val_rmse_Pb[-1][1]:.4f}, 缸3={val_rmse_Pb[-1][2]:.4f})")
    else:
        print(f"\n最终RMSE (MPa):")
        print(f"  Pa: {val_rmse_Pa[-1]:.4f}")
        print(f"  Pb: {val_rmse_Pb[-1]:.4f}")

# 最终R²统计
if len(val_r2_Pa) > 0:
    if isinstance(val_r2_Pa[-1], list):
        final_r2_Pa_avg = np.mean(val_r2_Pa[-1])
        final_r2_Pb_avg = np.mean(val_r2_Pb[-1])
        print(f"\n最终R² (平均):")
        print(f"  Pa: {final_r2_Pa_avg:.4f} (缸1={val_r2_Pa[-1][0]:.4f}, 缸2={val_r2_Pa[-1][1]:.4f}, 缸3={val_r2_Pa[-1][2]:.4f})")
        print(f"  Pb: {final_r2_Pb_avg:.4f} (缸1={val_r2_Pb[-1][0]:.4f}, 缸2={val_r2_Pb[-1][1]:.4f}, 缸3={val_r2_Pb[-1][2]:.4f})")
    else:
        print(f"\n最终R²:")
        print(f"  Pa: {val_r2_Pa[-1]:.4f}")
        print(f"  Pb: {val_r2_Pb[-1]:.4f}")

print("=" * 70)
print("\n✓ 完成！可以使用图片查看器打开图片查看详细曲线")
print(f"  图片路径: {save_path.absolute()}")

# 可选：显示图片（本地运行）
try:
    plt.show()
except:
    pass
