"""evaluate_stage1.py
评估Stage 1 (HGNN压力预测)效果

输出:
- 验证集指标（MSE, RMSE, R²）
- 预测vs真值对比图（分缸显示）

使用方法:
    python evaluation/evaluate_stage1.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models import HydraulicInverseModel
from utils.data_loader import create_dataloaders


def main():
    SCRIPT_DIR = Path(__file__).parent.parent
    ckpt_path = SCRIPT_DIR / "checkpoints" / "stage1_best.pt"
    
    if not ckpt_path.exists():
        print(f"❌ 找不到检查点: {ckpt_path}")
        print("   请先运行: python training/train_stage1.py")
        return
    
    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    config = checkpoint['config']
    norm_stats = checkpoint['norm_stats']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Move norm_stats to device
    for key in norm_stats:
        if isinstance(norm_stats[key], torch.Tensor):
            norm_stats[key] = norm_stats[key].to(device)
    
    # Fix paths
    if not Path(config['data']['train_file']).is_absolute():
        config['data']['train_file'] = str(SCRIPT_DIR / config['data']['train_file'])
    if 'test_file' not in config['data'] or not Path(config['data']['test_file']).is_absolute():
        config['data']['test_file'] = config['data']['train_file']
    
    # Load data
    print(f"\n[数据] {config['data']['train_file']}")
    train_loader, val_loader, test_loader, _, _ = create_dataloaders(
        train_path=config['data']['train_file'],
        test_path=config['data']['test_file'],
        batch_size=config['data']['batch_size'],
        window=config['model']['window'],
        downsample=config['data']['downsample'],
        device=device,
        num_workers=0,
        normalize=True,
        val_split=config['data'].get('val_split', 0.25),
        physics=config.get('physics', None)
    )
    
    # Create model
    model = HydraulicInverseModel(
        window=config['model']['window'],
        hgnn_emb=config['model']['hgnn_emb'],
        hgnn_layers=config['model']['hgnn_layers'],
        hgnn_dropout=0.0,  # No dropout during eval
        stage2_hidden=[64],
        stage2_dropout=0.0,
        stage3_hidden=[64],
        stage3_dropout=0.0,
        output_range=(0, 1),
        use_ppump=config['model']['use_ppump']
    ).to(device)
    
    # Load weights
    model.stage1.load_state_dict(checkpoint['stage1_state_dict'])
    model.eval()
    
    print(f"✓ 加载模型 (Epoch {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.6f})")
    
    # Inference on validation set
    print("\n[评估验证集...]")
    
    Pa_preds = []
    Pa_trues = []
    Pb_preds = []
    Pb_trues = []
    
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            outputs = model.stage1(
                q_win=batch['q_win'],
                dq_win=batch['dq_win'],
                ddq_curr=batch['ddq_curr'],
                Ppump_win=batch['Ppump_win'],
                Ppump=batch['Ppump_curr']
            )
            
            # Denormalize to MPa
            Pa_pred_phys = (outputs['Pa_hat'] * norm_stats['Pa_std'] + norm_stats['Pa_mean']) / 1e6
            Pa_true_phys = (batch['Pa_curr'] * norm_stats['Pa_std'] + norm_stats['Pa_mean']) / 1e6
            Pb_pred_phys = (outputs['Pb_hat'] * norm_stats['Pb_std'] + norm_stats['Pb_mean']) / 1e6
            Pb_true_phys = (batch['Pb_curr'] * norm_stats['Pb_std'] + norm_stats['Pb_mean']) / 1e6
            
            Pa_preds.append(Pa_pred_phys.cpu().numpy())
            Pa_trues.append(Pa_true_phys.cpu().numpy())
            Pb_preds.append(Pb_pred_phys.cpu().numpy())
            Pb_trues.append(Pb_true_phys.cpu().numpy())
    
    Pa_preds = np.concatenate(Pa_preds, axis=0)  # [N, 3]
    Pa_trues = np.concatenate(Pa_trues, axis=0)
    Pb_preds = np.concatenate(Pb_preds, axis=0)
    Pb_trues = np.concatenate(Pb_trues, axis=0)
    
    print(f"验证集样本数: {len(Pa_preds)}")
    
    # Calculate metrics per cylinder
    print("\n" + "=" * 70)
    print("评估指标（分缸）- 物理单位 (MPa)")
    print("=" * 70)
    
    for i in range(3):
        Pa_err = Pa_trues[:, i] - Pa_preds[:, i]
        Pb_err = Pb_trues[:, i] - Pb_preds[:, i]
        
        mse_Pa = (Pa_err ** 2).mean()
        rmse_Pa = np.sqrt(mse_Pa)
        mae_Pa = np.abs(Pa_err).mean()
        
        ss_res_Pa = ((Pa_trues[:, i] - Pa_preds[:, i]) ** 2).sum()
        ss_tot_Pa = ((Pa_trues[:, i] - Pa_trues[:, i].mean()) ** 2).sum()
        r2_Pa = 1.0 - (ss_res_Pa / ss_tot_Pa) if ss_tot_Pa > 0 else 0.0
        
        mse_Pb = (Pb_err ** 2).mean()
        rmse_Pb = np.sqrt(mse_Pb)
        mae_Pb = np.abs(Pb_err).mean()
        
        ss_res_Pb = ((Pb_trues[:, i] - Pb_preds[:, i]) ** 2).sum()
        ss_tot_Pb = ((Pb_trues[:, i] - Pb_trues[:, i].mean()) ** 2).sum()
        r2_Pb = 1.0 - (ss_res_Pb / ss_tot_Pb) if ss_tot_Pb > 0 else 0.0
        
        print(f"\n缸 {i+1}:")
        print(f"  Pa:  RMSE={rmse_Pa:.4f} MPa | MAE={mae_Pa:.4f} MPa | R²={r2_Pa:.4f}")
        print(f"  Pb:  RMSE={rmse_Pb:.4f} MPa | MAE={mae_Pb:.4f} MPa | R²={r2_Pb:.4f}")
    
    print("=" * 70)
    
    # Overall metrics
    print("\n总体指标（所有缸平均）:")
    rmse_Pa_overall = np.sqrt(((Pa_trues - Pa_preds) ** 2).mean())
    rmse_Pb_overall = np.sqrt(((Pb_trues - Pb_preds) ** 2).mean())
    
    ss_res_Pa_all = ((Pa_trues - Pa_preds) ** 2).sum()
    ss_tot_Pa_all = ((Pa_trues - Pa_trues.mean()) ** 2).sum()
    r2_Pa_overall = 1.0 - (ss_res_Pa_all / ss_tot_Pa_all)
    
    ss_res_Pb_all = ((Pb_trues - Pb_preds) ** 2).sum()
    ss_tot_Pb_all = ((Pb_trues - Pb_trues.mean()) ** 2).sum()
    r2_Pb_overall = 1.0 - (ss_res_Pb_all / ss_tot_Pb_all)
    
    print(f"  Pa:  RMSE={rmse_Pa_overall:.4f} MPa | R²={r2_Pa_overall:.4f}")
    print(f"  Pb:  RMSE={rmse_Pb_overall:.4f} MPa | R²={r2_Pb_overall:.4f}")
    
    # Evaluation
    print("\n" + "=" * 70)
    print("评估结论")
    print("=" * 70)
    
    if r2_Pa_overall > 0.9 and r2_Pb_overall > 0.9:
        print("✓ Stage 1 效果优秀 (R² > 0.9)")
        print("  可以继续训练 Stage 2/3 或端到端微调")
    elif r2_Pa_overall > 0.7 and r2_Pb_overall > 0.7:
        print("⚠️  Stage 1 效果良好但可改进 (R² > 0.7)")
        print("  建议调整超参数或增加训练轮数")
    else:
        print("❌ Stage 1 效果较差 (R² < 0.7)")
        print("  需要检查：")
        print("  - 数据质量和归一化")
        print("  - 模型容量 (hgnn_emb, hgnn_layers)")
        print("  - 学习率和正则化")
    
    # Plot
    print("\n" + "=" * 70)
    print("生成对比图...")
    print("=" * 70)
    
    plots_dir = SCRIPT_DIR / "checkpoints" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), dpi=100)
    fig.suptitle('Stage 1 - Pressure Prediction (Validation Set)', fontsize=16, fontweight='bold')
    
    # Only plot first 2000 samples for clarity
    n_plot = min(2000, len(Pa_preds))
    x_axis = range(n_plot)
    
    for i in range(3):
        # Pa (left column)
        ax_pa = axes[i, 0]
        ax_pa.plot(x_axis, Pa_trues[:n_plot, i], 'k-', label='True', linewidth=1.5, alpha=0.6)
        ax_pa.plot(x_axis, Pa_preds[:n_plot, i], 'r--', label='Pred', linewidth=1.5)
        ax_pa.set_ylabel(f'Cylinder {i+1}\nPa (MPa)', fontsize=10)
        ax_pa.grid(True, linestyle=':', alpha=0.6)
        if i == 0:
            ax_pa.legend(loc='upper right', fontsize=9)
        if i == 2:
            ax_pa.set_xlabel('Sample Index', fontsize=10)
        
        # Pb (right column)
        ax_pb = axes[i, 1]
        ax_pb.plot(x_axis, Pb_trues[:n_plot, i], 'k-', label='True', linewidth=1.5, alpha=0.6)
        ax_pb.plot(x_axis, Pb_preds[:n_plot, i], 'b--', label='Pred', linewidth=1.5)
        ax_pb.set_ylabel(f'Cylinder {i+1}\nPb (MPa)', fontsize=10)
        ax_pb.grid(True, linestyle=':', alpha=0.6)
        if i == 0:
            ax_pb.legend(loc='upper right', fontsize=9)
        if i == 2:
            ax_pb.set_xlabel('Sample Index', fontsize=10)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    
    save_path = plots_dir / "stage1_prediction.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ 图片已保存: {save_path}")
    
    plt.show()
    
    print("\n" + "=" * 70)
    print("✓ 评估完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
