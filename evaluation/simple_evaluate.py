# simple_evaluate.py
# 简单的模型评估和可视化脚本
# 在交互式窗口中显示预测值vs真值对比

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import argparse

# 设置matplotlib中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import HydraulicInverseModel
from utils.data_loader import create_dataloaders


def load_model_and_data(checkpoint_path='checkpoints/best_model.pt'):
    """加载模型和数据"""
    # 确保路径正确
    if not os.path.isabs(checkpoint_path):
        code_python_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        checkpoint_path = os.path.join(code_python_dir, checkpoint_path)
    
    print(f"[加载模型] {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[设备] {device}")
    
    # 修正数据路径
    code_python_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for key in ['train_file', 'test_file']:
        if key in config['data']:
            data_file = config['data'][key]
            if not os.path.isabs(data_file):
                config['data'][key] = os.path.join(code_python_dir, data_file)
    
    # 创建数据加载器
    print("\n[加载数据]")
    train_loader, val_loader, test_loader, norm_stats, dt = create_dataloaders(
        train_path=config['data']['train_file'],
        test_path=config['data']['test_file'],
        batch_size=config['data']['batch_size'],
        window=config['data']['window'],
        device=device,
        downsample=config['data'].get('downsample', 1),
        normalize=config['data'].get('normalize', True),
        val_split=config['data'].get('val_split', 0.25),
        physics=config.get('physics', None)
    )
    
    # 创建模型
    model = HydraulicInverseModel(
        window=config['model']['window'],
        hgnn_emb=config['model']['hgnn_emb'],
        hgnn_layers=config['model']['hgnn_layers'],
        hgnn_dropout=config['model']['hgnn_dropout'],
        stage2_hidden=config['model']['stage2_hidden'],
        stage2_dropout=config['model']['stage2_dropout'],
        stage3_hidden=config['model']['stage3_hidden'],
        stage3_dropout=config['model']['stage3_dropout'],
        output_range=tuple(config['model']['output_range']),
        use_ppump=config['model']['use_ppump']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 将归一化统计信息移动到设备
    if norm_stats is not None:
        for key in norm_stats:
            if isinstance(norm_stats[key], dict):
                for sub_key in norm_stats[key]:
                    if isinstance(norm_stats[key][sub_key], torch.Tensor):
                        norm_stats[key][sub_key] = norm_stats[key][sub_key].to(device)
            elif isinstance(norm_stats[key], torch.Tensor):
                norm_stats[key] = norm_stats[key].to(device)
    
    print(f"[模型加载完成] Epoch {checkpoint['epoch']}")
    
    return model, test_loader, norm_stats, dt, device


def predict_on_dataset(model, data_loader, norm_stats, dt, device):
    """在数据集上进行预测"""
    model.eval()
    
    all_Pa_true = []
    all_Pa_pred = []
    all_Pb_true = []
    all_Pb_pred = []
    all_u_true = []
    all_u_pred = []
    
    print("\n[预测中...]")
    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            # 将数据移到设备
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            # 前向传播
            outputs = model(
                q_win=batch['q_win'],
                dq_win=batch['dq_win'],
                ddq_curr=batch['ddq_curr'],
                Ppump_win=batch.get('Ppump_win', None),
                Ppump=batch['Ppump_curr'],
                Pa_prev=batch['Pa_prev'],
                Pb_prev=batch['Pb_prev'],
                dt=dt
            )
            
            # 反归一化到物理单位 (MPa)
            if norm_stats is not None and 'Pa_std' in norm_stats:
                Pa_true = (batch['Pa_curr'] * norm_stats['Pa_std'] + norm_stats['Pa_mean']) / 1e6
                Pa_pred = (outputs['Pa_hat'] * norm_stats['Pa_std'] + norm_stats['Pa_mean']) / 1e6
                Pb_true = (batch['Pb_curr'] * norm_stats['Pb_std'] + norm_stats['Pb_mean']) / 1e6
                Pb_pred = (outputs['Pb_hat'] * norm_stats['Pb_std'] + norm_stats['Pb_mean']) / 1e6
            else:
                Pa_true = batch['Pa_curr']
                Pa_pred = outputs['Pa_hat']
                Pb_true = batch['Pb_curr']
                Pb_pred = outputs['Pb_hat']
            
            u_true = batch['u_curr']
            u_pred = outputs['u_hat']
            
            # 累积结果
            all_Pa_true.append(Pa_true.cpu())
            all_Pa_pred.append(Pa_pred.cpu())
            all_Pb_true.append(Pb_true.cpu())
            all_Pb_pred.append(Pb_pred.cpu())
            all_u_true.append(u_true.cpu())
            all_u_pred.append(u_pred.cpu())
    
    # 合并所有batch
    Pa_true = torch.cat(all_Pa_true, dim=0).numpy()  # [N, 3]
    Pa_pred = torch.cat(all_Pa_pred, dim=0).numpy()  # [N, 3]
    Pb_true = torch.cat(all_Pb_true, dim=0).numpy()  # [N, 3]
    Pb_pred = torch.cat(all_Pb_pred, dim=0).numpy()  # [N, 3]
    u_true = torch.cat(all_u_true, dim=0).numpy()    # [N, 3]
    u_pred = torch.cat(all_u_pred, dim=0).numpy()    # [N, 3]
    
    print(f"[预测完成] 共 {len(Pa_true)} 个样本")
    print(f"[数据形状] Pa: {Pa_true.shape}, Pb: {Pb_true.shape}, u: {u_true.shape}")
    
    return Pa_true, Pa_pred, Pb_true, Pb_pred, u_true, u_pred


def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-10))
    
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2}


def plot_comparison(Pa_true, Pa_pred, Pb_true, Pb_pred, u_true, u_pred):
    """绘制预测值vs真值对比图（分3个缸）"""
    print("\n[生成对比图...]")
    
    # Pa_true/pred shape: [N, 3], 每列对应一个缸
    n_samples = Pa_true.shape[0]
    
    # 计算每个缸的指标
    print("\n" + "=" * 60)
    print("评估指标汇总（分缸）")
    print("=" * 60)
    
    for i in range(3):
        Pa_metrics = calculate_metrics(Pa_true[:, i], Pa_pred[:, i])
        Pb_metrics = calculate_metrics(Pb_true[:, i], Pb_pred[:, i])
        u_metrics = calculate_metrics(u_true[:, i], u_pred[:, i])
        
        print(f"\n缸 {i+1}:")
        print(f"  Pa:  RMSE={Pa_metrics['RMSE']:.4f} MPa | MAE={Pa_metrics['MAE']:.4f} MPa | R²={Pa_metrics['R2']:.4f}")
        print(f"  Pb:  RMSE={Pb_metrics['RMSE']:.4f} MPa | MAE={Pb_metrics['MAE']:.4f} MPa | R²={Pb_metrics['R2']:.4f}")
        print(f"  u:   RMSE={u_metrics['RMSE']:.4f}     | MAE={u_metrics['MAE']:.4f}     | R²={u_metrics['R2']:.4f}")
    
    print("=" * 60)
    
    # 创建图形 - 每个缸一行，共3行
    fig = plt.figure(figsize=(20, 12))
    
    # 只取前500个点绘制（避免太密集）
    n_plot = min(18500, n_samples)
    indices = np.arange(n_plot)
    
    cylinder_names = ['Cylinder 1', 'Cylinder 2', 'Cylinder 3']
    
    for i in range(3):
        # 计算当前缸的指标
        Pa_metrics = calculate_metrics(Pa_true[:, i], Pa_pred[:, i])
        Pb_metrics = calculate_metrics(Pb_true[:, i], Pb_pred[:, i])
        u_metrics = calculate_metrics(u_true[:, i], u_pred[:, i])
        
        # Pa时间序列
        ax1 = plt.subplot(3, 4, i*4 + 1)
        ax1.plot(indices, Pa_true[:n_plot, i], 'b-', label='True', alpha=0.8, linewidth=1)
        ax1.plot(indices, Pa_pred[:n_plot, i], 'r--', label='Pred', alpha=0.8, linewidth=1)
        ax1.set_xlabel('Sample')
        ax1.set_ylabel('Pa (MPa)')
        ax1.set_title(f'{cylinder_names[i]} - Pa\nRMSE={Pa_metrics["RMSE"]:.3f} MPa, R2={Pa_metrics["R2"]:.3f}')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Pb时间序列
        ax2 = plt.subplot(3, 4, i*4 + 2)
        ax2.plot(indices, Pb_true[:n_plot, i], 'b-', label='True', alpha=0.8, linewidth=1)
        ax2.plot(indices, Pb_pred[:n_plot, i], 'r--', label='Pred', alpha=0.8, linewidth=1)
        ax2.set_xlabel('Sample')
        ax2.set_ylabel('Pb (MPa)')
        ax2.set_title(f'{cylinder_names[i]} - Pb\nRMSE={Pb_metrics["RMSE"]:.3f} MPa, R2={Pb_metrics["R2"]:.3f}')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # u时间序列
        ax3 = plt.subplot(3, 4, i*4 + 3)
        ax3.plot(indices, u_true[:n_plot, i], 'b-', label='True', alpha=0.8, linewidth=1)
        ax3.plot(indices, u_pred[:n_plot, i], 'r--', label='Pred', alpha=0.8, linewidth=1)
        ax3.set_xlabel('Sample')
        ax3.set_ylabel('Valve u')
        ax3.set_title(f'{cylinder_names[i]} - Valve\nRMSE={u_metrics["RMSE"]:.3f}, R2={u_metrics["R2"]:.3f}')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        # 散点图（Pa）
        ax4 = plt.subplot(3, 4, i*4 + 4)
        ax4.scatter(Pa_true[:, i], Pa_pred[:, i], alpha=0.3, s=2)
        min_val = min(Pa_true[:, i].min(), Pa_pred[:, i].min())
        max_val = max(Pa_true[:, i].max(), Pa_pred[:, i].max())
        ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax4.set_xlabel('True Pa (MPa)')
        ax4.set_ylabel('Pred Pa (MPa)')
        ax4.set_title(f'{cylinder_names[i]} - Pa Scatter\nR2={Pa_metrics["R2"]:.3f}')
        ax4.grid(True, alpha=0.3)
        ax4.axis('equal')
    
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='简单评估脚本')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                        help='模型检查点路径')
    args = parser.parse_args()
    
    # 加载模型和数据
    model, test_loader, norm_stats, dt, device = load_model_and_data(args.checkpoint)
    
    # 预测
    Pa_true, Pa_pred, Pb_true, Pb_pred, u_true, u_pred = predict_on_dataset(
        model, test_loader, norm_stats, dt, device
    )
    
    # 可视化
    plot_comparison(Pa_true, Pa_pred, Pb_true, Pb_pred, u_true, u_pred)


if __name__ == '__main__':
    main()
