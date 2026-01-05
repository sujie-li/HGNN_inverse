"""train_stage1.py
Stage 1 单独训练：运动状态 → 压力预测 (q,dq,ddq → Pa,Pb)

使用方法:
    python training/train_stage1.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from contextlib import nullcontext
try:
    from torch.amp import GradScaler
except Exception:
    from torch.cuda.amp import GradScaler
import numpy as np
import os
import json
import time
import warnings
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import HydraulicInverseModel
from utils.data_loader import create_dataloaders


def train_stage1(config):
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Mixed precision
    use_amp = torch.cuda.is_available()
    scaler = GradScaler('cuda') if use_amp else GradScaler('cuda', enabled=False)
    if use_amp:
        warnings.filterwarnings('ignore', message='.*TF32.*')
    
    # Load data
    print(f"\n[数据] {config['data']['train_file']}")
    train_loader, val_loader, test_loader, norm_stats, dt = create_dataloaders(
        train_path=config['data']['train_file'],
        test_path=config['data'].get('test_file', config['data']['train_file']),  # Use train as test if not specified
        batch_size=config['data']['batch_size'],
        window=config['data']['window'],
        downsample=config['data']['downsample'],
        device=device,
        num_workers=0,
        normalize=True,
        val_split=config['data'].get('val_split', 0.25),
        physics=config.get('physics', None)
    )
    
    # Move norm_stats to GPU
    if norm_stats is not None:
        for key in norm_stats:
            if isinstance(norm_stats[key], torch.Tensor):
                norm_stats[key] = norm_stats[key].to(device)
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model (only Stage 1)
    model = HydraulicInverseModel(
        window=config['model']['window'],
        hgnn_emb=config['model']['hgnn_emb'],
        hgnn_layers=config['model']['hgnn_layers'],
        hgnn_dropout=config['model']['hgnn_dropout'],
        stage2_hidden=[64],  # Dummy
        stage2_dropout=0.0,
        stage3_hidden=[64],  # Dummy
        stage3_dropout=0.0,
        output_range=(0, 1),
        use_ppump=config['model']['use_ppump']
    ).to(device)
    
    # Only train Stage 1
    stage1 = model.stage1
    params = sum(p.numel() for p in stage1.parameters())
    print(f"\n[模型] Stage 1 (HGNN): {params:,} params")
    
    # Optimizer
    optimizer = optim.Adam(
        stage1.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config['training']['scheduler_factor'],
        patience=config['training']['scheduler_patience'],
        min_lr=config['training']['scheduler_min_lr']
    )
    
    # Training loop
    best_loss = float('inf')
    patience_counter = 0
    patience = config['training']['patience']
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_rmse_Pa': [], 'train_rmse_Pb': [],
        'val_rmse_Pa': [], 'val_rmse_Pb': [],
        'train_r2_Pa': [], 'train_r2_Pb': [],
        'val_r2_Pa': [], 'val_r2_Pb': [],
        'learning_rate': []
    }
    
    save_dir = config['training']['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "=" * 80)
    print("开始训练 Stage 1")
    print("=" * 80)
    
    for epoch in range(config['training']['epochs']):
        t_start = time.time()
        
        # Train
        stage1.train()
        train_loss = 0.0
        train_mse_Pa = [0.0, 0.0, 0.0]
        train_mse_Pb = [0.0, 0.0, 0.0]
        n_train = 0
        
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v 
                     for k, v in batch.items()}
            
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                Pa_hat, Pb_hat = stage1(
                    q_win=batch['q_win'],
                    dq_win=batch['dq_win'],
                    ddq_curr=batch['ddq_curr'],
                    Ppump_win=batch['Ppump_win']
                )
                
                loss_Pa = nn.functional.mse_loss(Pa_hat, batch['Pa_curr'])
                loss_Pb = nn.functional.mse_loss(Pb_hat, batch['Pb_curr'])
                loss = loss_Pa + loss_Pb
            
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(stage1.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            
            bs = batch['Pa_curr'].shape[0]
            train_loss += loss.item() * bs
            
            # Per-cylinder MSE
            if norm_stats is not None:
                Pa_true_phys = (batch['Pa_curr'] * norm_stats['Pa_std'] + norm_stats['Pa_mean']) / 1e6
                Pa_pred_phys = (Pa_hat.detach() * norm_stats['Pa_std'] + norm_stats['Pa_mean']) / 1e6
                Pb_true_phys = (batch['Pb_curr'] * norm_stats['Pb_std'] + norm_stats['Pb_mean']) / 1e6
                Pb_pred_phys = (Pb_hat.detach() * norm_stats['Pb_std'] + norm_stats['Pb_mean']) / 1e6
                
                for i in range(3):
                    train_mse_Pa[i] += ((Pa_true_phys[:, i] - Pa_pred_phys[:, i]) ** 2).sum().item()
                    train_mse_Pb[i] += ((Pb_true_phys[:, i] - Pb_pred_phys[:, i]) ** 2).sum().item()
            
            n_train += bs
        
        train_loss /= n_train
        train_rmse_Pa = [(mse / n_train) ** 0.5 for mse in train_mse_Pa]
        train_rmse_Pb = [(mse / n_train) ** 0.5 for mse in train_mse_Pb]
        
        # Validation
        stage1.eval()
        val_loss = 0.0
        val_mse_Pa = [0.0, 0.0, 0.0]
        val_mse_Pb = [0.0, 0.0, 0.0]
        n_val = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                    Pa_hat, Pb_hat = stage1(
                        q_win=batch['q_win'],
                        dq_win=batch['dq_win'],
                        ddq_curr=batch['ddq_curr'],
                        Ppump_win=batch['Ppump_win']
                    )
                    
                    loss_Pa = nn.functional.mse_loss(Pa_hat, batch['Pa_curr'])
                    loss_Pb = nn.functional.mse_loss(Pb_hat, batch['Pb_curr'])
                    loss = loss_Pa + loss_Pb
                
                bs = batch['Pa_curr'].shape[0]
                val_loss += loss.item() * bs
                
                if norm_stats is not None:
                    Pa_true_phys = (batch['Pa_curr'] * norm_stats['Pa_std'] + norm_stats['Pa_mean']) / 1e6
                    Pa_pred_phys = (Pa_hat * norm_stats['Pa_std'] + norm_stats['Pa_mean']) / 1e6
                    Pb_true_phys = (batch['Pb_curr'] * norm_stats['Pb_std'] + norm_stats['Pb_mean']) / 1e6
                    Pb_pred_phys = (Pb_hat * norm_stats['Pb_std'] + norm_stats['Pb_mean']) / 1e6
                    
                    for i in range(3):
                        val_mse_Pa[i] += ((Pa_true_phys[:, i] - Pa_pred_phys[:, i]) ** 2).sum().item()
                        val_mse_Pb[i] += ((Pb_true_phys[:, i] - Pb_pred_phys[:, i]) ** 2).sum().item()
                
                n_val += bs
        
        val_loss /= n_val
        val_rmse_Pa = [(mse / n_val) ** 0.5 for mse in val_mse_Pa]
        val_rmse_Pb = [(mse / n_val) ** 0.5 for mse in val_mse_Pb]
        
        # Update scheduler
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record history
        history['train_loss'].append(float(train_loss))
        history['val_loss'].append(float(val_loss))
        history['train_rmse_Pa'].append(train_rmse_Pa)
        history['train_rmse_Pb'].append(train_rmse_Pb)
        history['val_rmse_Pa'].append(val_rmse_Pa)
        history['val_rmse_Pb'].append(val_rmse_Pb)
        history['learning_rate'].append(float(current_lr))
        
        # Print
        elapsed = time.time() - t_start
        gap = train_loss / (val_loss + 1e-8)
        status = '✓' if val_loss < best_loss else '✗'
        
        avg_rmse_Pa_train = sum(train_rmse_Pa) / 3
        avg_rmse_Pb_train = sum(train_rmse_Pb) / 3
        avg_rmse_Pa_val = sum(val_rmse_Pa) / 3
        avg_rmse_Pb_val = sum(val_rmse_Pb) / 3
        
        print(
            f"[Epoch {epoch+1:3d}/{config['training']['epochs']}] {status} "
            f"Loss: {train_loss:.6f}→{val_loss:.6f} | "
            f"RMSE(Pa/Pb): {avg_rmse_Pa_train:.4f}/{avg_rmse_Pb_train:.4f}→"
            f"{avg_rmse_Pa_val:.4f}/{avg_rmse_Pb_val:.4f} | "
            f"Gap: {gap:.2f} | {elapsed:.1f}s"
        )
        
        # Detailed report every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print("\n" + "=" * 80)
            print(f"详细指标 - Epoch {epoch+1}")
            print("=" * 80)
            print("训练集 RMSE (MPa):")
            print(f"  Pa:  1={train_rmse_Pa[0]:.4f}  2={train_rmse_Pa[1]:.4f}  3={train_rmse_Pa[2]:.4f}")
            print(f"  Pb:  1={train_rmse_Pb[0]:.4f}  2={train_rmse_Pb[1]:.4f}  3={train_rmse_Pb[2]:.4f}")
            print("验证集 RMSE (MPa):")
            print(f"  Pa:  1={val_rmse_Pa[0]:.4f}  2={val_rmse_Pa[1]:.4f}  3={val_rmse_Pa[2]:.4f}")
            print(f"  Pb:  1={val_rmse_Pb[0]:.4f}  2={val_rmse_Pb[1]:.4f}  3={val_rmse_Pb[2]:.4f}")
            print("=" * 80 + "\n")
        
        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'stage1_state_dict': stage1.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_loss,
                'norm_stats': norm_stats,
                'config': config
            }, os.path.join(save_dir, 'stage1_best.pt'))
            print(f"  → Best model saved (Val Loss: {best_loss:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[早停] {patience} epochs without improvement")
                break
    
    # Save history
    with open(os.path.join(save_dir, 'stage1_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "=" * 80)
    print("训练完成!")
    print(f"最佳验证损失: {best_loss:.6f}")
    print("=" * 80)
    print("\n运行评估脚本查看效果:")
    print("  python evaluation/evaluate_stage1.py")


if __name__ == "__main__":
    import argparse
    import yaml
    from pathlib import Path
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    args = parser.parse_args()
    
    # Resolve config path relative to script directory
    script_dir = Path(__file__).parent.parent  # code_python/
    config_path = script_dir / args.config
    
    if not config_path.exists():
        print(f"❌ 找不到配置文件: {config_path}")
        print(f"   当前工作目录: {Path.cwd()}")
        print(f"   脚本目录: {script_dir}")
        exit(1)
    
    # Load config
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Fix all data file paths to absolute paths
    if not Path(config['data']['train_file']).is_absolute():
        config['data']['train_file'] = str(script_dir / config['data']['train_file'])
    
    if 'test_file' in config['data'] and not Path(config['data']['test_file']).is_absolute():
        config['data']['test_file'] = str(script_dir / config['data']['test_file'])
    else:
        # For Stage 1 training, we don't need test set, use train as dummy
        config['data']['test_file'] = config['data']['train_file']
    
    train_stage1(config)
