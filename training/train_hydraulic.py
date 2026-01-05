"""train_hydraulic.py
逆向液压模型训练脚本
端到端训练: q,dq,ddq → Pa,Pb → Q → u

使用方法:
    python training/train_hydraulic.py --config configs/default.yaml

输出:
    - checkpoints/best_model.pt
    - checkpoints/training_history.json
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

from models import HydraulicInverseModel, HydraulicPhysicsLoss, get_cylinder_areas, compute_torque_arm
from utils.data_loader import create_dataloaders


class _R2Accumulator:
    """Streaming R² computation to avoid large tensor concatenation"""
    def __init__(self):
        self.n = 0
        self.sum_y = 0.0
        self.sum_y2 = 0.0
        self.sse = 0.0

    @torch.no_grad()
    def update(self, y_true: torch.Tensor, y_pred: torch.Tensor):
        y_true = y_true.detach().float().reshape(-1)
        y_pred = y_pred.detach().float().reshape(-1)
        self.n += y_true.numel()
        self.sum_y += y_true.sum().item()
        self.sum_y2 += (y_true * y_true).sum().item()
        diff = y_true - y_pred
        self.sse += (diff * diff).sum().item()

    def compute(self) -> float:
        if self.n <= 1:
            return 0.0
        sst = self.sum_y2 - (self.sum_y * self.sum_y) / max(self.n, 1)
        if sst <= 1e-12:
            return 0.0
        return float(1.0 - self.sse / (sst + 1e-12))


class Trainer:
    """Hydraulic Inverse Model Trainer"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

        self.use_amp = bool(config.get('training', {}).get('amp', True)) and self.device.type == 'cuda'
        self.non_blocking = bool(config.get('training', {}).get('non_blocking', True)) and self.device.type == 'cuda'
        try:
            self.scaler = GradScaler('cuda', enabled=self.use_amp)  # type: ignore[arg-type]
        except Exception:
            self.scaler = GradScaler(enabled=self.use_amp)
        if self.device.type == 'cuda':
            torch.backends.cudnn.benchmark = bool(config.get('training', {}).get('cudnn_benchmark', True))
            warnings.filterwarnings(
                "ignore",
                message=r"Please use the new API settings to control TF32 behavior.*",
            )
            try:
                torch.set_float32_matmul_precision('high')
            except Exception:
                pass
        
        print("=" * 70)
        print("初始化训练器")
        print("=" * 70)
        print(f"设备: {self.device}")
        print(f"AMP混合精度: {'开启' if self.use_amp else '关闭'}")

        # ========== 创建数据加载器 ========== 
        self.train_loader, self.val_loader, self.test_loader, self.norm_stats, self.dt = create_dataloaders(
            train_path=config['data']['train_file'],
            test_path=config['data']['test_file'],
            batch_size=config['data']['batch_size'],
            window=config['data']['window'],
            device=self.device,
            downsample=config['data'].get('downsample', 1),
            normalize=config['data'].get('normalize', True),
            val_split=config['data'].get('val_split', 0.25),
            physics=config.get('physics', None)
        )
        
        # ========== 将归一化统计信息移动到GPU ==========
        if self.norm_stats is not None:
            for key in self.norm_stats:
                if isinstance(self.norm_stats[key], dict):
                    for sub_key in self.norm_stats[key]:
                        if isinstance(self.norm_stats[key][sub_key], torch.Tensor):
                            self.norm_stats[key][sub_key] = self.norm_stats[key][sub_key].to(self.device)
                elif isinstance(self.norm_stats[key], torch.Tensor):
                    self.norm_stats[key] = self.norm_stats[key].to(self.device)
        
        # ========== 创建模型 ==========
        print("\n[模型]")
        self.model = HydraulicInverseModel(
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
        ).to(self.device)
        
        params = self.model.count_parameters()
        print(f"  阶段1 (HGNN): {params['stage1']:,} 参数")
        print(f"  阶段2 (MLP):  {params['stage2']:,} 参数")
        print(f"  阶段3 (MLP):  {params['stage3']:,} 参数")
        print(f"  总计:         {params['total']:,} 参数")
        
        # ========== 物理约束损失 ==========
        print("\n[物理约束]")
        Aa, Ab = get_cylinder_areas(self.device)
        self.physics_loss = HydraulicPhysicsLoss(
            Aa=Aa, Ab=Ab,
            beta=config['physics']['beta'],
            stroke=config['physics']['stroke'],
            V0=config['physics'].get('V0', 5e-5),
            Cd=config['physics']['Cd'],
            kv=config['physics']['kv'],
            rho=config['physics']['rho'],
            weights={
                'continuity': config['loss_weights']['continuity'],
                'valve_flow': config['loss_weights']['valve_flow']
            },
            norm_stats=self.norm_stats  # ✓ 传递归一化统计信息
        ).to(self.device)
        print(f"  连续性方程权重: {config['loss_weights']['continuity']}")
        print(f"  阀流量方程权重: {config['loss_weights']['valve_flow']}")
        
        # ========== 优化器 ==========
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # ========== 学习率调度器 ==========
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=config['training']['scheduler_factor'],
            patience=config['training']['scheduler_patience'],
            min_lr=config['training']['scheduler_min_lr']
        )
        
        # ========== 损失权重 ==========
        self.loss_weights = config['loss_weights']
        
        # ========== 训练状态 ==========
        self.epoch = 0
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.patience = config['training']['patience']
        
        # ========== 保存路径 ==========
        self.save_dir = config['training']['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)
        
        # ========== 训练历史 ==========
        self.history = {
            'train_loss': [],
            'train_loss_Pa': [],
            'train_loss_Pb': [],
            'train_loss_u': [],
            'train_loss_physics': [],
            'train_r2_Pa': [],
            'train_r2_Pb': [],
            'train_r2_u': [],
            'val_loss': [],
            'val_loss_Pa': [],
            'val_loss_Pb': [],
            'val_loss_u': [],
            'val_r2_Pa': [],
            'val_r2_Pb': [],
            'val_r2_u': [],
            'learning_rate': []
        }
        
        print("\n" + "=" * 70)

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type='cuda', dtype=torch.float16, enabled=True)
        return nullcontext()
    
    def train_epoch(self):
        """Train one epoch"""
        self.model.train()
        
        total_loss = 0.0
        loss_Pa_sum = 0.0
        loss_Pb_sum = 0.0
        loss_u_sum = 0.0
        loss_physics_sum = 0.0
        loss_physC_sum = 0.0
        loss_physV_sum = 0.0
        
        r2_Pa_acc = [_R2Accumulator() for _ in range(3)]
        r2_Pb_acc = [_R2Accumulator() for _ in range(3)]
        r2_u_acc = [_R2Accumulator() for _ in range(3)]

        mse_Pa_phys = [0.0, 0.0, 0.0]
        mse_Pb_phys = [0.0, 0.0, 0.0]
        rmse_Pa_phys = [0.0, 0.0, 0.0]
        rmse_Pb_phys = [0.0, 0.0, 0.0]
        num_samples = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # 将批次数据移至设备
            batch = {
                k: (v.to(self.device, non_blocking=self.non_blocking) if torch.is_tensor(v) else v)
                for k, v in batch.items()
            }

            bs = int(batch['Pa_curr'].shape[0])
            num_samples += bs

            # ========== 前向传播（AMP）==========
            # ✓ Teacher Forcing: 在训练时传递真实的压力导数
            with self._autocast():
                outputs = self.model(
                    q_win=batch['q_win'],
                    dq_win=batch['dq_win'],
                    ddq_curr=batch['ddq_curr'],
                    Ppump_win=batch['Ppump_win'],  # ✓ 传递历史窗口给Stage1
                    Ppump=batch['Ppump_curr'],      # 传递当前值给Stage2/3
                    Pa_prev=batch['Pa_prev'],
                    Pb_prev=batch['Pb_prev'],
                    dt=self.dt,
                    dPa_dt_true=batch['dPa_dt'],
                    dPb_dt_true=batch['dPb_dt']
                )

                # ========== 监督损失 ==========
                loss_Pa = nn.functional.mse_loss(outputs['Pa_hat'], batch['Pa_curr'])
                loss_Pb = nn.functional.mse_loss(outputs['Pb_hat'], batch['Pb_curr'])
                loss_u = nn.functional.mse_loss(outputs['u_hat'], batch['u_curr'])

            # ========== 物理约束损失（强制FP32，避免AMP数值问题）==========
            # 物理损失始终用FP32
            with nullcontext():
                if self.norm_stats is not None and 'q_std' in self.norm_stats and 'q_mean' in self.norm_stats:
                    q_phys = batch['q_curr'].float() * self.norm_stats['q_std'].float() + self.norm_stats['q_mean'].float()
                else:
                    q_phys = batch['q_curr'].float()
                Lf = compute_torque_arm(q_phys, self.device)

                outputs_fp32 = {k: (v.float() if torch.is_tensor(v) else v) for k, v in outputs.items()}
                loss_physics, physics_dict = self.physics_loss(
                    outputs=outputs_fp32,
                    dPa_dt_meas=batch['dPa_dt'].float(),
                    dPb_dt_meas=batch['dPb_dt'].float(),
                    q=batch['q_curr'].float(),
                    dq=batch['dq_curr'].float(),
                    Lf=Lf.float() if torch.is_tensor(Lf) else Lf,
                    Ppump=batch['Ppump_curr'].float()
                )

                if isinstance(physics_dict, dict):
                    if 'continuity' in physics_dict:
                        c = physics_dict['continuity']
                        loss_physC_sum += float(c.detach().float().item()) if torch.is_tensor(c) else float(c)
                    if 'valve_flow' in physics_dict:
                        v = physics_dict['valve_flow']
                        loss_physV_sum += float(v.detach().float().item()) if torch.is_tensor(v) else float(v)
            
            # ========== 调试：检测NaN/Inf ==========
            if torch.isnan(loss_physics) or torch.isinf(loss_physics):
                print(f"\n!!! 物理损失异常 !!!")
                print(f"  loss_physics: {loss_physics.item()}")
                print(f"  continuity: {physics_dict.get('continuity', 'N/A')}")
                print(f"  valve_flow: {physics_dict.get('valve_flow', 'N/A')}")
                print(f"  Pa_hat range: [{outputs['Pa_hat'].min().item():.2e}, {outputs['Pa_hat'].max().item():.2e}]")
                print(f"  Q_hat range: [{outputs['Q_hat'].min().item():.2e}, {outputs['Q_hat'].max().item():.2e}]")
                print(f"  u_hat range: [{outputs['u_hat'].min().item():.2e}, {outputs['u_hat'].max().item():.2e}]")
                raise ValueError("物理损失包含NaN或Inf，训练终止")
            
            # ========== 总损失 ==========
            loss = (
                self.loss_weights['Pa'] * loss_Pa.float() +
                self.loss_weights['Pb'] * loss_Pb.float() +
                self.loss_weights['u'] * loss_u.float() +
                loss_physics.float()
            )
            
            # ========== 反向传播 ==========
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            
            # 梯度裁剪
            if self.config['training'].get('grad_clip', 0) > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['grad_clip']
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # ========== 累计指标（分缸）==========
            # batch['Pa_curr'] shape: [batch_size, 3]
            for cyl_idx in range(3):
                r2_Pa_acc[cyl_idx].update(batch['Pa_curr'][:, cyl_idx], outputs['Pa_hat'][:, cyl_idx])
                r2_Pb_acc[cyl_idx].update(batch['Pb_curr'][:, cyl_idx], outputs['Pb_hat'][:, cyl_idx])
                r2_u_acc[cyl_idx].update(batch['u_curr'][:, cyl_idx], outputs['u_hat'][:, cyl_idx])
            
            # 累计物理单位MSE和RMSE（反归一化到Pa，然后转MPa显示）- 分缸
            if self.norm_stats is not None and 'Pa_std' in self.norm_stats:
                Pa_true_phys = (batch['Pa_curr'] * self.norm_stats['Pa_std'] + self.norm_stats['Pa_mean']) / 1e6  # [bs, 3] MPa
                Pa_pred_phys = (outputs['Pa_hat'].detach() * self.norm_stats['Pa_std'] + self.norm_stats['Pa_mean']) / 1e6
                Pb_true_phys = (batch['Pb_curr'] * self.norm_stats['Pb_std'] + self.norm_stats['Pb_mean']) / 1e6
                Pb_pred_phys = (outputs['Pb_hat'].detach() * self.norm_stats['Pb_std'] + self.norm_stats['Pb_mean']) / 1e6
                
                for cyl_idx in range(3):
                    Pa_err = Pa_true_phys[:, cyl_idx] - Pa_pred_phys[:, cyl_idx]
                    Pb_err = Pb_true_phys[:, cyl_idx] - Pb_pred_phys[:, cyl_idx]
                    mse_Pa_phys[cyl_idx] += (Pa_err ** 2).sum().item()
                    mse_Pb_phys[cyl_idx] += (Pb_err ** 2).sum().item()
                    rmse_Pa_phys[cyl_idx] += (Pa_err ** 2).sum().item()
                    rmse_Pb_phys[cyl_idx] += (Pb_err ** 2).sum().item()
            
            # ========== 统计 ==========
            total_loss += loss.item()
            loss_Pa_sum += loss_Pa.item()
            loss_Pb_sum += loss_Pb.item()
            loss_u_sum += loss_u.item()
            loss_physics_sum += loss_physics.item()
        
        # 平均损失和R²（分缸）
        n = len(self.train_loader)
        
        r2_Pa = [acc.compute() for acc in r2_Pa_acc]  # [cyl1, cyl2, cyl3]
        r2_Pb = [acc.compute() for acc in r2_Pb_acc]
        r2_u = [acc.compute() for acc in r2_u_acc]
        
        # 计算物理单位MSE和RMSE (MPa) - 分缸
        mse_Pa_mpa = [(mse / max(num_samples, 1)) for mse in mse_Pa_phys] if num_samples > 0 else [0.0, 0.0, 0.0]
        mse_Pb_mpa = [(mse / max(num_samples, 1)) for mse in mse_Pb_phys] if num_samples > 0 else [0.0, 0.0, 0.0]
        rmse_Pa_mpa = [(rmse / max(num_samples, 1)) ** 0.5 for rmse in rmse_Pa_phys] if num_samples > 0 else [0.0, 0.0, 0.0]
        rmse_Pb_mpa = [(rmse / max(num_samples, 1)) ** 0.5 for rmse in rmse_Pb_phys] if num_samples > 0 else [0.0, 0.0, 0.0]
        
        return {
            'total': total_loss / n,
            'Pa': loss_Pa_sum / n,
            'Pb': loss_Pb_sum / n,
            'u': loss_u_sum / n,
            'physics': loss_physics_sum / n,
            'physics_continuity': loss_physC_sum / n,
            'physics_valve_flow': loss_physV_sum / n,
            'r2_Pa': r2_Pa,  # [cyl1, cyl2, cyl3]
            'r2_Pb': r2_Pb,
            'r2_u': r2_u,
            'num_samples': num_samples,
            'mse_Pa_mpa': mse_Pa_mpa,  # [cyl1, cyl2, cyl3]
            'mse_Pb_mpa': mse_Pb_mpa,
            'rmse_Pa_mpa': rmse_Pa_mpa,  # [cyl1, cyl2, cyl3]
            'rmse_Pb_mpa': rmse_Pb_mpa
        }
    
    def validate(self):
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        loss_Pa_sum = 0.0
        loss_Pb_sum = 0.0
        loss_u_sum = 0.0
        
        r2_Pa_acc = [_R2Accumulator() for _ in range(3)]  # 3个缸
        r2_Pb_acc = [_R2Accumulator() for _ in range(3)]
        r2_u_acc = [_R2Accumulator() for _ in range(3)]
        
        # 物理单位误差累计（MPa）- 分缸
        mse_Pa_phys = [0.0, 0.0, 0.0]
        mse_Pb_phys = [0.0, 0.0, 0.0]
        rmse_Pa_phys = [0.0, 0.0, 0.0]
        rmse_Pb_phys = [0.0, 0.0, 0.0]
        num_samples = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                # 将批次数据移至设备
                batch = {
                    k: (v.to(self.device, non_blocking=self.non_blocking) if torch.is_tensor(v) else v)
                    for k, v in batch.items()
                }
                bs = int(batch['Pa_curr'].shape[0])
                num_samples += bs

                with self._autocast():
                    outputs = self.model(
                        q_win=batch['q_win'],
                        dq_win=batch['dq_win'],
                        ddq_curr=batch['ddq_curr'],
                        Ppump_win=batch.get('Ppump_win', None),
                        Ppump=batch['Ppump_curr'],
                        Pa_prev=batch['Pa_prev'],
                        Pb_prev=batch['Pb_prev'],
                        dt=self.dt
                    )

                    loss_Pa = nn.functional.mse_loss(outputs['Pa_hat'], batch['Pa_curr'])
                    loss_Pb = nn.functional.mse_loss(outputs['Pb_hat'], batch['Pb_curr'])
                    loss_u = nn.functional.mse_loss(outputs['u_hat'], batch['u_curr'])
                
                loss = (self.loss_weights['Pa'] * loss_Pa +
                        self.loss_weights['Pb'] * loss_Pb +
                        self.loss_weights['u'] * loss_u)
                
                # 累计指标（分缸）
                for cyl_idx in range(3):
                    r2_Pa_acc[cyl_idx].update(batch['Pa_curr'][:, cyl_idx], outputs['Pa_hat'][:, cyl_idx])
                    r2_Pb_acc[cyl_idx].update(batch['Pb_curr'][:, cyl_idx], outputs['Pb_hat'][:, cyl_idx])
                    r2_u_acc[cyl_idx].update(batch['u_curr'][:, cyl_idx], outputs['u_hat'][:, cyl_idx])
                
                # 累计物理单位MSE和RMSE（反归一化到Pa，然后转MPa显示）- 分缸
                if self.norm_stats is not None and 'Pa_std' in self.norm_stats:
                    Pa_true_phys = (batch['Pa_curr'] * self.norm_stats['Pa_std'] + self.norm_stats['Pa_mean']) / 1e6
                    Pa_pred_phys = (outputs['Pa_hat'] * self.norm_stats['Pa_std'] + self.norm_stats['Pa_mean']) / 1e6
                    Pb_true_phys = (batch['Pb_curr'] * self.norm_stats['Pb_std'] + self.norm_stats['Pb_mean']) / 1e6
                    Pb_pred_phys = (outputs['Pb_hat'] * self.norm_stats['Pb_std'] + self.norm_stats['Pb_mean']) / 1e6
                    
                    for cyl_idx in range(3):
                        Pa_err = Pa_true_phys[:, cyl_idx] - Pa_pred_phys[:, cyl_idx]
                        Pb_err = Pb_true_phys[:, cyl_idx] - Pb_pred_phys[:, cyl_idx]
                        mse_Pa_phys[cyl_idx] += (Pa_err ** 2).sum().item()
                        mse_Pb_phys[cyl_idx] += (Pb_err ** 2).sum().item()
                        rmse_Pa_phys[cyl_idx] += (Pa_err ** 2).sum().item()
                        rmse_Pb_phys[cyl_idx] += (Pb_err ** 2).sum().item()
                
                total_loss += loss.item()
                loss_Pa_sum += loss_Pa.item()
                loss_Pb_sum += loss_Pb.item()
                loss_u_sum += loss_u.item()

        r2_Pa = [acc.compute() for acc in r2_Pa_acc]  # [cyl1, cyl2, cyl3]
        r2_Pb = [acc.compute() for acc in r2_Pb_acc]
        r2_u = [acc.compute() for acc in r2_u_acc]
        
        # 计算物理单位MSE和RMSE (MPa) - 分缸
        mse_Pa_mpa = [(mse / max(num_samples, 1)) for mse in mse_Pa_phys] if num_samples > 0 else [0.0, 0.0, 0.0]
        mse_Pb_mpa = [(mse / max(num_samples, 1)) for mse in mse_Pb_phys] if num_samples > 0 else [0.0, 0.0, 0.0]
        rmse_Pa_mpa = [(rmse / max(num_samples, 1)) ** 0.5 for rmse in rmse_Pa_phys] if num_samples > 0 else [0.0, 0.0, 0.0]
        rmse_Pb_mpa = [(rmse / max(num_samples, 1)) ** 0.5 for rmse in rmse_Pb_phys] if num_samples > 0 else [0.0, 0.0, 0.0]
        
        n = len(self.val_loader)
        return {
            'total': total_loss / n,
            'Pa': loss_Pa_sum / n,
            'Pb': loss_Pb_sum / n,
            'u': loss_u_sum / n,
            'r2_Pa': r2_Pa,  # [cyl1, cyl2, cyl3]
            'r2_Pb': r2_Pb,
            'r2_u': r2_u,
            'num_samples': num_samples,
            'mse_Pa_mpa': mse_Pa_mpa,  # [cyl1, cyl2, cyl3]
            'mse_Pb_mpa': mse_Pb_mpa,
            'rmse_Pa_mpa': rmse_Pa_mpa,  # [cyl1, cyl2, cyl3]
            'rmse_Pb_mpa': rmse_Pb_mpa
        }
    
    def save_checkpoint(self, filename='checkpoint.pt'):
        """保存检查点"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'history': self.history,
            'config': self.config
        }
        path = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, path)
    
    def train(self):
        """训练主循环"""
        print("\n" + "=" * 70)
        print("开始训练")
        print("=" * 70)
        
        val_interval = self.config['training'].get('val_interval', 1)
        verbose = self.config['training'].get('verbose', 1)
        detail_interval = 10  # 每10轮显示一次详细分缸指标

        print("\n" + "=" * 80)
        print("开始训练")
        print("=" * 80)
        
        for epoch in range(self.config['training']['epochs']):
            self.epoch = epoch
            t_epoch_start = time.time()
            
            # 训练
            train_losses = self.train_epoch()
            
            # 是否进行验证
            do_validate = (epoch + 1) % val_interval == 0 or epoch == 0
            
            if do_validate:
                # 验证
                val_losses = self.validate()
                
                # 学习率调度
                self.scheduler.step(val_losses['total'])
                current_lr = self.optimizer.param_groups[0]['lr']
                
                # 记录历史
                self.history['train_loss'].append(train_losses['total'])
                self.history['train_loss_Pa'].append(train_losses['Pa'])
                self.history['train_loss_Pb'].append(train_losses['Pb'])
                self.history['train_loss_u'].append(train_losses['u'])
                self.history['train_loss_physics'].append(train_losses['physics'])
                self.history['val_loss'].append(val_losses['total'])
                self.history['val_loss_Pa'].append(val_losses['Pa'])
                self.history['val_loss_Pb'].append(val_losses['Pb'])
                self.history['val_loss_u'].append(val_losses['u'])
                self.history['val_r2_Pa'].append(val_losses['r2_Pa'])
                self.history['val_r2_Pb'].append(val_losses['r2_Pb'])
                self.history['val_r2_u'].append(val_losses['r2_u'])
                self.history['train_r2_Pa'].append(train_losses['r2_Pa'])
                self.history['train_r2_Pb'].append(train_losses['r2_Pb'])
                self.history['train_r2_u'].append(train_losses['r2_u'])
                self.history['learning_rate'].append(current_lr)
                
                # 计算gap和时间
                gap = train_losses['total'] / (val_losses['total'] + 1e-8)
                elapsed = time.time() - t_epoch_start
                improved = val_losses['total'] < self.best_loss
                status = '✓' if improved else '✗'
                
                # 计算平均RMSE（用于单行显示）
                avg_rmse_Pa_train = sum(train_losses['rmse_Pa_mpa']) / 3
                avg_rmse_Pb_train = sum(train_losses['rmse_Pb_mpa']) / 3
                avg_rmse_Pa_val = sum(val_losses['rmse_Pa_mpa']) / 3
                avg_rmse_Pb_val = sum(val_losses['rmse_Pb_mpa']) / 3

                # 单行显示核心指标
                print(
                    f"[Epoch {epoch+1:3d}/{self.config['training']['epochs']}] {status} "
                    f"Loss: {train_losses['total']:.6f}→{val_losses['total']:.6f} | "
                    f"RMSE(Pa/Pb): {avg_rmse_Pa_train:.4f}/{avg_rmse_Pb_train:.4f}→{avg_rmse_Pa_val:.4f}/{avg_rmse_Pb_val:.4f} | "
                    f"Gap: {gap:.2f} | {elapsed:.1f}s"
                )
                
                # 每10轮显示一次详细分缸指标
                if (epoch + 1) % detail_interval == 0 or epoch == 0:
                    print("\n" + "=" * 80)
                    print(f"详细指标（分缸）- Epoch {epoch+1}")
                    print("=" * 80)
                    print("训练集:")
                    print(f"  MSE  Pa:  1={train_losses['mse_Pa_mpa'][0]:.4f}  2={train_losses['mse_Pa_mpa'][1]:.4f}  3={train_losses['mse_Pa_mpa'][2]:.4f}  "
                          f"|  Pb:  1={train_losses['mse_Pb_mpa'][0]:.4f}  2={train_losses['mse_Pb_mpa'][1]:.4f}  3={train_losses['mse_Pb_mpa'][2]:.4f}")
                    print(f"  RMSE Pa:  1={train_losses['rmse_Pa_mpa'][0]:.4f}  2={train_losses['rmse_Pa_mpa'][1]:.4f}  3={train_losses['rmse_Pa_mpa'][2]:.4f}  "
                          f"|  Pb:  1={train_losses['rmse_Pb_mpa'][0]:.4f}  2={train_losses['rmse_Pb_mpa'][1]:.4f}  3={train_losses['rmse_Pb_mpa'][2]:.4f}")
                    print(f"  R²   Pa:  1={train_losses['r2_Pa'][0]:.4f}  2={train_losses['r2_Pa'][1]:.4f}  3={train_losses['r2_Pa'][2]:.4f}  "
                          f"|  Pb:  1={train_losses['r2_Pb'][0]:.4f}  2={train_losses['r2_Pb'][1]:.4f}  3={train_losses['r2_Pb'][2]:.4f}")
                    print("验证集:")
                    print(f"  MSE  Pa:  1={val_losses['mse_Pa_mpa'][0]:.4f}  2={val_losses['mse_Pa_mpa'][1]:.4f}  3={val_losses['mse_Pa_mpa'][2]:.4f}  "
                          f"|  Pb:  1={val_losses['mse_Pb_mpa'][0]:.4f}  2={val_losses['mse_Pb_mpa'][1]:.4f}  3={val_losses['mse_Pb_mpa'][2]:.4f}")
                    print(f"  RMSE Pa:  1={val_losses['rmse_Pa_mpa'][0]:.4f}  2={val_losses['rmse_Pa_mpa'][1]:.4f}  3={val_losses['rmse_Pa_mpa'][2]:.4f}  "
                          f"|  Pb:  1={val_losses['rmse_Pb_mpa'][0]:.4f}  2={val_losses['rmse_Pb_mpa'][1]:.4f}  3={val_losses['rmse_Pb_mpa'][2]:.4f}")
                    print(f"  R²   Pa:  1={val_losses['r2_Pa'][0]:.4f}  2={val_losses['r2_Pa'][1]:.4f}  3={val_losses['r2_Pa'][2]:.4f}  "
                          f"|  Pb:  1={val_losses['r2_Pb'][0]:.4f}  2={val_losses['r2_Pb'][1]:.4f}  3={val_losses['r2_Pb'][2]:.4f}")
                    print("=" * 80 + "\n")
                
                # 保存最佳模型
                if improved:
                    self.best_loss = val_losses['total']
                    self.patience_counter = 0
                    self.save_checkpoint('best_model.pt')
                    print(f"  → Best model saved (Val Loss: {self.best_loss:.6f})")
                else:
                    self.patience_counter += 1
                
                # 定期保存
                if (epoch + 1) % self.config['training'].get('save_interval', 10) == 0:
                    self.save_checkpoint(f'checkpoint_epoch{epoch+1}.pt')
                
                # 早停
                if self.config['training']['early_stop'] and self.patience_counter >= self.patience:
                    print(f"\n[早停] 触发早停 (Patience {self.patience} 未改进)")
                    break
            else:
                # 只训练，不验证
                print(
                    f"{epoch+1:5d} | {train_losses['total']:10.6f} | (validation skipped)"
                )
        
        # 保存最终模型
        self.save_checkpoint('final_model.pt')
        
        # 保存训练历史
        history_path = os.path.join(self.save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print("\n" + "=" * 70)
        print("训练完成!")
        print(f"最佳验证损失: {self.best_loss:.6f}")
        print("=" * 70)


def load_config(config_path='configs/default.yaml'):
    """加载配置文件"""
    import yaml
    import os
    from pathlib import Path
    
    # 处理None值，使用默认配置路径
    if config_path is None:
        config_path = 'configs/default.yaml'
    
    # 如果是相对路径，基于脚本所在目录解析
    if not os.path.isabs(config_path):
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(script_dir, config_path)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # ========== 修正数据路径（支持多种运行方式） ==========
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    code_python_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    current_dir = os.getcwd()  # 当前工作目录
    
    # 对于train_file和test_file，尝试多个可能的位置
    for key in ['train_file', 'test_file']:
        if key in config['data']:
            data_file = config['data'][key]
            
            # 检查可能的路径（按优先级排序）
            possible_paths = [
                os.path.join(code_python_dir, data_file),              # 1. code_python下的相对路径
                os.path.join(current_dir, 'code_python', data_file),   # 2. 当前目录/code_python/...
                os.path.join(current_dir, data_file),                  # 3. 当前目录下的相对路径
                os.path.join(project_root, data_file),                 # 4. 项目根目录下的相对路径
                os.path.join(project_root, 'code_python', data_file),  # 5. 项目根/code_python/...
                os.path.join(code_python_dir, 'data', os.path.basename(data_file))  # 6. code_python/data/文件名
            ]
            
            # 找到第一个存在的路径
            found = False
            for path in possible_paths:
                if os.path.exists(path):
                    config['data'][key] = path
                    found = True
                    break
            
            if not found:
                print(f"[警告] 找不到数据文件: {data_file}")
                print(f"  尝试过的路径:")
                for p in possible_paths:
                    print(f"    - {p}")

    
    # ========== 修正checkpoints保存路径 ==========
    save_dir = config['training'].get('save_dir', 'checkpoints')
    # 如果是相对路径，基于code_python_dir解析（而不是当前工作目录）
    if not os.path.isabs(save_dir):
        # 兼容用户把save_dir写成"code_python/checkpoints"的情况
        save_dir_norm = save_dir.replace('\\', '/').lstrip('./')
        if save_dir_norm.startswith('code_python/'):
            save_dir = save_dir_norm[len('code_python/'):]
        save_dir = os.path.join(code_python_dir, save_dir)
    
    # 更新config中的路径
    config['training']['save_dir'] = save_dir
    config['checkpoints_dir'] = Path(save_dir)
    
    return config


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='训练逆向液压模型')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 创建训练器
    trainer = Trainer(config)
    
    # 开始训练
    trainer.train()
