# hydraulic_model.py
# ==========================================
# 端到端液压逆向模型
# 整合三个阶段: 运动→压力→流量→阀信号
# 支持中间变量监督 + 物理约束损失
# ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hgnn_stage1 import MotionToPressureHGNN
from .mlp_stage2 import PressureToFlowMLP
from .mlp_stage3 import FlowToValveMLP


class HydraulicInverseModel(nn.Module):
    """
    端到端液压逆向模型
    
    数据流:
        q_win, dq_win, ddq → [HGNN] → Pa, Pb
                                        ↓
        + dPa/dt, dPb/dt (数值微分) → [MLP2] → Q
                                                ↓
        + ΔP (压差) ─────────────────→ [MLP3] → u
    
    特点:
        1. 端到端训练，一次前向传播
        2. 所有中间变量都可监督
        3. 支持物理约束损失
    """
    
    def __init__(self,
                 # 阶段1参数 (HGNN)
                 window=10,
                 hgnn_emb=64,
                 hgnn_layers=3,
                 hgnn_dropout=0.2,
                 # 阶段2参数 (MLP)
                 stage2_hidden=[128, 128, 64],
                 stage2_dropout=0.2,
                 # 阶段3参数 (MLP)
                 stage3_hidden=[64, 64],
                 stage3_dropout=0.2,
                 output_range=(-1, 1),
                 # 通用参数
                 use_ppump=True):
        super().__init__()
        
        self.window = window
        self.use_ppump = use_ppump
        
        # 阶段1: 运动 → 压力
        self.stage1 = MotionToPressureHGNN(
            window=window,
            emb_dim=hgnn_emb,
            n_layers=hgnn_layers,
            dropout=hgnn_dropout
        )
        
        # 阶段2: 压力 → 流量
        self.stage2 = PressureToFlowMLP(
            hidden_dims=stage2_hidden,
            dropout=stage2_dropout,
            use_ppump=use_ppump
        )
        
        # 阶段3: 流量 → 阀信号
        self.stage3 = FlowToValveMLP(
            hidden_dims=stage3_hidden,
            dropout=stage3_dropout,
            output_range=output_range
        )
    
    def forward(self, q_win, dq_win, ddq_curr, Ppump_win=None, Ppump=None,
                Pa_prev=None, Pb_prev=None, dt=0.01,
                dPa_dt_true=None, dPb_dt_true=None):
        """
        端到端前向传播
        
        Args:
            q_win: (B, W, 3) 关节角窗口
            dq_win: (B, W, 3) 关节速度窗口
            ddq_curr: (B, 3) 当前关节加速度
            Ppump_win: (B, W, 1) 泵压力历史窗口 (用于Stage1，捕捉压力动态)
            Ppump: (B, 1) 泵压力 (用于Stage2/3，计算压差)
            Pa_prev: (B, 3) 上一时刻的Pa (用于计算dP/dt)
            Pb_prev: (B, 3) 上一时刻的Pb
            dt: 时间步长 (秒)
            dPa_dt_true: (B, 3) 真实的Pa导数，用于Teacher Forcing (训练时提供)
            dPb_dt_true: (B, 3) 真实的Pb导数，用于Teacher Forcing (训练时提供)
        
        Returns:
            dict: 包含所有中间变量和最终输出
        """
        # ========== 阶段1: 运动 → 压力 ==========
        # ✓ 传递Ppump窗口给Stage1（而不是单时刻值）
        Pa_hat, Pb_hat = self.stage1(q_win, dq_win, ddq_curr, Ppump_win)
        
        # ========== 计算压力导数 ==========
        # ✓ Teacher Forcing: 如果提供了真实导数，使用真实导数（训练时）
        #   否则用预测压力计算导数（推理时）
        if dPa_dt_true is not None:
            # 训练时：使用真实导数，避免预测误差放大
            dPa_dt = dPa_dt_true
            dPb_dt = dPb_dt_true
        else:
            # 推理/测试时：用预测压力计算导数
            # ✓ 修复: 归一化数据需要除以归一化后的dt
            # 归一化的压力差 / 实际dt ≈ 归一化的dP/dt
            # 为保持量纲一致，使用dt=1.0（归一化时间步）
            if Pa_prev is not None and Pb_prev is not None:
                # 注意：这里的Pa_hat和Pa_prev都是归一化后的值
                # dt应该使用归一化的时间步长，这里简化为1个时间步
                dPa_dt = (Pa_hat - Pa_prev) / 1.0  # 归一化的导数
                dPb_dt = (Pb_hat - Pb_prev) / 1.0
            else:
                # 第一帧或无历史时，设为0
                dPa_dt = torch.zeros_like(Pa_hat)
                dPb_dt = torch.zeros_like(Pb_hat)
        
        # ========== 阶段2: 压力 → 流量 ==========
        q_curr = q_win[:, -1, :]   # 取窗口最后一帧
        dq_curr = dq_win[:, -1, :]
        
        Q_hat = self.stage2(Pa_hat, Pb_hat, dPa_dt, dPb_dt, q_curr, dq_curr, Ppump)
        
        # ========== 阶段3: 流量 → 阀信号 ==========
        # 压差: Ppump - Pa
        if Ppump is not None:
            delta_P = Ppump - Pa_hat  # (B, 3)
        else:
            delta_P = -Pa_hat  # 假设Ppump=0
        
        u_hat = self.stage3(Q_hat, delta_P, Ppump)
        
        # ========== 返回所有中间变量 ==========
        return {
            # 阶段1输出
            'Pa_hat': Pa_hat,
            'Pb_hat': Pb_hat,
            # 压力导数
            'dPa_dt': dPa_dt,
            'dPb_dt': dPb_dt,
            # 阶段2输出
            'Q_hat': Q_hat,
            # 阶段3输出
            'u_hat': u_hat,
            # 辅助变量
            'delta_P': delta_P,
            'q_curr': q_curr,
            'dq_curr': dq_curr
        }
    
    def forward_with_true_pressure(self, q_win, dq_win, ddq_curr, Ppump,
                                    Pa_true, Pb_true, dPa_dt_true, dPb_dt_true):
        """
        使用真实压力数据的前向传播
        
        用于阶段独立评估或分阶段训练
        阶段1使用网络预测，阶段2/3使用真实压力
        
        Returns:
            dict: 包含所有中间变量
        """
        # 阶段1: 运动 → 压力 (网络预测)
        Pa_hat, Pb_hat = self.stage1(q_win, dq_win, ddq_curr, Ppump)
        
        # 阶段2: 使用真实压力
        q_curr = q_win[:, -1, :]
        dq_curr = dq_win[:, -1, :]
        Q_hat = self.stage2(Pa_true, Pb_true, dPa_dt_true, dPb_dt_true, 
                           q_curr, dq_curr, Ppump)
        
        # 阶段3: 使用真实压力计算压差
        delta_P = Ppump - Pa_true
        u_hat = self.stage3(Q_hat, delta_P, Ppump)
        
        return {
            'Pa_hat': Pa_hat,
            'Pb_hat': Pb_hat,
            'Q_hat': Q_hat,
            'u_hat': u_hat,
            'delta_P': delta_P
        }
    
    def count_parameters(self):
        """统计各阶段参数量"""
        stage1_params = sum(p.numel() for p in self.stage1.parameters() if p.requires_grad)
        stage2_params = sum(p.numel() for p in self.stage2.parameters() if p.requires_grad)
        stage3_params = sum(p.numel() for p in self.stage3.parameters() if p.requires_grad)
        total = stage1_params + stage2_params + stage3_params
        
        return {
            'stage1': stage1_params,
            'stage2': stage2_params,
            'stage3': stage3_params,
            'total': total
        }


def build_hydraulic_model(config=None):
    """
    工厂函数: 根据配置构建模型
    """
    if config is None:
        config = {}
    
    default_config = {
        'window': 10,
        'hgnn_emb': 64,
        'hgnn_layers': 3,
        'hgnn_dropout': 0.2,
        'stage2_hidden': [128, 128, 64],
        'stage2_dropout': 0.2,
        'stage3_hidden': [64, 64],
        'stage3_dropout': 0.2,
        'output_range': (-1, 1),
        'use_ppump': True
    }
    
    # 合并用户配置
    for key in config:
        default_config[key] = config[key]
    
    return HydraulicInverseModel(**default_config)


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("端到端液压逆向模型测试")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    
    # 创建模型
    model = build_hydraulic_model({
        'window': 10,
        'hgnn_emb': 64,
        'hgnn_layers': 3
    }).to(device)
    
    # 统计参数量
    params = model.count_parameters()
    print(f"\n参数量:")
    print(f"  阶段1 (HGNN): {params['stage1']:,}")
    print(f"  阶段2 (MLP):  {params['stage2']:,}")
    print(f"  阶段3 (MLP):  {params['stage3']:,}")
    print(f"  总计:         {params['total']:,}")
    
    # 测试端到端前向传播
    print("\n--- 端到端前向传播测试 ---")
    B = 32
    W = 10
    
    q_win = torch.randn(B, W, 3, device=device)
    dq_win = torch.randn(B, W, 3, device=device)
    ddq_curr = torch.randn(B, 3, device=device)
    Ppump = torch.abs(torch.randn(B, 1, device=device)) * 10e6  # 正泵压
    Pa_prev = torch.abs(torch.randn(B, 3, device=device)) * 5e6
    Pb_prev = torch.abs(torch.randn(B, 3, device=device)) * 5e6
    
    outputs = model(q_win, dq_win, ddq_curr, Ppump, Pa_prev, Pb_prev, dt=0.01)
    
    print("输出变量:")
    for key, val in outputs.items():
        if isinstance(val, torch.Tensor):
            print(f"  {key}: {val.shape}")
    
    # 测试使用真实压力的前向传播
    print("\n--- 使用真实压力的前向传播测试 ---")
    Pa_true = torch.abs(torch.randn(B, 3, device=device)) * 5e6
    Pb_true = torch.abs(torch.randn(B, 3, device=device)) * 3e6
    dPa_dt_true = torch.randn(B, 3, device=device) * 1e6
    dPb_dt_true = torch.randn(B, 3, device=device) * 1e6
    
    outputs2 = model.forward_with_true_pressure(
        q_win, dq_win, ddq_curr, Ppump,
        Pa_true, Pb_true, dPa_dt_true, dPb_dt_true
    )
    
    print("输出变量:")
    for key, val in outputs2.items():
        if isinstance(val, torch.Tensor):
            print(f"  {key}: {val.shape}")
    
    print("\n✓ 测试通过!")
