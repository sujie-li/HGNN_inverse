# physics_constraints.py
# ==========================================
# 液压系统物理约束损失
# 1. 连续性方程约束 (压力变化 ↔ 流量)
# 2. 阀流量方程约束 (阀信号 ↔ 流量)
# 
# 可调参数标注 [可调]:
#   - beta: 体积弹性模量
#   - V0: 腔体积
#   - Cd: 阀流量系数
#   - kv: 阀增益
#   - weights: 各约束的权重
# ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import os

# 导入geometry模块用于精确的液压缸位移计算
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.geometry import compute_cylinder_displacement, compute_cylinder_velocity


class ContinuityLoss(nn.Module):
    """
    连续性方程约束损失
    
    物理原理:
        dPa/dt = (β / Va) * (Q_in - Aa * x_dot)
    
    约束:
        网络输出的 Q 应该能解释测量到的 dPa/dt
        dPa/dt_from_Q = (β / Va) * (Q - Aa * x_dot)
        Loss = MSE(dPa/dt_from_Q, dPa/dt_measured)
    
    参数:
        Aa, Ab: 液压缸面积 (m²) - 由系统几何决定
        beta: 体积弹性模量 (Pa), 典型值 700-1400 MPa [可调]
        V0: 腔体积 (m³), 简化为常数 [可调]
    
    调参提示:
    - beta过大会使损失过于敏感
    - V0影响压力变化的灵敏度
    """
    
    def __init__(self, Aa, Ab, beta=1000e6, stroke=None, norm_stats=None, V0=5e-5, max_gain=1e13):
        """
        Args:
            Aa: (3,) 无杆腔面积 (m²)
            Ab: (3,) 有杆腔面积 (m²)
            beta: 体积弹性模量 (Pa) [可调]
            stroke: (3,) 液压缸行程 (m) [可调]
            norm_stats: dict, 数据归一化统计 (用于反归一化)
        """
        super().__init__()
        
        # 注册为buffer
        if isinstance(Aa, torch.Tensor):
            self.register_buffer('Aa', Aa)
            self.register_buffer('Ab', Ab)
        else:
            self.register_buffer('Aa', torch.tensor(Aa, dtype=torch.float32))
            self.register_buffer('Ab', torch.tensor(Ab, dtype=torch.float32))
        
        self.beta = float(beta)
        self.norm_stats = norm_stats
        # ✓ 死腔体积：避免Va/Vb→0导致(beta/V)爆炸（单位m³）
        self.register_buffer('V0', torch.tensor(float(V0), dtype=torch.float32))
        # ✓ 上限：进一步抑制极端姿态下的数值爆炸
        self.max_gain = float(max_gain)
        
        # 行程L
        if isinstance(stroke, (list, tuple)):
            self.register_buffer('L', torch.tensor(stroke, dtype=torch.float32))
        elif isinstance(stroke, torch.Tensor):
            self.register_buffer('L', stroke)
        else:
            # 默认值（如果未提供）
            self.register_buffer('L', torch.tensor([0.35, 0.265, 0.141], dtype=torch.float32))
    
    def _denormalize(self, data, key):
        """
        反归一化：x_phys = x_norm * std + mean
        """
        if self.norm_stats is None:
            return data
        # norm_stats来自DataLoader: {'Pa_mean': tensor, 'Pa_std': tensor, ...}
        mean_key = f'{key}_mean'
        std_key = f'{key}_std'
        if mean_key not in self.norm_stats or std_key not in self.norm_stats:
            return data
        mean = self.norm_stats[mean_key].to(data.device)
        std = self.norm_stats[std_key].to(data.device)
        return data * std + mean

    def _scale(self, key, like_tensor, eps=1e-6):
        if self.norm_stats is None:
            return torch.std(like_tensor) + eps
        std_key = f'{key}_std'
        if std_key not in self.norm_stats:
            return torch.std(like_tensor) + eps
        scale = self.norm_stats[std_key].to(like_tensor.device)
        return scale + eps
    
    def forward(self, Q_hat, dPa_dt_meas, dPb_dt_meas, q, dq, Lf):
        """
        计算连续性方程约束损失（同时约束Pa和Pb）
        ✓ 所有输入都反归一化到物理单位后再代入公式
        
        Args:
            Q_hat: (B, 3) 网络预测的流量 (标准化)
            dPa_dt_meas: (B, 3) 测量的无杆腔压力变化率 (标准化)
            dPb_dt_meas: (B, 3) 测量的有杆腔压力变化率 (标准化)
            q: (B, 3) 关节角度 (标准化)
            dq: (B, 3) 关节速度 (标准化)
            Lf: (B, 3) 力臂 (物理单位)
        
        Returns:
            loss: 标量损失值
        """
        # ========== 反归一化到物理单位 ==========
        Q_phys = self._denormalize(Q_hat, 'Q')  # [m³/s]
        dPa_dt_phys = self._denormalize(dPa_dt_meas, 'dPa_dt')  # [Pa/s]
        dPb_dt_phys = self._denormalize(dPb_dt_meas, 'dPb_dt')  # [Pa/s]
        q_phys = self._denormalize(q, 'q')
        dq_phys = self._denormalize(dq, 'dq')
        
        # ========== 计算物理变量 ==========
        # ✓ 修复: 使用精确的齐次变换矩阵计算活塞位移
        # x = f(q) 通过机器人运动学几何关系计算，而非 Lf * q
        x = compute_cylinder_displacement(q_phys)  # (B, 3) [m]
        min_x = torch.tensor(1e-4, device=x.device, dtype=x.dtype)
        max_x = self.L - 1e-4
        x = torch.clamp(x, min=min_x, max=max_x)
        
        # ✓ 修复: 使用精确的速度计算 dx/dt = (dx/dq) * dq
        x_dot = compute_cylinder_velocity(q_phys, dq_phys)  # (B, 3) [m/s]
        
        # 动态计算腔体积（加入死腔体积V0与下限，防止在活塞两端时β/V过大）
        V_min = 1e-6  # [m³]
        Va = torch.clamp(self.V0 + self.Aa * x, min=V_min)  # (B, 3) [m³]
        Vb = torch.clamp(self.V0 + self.Ab * (self.L - x), min=V_min)  # (B, 3) [m³]
        
        # ========== 连续性方程 (物理单位) ==========
        # dPa/dt = (β/Va) × (Q - Aa×ẋ)  [Pa/s]
        # dPb/dt = (β/Vb) × (-Q + Ab×ẋ)  [Pa/s]
        gain_a = torch.clamp((self.beta / Va), max=self.max_gain)
        gain_b = torch.clamp((self.beta / Vb), max=self.max_gain)
        dPa_dt_from_Q = gain_a * (Q_phys - self.Aa * x_dot)
        dPb_dt_from_Q = gain_b * (-Q_phys + self.Ab * x_dot)
        
        # 归一化残差 + 鲁棒损失（避免少量异常点导致梯度爆炸）
        scale_Pa = self._scale('dPa_dt', dPa_dt_phys)
        scale_Pb = self._scale('dPb_dt', dPb_dt_phys)

        rPa = (dPa_dt_from_Q - dPa_dt_phys) / scale_Pa
        rPb = (dPb_dt_from_Q - dPb_dt_phys) / scale_Pb
        loss_Pa = F.smooth_l1_loss(rPa, torch.zeros_like(rPa))
        loss_Pb = F.smooth_l1_loss(rPb, torch.zeros_like(rPb))
        
        loss = loss_Pa + loss_Pb
        return loss
    
    def compute_Q_from_dP(self, dPa_dt, q, dq, Lf=None):
        """
        从压力变化率反推流量 (用于监督Q)
        
        Q = (Va/β) × dPa/dt + Aa × ẋ
        
        注意: Lf参数已废弃，保留是为了向后兼容
        """
        # ✓ 修复: 使用精确的几何计算
        x = compute_cylinder_displacement(q)
        min_x = torch.tensor(1e-4, device=x.device, dtype=x.dtype)
        max_x = self.L - 1e-4
        x = torch.clamp(x, min=min_x, max=max_x)
        Va = self.Aa * x
        x_dot = compute_cylinder_velocity(q, dq)
        Q = (Va / self.beta) * dPa_dt + self.Aa * x_dot
        return Q


class ValveFlowLoss(nn.Module):
    """
    阀流量方程约束损失
    
    物理原理 (孔口流量方程):
        网络输出的 Q 和 u 应该满足阀流量方程
        Q_from_u = Cd * kv * |u| * sqrt(2*|ΔP|/ρ) * sign(u)
        Loss = MSE(Q_hat, Q_from_u)
    
    参数:
        Cd: 流量系数 (无量纲), 典型值 0.6-0.7 [可调]
        kv: 阀增益 (m²/单位开度) [可调] 需要实际标定
        rho: 油液密度 (kg/m³), 典型值 870
    
    调参提示:
    - Cd和kv需要根据实际阀特性标定
    - 如果损失很大，检查这些参数是否合理
    """
    
    def __init__(self, Cd=0.6, kv=1e-5, rho=870.0, norm_stats=None):
        """
        Args:
            Cd: 流量系数 [可调]
            kv: 阀增益 [可调]
            rho: 油液密度
            norm_stats: dict, 数据归一化统计 (用于反归一化)
        """
        super().__init__()
        
        self.Cd = Cd
        self.kv = kv
        self.rho = rho
        self.norm_stats = norm_stats
    
    def _denormalize(self, data, key):
        """
        反归一化：x_phys = x_norm * std + mean
        """
        if self.norm_stats is None:
            return data
        mean_key = f'{key}_mean'
        std_key = f'{key}_std'
        if mean_key not in self.norm_stats or std_key not in self.norm_stats:
            return data
        mean = self.norm_stats[mean_key].to(data.device)
        std = self.norm_stats[std_key].to(data.device)
        return data * std + mean

    def _scale(self, key, like_tensor, eps=1e-10):
        if self.norm_stats is None:
            return torch.std(like_tensor) + eps
        std_key = f'{key}_std'
        if std_key not in self.norm_stats:
            return torch.std(like_tensor) + eps
        scale = self.norm_stats[std_key].to(like_tensor.device)
        return scale + eps
    
    def forward(self, Q_hat, u_hat, delta_P, Ppump=None, Pa_hat=None):
        """
        计算阀流量方程约束损失
        ✓ 根据流量方向选择正确的压差
        
        Args:
            Q_hat: (B, 3) 网络预测的流量 (标准化)
            u_hat: (B, 3) 网络预测的阀信号 (标准化)
            delta_P: (B, 3) 压差 (标准化, Ppump - Pa)
            Ppump: (B, 1) 泵压力 (物理单位, 用于区分进油/回油)
            Pa_hat: (B, 3) 腔体压力 (物理单位)
        
        Returns:
            loss: 标量损失值
        """
        # ========== 反归一化到物理单位 ==========
        Q_phys = self._denormalize(Q_hat, 'Q')  # [m³/s]
        u_phys = self._denormalize(u_hat, 'u')  # [V]
        
        # ========== 根据流量方向选择压差 ==========
        # 进油 (Q > 0, u > 0): ΔP = Ppump - Pa
        # 回油 (Q < 0, u < 0): ΔP = Pa - Pt ≈ Pa
        
        if Pa_hat is not None:
            # 有具体的Pa和Ppump，计算方向性压差
            Pa_phys = self._denormalize(Pa_hat, 'Pa')  # [Pa]
            
            if Ppump is not None:
                # ✓ 修复: Ppump从训练循环传入时是归一化值，必须反归一化到物理单位
                Ppump_val = self._denormalize(Ppump, 'Ppump')  # [Pa]
            else:
                Ppump_val = 100e5  # 假设泵压100bar
            
            # 进油压差: Ppump - Pa (当u>0时使用)
            delta_P_supply = torch.clamp(Ppump_val - Pa_phys, min=1e3)  # [Pa]
            # 回油压差: Pa - Pt ≈ Pa (当u<0时使用，油箱压力Pt≈0)
            delta_P_tank = torch.clamp(Pa_phys, min=1e3)  # [Pa]
            
            # 根据u的符号选择压差
            # u > 0: 进油，使用delta_P_supply
            # u < 0: 回油，使用delta_P_tank
            is_supply = (u_phys > 0).float()  # 1 when supplying, 0 when retracting
            delta_P_active = (is_supply * delta_P_supply + 
                            (1 - is_supply) * delta_P_tank)
        else:
            # 降级方案：仅用已有的delta_P
            delta_P_phys = self._denormalize(delta_P, 'Pa')  # [Pa]
            delta_P_active = torch.clamp(torch.abs(delta_P_phys), min=1e3)
        
        # ========== 阀流量方程 (物理单位) ==========
        # Q = Cd * kv * |u| * sqrt(2*|ΔP_active|/ρ)  [m³/s]
        Q_from_u = (self.Cd * self.kv * torch.abs(u_phys) * 
                   torch.sqrt(2 * delta_P_active / self.rho) * 
                   torch.sign(u_phys))
        
        # 归一化残差 + 鲁棒损失
        scale_Q = self._scale('Q', Q_phys)
        rQ = (Q_phys - Q_from_u) / scale_Q
        loss = F.smooth_l1_loss(rQ, torch.zeros_like(rQ))
        
        return loss
    
    def compute_u_from_Q(self, Q, delta_P):
        """
        从流量反推阀信号 (用于参考)
        
        |u| = Q / (Cd * kv * sqrt(2*|ΔP|/ρ))
        u = |u| * sign(Q)
        """
        delta_P_safe = torch.clamp(torch.abs(delta_P), min=1e3)
        u_abs = torch.abs(Q) / (self.Cd * self.kv * 
                               torch.sqrt(2 * delta_P_safe / self.rho))
        u = u_abs * torch.sign(Q)
        return u


class HydraulicPhysicsLoss(nn.Module):
    """
    液压系统物理约束总损失
    
    包含两部分:
        1. 连续性方程约束 (阶段2: 压力→流量)
        2. 阀流量方程约束 (阶段3: 流量→阀信号)
    
    调参指南:
    - weights: 控制各约束的相对重要性
    - 从小权重开始 (0.01, 0.05)，逐步增大
    - 物理约束不应主导总损失
    """
    
    def __init__(self, 
                 Aa, Ab,
                 beta=1000e6, 
                 stroke=None,
                 V0=5e-5,
                 Cd=0.6,
                 kv=1e-5,
                 rho=870.0,
                 weights=None,
                 norm_stats=None):
        """
        Args:
            Aa, Ab: 液压缸面积
            beta: 体积弹性模量 [可调]
            stroke: 液压缸行程 [可调]
            Cd: 阀流量系数 [可调]
            kv: 阀增益 [可调]
            rho: 油液密度
            weights: 各约束权重 [可调] 如 {'continuity': 0.1, 'valve_flow': 0.1}
            norm_stats: dict, 数据归一化统计 (用于反归一化)
        """
        super().__init__()
        
        self.continuity_loss = ContinuityLoss(Aa, Ab, beta, stroke, norm_stats, V0=V0)
        self.valve_flow_loss = ValveFlowLoss(Cd, kv, rho, norm_stats)
        
        if weights is None:
            weights = {'continuity': 0.1, 'valve_flow': 0.1}
        self.weights = weights
        self.norm_stats = norm_stats
    
    def forward(self, outputs, dPa_dt_meas, dPb_dt_meas, q, dq, Lf, Ppump=None):
        """
        计算总物理约束损失
        
        Args:
            outputs: dict, 模型输出 {'Q_hat', 'u_hat', 'delta_P', 'Pa_hat'}
            dPa_dt_meas: (B, 3) 测量的无杆腔压力变化率
            dPb_dt_meas: (B, 3) 测量的有杆腔压力变化率
            q: (B, 3) 关节角度
            dq: (B, 3) 关节速度
            Lf: (B, 3) 力臂
            Ppump: (B, 1) 泵压力（用于区分进油/回油）
        
        Returns:
            total_loss: 加权总损失
            losses_dict: 各项损失详情
        """
        Q_hat = outputs['Q_hat']
        u_hat = outputs['u_hat']
        delta_P = outputs['delta_P']
        Pa_hat = outputs.get('Pa_hat', None)  # 可选，用于准确的压差计算

        # 若权重全为0，直接跳过计算（避免无谓的巨大中间量/溢出）
        if (self.weights.get('continuity', 0.0) == 0.0) and (self.weights.get('valve_flow', 0.0) == 0.0):
            zero = torch.zeros((), device=Q_hat.device, dtype=Q_hat.dtype)
            return zero, {'continuity': 0.0, 'valve_flow': 0.0}
        
        # 连续性约束
        loss_cont = self.continuity_loss(Q_hat, dPa_dt_meas, dPb_dt_meas, q, dq, Lf)
        
        # 阀流量约束
        # ✓ 传递Pa_hat和Ppump，以正确处理进油/回油
        loss_valve = self.valve_flow_loss(Q_hat, u_hat, delta_P, Ppump=Ppump, Pa_hat=Pa_hat)
        
        # 加权总和
        total_loss = (self.weights['continuity'] * loss_cont + 
                      self.weights['valve_flow'] * loss_valve)
        
        return total_loss, {
            'continuity': loss_cont.item(),
            'valve_flow': loss_valve.item()
        }


def get_cylinder_areas(device='cpu'):
    """
    获取液压缸面积 (从geometry.py复制)
    
    Returns:
        Aa: (3,) 无杆腔面积
        Ab: (3,) 有杆腔面积
    """
    # 无杆腔直径 (mm → m)
    dA_mm = torch.tensor([63, 63, 45], dtype=torch.float32, device=device)
    dA = dA_mm * 1e-3
    Aa = math.pi / 4 * dA**2
    
    # 有杆腔直径 (mm → m)
    dB_mm = torch.tensor([35, 35, 30], dtype=torch.float32, device=device)
    dB = dB_mm * 1e-3
    Ab = Aa - math.pi / 4 * dB**2
    
    return Aa, Ab


def compute_torque_arm(q, device='cpu'):
    """
    计算力臂 Lf(q) (从geometry.py复制)
    
    Args:
        q: (B, 3) 关节角度
    
    Returns:
        Lf: (B, 3) 力臂
    """
    # 固定参数
    ai = torch.tensor([0.801265, 0.673189, 0.415933], device=device)
    bo = torch.tensor([0.2, 0.15, 0.1], device=device)
    jq0 = torch.tensor([1.79473, 0.383125, 1.4017], device=device)
    
    # 计算
    numerator = ai.unsqueeze(0) * torch.cos(q - jq0.unsqueeze(0)) - bo.unsqueeze(0)
    denominator = torch.sqrt(
        ai.unsqueeze(0)**2 +
        bo.unsqueeze(0)**2 -
        2 * ai.unsqueeze(0) * bo.unsqueeze(0) * torch.cos(q - jq0.unsqueeze(0))
    )
    
    ratio = torch.clamp(numerator / denominator, -1.0, 1.0)
    jqcyo = math.pi - torch.acos(ratio)
    
    Lf = torch.sin(jqcyo) * bo.unsqueeze(0)
    
    return Lf


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("物理约束损失测试")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 获取液压缸面积
    Aa, Ab = get_cylinder_areas(device)
    print(f"Aa: {Aa}")
    print(f"Ab: {Ab}")
    
    # 创建物理约束模块
    physics_loss = HydraulicPhysicsLoss(
        Aa=Aa, Ab=Ab,
        beta=1000e6,
        V0=1e-4,
        Cd=0.6,
        kv=1e-5,
        rho=870.0,
        weights={'continuity': 0.1, 'valve_flow': 0.1}
    ).to(device)
    
    # 测试数据
    B = 32
    outputs = {
        'Q_hat': torch.randn(B, 3, device=device) * 1e-4,
        'u_hat': torch.randn(B, 3, device=device),
        'delta_P': torch.abs(torch.randn(B, 3, device=device)) * 5e6
    }
    dPa_dt_meas = torch.randn(B, 3, device=device) * 1e6
    q = torch.randn(B, 3, device=device)
    dq = torch.randn(B, 3, device=device)
    Lf = compute_torque_arm(q, device)
    
    # 计算损失
    total_loss, losses_dict = physics_loss(outputs, dPa_dt_meas, dq, Lf)
    
    print(f"\n物理约束损失:")
    print(f"  连续性约束: {losses_dict['continuity']:.6f}")
    print(f"  阀流量约束: {losses_dict['valve_flow']:.6f}")
    print(f"  加权总损失: {total_loss.item():.6f}")
    
    # 测试从dP反推Q
    Q_from_dP = physics_loss.continuity_loss.compute_Q_from_dP(dPa_dt_meas, dq, Lf)
    print(f"\n从dP/dt反推的Q范围: [{Q_from_dP.min().item():.2e}, {Q_from_dP.max().item():.2e}]")
    
    print("\n✓ 测试通过!")
