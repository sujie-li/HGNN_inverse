# geometry.py
# ==========================================
# 机器人运动学几何计算
# 用于计算液压缸位移与速度
# 
# 基于齐次变换矩阵的精确几何模型
# ==========================================

import torch
import torch.nn as nn
import math


class CylinderKinematics(nn.Module):
    """
    液压缸运动学计算器
    
    功能:
        1. 根据关节角 q 计算液压缸位移 x
        2. 根据关节角速度 dq 计算液压缸速度 dx/dt
    
    实现:
        使用齐次变换矩阵计算液压缸的两个安装点位置
        位移 = ||DrivePoint - SupportPoint|| - L0
    """
    
    def __init__(self):
        super().__init__()
        
        # ========== 关节1参数 ==========
        # 初始缸长
        self.register_buffer('L0_1', torch.tensor(0.622, dtype=torch.float32))
        
        # 坐标变换参数
        self.register_buffer('porg_1', torch.tensor([-55e-3, 0, 995e-3], dtype=torch.float32))
        self.register_buffer('gamma_1', torch.tensor(-math.pi/2, dtype=torch.float32))
        self.register_buffer('beta_1', torch.tensor(0.0, dtype=torch.float32))
        
        # 安装点坐标
        self.register_buffer('DrivePoint_1', torch.tensor([
            200e-3 * math.sin(math.pi/9),
            200e-3 * math.cos(math.pi/9),
            0
        ], dtype=torch.float32))
        self.register_buffer('SupportPoint_1', torch.tensor([45e-3, 0, 200e-3], dtype=torch.float32))
        
        # ========== 关节2参数 ==========
        self.register_buffer('L0_2', torch.tensor(0.537, dtype=torch.float32))
        
        self.register_buffer('porg_2', torch.tensor([0, 0, 760e-3], dtype=torch.float32))
        self.register_buffer('gamma_2', torch.tensor(math.pi/2, dtype=torch.float32))
        self.register_buffer('beta_2', torch.tensor(0.0, dtype=torch.float32))
        
        self.register_buffer('DrivePoint_2', torch.tensor([
            150e-3 * math.cos(18.545/180*math.pi),
            -150e-3 * math.sin(18.545/180*math.pi),
            0
        ], dtype=torch.float32))
        self.register_buffer('SupportPoint_2', torch.tensor([0.04, 0, 0.088], dtype=torch.float32))
        
        # ========== 关节3参数 ==========
        self.register_buffer('L0_3', torch.tensor(0.338, dtype=torch.float32))
        
        self.register_buffer('porg_3', torch.tensor([-360e-3, 0, 0], dtype=torch.float32))
        self.register_buffer('gamma_3', torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer('beta_3', torch.tensor(0.0, dtype=torch.float32))
        
        self.register_buffer('DrivePoint_3', torch.tensor([0, 0.1, 0], dtype=torch.float32))
        self.register_buffer('SupportPoint_3', torch.tensor([0.05, -0.07, 0], dtype=torch.float32))
    
    def _rotation_matrix(self, alpha, beta, gamma):
        """
        计算旋转矩阵 R = Rx(gamma) * Ry(beta) * Rz(alpha)
        
        Args:
            alpha, beta, gamma: 旋转角度 (标量或批量)
        
        Returns:
            R: (B, 3, 3) 或 (3, 3) 旋转矩阵
        """
        # 支持批量计算
        cos_a = torch.cos(alpha)
        sin_a = torch.sin(alpha)
        cos_b = torch.cos(beta)
        sin_b = torch.sin(beta)
        cos_g = torch.cos(gamma)
        sin_g = torch.sin(gamma)
        
        # Rz(alpha)
        Rz = torch.stack([
            torch.stack([cos_a, -sin_a, torch.zeros_like(cos_a)], dim=-1),
            torch.stack([sin_a, cos_a, torch.zeros_like(cos_a)], dim=-1),
            torch.stack([torch.zeros_like(cos_a), torch.zeros_like(cos_a), torch.ones_like(cos_a)], dim=-1)
        ], dim=-2)
        
        # Ry(beta)
        Ry = torch.stack([
            torch.stack([cos_b, torch.zeros_like(cos_b), sin_b], dim=-1),
            torch.stack([torch.zeros_like(cos_b), torch.ones_like(cos_b), torch.zeros_like(cos_b)], dim=-1),
            torch.stack([-sin_b, torch.zeros_like(cos_b), cos_b], dim=-1)
        ], dim=-2)
        
        # Rx(gamma)
        Rx = torch.stack([
            torch.stack([torch.ones_like(cos_g), torch.zeros_like(cos_g), torch.zeros_like(cos_g)], dim=-1),
            torch.stack([torch.zeros_like(cos_g), cos_g, -sin_g], dim=-1),
            torch.stack([torch.zeros_like(cos_g), sin_g, cos_g], dim=-1)
        ], dim=-2)
        
        # R = Rx * Ry * Rz
        R = torch.matmul(torch.matmul(Rx, Ry), Rz)
        return R
    
    def _compute_displacement_single_joint(self, q, L0, porg, gamma, beta, 
                                          DrivePoint, SupportPoint, alpha_offset):
        """
        计算单个关节的液压缸位移
        
        Args:
            q: (B,) 关节角
            L0: 标量，初始缸长
            porg: (3,) 坐标原点
            gamma, beta: 标量，固定旋转角
            DrivePoint, SupportPoint: (3,) 安装点坐标
            alpha_offset: 标量，alpha的偏移量
        
        Returns:
            x: (B,) 液压缸位移
            cy_norm: (B,) 当前缸长（用于速度计算）
        """
        # 批量大小
        B = q.shape[0] if q.dim() > 0 else 1
        if q.dim() == 0:
            q = q.unsqueeze(0)
        
        # alpha = q + offset
        alpha = q + alpha_offset
        
        # 旋转矩阵 (B, 3, 3)
        R = self._rotation_matrix(alpha, beta.expand(B), gamma.expand(B))
        
        # 齐次变换矩阵的逆: T = [R', -R'*porg; 0 0 0 1]
        # 这里只需要 R' * (SupportPoint - porg)
        R_T = R.transpose(-2, -1)  # (B, 3, 3)
        
        # 将 SupportPoint 从上一级坐标系转换到当前坐标系
        # 先平移再旋转: R' * (SupportPoint - porg)
        SupportPoint_local = SupportPoint.unsqueeze(0).expand(B, -1)  # (B, 3)
        porg_expanded = porg.unsqueeze(0).expand(B, -1)  # (B, 3)
        
        # transformed_support = R' * (SupportPoint - porg)
        diff = (SupportPoint_local - porg_expanded).unsqueeze(-1)  # (B, 3, 1)
        transformed_support = torch.matmul(R_T, diff).squeeze(-1)  # (B, 3)
        
        # DrivePoint 在当前坐标系中
        DrivePoint_expanded = DrivePoint.unsqueeze(0).expand(B, -1)  # (B, 3)
        
        # cy = DrivePoint - transformed_support
        cy = DrivePoint_expanded - transformed_support  # (B, 3)
        
        # 当前缸长 L = ||cy||
        cy_norm = torch.norm(cy, dim=-1)  # (B,)
        
        # 位移 x = L - L0
        x = cy_norm - L0
        
        return x, cy_norm
    
    def compute_displacement(self, q):
        """
        计算所有三个关节的液压缸位移
        
        Args:
            q: (B, 3) 关节角 [q1, q2, q3] (rad)
        
        Returns:
            x: (B, 3) 液压缸位移 [x1, x2, x3] (m)
        """
        B = q.shape[0]
        
        # 关节1
        x1, _ = self._compute_displacement_single_joint(
            q[:, 0], self.L0_1, self.porg_1, self.gamma_1, self.beta_1,
            self.DrivePoint_1, self.SupportPoint_1, -math.pi/2
        )
        
        # 关节2
        x2, _ = self._compute_displacement_single_joint(
            q[:, 1], self.L0_2, self.porg_2, self.gamma_2, self.beta_2,
            self.DrivePoint_2, self.SupportPoint_2, -math.pi/2
        )
        
        # 关节3
        x3, _ = self._compute_displacement_single_joint(
            q[:, 2], self.L0_3, self.porg_3, self.gamma_3, self.beta_3,
            self.DrivePoint_3, self.SupportPoint_3, -math.pi
        )
        
        # 合并
        x = torch.stack([x1, x2, x3], dim=-1)  # (B, 3)
        return x
    
    def compute_velocity(self, q, dq):
        """
        计算液压缸速度 dx/dt
        
        方法: 使用数值微分（有限差分）
              dx/dt ≈ (x(q+ε) - x(q)) / ε * dq
        
        Args:
            q: (B, 3) 关节角
            dq: (B, 3) 关节角速度
        
        Returns:
            dx_dt: (B, 3) 液压缸速度 (m/s)
        """
        # 小扰动
        eps = 1e-5
        
        # 当前位移
        x = self.compute_displacement(q)  # (B, 3)
        
        # 扰动后位移（批量计算三个关节）
        dx_dt = torch.zeros_like(x)
        for i in range(3):
            q_perturbed = q.clone()
            q_perturbed[:, i] += eps
            x_perturbed = self.compute_displacement(q_perturbed)
            
            # dx/dq ≈ (x_perturbed - x) / eps
            dx_dq = (x_perturbed[:, i] - x[:, i]) / eps
            
            # dx/dt = (dx/dq) * dq
            dx_dt[:, i] = dx_dq * dq[:, i]
        
        return dx_dt


# ========== 全局实例（单例模式） ==========
_cylinder_kinematics_instance = None

def get_cylinder_kinematics():
    """获取全局CylinderKinematics实例"""
    global _cylinder_kinematics_instance
    if _cylinder_kinematics_instance is None:
        _cylinder_kinematics_instance = CylinderKinematics()
    return _cylinder_kinematics_instance


def compute_cylinder_displacement(q):
    """
    便捷函数: 计算液压缸位移
    
    Args:
        q: (B, 3) 关节角 (rad)
    
    Returns:
        x: (B, 3) 液压缸位移 (m)
    """
    kinematics = get_cylinder_kinematics()
    if q.device.type == 'cuda':
        kinematics = kinematics.cuda()
    return kinematics.compute_displacement(q)


def compute_cylinder_velocity(q, dq):
    """
    便捷函数: 计算液压缸速度
    
    Args:
        q: (B, 3) 关节角
        dq: (B, 3) 关节角速度
    
    Returns:
        dx_dt: (B, 3) 液压缸速度 (m/s)
    """
    kinematics = get_cylinder_kinematics()
    if q.device.type == 'cuda':
        kinematics = kinematics.cuda()
    return kinematics.compute_velocity(q, dq)
