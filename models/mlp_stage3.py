# mlp_stage3.py
# ==========================================
# 阶段3: 流量 → 阀信号预测 (MLP)
# 输入: Q (流量), ΔP (压差), Ppump (可选)
# 输出: u (阀控制信号)
# 
# 可调参数标注 [可调]:
#   - hidden_dims: 隐藏层维度列表
#   - dropout: Dropout率
#   - output_range: 输出范围 (根据实际阀信号范围)
# ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowToValveMLP(nn.Module):
    """
    阶段3: 流量 → 阀信号
    
    输入:
        Q: (B, 3) 流量
        delta_P: (B, 3) 压差 (Ppump - Pa)
        Ppump: (B, 1) 泵压力 (可选)
    
    输出:
        u: (B, 3) 阀控制信号 (范围由output_range决定)
    
    物理依据:
        阀流量方程: Q = Cd * kv * u * sqrt(2*ΔP/ρ)
        反解: u = Q / (Cd * kv * sqrt(2*ΔP/ρ))
    
    MLP用于学习这个非线性映射（包含死区、饱和等非理想因素）
    
    调参指南:
    - output_range: 根据实际阀信号范围调整，如[-5,5]伏
    - hidden_dims: 阀特性较简单，不需要过深网络
    """
    
    def __init__(self, hidden_dims=[64, 64], dropout=0.2, 
                 output_range=(-1, 1)):
        """
        Args:
            hidden_dims: 隐藏层维度 [可调] 如 [32,32] 或 [64,64,32]
            dropout: Dropout率 [可调]
            output_range: 输出范围 [可调] 如 (-5,5) 伏特
        """
        """
        Args:
            hidden_dims: 隐藏层维度
            dropout: Dropout率
            output_range: 输出范围，如(-1,1)或(-5,5)伏特
        """
        super().__init__()
        
        self.output_range = output_range
        
        # 输入维度: Q(3) + delta_P(3) = 6
        input_dim = 6
        
        # 构建MLP
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        
        # 输出层
        self.output_layer = nn.Linear(prev_dim, 3)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, Q, delta_P, Ppump=None):
        """
        前向传播
        
        Q: (B, 3) 流量
        delta_P: (B, 3) 压差
        Ppump: (B, 1) 泵压力 (未使用,保留接口)
        
        输出: u (B, 3)
        """
        # 拼接输入
        x = torch.cat([Q, delta_P], dim=1)  # (B, 6)
        
        # MLP编码
        x = self.encoder(x)
        
        # 输出阀信号
        u = self.output_layer(x)  # (B, 3)
        
        # ✓ 移除Tanh激活函数限制
        # 让网络直接输出归一化尺度的值，范围约为 [-3, 3]
        # Tanh会强制压制到 [-1, 1]，破坏了数据分布特性
        # u_min, u_max = self.output_range
        # u = torch.tanh(u) * ((u_max - u_min) / 2) + ((u_max + u_min) / 2)
        
        return u
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FlowToValveMLPPerValve(nn.Module):
    """
    阶段3 (备选): 每个阀独立的MLP
    
    适用于阀之间完全独立的情况
    """
    
    def __init__(self, hidden_dims=[32, 32], dropout=0.2, 
                 output_range=(-1, 1)):
        super().__init__()
        
        self.output_range = output_range
        
        # 每个阀一个MLP
        # 输入: Q_i + delta_P_i = 2
        input_dim = 2
        
        self.mlps = nn.ModuleList()
        for _ in range(3):
            layers = []
            prev_dim = input_dim
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
                prev_dim = hidden_dim
            layers.append(nn.Linear(prev_dim, 1))
            self.mlps.append(nn.Sequential(*layers))
    
    def forward(self, Q, delta_P, Ppump=None):
        """
        前向传播
        """
        u_list = []
        for i in range(3):
            x_i = torch.stack([Q[:, i], delta_P[:, i]], dim=1)  # (B, 2)
            u_i = self.mlps[i](x_i)  # (B, 1)
            u_list.append(u_i)
        
        u = torch.cat(u_list, dim=1)  # (B, 3)
        
        # 限制输出范围
        u_min, u_max = self.output_range
        u = torch.tanh(u) * ((u_max - u_min) / 2) + ((u_max + u_min) / 2)
        
        return u


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("阶段3 MLP 模型测试")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 测试共享MLP版本
    print("\n--- 共享MLP版本 ---")
    model = FlowToValveMLP(hidden_dims=[64, 64], output_range=(-1, 1)).to(device)
    print(f"参数量: {model.count_parameters():,}")
    
    B = 32
    Q = torch.randn(B, 3, device=device)
    delta_P = torch.abs(torch.randn(B, 3, device=device)) * 1e6  # 正压差
    Ppump = torch.randn(B, 1, device=device)
    
    u = model(Q, delta_P, Ppump)
    print(f"输出 u: {u.shape}")
    print(f"输出范围: [{u.min().item():.3f}, {u.max().item():.3f}]")
    
    # 测试独立MLP版本
    print("\n--- 独立MLP版本 ---")
    model2 = FlowToValveMLPPerValve(hidden_dims=[32, 32]).to(device)
    u2 = model2(Q, delta_P)
    print(f"输出 u: {u2.shape}")
    
    print("\n✓ 测试通过!")
