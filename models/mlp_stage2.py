# mlp_stage2.py
# ==========================================
# 阶段2: 压力变化 → 流量预测 (MLP)
# 输入: Pa, Pb, dPa/dt, dPb/dt, q, dq
# 输出: Q (流量)
# 
# 可调参数标注 [可调]:
#   - hidden_dims: 隐藏层维度列表
#   - dropout: Dropout率
#   - use_ppump: 是否使用泵压力输入
# ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class PressureToFlowMLP(nn.Module):
    """
    阶段2: 压力及其变化率 → 流量
    
    输入 (每个气缸):
        Pa_i: 无杆腔压力
        Pb_i: 有杆腔压力
        dPa_dt_i: 无杆腔压力变化率
        dPb_dt_i: 有杆腔压力变化率
        q_i: 关节角度
        dq_i: 关节速度
        Ppump: 泵压力 (可选)
    
    输出:
        Q: (B, 3) 三个气缸的流量
    
    结构: 共享MLP处理所有气缸 (捕捉气缸间耦合)
    
    调参指南:
    - hidden_dims: 增加层数/宽度可提高拟合能力
    - dropout: 防止过拟合，典型值0.1-0.3
    """
    
    def __init__(self, hidden_dims=[128, 128, 64], dropout=0.2, use_ppump=True):
        """
        Args:
            hidden_dims: 隐藏层维度列表 [可调] 如 [256,256,128]
            dropout: Dropout率 [可调] 范围: 0.1-0.3
            use_ppump: 是否使用泵压力 [可调] 建议True
        """
        super().__init__()
        
        self.use_ppump = use_ppump
        
        # 输入维度: Pa, Pb, dPa/dt, dPb/dt, q, dq = 6
        # 如果使用Ppump: +1 = 7
        # 乘以3个气缸: 18 或 21
        input_dim = 6 * 3
        if use_ppump:
            input_dim += 1
        
        # 构建MLP
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        
        # 输出层
        self.output_layer = nn.Linear(prev_dim, 3)  # 3个气缸的流量
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, Pa, Pb, dPa_dt, dPb_dt, q, dq, Ppump=None):
        """
        前向传播
        
        所有输入: (B, 3)
        Ppump: (B, 1) 可选
        输出: Q (B, 3)
        """
        # 拼接所有特征
        features = [Pa, Pb, dPa_dt, dPb_dt, q, dq]
        x = torch.cat(features, dim=1)  # (B, 18)
        
        if self.use_ppump and Ppump is not None:
            x = torch.cat([x, Ppump], dim=1)  # (B, 19)
        
        # MLP编码
        x = self.encoder(x)
        
        # 输出流量
        Q = self.output_layer(x)
        
        return Q
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class PressureToFlowMLPPerCylinder(nn.Module):
    """
    阶段2 (备选): 每个气缸独立的MLP
    
    适用于气缸间耦合较弱的情况
    """
    
    def __init__(self, hidden_dims=[64, 64], dropout=0.2):
        super().__init__()
        
        # 每个气缸一个MLP
        # 输入: Pa, Pb, dPa/dt, dPb/dt, q, dq = 6
        input_dim = 6
        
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
    
    def forward(self, Pa, Pb, dPa_dt, dPb_dt, q, dq, Ppump=None):
        """
        前向传播
        """
        Q_list = []
        for i in range(3):
            # 第i个气缸的特征
            x_i = torch.stack([
                Pa[:, i], Pb[:, i], 
                dPa_dt[:, i], dPb_dt[:, i],
                q[:, i], dq[:, i]
            ], dim=1)  # (B, 6)
            
            Q_i = self.mlps[i](x_i)  # (B, 1)
            Q_list.append(Q_i)
        
        Q = torch.cat(Q_list, dim=1)  # (B, 3)
        return Q


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("阶段2 MLP 模型测试")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 测试共享MLP版本
    print("\n--- 共享MLP版本 ---")
    model = PressureToFlowMLP(hidden_dims=[128, 128, 64], use_ppump=True).to(device)
    print(f"参数量: {model.count_parameters():,}")
    
    B = 32
    Pa = torch.randn(B, 3, device=device)
    Pb = torch.randn(B, 3, device=device)
    dPa_dt = torch.randn(B, 3, device=device)
    dPb_dt = torch.randn(B, 3, device=device)
    q = torch.randn(B, 3, device=device)
    dq = torch.randn(B, 3, device=device)
    Ppump = torch.randn(B, 1, device=device)
    
    Q = model(Pa, Pb, dPa_dt, dPb_dt, q, dq, Ppump)
    print(f"输出 Q: {Q.shape}")
    
    # 测试独立MLP版本
    print("\n--- 独立MLP版本 ---")
    model2 = PressureToFlowMLPPerCylinder(hidden_dims=[64, 64]).to(device)
    Q2 = model2(Pa, Pb, dPa_dt, dPb_dt, q, dq)
    print(f"输出 Q: {Q2.shape}")
    
    print("\n✓ 测试通过!")
