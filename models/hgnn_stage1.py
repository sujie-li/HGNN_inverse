# hgnn_stage1.py
# ==========================================
# 阶段1: 运动状态 → 压力预测 (HGNN)
# 输入: q, dq, ddq (运动状态) + Ppump (可选)
# 输出: Pa, Pb (无杆腔/有杆腔压力)
# 
# 超图结构:
#   节点: [Pump, Unit1, Unit2, Unit3] (4个)
#   超边: E_hyd (液压耦合), E_mech (机械耦合)
# 
# 可调参数标注 [可调]:
#   - window: 时间窗口大小
#   - emb_dim: 节点嵌入维度
#   - n_layers: HGNN层数
#   - dropout: Dropout率
#   - hidden: TimeEncoder隐藏层维度
#   - kernel: 卷积核大小
# ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class PumpTimeEncoder(nn.Module):
    """
    泵压力时间编码器
    
    专门处理Ppump的时间序列，捕捉泵压力动态:
    - 压力波动趋势 (dPpump/dt)
    - 负载状态变化（上升=卸载，下降=加载）
    - 多关节耦合信号（共享泵源）
    
    输入: (B, W, 1) -> 输出: (B, out_dim)
    """
    def __init__(self, window, out_dim=32, hidden=32):
        """
        Args:
            window: 时间窗口大小
            out_dim: 输出特征维度
            hidden: 隐藏层维度
        """
        super().__init__()
        # 因为Ppump只有1个通道，使用简化的架构
        self.conv1 = nn.Conv1d(1, hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.fc = nn.Linear(hidden, out_dim)
    
    def forward(self, x):
        """
        x: (B, W, 1) 泵压力时间窗口
        """
        # 转为 (B, 1, W)
        x = x.transpose(1, 2)
        
        # 第1层卷积
        x = F.relu(self.bn1(self.conv1(x)))  # (B, hidden, W)
        
        # 第2层卷积
        x = F.relu(self.bn2(self.conv2(x)))  # (B, hidden, W)
        
        # 全局平均池化
        x = x.mean(dim=-1)  # (B, hidden)
        
        # 输出投影
        out = self.fc(x)  # (B, out_dim)
        return out


class TimeEncoderCausal(nn.Module):
    """
    因果时间编码器: 将时间窗口编码为特征向量
    输入: (B, W, C) -> 输出: (B, out_dim)
    
    使用3层因果卷积 + 残差连接
    """
    def __init__(self, in_channels, window, out_dim=32, hidden=64, kernel=3):
        """
        Args:
            in_channels: 输入通道数 (如 q+dq=2)
            window: 时间窗口大小
            out_dim: 输出特征维度 [可调]
            hidden: 隐藏层维度 [可调] 建议: 32/64/128
            kernel: 卷积核大小 [可调] 建议: 3/5/7 (奇数)
        """
        super().__init__()
        self.window = window
        self.k = kernel
        
        # 因果卷积层
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=kernel, padding=kernel-1)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=kernel, padding=kernel-1)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=kernel, padding=2*(kernel-1), dilation=2)
        self.bn3 = nn.BatchNorm1d(hidden)
        
        self.fc = nn.Linear(hidden, out_dim)
    
    def forward(self, x):
        """
        x: (B, W, C) 时间窗口数据
        """
        # 转为 (B, C, W) 用于Conv1d
        x = x.transpose(1, 2)
        
        # 第1层
        y = F.relu(self.bn1(self.conv1(x)))
        if self.k - 1 > 0:
            y = y[:, :, :-(self.k - 1)]
        
        # 第2层 + 残差
        identity = y
        y = F.relu(self.bn2(self.conv2(y)))
        if self.k - 1 > 0:
            y = y[:, :, :-(self.k - 1)]
        y = y + identity
        
        # 第3层 (膨胀卷积)
        identity = y
        y = F.relu(self.bn3(self.conv3(y)))
        if 2 * (self.k - 1) > 0:
            y = y[:, :, :-2 * (self.k - 1)]
        y = y + identity
        
        # 取最后时刻的特征
        last = y[:, :, -1]
        return F.relu(self.fc(last))


def compute_degrees(H):
    """
    计算超图的度数归一化系数
    H: (V, E) 关联矩阵
    返回: dv_inv_sqrt (V,), de_inv (E,)
    """
    dv = H.sum(dim=1)
    de = H.sum(dim=0)
    dv = torch.clamp(dv, min=1.0)
    de = torch.clamp(de, min=1.0)
    dv_inv_sqrt = dv.pow(-0.5)
    de_inv = de.pow(-1.0)
    return dv_inv_sqrt, de_inv


class HGNNLayer(nn.Module):
    """
    超图卷积层
    
    公式: X_out = σ(Dv^(-1/2) H Θ De^(-1) H^T Dv^(-1/2) X W)
    
    包含:
    - 节点到超边的聚合
    - 超边权重学习
    - 超边到节点的广播
    - 残差连接 + LayerNorm
    """
    def __init__(self, in_dim, out_dim, num_edges, dropout=0.2):
        """
        Args:
            in_dim: 输入特征维度
            out_dim: 输出特征维度 [可调]
            num_edges: 超边数量 (本模型中为2)
            dropout: Dropout率 [可调] 范围: 0.1-0.3
        """
        super().__init__()
        self.theta = nn.Linear(in_dim, out_dim, bias=True)
        self.edge_weights = nn.Parameter(torch.ones(num_edges))
        self.ln = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.residual = (in_dim == out_dim)
    
    def forward(self, X, H, dv_inv_sqrt, de_inv):
        """
        X: (B, V, C_in) 节点特征
        H: (V, E) 关联矩阵
        """
        B, V, C_in = X.shape
        E = H.shape[1]
        
        # Step 1: 节点归一化
        dv_norm = dv_inv_sqrt.unsqueeze(0).unsqueeze(-1)
        X_norm = X * dv_norm
        
        # Step 2: 聚合到超边
        H_t = H.t().float().unsqueeze(0).expand(B, -1, -1)
        E_agg = torch.bmm(H_t, X_norm)
        de_norm = de_inv.unsqueeze(0).unsqueeze(-1)
        E_agg = E_agg * de_norm
        
        # Step 3: 超边权重
        edge_weight_norm = self.edge_weights.unsqueeze(0).unsqueeze(-1)
        E_agg = E_agg * edge_weight_norm
        
        # Step 4: 广播回节点
        H_batch = H.unsqueeze(0).expand(B, -1, -1).float()
        V_agg = torch.bmm(H_batch, E_agg)
        V_agg = V_agg * dv_norm
        
        # Step 5: 线性变换
        X_out = self.theta(V_agg)
        
        # 残差 + LayerNorm + Dropout
        if self.residual:
            X_out = X_out + X
        X_out = self.ln(X_out)
        X_out = F.relu(X_out)
        X_out = self.dropout(X_out)
        
        return X_out


def build_stage1_incidence(device):
    """
    构建阶段1的超图关联矩阵
    
    节点 (4个):
        0: Pump (泵)
        1: Unit1 (执行单元1)
        2: Unit2 (执行单元2)
        3: Unit3 (执行单元3)
    
    超边 (2条):
        E0: {Pump, Unit1, Unit2, Unit3} - 液压耦合 (共用泵)
        E1: {Unit1, Unit2, Unit3}       - 机械耦合 (闭链)
    """
    H = torch.zeros(4, 2, device=device)
    
    # E0: 液压耦合 - 所有节点
    H[0, 0] = 1  # Pump
    H[1, 0] = 1  # Unit1
    H[2, 0] = 1  # Unit2
    H[3, 0] = 1  # Unit3
    
    # E1: 机械耦合 - 三个执行单元
    H[1, 1] = 1  # Unit1
    H[2, 1] = 1  # Unit2
    H[3, 1] = 1  # Unit3
    
    return H


class MotionToPressureHGNN(nn.Module):
    """
    运动状态到压力预测的超图神经网络 (阶段1)
    
    输入:
        q_win: (B, W, 3) 关节角窗口
        dq_win: (B, W, 3) 关节速度窗口
        ddq_curr: (B, 3) 当前关节加速度
        Ppump: (B, 1) 泵压力 (可选)
    
    输出:
        Pa_hat: (B, 3) 无杆腔压力
        Pb_hat: (B, 3) 有杆腔压力
    
    调参指南:
    - emb_dim: 增大可提高表达能力，但增加计算量
    - n_layers: 2-5层通常足够，过深可能过拟合
    - dropout: 过拟合时增大，欠拟合时减小
    """
    
    def __init__(self, window=10, emb_dim=64, n_layers=3, dropout=0.2):
        """
        Args:
            window: 时间窗口大小 [可调] 建议: 5-20
            emb_dim: 节点嵌入维度 [可调] 建议: 32/64/128
            n_layers: HGNN层数 [可调] 建议: 2-5
            dropout: Dropout率 [可调] 范围: 0.1-0.3
        """
        super().__init__()
        
        self.window = window
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        
        # 时间编码器 (每个Unit一个, 输入 q_i + dq_i = 2维)
        self.time_encoders = nn.ModuleList([
            TimeEncoderCausal(in_channels=2, window=window, out_dim=emb_dim//2)
            for _ in range(3)
        ])
        
        # ddq编码器 (当前加速度)
        self.ddq_encoder = nn.Linear(1, emb_dim//2)
        
        # ✓ Pump编码器：使用时间编码器处理Ppump历史窗口
        self.ppump_time_enc = PumpTimeEncoder(window=window, out_dim=emb_dim, hidden=32)
        
        # HGNN层
        self.hgnn_layers = nn.ModuleList([
            HGNNLayer(emb_dim, emb_dim, num_edges=2, dropout=dropout)
            for _ in range(n_layers)
        ])
        
        # 压力解码器 (每个Unit输出 Pa, Pb)
        self.pressure_decoder = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2)  # Pa, Pb
        )
    
    def forward(self, q_win, dq_win, ddq_curr, Ppump_win=None):
        """
        前向传播
        
        Args:
            q_win: (B, W, 3) 关节角窗口
            dq_win: (B, W, 3) 关节速度窗口
            ddq_curr: (B, 3) 当前加速度
            Ppump_win: (B, W, 1) 泵压力历史窗口
        """
        B = q_win.shape[0]
        device = q_win.device
        
        # 构建超图
        H_inc = build_stage1_incidence(device)
        dv_inv_sqrt, de_inv = compute_degrees(H_inc)
        
        # ========== 节点特征初始化 ==========
        node_feats = []
        
        # 节点0: Pump - 使用时间编码器处理历史窗口
        if Ppump_win is not None:
            pump_feat = self.ppump_time_enc(Ppump_win)  # (B, W, 1) -> (B, emb_dim)
        else:
            pump_feat = torch.zeros(B, self.emb_dim, device=device)
        node_feats.append(pump_feat)
        
        # 节点1-3: Unit1, Unit2, Unit3
        for i in range(3):
            # 时间窗口特征: (q_i, dq_i)
            qd_win = torch.stack([q_win[:, :, i], dq_win[:, :, i]], dim=-1)  # (B, W, 2)
            time_feat = self.time_encoders[i](qd_win)  # (B, emb_dim//2)
            
            # 当前加速度特征
            ddq_feat = self.ddq_encoder(ddq_curr[:, i:i+1])  # (B, emb_dim//2)
            
            # 拼接
            unit_feat = torch.cat([time_feat, ddq_feat], dim=-1)  # (B, emb_dim)
            node_feats.append(unit_feat)
        
        # 堆叠为节点特征矩阵
        X = torch.stack(node_feats, dim=1)  # (B, 4, emb_dim)
        
        # ========== HGNN传播 ==========
        for layer in self.hgnn_layers:
            X = layer(X, H_inc, dv_inv_sqrt, de_inv)
        
        # ========== 解码压力 ==========
        # 从Unit节点(1,2,3)解码压力
        unit_feats = X[:, 1:4, :]  # (B, 3, emb_dim)
        pressures = self.pressure_decoder(unit_feats)  # (B, 3, 2)
        
        Pa_hat = pressures[:, :, 0]  # (B, 3)
        Pb_hat = pressures[:, :, 1]  # (B, 3)
        
        return Pa_hat, Pb_hat


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("阶段1 HGNN 模型测试")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    
    # 创建模型
    model = MotionToPressureHGNN(window=10, emb_dim=64, n_layers=3).to(device)
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    
    # 测试前向传播
    B = 32
    W = 10
    q_win = torch.randn(B, W, 3, device=device)
    dq_win = torch.randn(B, W, 3, device=device)
    ddq_curr = torch.randn(B, 3, device=device)
    Ppump = torch.randn(B, 1, device=device)
    
    Pa_hat, Pb_hat = model(q_win, dq_win, ddq_curr, Ppump)
    
    print(f"\n输入:")
    print(f"  q_win: {q_win.shape}")
    print(f"  dq_win: {dq_win.shape}")
    print(f"  ddq_curr: {ddq_curr.shape}")
    print(f"  Ppump: {Ppump.shape}")
    print(f"\n输出:")
    print(f"  Pa_hat: {Pa_hat.shape}")
    print(f"  Pb_hat: {Pb_hat.shape}")
    
    print("\n✓ 测试通过!")
