# data_loader.py
# ==========================================
# 逆向液压模型数据加载器
# 输入: q, dq, ddq (运动状态)
# 输出: Pa, Pb, Q, u (压力、流量、阀信号)
# 
# 数据集信息:
#   - 训练集: 750s 有效数据 @ 1000Hz
#   - 测试集: 185s @ 1000Hz
#   - 时间窗口: 10帧 (可调)
#   - 数值微分: 计算 dPa/dt, dPb/dt
# ==========================================

import torch
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio
import numpy as np
import math

from utils.geometry import compute_cylinder_displacement, compute_cylinder_velocity

try:
    import h5py
    _HAS_H5PY = True
except Exception:
    _HAS_H5PY = False


class HydraulicInverseDataset(Dataset):
    """
    逆向液压模型数据集
    
    数据流: q,dq,ddq → Pa,Pb → Q → u
    
    特性:
    - 因果窗口: 只使用历史数据预测当前
    - 数值微分: 自动计算 dPa/dt, dPb/dt
    - 兼容 v7.2 和 v7.3 (HDF5) 格式
    """
    
    def __init__(self, mat_path, device="cpu", window=10, downsample=1, physics=None):
        """
        Args:
            mat_path: MATLAB .mat 文件路径
            device: "cpu" or "cuda" (仅用于参考，实际加载总是到CPU)
            window: 时间窗口大小 [可调] 建议: 5-20帧
            downsample: 降采样因子 [可调] 1=不降采样
        """
        super().__init__()
        
        self.device = device
        self.window = window
        self.downsample = downsample
        # 物理参数（可选）：用于估计Q的统计量，保证物理约束量纲一致
        self.physics = physics or {}
        
        # ========== 读取 MAT 文件 ==========
        try:
            mat = sio.loadmat(mat_path)
            data = mat["data"]
            
            t = data["t"][0][0].squeeze()
            q = data["q"][0][0]          # [N, 3]
            dq = data["dq"][0][0]        # [N, 3]
            ddq = data["ddq"][0][0]      # [N, 3]
            Pa = data["Pa"][0][0]        # [N, 3]
            Pb = data["Pb"][0][0]        # [N, 3]
            Ppump = data["Ppump"][0][0]  # [N, 1]
            u = data["u"][0][0]          # [N, 3]
            
        except NotImplementedError as e:
            # v7.3 (HDF5) 格式，使用 h5py
            if not _HAS_H5PY:
                raise RuntimeError("MAT file is v7.3 (HDF5) but h5py not installed") from e
            
            def _find_dataset_group(root, name):
                if name in root:
                    return root[name]
                for k in root.keys():
                    try:
                        obj = root[k]
                        if isinstance(obj, h5py.Group):
                            res = _find_dataset_group(obj, name)
                            if res is not None:
                                return res
                    except Exception:
                        continue
                return None
            
            f = h5py.File(mat_path, 'r')
            fields = ['t', 'q', 'dq', 'ddq', 'Pa', 'Pb', 'Ppump', 'u']
            found = {}
            
            for fld in fields:
                ds = _find_dataset_group(f, fld)
                if ds is None:
                    found[fld] = None
                else:
                    try:
                        arr = ds[()]
                    except Exception:
                        arr = np.array(ds)
                    found[fld] = arr
            
            if all(v is None for v in found.values()):
                raise RuntimeError(f"Cannot find fields in MAT file. Keys: {list(f.keys())}")
            
            t = found['t']
            q = found['q']
            dq = found['dq']
            ddq = found['ddq']
            Pa = found['Pa']  # ✓ 修复: 之前错误地写成found['Pb']
            Pb = found['Pb']
            Ppump = found['Ppump']
            u = found['u']
            
            # 调整维度 (v7.3可能是 (C, N))
            def _maybe_time_major(arr, name):
                if arr is None:
                    return None
                a = np.asarray(arr)
                if a.ndim == 2 and a.shape[0] in (1, 3) and a.shape[1] >= a.shape[0]:
                    a = a.T
                return a
            
            t = _maybe_time_major(t, 't')
            q = _maybe_time_major(q, 'q')
            dq = _maybe_time_major(dq, 'dq')
            ddq = _maybe_time_major(ddq, 'ddq')
            Pa = _maybe_time_major(Pa, 'Pa')
            Pb = _maybe_time_major(Pb, 'Pb')
            Ppump = _maybe_time_major(Ppump, 'Ppump')
            u = _maybe_time_major(u, 'u')
            
            f.close()
        
        # ========== 单位转换 ==========
        # 如果MAT文件中压力单位是MPa，需要转换为Pa
        # 检查压力数值范围来判断单位
        if Pa is not None:
            Pa_max = np.max(np.abs(Pa)) if Pa.size > 0 else 0
            if Pa_max < 100:  # 如果最大值<100，可能是MPa单位
                print("  [单位转换] 压力从 MPa 转换为 Pa (×1e6)")
                Pa = Pa * 1e6
                Pb = Pb * 1e6
                Ppump = Ppump * 1e6
        
        # ========== 转换为 Tensor（始终在CPU上，DataLoader会处理移动到GPU）==========
        self.t = torch.tensor(t, dtype=torch.float32, device="cpu")
        self.q = torch.tensor(q, dtype=torch.float32, device="cpu")
        self.dq = torch.tensor(dq, dtype=torch.float32, device="cpu")
        self.ddq = torch.tensor(ddq, dtype=torch.float32, device="cpu")
        self.Pa = torch.tensor(Pa, dtype=torch.float32, device="cpu")
        self.Pb = torch.tensor(Pb, dtype=torch.float32, device="cpu")
        self.Ppump = torch.tensor(Ppump, dtype=torch.float32, device="cpu")
        self.u = torch.tensor(u, dtype=torch.float32, device="cpu")
        
        self.N = self.q.shape[0]
        
        # ========== 归一化参数（用于存储统计量） ==========
        self.norm_stats = None
        
        # ========== ✓ 修复：先在高频数据上计算压力导数 ==========
        # 计算原始数据的时间步长
        t_np_full = self.t.cpu().numpy() if isinstance(self.t, torch.Tensor) else self.t
        if t_np_full.ndim > 1:
            t_np_full = t_np_full.squeeze()
        if len(t_np_full) > 1:
            dt_full = float(np.mean(np.diff(t_np_full)))
        else:
            dt_full = 0.001  # 默认1000Hz
        
        print(f"[微分计算] 在原始高频数据上计算压力导数 (dt={dt_full:.6f}s)")
        
        # 在高频数据上计算导数（保留液压系统的高频压力冲击特性）
        dPa_dt_full = torch.zeros_like(self.Pa)
        dPb_dt_full = torch.zeros_like(self.Pb)
        # 向量化一阶差分：dP/dt[i] = (P[i]-P[i-1])/dt
        dPa_dt_full[1:] = (self.Pa[1:] - self.Pa[:-1]) / dt_full
        dPb_dt_full[1:] = (self.Pb[1:] - self.Pb[:-1]) / dt_full
        
        # 存储高频导数
        self.dPa_dt = dPa_dt_full
        self.dPb_dt = dPb_dt_full
        
        # ========== 降采样 ==========
        if downsample > 1:
            indices = torch.arange(0, self.N, downsample, dtype=torch.long)
            self.t = self.t[indices]
            self.q = self.q[indices]
            self.dq = self.dq[indices]
            self.ddq = self.ddq[indices]
            self.Pa = self.Pa[indices]
            self.Pb = self.Pb[indices]
            self.Ppump = self.Ppump[indices]
            self.u = self.u[indices]
            # ✓ 对导数也进行降采样
            self.dPa_dt = self.dPa_dt[indices]
            self.dPb_dt = self.dPb_dt[indices]
            self.N = len(indices)
            print(f"[降采样] 每 {downsample} 个样本取 1 个，剩余 {self.N} 个样本")
        
        # ========== 计算时间步长 dt（降采样后）==========
        if self.N > 1:
            t_np = self.t.cpu().numpy() if isinstance(self.t, torch.Tensor) else self.t
            if t_np.ndim == 1:
                dt_values = np.diff(t_np)
            else:
                dt_values = np.diff(t_np.squeeze())
            self.dt = float(np.mean(dt_values)) if len(dt_values) > 0 else 0.01
        else:
            self.dt = 0.01  # 默认 100Hz
        
        print(f"[完成] 数据加载完成: {self.N} 个样本, dt={self.dt:.4f}s")
    
    def normalize(self, stats=None):
        """
        数据归一化：z = (x - mean) / std
        
        Args:
            stats: dict, 如果提供则使用给定的统计量，否则从当前数据计算
        
        Returns:
            stats: dict, 归一化统计量 {'q_mean', 'q_std', ...}
        """
        if stats is None:
            # ✓ 使用已预计算的压力导数（在高频数据上计算，保留了真实的dP/dt特性）
            # 不再重新计算，避免在降采样后的数据上计算导致信息丢失
            
            # 计算统计量（从训练集）
            stats = {
                'q_mean': self.q.mean(dim=0),
                'q_std': self.q.std(dim=0) + 1e-8,
                'dq_mean': self.dq.mean(dim=0),
                'dq_std': self.dq.std(dim=0) + 1e-8,
                'ddq_mean': self.ddq.mean(dim=0),
                'ddq_std': self.ddq.std(dim=0) + 1e-8,
                'Pa_mean': self.Pa.mean(dim=0),
                'Pa_std': self.Pa.std(dim=0) + 1e-8,
                'Pb_mean': self.Pb.mean(dim=0),
                'Pb_std': self.Pb.std(dim=0) + 1e-8,
                'Ppump_mean': self.Ppump.mean(dim=0),
                'Ppump_std': self.Ppump.std(dim=0) + 1e-8,
                'u_mean': self.u.mean(dim=0),
                'u_std': self.u.std(dim=0) + 1e-8,
                # ✓ 添加流量和压力导数的统计（使用预计算的高频导数）
                # Q的统计量将尽量用连续性方程从数据估计得到，保证物理约束量纲一致
                'Q_mean': torch.zeros(3),
                'Q_std': torch.ones(3),
                'dPa_dt_mean': self.dPa_dt.mean(dim=0),
                'dPa_dt_std': self.dPa_dt.std(dim=0) + 1e-8,
                'dPb_dt_mean': self.dPb_dt.mean(dim=0),
                'dPb_dt_std': self.dPb_dt.std(dim=0) + 1e-8,
            }

            # ========== 估计Q的统计量（物理单位 m^3/s）==========
            # 目的：让 physics_constraints 中的 Q_hat 经过反归一化后确实是物理流量
            # Q ≈ (Va/beta) * dPa/dt + Aa * x_dot
            # Q ≈ Ab * x_dot - (Vb/beta) * dPb/dt
            try:
                beta = float(self.physics.get('beta', 0.0))
                stroke = self.physics.get('stroke', [0.35, 0.265, 0.141])
                V0 = float(self.physics.get('V0', 5e-5))
                if beta > 0:
                    L = torch.tensor(stroke, dtype=torch.float32)
                    q_phys = self.q
                    dq_phys = self.dq

                    x = compute_cylinder_displacement(q_phys)
                    min_x = torch.tensor(1e-4, dtype=x.dtype)
                    max_x = L - 1e-4
                    x = torch.clamp(x, min=min_x, max=max_x)
                    x_dot = compute_cylinder_velocity(q_phys, dq_phys)

                    # 面积（与models.physics_constraints.get_cylinder_areas保持一致）
                    dA = torch.tensor([63, 63, 45], dtype=torch.float32) * 1e-3
                    Aa = (math.pi / 4.0) * dA**2
                    dB = torch.tensor([35, 35, 30], dtype=torch.float32) * 1e-3
                    Ab = Aa - (math.pi / 4.0) * dB**2

                    Va = V0 + Aa.unsqueeze(0) * x
                    Vb = V0 + Ab.unsqueeze(0) * (L.unsqueeze(0) - x)

                    Q_a = (Va / beta) * self.dPa_dt + Aa.unsqueeze(0) * x_dot
                    Q_b = Ab.unsqueeze(0) * x_dot - (Vb / beta) * self.dPb_dt
                    Q_est = 0.5 * (Q_a + Q_b)

                    stats['Q_mean'] = Q_est.mean(dim=0)
                    stats['Q_std'] = Q_est.std(dim=0) + 1e-8
            except Exception:
                # 保持默认Q统计量，避免因几何/数据异常中断训练
                pass
        
        # 应用归一化
        self.q = (self.q - stats['q_mean']) / stats['q_std']
        self.dq = (self.dq - stats['dq_mean']) / stats['dq_std']
        self.ddq = (self.ddq - stats['ddq_mean']) / stats['ddq_std']
        self.Pa = (self.Pa - stats['Pa_mean']) / stats['Pa_std']
        self.Pb = (self.Pb - stats['Pb_mean']) / stats['Pb_std']
        self.Ppump = (self.Ppump - stats['Ppump_mean']) / stats['Ppump_std']
        self.u = (self.u - stats['u_mean']) / stats['u_std']
        # ✓ 对压力导数也进行归一化
        self.dPa_dt = (self.dPa_dt - stats['dPa_dt_mean']) / stats['dPa_dt_std']
        self.dPb_dt = (self.dPb_dt - stats['dPb_dt_mean']) / stats['dPb_dt_std']
        
        self.norm_stats = stats
        return stats
    
    def denormalize_output(self, Pa, Pb, u):
        """
        反归一化输出：x = z * std + mean
        
        Args:
            Pa, Pb, u: 归一化后的预测值
        
        Returns:
            Pa, Pb, u: 原始尺度的预测值
        """
        if self.norm_stats is None:
            return Pa, Pb, u
        
        Pa = Pa * self.norm_stats['Pa_std'] + self.norm_stats['Pa_mean']
        Pb = Pb * self.norm_stats['Pb_std'] + self.norm_stats['Pb_mean']
        u = u * self.norm_stats['u_std'] + self.norm_stats['u_mean']
        
        return Pa, Pb, u
    
    def __len__(self):
        # 需要留出窗口空间
        return self.N - self.window
    
    def __getitem__(self, idx):
        """
        返回:
            输入 (HGNN):
                q_win: [window, 3] 关节角窗口
                dq_win: [window, 3] 关节速度窗口
                ddq_curr: [3] 当前关节加速度
                Ppump_curr: [1] 当前泵压力
            
            监督信号:
                Pa_curr: [3] 当前无杆腔压力
                Pb_curr: [3] 当前有杆腔压力
                u_curr: [3] 当前阀信号
            
            辅助信号 (用于物理约束):
                dPa_dt: [3] 压力导数
                dPb_dt: [3] 压力导数
                Pa_prev: [3] 上一帧压力
                Pb_prev: [3] 上一帧压力
                q_curr: [3] 当前关节角
                dq_curr: [3] 当前关节速度
        """
        
        # ========== 构建时间窗口 (因果窗口) ==========
        j = idx + self.window  # 当前帧索引
        
        q_win = self.q[idx:j]          # [window, 3]
        dq_win = self.dq[idx:j]        # [window, 3]
        
        # 当前帧数据
        q_curr = self.q[j]             # [3]
        dq_curr = self.dq[j]           # [3]
        ddq_curr = self.ddq[j]         # [3]
        
        Pa_curr = self.Pa[j]           # [3]
        Pb_curr = self.Pb[j]           # [3]
        u_curr = self.u[j]             # [3]
        
        # ✓ 修改: 返回Ppump窗口以捕捉泵压力动态（而不仅是当前值）
        Ppump_win = self.Ppump[idx:j]  # [window, 1]
        Ppump_curr = self.Ppump[j]     # [1] (保留用于Stage2/3)
        
        # ========== ✓ 使用预计算的压力导数（已在高频数据上计算） ==========
        dPa_dt = self.dPa_dt[j]        # [3]
        dPb_dt = self.dPb_dt[j]        # [3]
        
        # 上一帧压力（用于推理时的数值微分）
        if j > 0:
            Pa_prev = self.Pa[j - 1]
            Pb_prev = self.Pb[j - 1]
        else:
            Pa_prev = Pa_curr
            Pb_prev = Pb_curr
        
        return {
            # ========== 输入 ==========
            "q_win": q_win,               # [window, 3]
            "dq_win": dq_win,             # [window, 3]
            "ddq_curr": ddq_curr,         # [3]
            "Ppump_win": Ppump_win,       # [window, 1] ✓ 泵压力历史窗口
            "Ppump_curr": Ppump_curr,     # [1] (用于Stage2/3)
            
            # ========== 监督信号 ==========
            "Pa_curr": Pa_curr,           # [3]
            "Pb_curr": Pb_curr,           # [3]
            "u_curr": u_curr,             # [3]
            
            # ========== 辅助信号 (物理约束) ==========
            "dPa_dt": dPa_dt,             # [3]
            "dPb_dt": dPb_dt,             # [3]
            "Pa_prev": Pa_prev,           # [3]
            "Pb_prev": Pb_prev,           # [3]
            "q_curr": q_curr,             # [3]
            "dq_curr": dq_curr,           # [3]
        }


def create_dataloaders(train_path, test_path, batch_size=128, window=10, 
                       device="cpu", downsample=1, num_workers=4, 
                       normalize=True, val_split=0.25, physics=None):
    """
    创建训练/验证/测试数据加载器
    
    Args:
        train_path: 训练数据路径
        test_path: 测试数据路径
        batch_size: 批大小
        window: 时间窗口
        device: 设备
        downsample: 降采样
        num_workers: DataLoader 工作进程数
        normalize: 是否归一化
        val_split: 验证集比例
    
    Returns:
        train_loader, val_loader, test_loader, norm_stats, dt
    """
    
    print("=" * 60)
    print("创建数据加载器")
    print("=" * 60)
    
    # 加载完整训练数据
    print(f"\n[训练数据] {train_path}")
    full_train_dataset = HydraulicInverseDataset(
        train_path, 
        device=device, 
        window=window,
        downsample=downsample,
        physics=physics
    )
    
    # 划分训练集和验证集
    total_len = len(full_train_dataset)
    train_len = int(total_len * (1 - val_split))
    val_len = total_len - train_len
    
    print(f"  总样本: {total_len}")
    print(f"  训练集: {train_len} ({1-val_split:.1%})")
    print(f"  验证集: {val_len} ({val_split:.1%})")
    
    # 使用Subset保持时序
    from torch.utils.data import Subset
    train_indices = list(range(train_len))
    val_indices = list(range(train_len, total_len))
    
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_train_dataset, val_indices)
    
    # 保存dt供模型使用
    dt = full_train_dataset.dt
    
    # 归一化
    norm_stats = None
    if normalize:
        print("\n[归一化]")
        norm_stats = full_train_dataset.normalize()
        print("  [OK] 已应用归一化")
    
    # GPU配置
    use_pin_memory = device.type == 'cuda'
    actual_num_workers = num_workers if device.type == 'cuda' else 0
    
    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=actual_num_workers,
        pin_memory=use_pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=actual_num_workers,
        pin_memory=use_pin_memory
    )
    
    # 测试集
    print(f"\n[测试集] {test_path}")
    test_dataset = HydraulicInverseDataset(
        test_path,
        device=device,
        window=window,
        downsample=downsample,
        physics=physics
    )
    
    if normalize and norm_stats is not None:
        test_dataset.normalize(norm_stats)
        print("  [OK] 已应用归一化")
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=actual_num_workers,
        pin_memory=use_pin_memory
    )
    
    print("\n" + "=" * 60)
    print(f"训练集: {len(train_dataset)} 样本, {len(train_loader)} 批次")
    print(f"验证集: {len(val_dataset)} 样本, {len(val_loader)} 批次")
    print(f"测试集: {len(test_dataset)} 样本, {len(test_loader)} 批次")
    print(f"时间步长: dt={dt:.4f}s")
    print(f"GPU加速: pin_memory={use_pin_memory}, num_workers={actual_num_workers}")
    print("=" * 60 + "\n")
    
    return train_loader, val_loader, test_loader, norm_stats, dt


# ==================== 测试代码 ====================
if __name__ == "__main__":
    import os
    
    print("测试数据加载器")
    
    # 测试路径
    data_dir = "../data"
    train_file = "data_processed_smooth(820s).mat"
    test_file = "data_test(180s).mat"
    
    train_path = os.path.join(data_dir, train_file)
    test_path = os.path.join(data_dir, test_file)
    
    # 创建数据加载器
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, test_loader = create_dataloaders(
        train_path=train_path,
        test_path=test_path,
        batch_size=32,
        window=10,
        device=device,
        downsample=1
    )
    
    # 测试一个batch
    print("测试获取一个batch:")
    batch = next(iter(train_loader))
    
    print("\n输入:")
    print(f"  q_win: {batch['q_win'].shape}")
    print(f"  dq_win: {batch['dq_win'].shape}")
    print(f"  ddq_curr: {batch['ddq_curr'].shape}")
    print(f"  Ppump_curr: {batch['Ppump_curr'].shape}")
    
    print("\n监督信号:")
    print(f"  Pa_curr: {batch['Pa_curr'].shape}")
    print(f"  Pb_curr: {batch['Pb_curr'].shape}")
    print(f"  u_curr: {batch['u_curr'].shape}")
    
    print("\n辅助信号:")
    print(f"  dPa_dt: {batch['dPa_dt'].shape}")
    print(f"  dPb_dt: {batch['dPb_dt'].shape}")
    print(f"  q_curr: {batch['q_curr'].shape}")
    print(f"  dq_curr: {batch['dq_curr'].shape}")
    
    print("\n✓ 数据加载器测试通过!")
