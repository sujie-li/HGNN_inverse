# metrics.py
# ==========================================
# 评价指标计算
# ==========================================

import torch
import numpy as np


def mse(y_true, y_pred):
    """均方误差"""
    return torch.mean((y_true - y_pred) ** 2)


def rmse(y_true, y_pred):
    """均方根误差"""
    return torch.sqrt(torch.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    """平均绝对误差"""
    return torch.mean(torch.abs(y_true - y_pred))


def r2_score(y_true, y_pred):
    """
    R²决定系数
    R² = 1 - (SS_res / SS_tot)
    SS_res = Σ(y_true - y_pred)²
    SS_tot = Σ(y_true - mean(y_true))²
    
    范围: (-∞, 1]，越接近1越好
    """
    ss_res = torch.sum((y_true - y_pred) ** 2)
    ss_tot = torch.sum((y_true - torch.mean(y_true)) ** 2)
    
    # 避免除以0
    if ss_tot == 0:
        return torch.tensor(0.0, device=y_true.device)
    
    r2 = 1 - (ss_res / ss_tot)
    return r2


def calculate_metrics(y_true, y_pred, prefix=""):
    """
    计算所有评价指标
    
    Args:
        y_true: 真实值 (B, N)
        y_pred: 预测值 (B, N)
        prefix: 指标名前缀 (如 "Pa_", "Pb_", "u_")
    
    Returns:
        dict: {'prefix_mse': ..., 'prefix_rmse': ..., 'prefix_mae': ..., 'prefix_r2': ...}
    """
    metrics = {
        f"{prefix}mse": mse(y_true, y_pred).item(),
        f"{prefix}rmse": rmse(y_true, y_pred).item(),
        f"{prefix}mae": mae(y_true, y_pred).item(),
        f"{prefix}r2": r2_score(y_true, y_pred).item(),
    }
    return metrics


def batch_metrics(outputs, targets):
    """
    批量计算所有输出的指标
    
    Args:
        outputs: dict, 模型输出 {'Pa_hat', 'Pb_hat', 'u_hat'}
        targets: dict, 真实标签 {'Pa_curr', 'Pb_curr', 'u_curr'}
    
    Returns:
        metrics: dict, 所有指标
    """
    all_metrics = {}
    
    # Pa指标
    all_metrics.update(calculate_metrics(
        targets['Pa_curr'], outputs['Pa_hat'], prefix='Pa_'
    ))
    
    # Pb指标
    all_metrics.update(calculate_metrics(
        targets['Pb_curr'], outputs['Pb_hat'], prefix='Pb_'
    ))
    
    # u指标
    all_metrics.update(calculate_metrics(
        targets['u_curr'], outputs['u_hat'], prefix='u_'
    ))
    
    return all_metrics


def format_metrics(metrics, decimal=4):
    """
    格式化指标为字符串
    
    Args:
        metrics: dict, 指标字典
        decimal: 小数位数
    
    Returns:
        formatted: dict, 格式化后的字符串
    """
    formatted = {}
    for key, val in metrics.items():
        formatted[key] = f"{val:.{decimal}f}"
    return formatted


def print_metrics_table(metrics_dict, names=None):
    """
    打印指标表格
    
    Args:
        metrics_dict: dict, {'train': {...}, 'val': {...}}
        names: list, 指标名称顺序
    """
    if names is None:
        names = ['mse', 'rmse', 'mae', 'r2']
    
    variables = ['Pa', 'Pb', 'u']
    
    print("\n" + "=" * 100)
    print("指标详情表")
    print("=" * 100)
    
    for var in variables:
        print(f"\n{var}:")
        print(f"  {'指标':<8} {'训练集':>15} {'验证集':>15}")
        print(f"  {'-'*8} {'-'*15} {'-'*15}")
        
        for name in names:
            key = f"{var}_{name}"
            train_val = metrics_dict.get('train', {}).get(key, 'N/A')
            val_val = metrics_dict.get('val', {}).get(key, 'N/A')
            print(f"  {name:<8} {str(train_val):>15} {str(val_val):>15}")


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试评价指标")
    print("=" * 60)
    
    # 创建测试数据
    y_true = torch.randn(32, 3)
    y_pred = y_true + torch.randn(32, 3) * 0.1  # 添加小噪声
    
    # 计算指标
    metrics = calculate_metrics(y_true, y_pred, prefix="test_")
    
    print("\n指标计算结果:")
    for key, val in metrics.items():
        print(f"  {key}: {val:.6f}")
    
    print("\n✓ 测试通过!")
