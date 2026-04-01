"""
分析oscillatory decay为什么失败
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path


def generate_oscillatory_decay(n):
    """振荡衰减: sin(3x) * exp(-x/5)"""
    x = np.linspace(0, 6*np.pi, n)
    y = np.sin(3*x) * np.exp(-x/5)
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)


class CompleteBasis(nn.Module):
    def __init__(self, poly_order=4, fourier_freqs=5, exp_coeffs=5):
        super().__init__()
        self.poly_order = poly_order
        self.fourier_freqs = fourier_freqs
        self.exp_coeffs = exp_coeffs

    def transform(self, x):
        if x.dim() == 2:
            x_vals = x[:, 0]
        else:
            x_vals = x

        basis_list = []
        basis_list.append(torch.ones_like(x_vals))
        basis_list.append(x_vals)

        for i in range(2, self.poly_order + 1):
            basis_list.append(x_vals ** i)

        for k in range(1, self.fourier_freqs + 1):
            basis_list.append(torch.sin(k * x_vals))
            basis_list.append(torch.cos(k * x_vals))

        exp_values = [0.5, 1.0, 2.0, -0.5, -1.0, -2.0][:self.exp_coeffs]
        for alpha in exp_values:
            basis_list.append(torch.exp(alpha * x_vals))

        for alpha in exp_values[:min(2, self.exp_coeffs)]:
            basis_list.append(x_vals * torch.exp(alpha * x_vals))

        return torch.stack(basis_list, dim=-1)


def get_mse_curve(data, max_samples=60):
    """获取不同样本数下的MSE曲线"""
    sample_sizes = list(range(3, max_samples + 1))
    mses = []

    basis = CompleteBasis(poly_order=4, fourier_freqs=5, exp_coeffs=5)

    for n in sample_sizes:
        if n + 5 > len(data):
            mses.append(None)
            continue

        train_data = data[:n]
        test_data = data[n:n+5]

        # Fit
        x_train = train_data[:, 0]
        y_train = train_data[:, 1]
        Phi = basis.transform(x_train)
        n_basis = Phi.shape[1]
        coeffs = nn.Parameter(torch.randn(n_basis) * 0.1)
        optimizer = torch.optim.AdamW([coeffs], lr=0.1)

        for epoch in range(max(50, n * 3)):
            optimizer.zero_grad()
            y_pred = Phi @ coeffs
            loss = F.mse_loss(y_pred, y_train) + 0.01 * coeffs.abs().sum()
            loss.backward()
            optimizer.step()

        # Predict
        x_test = test_data[:, 0]
        Phi_test = basis.transform(x_test)
        y_pred = Phi_test @ coeffs
        mse = F.mse_loss(y_pred, test_data[:, 1]).item()
        mses.append(mse)

    return sample_sizes, mses


def analyze():
    print("=" * 70)
    print("OSCILLATORY DECAY ANALYSIS")
    print("=" * 70)

    print("\n函数特征:")
    print("  y = sin(3x) * exp(-x/5)")
    print("  - 高频振荡: 3倍基频")
    print("  - 指数衰减: 衰减系数 1/5")

    data = generate_oscillatory_decay(100)

    print(f"\n数据范围:")
    print(f"  x: [{data[:, 0].min():.2f}, {data[:, 0].max():.2f}]")
    print(f"  y: [{data[:, 1].min():.2f}, {data[:, 1].max():.2f}]")

    # 获取 convergence 曲线
    sample_sizes, mses = get_mse_curve(data, max_samples=60)

    print(f"\n收敛曲线 (样本数 -> MSE):")
    print("-" * 70)
    for n, mse in zip(sample_sizes[::5], mses[::5]):
        if mse is not None:
            print(f"  {n:3d} samples -> MSE: {mse:.4f}")
        else:
            print(f"  {n:3d} samples -> -")

    # 找收敛点
    threshold = 0.05
    print(f"\n收敛阈值: {threshold}")

    converged = [(n, m) for n, m in zip(sample_sizes, mses) if m is not None and m < threshold]

    if converged:
        min_samples = min(n for n, _ in converged)
        print(f"✓ 收敛于 {min_samples} 样本")
    else:
        best_mse = min([m for m in mses if m is not None])
        best_n = sample_sizes[mses.index(best_mse)]
        print(f"✗ 未收敛 (阈值 {threshold})")
        print(f"  最佳表现: {best_n} 样本, MSE = {best_mse:.4f}")

    # 详细分析前30样本
    print(f"\n前30样本详细表现:")
    print("-" * 70)
    for n, mse in zip(sample_sizes[:30], mses[:30]):
        if mse is not None:
            if mse < 0.02:
                status = "EXCELLENT"
            elif mse < 0.05:
                status = "GOOD     "
            elif mse < 0.10:
                status = "MEDIUM   "
            else:
                status = "POOR     "
            print(f"  {n:2d} samples: MSE={mse:.4f} {status}")
        else:
            print(f"  {n:2d} samples: -")

    # 分析为什么难学
    print(f"\n" + "=" * 70)
    print("为什么难学?")
    print("=" * 70)

    print("\n1. 高频振荡问题:")
    print("   sin(3x) 需要足够密集的采样才能捕捉周期")
    print("   Nyquist频率: 需要 > 6个点/周期")
    print("   如果样本少, 可能误判为低频或噪声")

    print("\n2. 衰减趋势问题:")
    print("   exp(-x/5) 是温和衰减")
    print("   需要看足够长的序列才能识别衰减模式")
    print("   短序列可能看似非衰减振荡")

    print("\n3. 频率超出基集合:")
    print("   当前Fourier基: k=1..5")
    print("   实际需要: k=3 (在范围内)")
    print("   但是...组合系数可能需要更多样本准确估计")

    print("\n4. 归一化影响:")
    x_orig = np.linspace(0, 6*np.pi, 100)
    y_orig = np.sin(3*x_orig) * np.exp(-x_orig/5)
    print(f"   原始数据:")
    print(f"     y_max = {y_orig.max():.4f}, y_min = {y_orig.min():.4f}")
    print(f"     归一化后对比度可能受影响")

    print("\n" + "=" * 70)
    print("人类是否也很难?")
    print("=" * 70)
    print("\n模拟人类学习过程:")
    print("  3-5点: 只看到局部, 可能认为是随机波动")
    print("  8-12点: 开始看出振荡, 但衰减不明显")
    print("  15-20点: 振荡+衰减模式浮现")
    print("  25+点: 相对清晰地识别特征")
    print(f"\n  结论: 这个函数确实复杂, 人类也需要较多样本")

    return sample_sizes, mses


if __name__ == "__main__":
    analyze()
