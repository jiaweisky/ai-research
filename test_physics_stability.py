"""测试physics能量模式的数值稳定性"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def compute_energy_loss_fixed(preds, targets, mode="smooth"):
    """修复后的能量损失计算"""
    if mode == "mse":
        return F.mse_loss(preds, targets)

    n = preds.shape[1]
    f = preds[..., 1]  # (batch, seq)

    if mode == "smooth":
        if n < 3:
            return F.mse_loss(preds, targets)
        second_diff = f[:, :-2] - 2*f[:, 1:-1] + f[:, 2:]
        smooth_loss = (second_diff**2).mean()
        pred_loss = F.mse_loss(preds, targets)
        return pred_loss + 0.1 * smooth_loss

    elif mode == "curvature":
        if preds.shape[2] < 3:
            return F.mse_loss(preds, targets)
        first_deriv = f[:, 1:] - f[:, :-1]
        seconde_deriv = first_deriv[:, 1:] - first_deriv[:, :-1]
        curvature = (seconde_deriv.abs()) / ((1 + first_deriv[:, :-1]**2)**(1.5) + 1e-8)
        curvature_loss = curvature.mean()
        pred_loss = F.mse_loss(preds, targets)
        return pred_loss + 0.05 * curvature_loss

    elif mode == "physics":
        """修复后的物理能量计算"""
        # 找出可能的问题：数值不稳定
        print(f"  Input f range: [{f.min().item():.4f}, {f.max().item():.4f}]")
        print(f"  Input f mean: {f.mean().item():.4f}, std: {f.std().item():.4f}")

        # 应变能（拉伸）
        first_diff = f[:, 1:] - f[:, :-1]
        print(f"  first_diff range: [{first_diff.min().item():.4f}, {first_diff.max().item():.4f}]")
        strain = first_diff**2
        print(f"  strain range: [{strain.min().item():.4f}, {strain.max().item():.4f}]")

        # 弯曲能（曲率）
        if n >= 3:
            # 修改这里：避免大数相减
            second_diff = (f[:, 1:-1] - f[:, :-2]) - (f[:, 2:] - f[:, 1:-1])
            bending = second_diff**2

            strain_mean = strain.mean()
            bending_mean = bending.mean()

            # 检查是否有限
            print(f"  strain_mean: {strain_mean:.6f}, is_finite: {torch.isfinite(strain_mean)}")
            print(f"  bending_mean: {bending_mean:.6f}, is_finite: {torch.isfinite(bending_mean)}")

            if not (torch.isfinite(strain_mean) and torch.isfinite(bending_mean)):
                energy = torch.tensor(0.0, device=preds.device)
            else:
                energy = strain_mean + bending_mean
        else:
            strain_mean = strain.mean()
            if not torch.isfinite(strain_mean):
                energy = torch.tensor(0.0, device=preds.device)
            else:
                energy = strain_mean

        pred_loss = F.mse_loss(preds, targets)
        print(f"  pred_loss: {pred_loss:.6f}, energy: {energy:.6f}")
        return pred_loss + torch.clamp(energy, min=-10, max=10) * 0.01

    return F.mse_loss(preds, targets)


# 测试不同能量模式
torch.manual_seed(42)
np.random.seed(42)

# 模拟一个训练步骤
batch_size = 4
seq_len = 30

# 生成测试数据（归一化后的）
x = torch.randn(batch_size, seq_len, 2)
targets = torch.randn(batch_size, seq_len, 2)

# 模拟一个预测输出
preds = x + torch.randn(batch_size, seq_len, 2) * 0.1

print("="*60)
print("Testing Energy Loss Modes")
print("="*60)

modes = ["baseline", "smooth", "curvature", "physics"]

for mode in modes:
    print(f"\n--- Mode: {mode} ---")
    try:
        if mode == "baseline":
            loss = F.mse_loss(preds, targets)
        else:
            loss = compute_energy_loss_fixed(preds, targets, mode=mode)
        print(f"Loss: {loss:.6f}, is_finite: {torch.isfinite(loss)}")
    except Exception as e:
        print(f"ERROR: {e}")

print("\n" + "="*60)
print("Testing with gradient computation")
print("="*60)

# 测试反向传播
for mode in ["physics"]:
    print(f"\n--- Mode: {mode} gradient test ---")
    preds_grad = preds.clone().requires_grad_(True)
    try:
        if mode == "baseline":
            loss = F.mse_loss(preds_grad, targets)
        else:
            loss = compute_energy_loss_fixed(preds_grad, targets, mode=mode)

        print(f"Forward Loss: {loss:.6f}")

        loss.backward()
        print(f"Backward successful, grad norm: {preds_grad.grad.norm():.6f}")

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
