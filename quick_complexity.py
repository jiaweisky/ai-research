"""快速版本：函数复杂度分析 - 更少迭代"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt


# 测试函数
def generate_sine(n_points):
    x = np.linspace(0, 4*np.pi, n_points)
    y = np.sin(x)
    return normalize(x, y)

def generate_sigmoid(n_points):
    x = np.linspace(-5, 5, n_points)
    y = 1 / (1 + np.exp(-x))
    return normalize(x, y)

def generate_linear(n_points):
    x = np.linspace(-2, 2, n_points)
    y = 0.5 * x + 1
    return normalize(x, y)

def normalize(x, y):
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)


# 简化的能量函数
def simple_energy(f):
    if f.dim() == 3:
        f = f.squeeze(0)
    if f.shape[1] < 2:
        return torch.tensor(0.0, device=f.device)
    diff = (f[:, 1:] - f[:, :-1]) ** 2
    return diff.mean()


# 模型
class SimpleModel(nn.Module):
    def __init__(self, d_model=16):
        super().__init__()
        self.emb = nn.Linear(2, d_model)
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, nhead=1, dim_feedforward=d_model, batch_first=True),
            num_layers=1
        )
        self.out = nn.Linear(d_model, 2)
        self.pos = nn.Parameter(torch.randn(50, d_model))

    def forward(self, x):
        seq_len = x.shape[1]
        h = self.emb(x) + self.pos[:seq_len]
        h = self.dec(h, h)
        return self.out(h)


def evaluate_at_size(data, train_size, n_iter=2):
    """评估给定训练样本大小的外推性能"""
    if train_size >= data.shape[0] - 5:
        return None

    train_data = data[:train_size]
    test_data = data[train_size:train_size+5]

    mses = []
    for _ in range(n_iter):
        model = SimpleModel()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

        # 快速训练
        model.train()
        for _ in range(20):
            for i in range(train_size - 1):
                opt.zero_grad()
                pred = model(train_data[:i+1].unsqueeze(0))[:, -1:, :]
                loss = F.mse_loss(pred, train_data[i+1:i+2].unsqueeze(0))
                if train_size >= 3:
                    loss += 0.005 * simple_energy(pred)
                loss.backward()
                opt.step()

        # 外推
        model.eval()
        with torch.no_grad():
            gen = train_data.clone()
            for _ in range(5):
                pred = model(gen.unsqueeze(0))[:, -1:, :]
                gen = torch.cat([gen, pred[0]])
            pred_vals = gen[train_size:train_size+5]
            mse = F.mse_loss(pred_vals, test_data).item()
            mses.append(mse)

    return np.mean(mses)


def run_analysis():
    """运行分析"""
    print("Quick Function Complexity Analysis")
    print("="*50)

    functions = {
        "sine": generate_sine,
        "sigmoid": generate_sigmoid,
        "linear": generate_linear,
    }

    results = {}
    train_sizes = [3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]

    for func_name, generator in functions.items():
        print(f"\n{func_name}:")
        full_data = generator(50)

        curve = []
        converged = False
        conv_point = None

        for size in train_sizes:
            result = evaluate_at_size(full_data, size)
            if result is None:
                break

            curve.append({"size": size, "mse": float(result)})
            print(f"  {size:2d} samples: MSE={result:.4f}")

            if result < 0.02:
                if not converged:
                    converged = True
                    conv_point = size
                    print(f"  >> Converged at {size}!")

        results[func_name] = {"converged": converged, "point": conv_point, "curve": curve}

    # 保存结果
    with open("results/quick_complexity.json", "w") as f:
        json.dump(results, f, indent=2)

    # 摘要
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"{'Function':<10} {'Converged':<10} {'Samples':<10}")
    print("-"*50)
    for name, data in results.items():
        print(f"{name:<10} {str(data['converged']):<10} {str(data['point']):<10}")

    # 简单的文本可视化
    print("\nLEARNING CURVES:")
    for name, data in results.items():
        print(f"\n{name}:")
        for c in data["curve"]:
            bar = "=" * int(min(50, c["mse"] * 2000))
            print(f"  {c['size']:2d}s: {bar} {c['mse']:.4f}")

    return results


if __name__ == "__main__":
    run_analysis()
