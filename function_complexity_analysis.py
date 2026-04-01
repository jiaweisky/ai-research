"""
函数复杂度分析：评估不同函数类型需要的样本量
目标：确定"完全预测"函数特性所需的最小样本量
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, List
import matplotlib.pyplot as plt


# ============= 测试函数生成 =============
def generate_sine(n_points):
    """正弦波：周期性，平滑"""
    x = np.linspace(0, 4*np.pi, n_points)
    y = np.sin(x)
    return normalize_data(x, y)


def generate_polynomial(n_points, degree=3):
    """多项式：局部特征"""
    x = np.linspace(-2, 2, n_points)
    y = x**3 - 2*x**2 + x - 0.5
    return normalize_data(x, y)


def generate_exponential(n_points):
    """指数函数：单调增长"""
    x = np.linspace(-1, 2, n_points)
    y = np.exp(x)
    return normalize_data(x, y)


def generate_sigmoid(n_points):
    """Sigmoid函数：S型，有转折点"""
    x = np.linspace(-5, 5, n_points)
    y = 1 / (1 + np.exp(-x))
    return normalize_data(x, y)


def generate_combined(n_points):
    """组合函数：sin + linear"""
    x = np.linspace(0, 4*np.pi, n_points)
    y = np.sin(x) + 0.3 * x / x.max()
    return normalize_data(x, y)


def generate_gaussian(n_points):
    """高斯函数：钟形曲线"""
    x = np.linspace(-3, 3, n_points)
    y = np.exp(-x**2)
    return normalize_data(x, y)


def normalize_data(x, y):
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)


# ============= 模型定义 =============
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class AutoRegressiveModel(nn.Module):
    def __init__(self, d_model=32, n_layers=2):
        super().__init__()
        self.embedding = nn.Linear(2, d_model)
        self.pos_encoding = SinusoidalPosEmb(d_model)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead=2, dim_feedforward=d_model*2, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        self.output = nn.Linear(d_model, 2)

    def forward(self, x_seq):
        batch, seq_len, _ = x_seq.shape
        x = self.embedding(x_seq)
        x = x + self.pos_encoding(torch.arange(seq_len, device=x.device)).unsqueeze(0)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        hidden = self.decoder(x, x, tgt_mask=mask)
        return self.output(hidden)


# ============= 能量函数 =============
def elastic_energy(f):
    if f.dim() == 3:
        f = f.squeeze(0)
    n = f.shape[1]
    if n < 3:
        return torch.tensor(0.0, device=f.device)
    strain = torch.abs(f[:, 1:] - f[:, :-1]).mean()
    if n >= 4:
        third_diff = (f[:, 3:] - 3*f[:, 2:-1] + 3*f[:, 1:-2] - f[:, :-3])
        bending = (third_diff ** 2).mean()
    else:
        bending = torch.tensor(0.0, device=f.device)
    return strain + 0.1 * bending


# ============= 学习曲线实验 =============
class LearningCurveExperiment:
    def __init__(self):
        self.results = {}

    def evaluate_at_size(self, data: torch.Tensor, train_size: int,
                        n_iterations: int = 5, extrapolate_to: int = 10):
        """评估在特定训练样本大小下的性能"""
        full_size = data.shape[0]

        # 确保有足够数据用于外推
        if train_size + extrapolate_to > full_size:
            extrapolate_to = full_size - train_size - 1
            if extrapolate_to <= 0:
                return np.inf

        train_data = data[:train_size]
        test_data = data[train_size:train_size+extrapolate_to]

        mse_list = []

        for _ in range(n_iterations):
            model = AutoRegressiveModel(d_model=32, n_layers=2)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

            # 训练
            model.train()
            for epoch in range(50):
                seq_len = train_size
                for i in range(seq_len - 1):
                    x_seq = train_data[:i+1].unsqueeze(0)
                    target = train_data[i+1:i+2].unsqueeze(0)

                    optimizer.zero_grad()
                    preds = model(x_seq)[:, -1:, :]
                    loss = F.mse_loss(preds, target)

                    if seq_len >= 3:
                        f_pred = preds[0]
                        loss += 0.01 * elastic_energy(f_pred.unsqueeze(0))

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

            # 外推评估
            model.eval()
            with torch.no_grad():
                generated = train_data.clone()
                for _ in range(extrapolate_to):
                    seq = generated.unsqueeze(0)
                    pred = model(seq)[:, -1:, :]
                    generated = torch.cat([generated, pred[0]])

                pred_vals = generated[train_size:train_size+extrapolate_to]
                mse = F.mse_loss(pred_vals, test_data).item()
                mse_list.append(mse)

        return np.mean(mse_list), np.std(mse_list)

    def run_learning_curve(self, func_name: str, generator: Callable, total_points: int = 100):
        """运行学习曲线实验"""
        print(f"\n{'='*50}")
        print(f"Analyzing: {func_name}")
        print(f"{'='*50}")

        full_data = generator(total_points)

        # 测试不同训练样本大小
        train_sizes = [3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80]

        results = []
        converged = False
        convergence_point = None

        prev_mse = None
        stable_count = 0

        for size in train_sizes:
            if size >= total_points - 10:
                break

            mean_mse, std_mse = self.evaluate_at_size(full_data, size, n_iterations=3)

            results.append({
                "train_size": size,
                "extrapolation_mse_mean": float(mean_mse),
                "extrapolation_mse_std": float(std_mse)
            })

            print(f"  {size:3d} samples: MSE={mean_mse:.6f} ± {std_mse:.6f}")

            # 判断收敛
            threshold = 0.01  # 收敛阈值
            if mean_mse < threshold:
                if prev_mse is not None and abs(mean_mse - prev_mse) < threshold * 0.5:
                    stable_count += 1
                    if stable_count >= 3 and not converged:
                        converged = True
                        convergence_point = size
                        print(f"  >> Converged at {size} samples!")
                else:
                    stable_count = 0
            prev_mse = mean_mse

        self.results[func_name] = {
            "total_points": total_points,
            "converged": converged,
            "convergence_point": convergence_point,
            "learning_curve": results
        }

        return results

    def analyze_complexity(self):
        """分析函数复杂度与所需样本量的关系"""
        functions = {
            "sine": generate_sine,
            "polynomial": generate_polynomial,
            "exponential": generate_exponential,
            "sigmoid": generate_sigmoid,
            "combined": generate_combined,
            "gaussian": generate_gaussian,
        }

        print("\n" + "="*60)
        print("FUNCTION COMPLEXITY ANALYSIS")
        print("Finding minimum samples for mastery")
        print("="*60)

        for func_name, generator in functions.items():
            self.run_learning_curve(func_name, generator, total_points=80)

        # 保存结果
        output_file = Path("results/complexity_analysis.json")
        with open(output_file, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

        return self.results

    def visualize(self):
        """可视化学习曲线"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        markers = ['o', 's', '^', 'D', 'v', '*']

        for i, (func_name, data) in enumerate(self.results.items()):
            ax = axes[i]

            curve = data["learning_curve"]
            sizes = [c["train_size"] for c in curve]
            means = [c["extrapolation_mse_mean"] for c in curve]
            stds = [c["extrapolation_mse_std"] for c in curve]

            ax.errorbar(sizes, means, yerr=stds, marker=markers[i], color=colors[i],
                       linewidth=2, markersize=6, capsize=4, label=func_name)

            # 标记收敛点
            if data["converged"]:
                conv_point = data["convergence_point"]
                ax.axvline(x=conv_point, color='red', linestyle='--', alpha=0.5,
                          label=f'Converged at {conv_point}')

            ax.set_xlabel("Training Samples", fontsize=10)
            ax.set_ylabel("Extrapolation MSE", fontsize=10)
            ax.set_title(f"{func_name.title()}", fontsize=12, fontweight='bold')
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        plt.tight_layout()
        output_file = Path("results/complexity_analysis_visualization.png")
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {output_file}")
        plt.close()

        # 创建对比图
        fig, ax = plt.subplots(figsize=(12, 6))

        for i, (func_name, data) in enumerate(self.results.items()):
            curve = data["learning_curve"]
            sizes = [c["train_size"] for c in curve]
            means = [c["extrapolation_mse_mean"] for c in curve]

            ax.plot(sizes, means, marker=markers[i], color=colors[i],
                   linewidth=2, markersize=6, label=func_name)

            if data["converged"]:
                conv_point = data["convergence_point"]
                # 找到对应的MSE
                conv_mse = next((c["extrapolation_mse_mean"] for c in curve
                               if c["train_size"] == conv_point), None)
                if conv_mse is not None:
                    ax.scatter([conv_point], [conv_mse], color='red', s=200,
                              marker='*', zorder=10, alpha=0.7)

        ax.axhline(y=0.01, color='gray', linestyle=':', alpha=0.7,
                  label='Convergence Threshold (MSE=0.01)')
        ax.set_xlabel("Training Samples", fontsize=12)
        ax.set_ylabel("Extrapolation MSE", fontsize=12)
        ax.set_title("Learning Curve Comparison Across Function Types",
                    fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10, loc='upper right')

        plt.tight_layout()
        output_file = Path("results/complexity_comparison.png")
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Comparison saved to: {output_file}")
        plt.close()

        # 打印摘要
        self._print_summary()

    def _print_summary(self):
        """打印摘要"""
        print("\n" + "="*60)
        print("SUMMARY: Minimum Samples for Function Mastery")
        print("="*60)
        print(f"\n{'Function':<15} {'Converged?':<12} {'Min Samples':<12}")
        print("-"*60)

        converged_funcs = []
        for func_name, data in self.results.items():
            converged = "Yes" if data["converged"] else "No"
            samples = data["convergence_point"] if data["converged"] else "N/A"
            print(f"{func_name:<15} {converged:<12} {str(samples):<12}")

            if data["converged"]:
                converged_funcs.append((func_name, data["convergence_point"]))

        if converged_funcs:
            avg_samples = sum(s for _, s in converged_funcs) / len(converged_funcs)
            print("\n" + "-"*60)
            print(f"Average samples for mastery: {avg_samples:.1f}")
            print(f"Range: {min(s for _, s in converged_funcs)} - {max(s for _, s in converged_funcs)}")


def main():
    experiment = LearningCurveExperiment()
    results = experiment.analyze_complexity()
    experiment.visualize()


if __name__ == "__main__":
    main()
