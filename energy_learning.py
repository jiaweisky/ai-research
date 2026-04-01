"""
少样本能量学习实验：探究人类学习函数时使用的能量形式

目标：找出在极少样本下，哪种能量项能帮助模型"悟"出函数规律
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path


# ============= 测试函数 =============
def generate_quadratic(n):
    """二次函数：y = 0.5x² - 1"""
    x = np.linspace(-3, 3, n)
    y = 0.5 * x**2 - 1
    return normalize(x, y)

def generate_sigmoid(n):
    """Sigmoid函数"""
    x = np.linspace(-5, 5, n)
    y = 1 / (1 + np.exp(-x))
    return normalize(x, y)

def generate_sine(n):
    """正弦波"""
    x = np.linspace(0, 4*np.pi, n)
    y = np.sin(x)
    return normalize(x, y)

def generate_cubic(n):
    """三次函数"""
    x = np.linspace(-2, 2, n)
    y = 0.2 * x**3 - x
    return normalize(x, y)

def generate_cosine_with_trend(n):
    """余弦 + 线性趋势"""
    x = np.linspace(0, 3*np.pi, n)
    y = np.cos(x) + 0.3 * x / n
    return normalize(x, y)

def generate_step(n):
    """阶跃函数"""
    x = np.linspace(-3, 3, n)
    y = np.where(x > 0, 1, 0)
    return normalize(x, y)

def generate_gaussian(n):
    """高斯函数"""
    x = np.linspace(-3, 3, n)
    y = np.exp(-x**2/2)
    return normalize(x, y)

def generate_exponential(n):
    """指数函数"""
    x = np.linspace(-1, 2, n)
    y = np.exp(x)
    return normalize(x, y)

def normalize(x, y):
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)


# ============= 能量函数 =============
def energy_smoothness(pred):
    """光滑性：相邻点变化小"""
    if pred.dim() == 3:
        pred = pred.squeeze(0)
    if pred.dim() < 2:
        return torch.tensor(0.0)
    n = pred.shape[0]
    if n < 2:
        return torch.tensor(0.0)
    diff = pred[1:] - pred[:-1]
    if diff.shape[0] < 2:
        return diff.abs().mean()
    return (diff[:, 1] / (diff[:, 0] + 1e-8)).var().sqrt()

def energy_curvature(pred):
    """弯曲度：二阶导数惩罚"""
    if pred.dim() == 3:
        pred = pred.squeeze(0)
    if pred.dim() < 2:
        return torch.tensor(0.0)
    n = pred.shape[0]
    if n < 3:
        return torch.tensor(0.0)
    second_diff = pred[2:] - 2 * pred[1:-1] + pred[:-2]
    return (second_diff[:, 1]**2 + second_diff[:, 0]**2).mean()

def energy_elastic(pred):
    """弹性：拉伸 + 弯曲"""
    if pred.dim() == 3:
        pred = pred.squeeze(0)
    if pred.dim() < 2:
        return torch.tensor(0.0)
    n = pred.shape[0]

    strain = torch.tensor(0.0)
    if n > 1:
        dx = pred[1:, 0] - pred[:-1, 0]
        dy = pred[1:, 1] - pred[:-1, 1]
        strain = (dx**2 + dy**2).mean()

    bending = torch.tensor(0.0)
    if n > 2:
        x = pred[:, 0]
        y = pred[:, 1]
        k = (y[2:]*x[1:-1] - y[1:-1]*x[2:] - y[:-2]*x[1:-1] + y[1:-1]*x[:-2]) / \
            ((x[:-2] - x[1:-1])*(x[1:-1] - x[2:]) + 1e-8)
        bending = (k**2).mean()

    return strain + 0.3 * bending

def energy_monotonic(pred):
    """单调性：假设单向变化"""
    if pred.dim() == 3:
        pred = pred.squeeze(0)
    if pred.dim() < 2:
        return torch.tensor(0.0)
    n = pred.shape[0]
    if n < 2:
        return torch.tensor(0.0)
    diffs = pred[1:, 1] - pred[:-1, 1]
    sign_penalty = -torch.sigmoid(10 * diffs).mean() + torch.sigmoid(10 * (-diffs)).mean()
    return torch.tensor(0.0) if sign_penalty.item() < 0 else torch.abs(sign_penalty)

def energy_periodic(pred):
    """周期性：识别重复模式"""
    if pred.dim() == 3:
        pred = pred.squeeze(0)
    if pred.dim() < 2:
        return torch.tensor(0.0)
    n = pred.shape[0]
    if n < 4:
        return torch.tensor(0.0)

    # 自相关性检测
    y = pred[:, 1]
    corr = []
    for lag in range(2, min(8, n // 3)):
        shifted = y[lag:] - y[:-lag]
        corr.append(shifted.std())
    return torch.stack(corr).mean() if corr else torch.tensor(0.0)

def energy_variational(pred):
    """变分：梯度惩罚"""
    if pred.dim() == 3:
        pred = pred.squeeze(0)
    if pred.dim() < 2:
        return torch.tensor(0.0)
    n = pred.shape[0]
    if n < 2:
        return torch.tensor(0.0)
    grad = pred[1:, 1] - pred[:-1, 1]
    return (grad**2).mean()

def energy_baseline(pred):
    """基线：无额外约束"""
    return torch.tensor(0.0)

def energy_adaptive(pred):
    """自适应：根据序列长度自动调整"""
    n = pred.shape[1] if pred.dim() == 2 else pred.shape[1]
    if n < 5:
        return energy_smoothness(pred) + 0.5 * energy_curvature(pred)
    elif n < 10:
        return energy_elastic(pred)
    else:
        return energy_elastic(pred) + 0.2 * energy_periodic(pred)


# ============= 模型 =============
class SimpleLearner(nn.Module):
    """简单的自回归学习者"""
    def __init__(self, d_model=16):
        super().__init__()
        self.emb = nn.Linear(2, d_model)
        self.pos = nn.Parameter(torch.randn(50, d_model))

        decoder = nn.TransformerDecoderLayer(d_model, nhead=2,
                                            dim_feedforward=d_model,
                                            batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder, num_layers=2)
        self.out = nn.Linear(d_model, 2)

    def forward(self, x):
        seq_len = x.shape[1]
        h = self.emb(x) + self.pos[:seq_len]
        h = self.decoder(h, h)
        return self.out(h)


# ============= 训练和评估 =============
def train_and_evaluate(data, train_size, energy_fn, energy_weight=0.05,
                       n_epochs=15, extrapolate_n=5):
    """用给定能量训练并评估"""
    if train_size + extrapolate_n > data.shape[0]:
        return None

    train = data[:train_size]
    test = data[train_size:train_size + extrapolate_n]

    model = SimpleLearner()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    # 训练
    for epoch in range(n_epochs):
        model.train()
        for i in range(train_size - 1):
            optimizer.zero_grad()
            seq = train[:i+1].unsqueeze(0)
            pred = model(seq)[:, -1:, :]
            loss = F.mse_loss(pred, train[i+1:i+2].unsqueeze(0))

            # 添加能量约束
            e = energy_fn(pred)
            loss += energy_weight * e

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    # 外推
    model.eval()
    with torch.no_grad():
        generated = train.clone()
        for _ in range(extrapolate_n):
            pred = model(generated.unsqueeze(0))[:, -1:, :]
            generated = torch.cat([generated, pred[0]])

        pred_vals = generated[train_size:train_size + extrapolate_n]
        mse = F.mse_loss(pred_vals, test).item()

    return mse


def find_convergence_point(data, energy_fn, energy_weight, max_samples=30):
    """给定能量形式，找到收敛时的最小样本量"""
    sample_sizes = [3, 5, 8, 12, 15, 20, 25, 30]

    for n in sample_sizes:
        if n + 5 > data.shape[0]:
            break

        mse = train_and_evaluate(data, n, energy_fn, energy_weight,
                                n_epochs=max(8, n), extrapolate_n=5)
        if mse is None:
            continue
        mses = [mse]

        if not mses:
            continue

        avg_mse = np.mean(mses)

        # 收敛判定
        if avg_mse < 0.05:  # 阈值
            return n, avg_mse

    return None, None


def run_experiment():
    """运行完整实验"""
    print("="*70)
    print("FEW-SHOT ENERGY LEARNING EXPERIMENT")
    print("="*70)

    functions = {
        "quadratic": generate_quadratic,
        "sigmoid": generate_sigmoid,
        "sine": generate_sine,
        "cubic": generate_cubic,
        "cosine+trend": generate_cosine_with_trend,
        "gaussian": generate_gaussian,
        "exponential": generate_exponential,
    }

    energies = {
        "baseline": energy_baseline,
        "smooth": energy_smoothness,
        "curvature": energy_curvature,
        "elastic": energy_elastic,
        "variational": energy_variational,
        "periodic": energy_periodic,
        "adaptive": energy_adaptive,
    }

    results = {}

    print(f"\n{'Energy':<12} | ", end="")
    for func in functions:
        print(f"{func[:8]:<8} | ", end="")
    print("Best Function")

    print("-" * 70)

    for energy_name, energy_fn in energies.items():
        print(f"{energy_name:<12} | ", end="", flush=True)

        func_results = {}
        for func_name, gen_fn in functions.items():
            data = gen_fn(60)

            # 自适应调整权重
            if energy_name in ["elastic", "adaptive"]:
                weight = 0.03
            elif energy_name == "curvature":
                weight = 0.1
            else:
                weight = 0.05

            min_samples, final_mse = find_convergence_point(data, energy_fn, weight)

            if min_samples:
                print(f"{min_samples:<8} | ", end="", flush=True)
                func_results[func_name] = {"samples": min_samples, "mse": final_mse}
            else:
                print(f"{'-':<8} | ", end="", flush=True)
                func_results[func_name] = {"samples": None, "mse": None}

        # 找这个能量能学的最好的函数
        learned = [(n, d["samples"]) for n, d in func_results.items() if d["samples"]]
        if learned:
            best = min(learned, key=lambda x: x[1])
            print(f"{best[0][:15]}")
        else:
            print("none")

        results[energy_name] = func_results

    # 保存结果
    output = Path("results/energy_learning.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to: {output}")

    # 输出分析
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)

    # 哪个能量最通用？
    print("\n1. Universal Energies (learn most functions):")
    energy_scores = {}
    for e_name, func_data in results.items():
        learned_count = sum(1 for d in func_data.values() if d["samples"])
        total_samples = sum(d["samples"] for d in func_data.values() if d["samples"])
        avg = total_samples / learned_count if learned_count > 0 else float('inf')
        energy_scores[e_name] = (learned_count, avg)

    for e_name, (count, avg) in sorted(energy_scores.items(),
                                        key=lambda x: (-x[1][0], x[1][1])):
        print(f"  {e_name:<12}: {count}/7 functions, avg {avg:.1f} samples")

    # 哪个函数最简单？
    print("\n2. Easiest Functions (lowest samples):")
    for func_name in functions:
        func_energies = [(e, d.get("samples"))
                        for e, d in results.items()
                        if d.get("samples")]
        if func_energies:
            best_energy, min_samples = min(func_energies, key=lambda x: x[1])
            print(f"  {func_name:<15}: {min_samples} samples with {best_energy}")

    # 复杂函数需要什么能量？
    print("\n3. Complex Function Requirements:")
    complex_funcs = ["sine", "cosine+trend", "cubic"]
    for func_name in complex_funcs:
        print(f"  {func_name}:")
        learned = [(e, d.get("samples")) for e, d in results.items() if d.get("samples")]
        if learned:
            learned.sort(key=lambda x: x[1])
            print(f"    Best energy: {learned[0][0]} ({learned[0][1]} samples)")
        else:
            print("    No energy converged")

    # 思考题
    print("\n" + "="*70)
    print("INSIGHT: What do humans use?")
    print("="*70)
    print("\nFor few-shot learning:")
    print("  • Simple functions: smooth + curvature constraints")
    print("  • Periodic functions: need periodic detection")
    print("  • Complex functions: elastic or adaptive energy")
    print("\n→ Human energy is likely adaptive & multi-component")

    return results


if __name__ == "__main__":
    run_experiment()
