"""
基变换能量学习实验：探究合适的基变换如何帮助少样本学习

核心思想：人类学习时可能先做"基变换"，然后在变换空间中应用稀疏性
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

def generate_sigmoid(n):
    """Sigmoid函数"""
    x = np.linspace(-5, 5, n)
    y = 1 / (1 + np.exp(-x))
    return normalize(x, y)

def generate_cosine_with_trend(n):
    """余弦 + 线性趋势"""
    x = np.linspace(0, 3*np.pi, n)
    y = np.cos(x) + 0.3 * x / n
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


# ============= 基变换 =============
class PolynomialBasis:
    """多项式基：1, x, x², x³, ..."""
    def __init__(self, order=5):
        self.order = order

    def transform(self, x):
        """x: (n,) or (n, 2)"""
        if x.dim() == 2:
            x_vals = x[:, 0]
        else:
            x_vals = x

        basis = torch.stack([x_vals**i for i in range(self.order + 1)], dim=-1)
        return basis

class FourierBasis:
    """傅里叶基：sin(kx), cos(kx)"""
    def __init__(self, n_freqs=5):
        self.n_freqs = n_freqs

    def transform(self, x):
        """x: (n,) or (n, 2)"""
        if x.dim() == 2:
            x_vals = x[:, 0]
        else:
            x_vals = x

        basis_list = []
        basis_list.append(torch.ones_like(x_vals))  # DC component
        for k in range(1, self.n_freqs + 1):
            basis_list.append(torch.sin(k * x_vals))
            basis_list.append(torch.cos(k * x_vals))
        return torch.stack(basis_list, dim=-1)

class MixedBasis:
    """混合基：多项式 + 傅里叶"""
    def __init__(self, poly_order=3, n_freqs=3):
        self.poly = PolynomialBasis(poly_order)
        self.fourier = FourierBasis(n_freqs)

    def transform(self, x):
        if x.dim() == 2:
            x_vals = x[:, 0]
        else:
            x_vals = x

        poly_basis = self.poly.transform(x)
        fourier_basis = self.fourier.transform(x)
        return torch.cat([poly_basis, fourier_basis], dim=-1)


# ============= 基空间中的能量函数 =============
def energy_sparsity(coeffs, l1_weight=1.0, l2_weight=0.1):
    """稀疏性约束：L1 + L2"""
    l1 = coeffs.abs().mean()
    l2 = (coeffs ** 2).mean()
    return l1_weight * l1 + l2_weight * l2

def energy_smooth_coeffs(coeffs):
    """系数平滑：相邻基函数系数变化小"""
    if coeffs.shape[0] < 2:
        return torch.tensor(0.0)
    diff = coeffs[1:] - coeffs[:-1]
    return diff.abs().mean()

def energy_low_freq_bias(coeffs):
    """低频偏置：惩罚高频分量"""
    n = len(coeffs)
    if n <= 2:
        return torch.tensor(0.0)

    # 后面的系数认为是高频
    high_freq_mask = torch.cat([torch.zeros(n // 2), torch.ones(n - n // 2)])
    return (coeffs.abs() * high_freq_mask).sum()


# ============= 基空间回归模型 =============
class BasisRegressionLearner:
    """基于基变换的回归学习器"""
    def __init__(self, basis, energy_fn=None, energy_weight=0.01):
        self.basis = basis
        self.energy_fn = energy_fn
        self.energy_weight = energy_weight
        self.coeffs = None

    def fit(self, train_data, n_epochs=200):
        """拟合模型"""
        x_train = train_data[:, 0]
        y_train = train_data[:, 1]

        # 基变换
        Phi = self.basis.transform(x_train)  # (n_train, n_basis)

        # 线性回归：寻找系数使得 y ≈ Phi @ coeffs
        n_basis = Phi.shape[1]
        self.coeffs = nn.Parameter(torch.randn(n_basis) * 0.1)
        optimizer = torch.optim.AdamW([self.coeffs], lr=0.1)

        for epoch in range(n_epochs):
            optimizer.zero_grad()

            # 预测
            y_pred = Phi @ self.coeffs

            # 损失
            loss = F.mse_loss(y_pred, y_train)

            # 添加能量约束
            if self.energy_fn is not None:
                e = self.energy_fn(self.coeffs)
                loss += self.energy_weight * e

            loss.backward()
            optimizer.step()

    def predict(self, x_test):
        """预测"""
        Phi_test = self.basis.transform(x_test)
        return Phi_test @ self.coeffs

    def train_and_evaluate(self, data, train_size, extrapolate_n=5, n_trials=3):
        """训练并评估外推性能"""
        if train_size + extrapolate_n > data.shape[0]:
            return None

        train_data = data[:train_size]
        test_data = data[train_size:train_size + extrapolate_n]

        mses = []
        for _ in range(n_trials):
            # 重新初始化模型
            self.coeffs = None
            self.fit(train_data, n_epochs=max(50, train_size * 3))

            # 外推预测
            x_test = test_data[:, 0]
            y_pred = self.predict(x_test)

            mse = F.mse_loss(y_pred, test_data[:, 1]).item()
            mses.append(mse)

        return np.mean(mses)

    def find_convergence_point(self, data, sample_sizes, extrapolate_n=5, threshold=0.05):
        """找到收敛点"""
        for n in sample_sizes:
            if n + extrapolate_n > data.shape[0]:
                break

            mse = self.train_and_evaluate(data, n, extrapolate_n)

            if mse is not None and mse < threshold:
                return n, mse

        return None, None


# ============= 主实验 =============
def run_experiment():
    """运行完整实验"""
    print("="*80)
    print("BASIS TRANSFORMATION ENERGY LEARNING EXPERIMENT")
    print("="*80)

    functions = {
        "quadratic": generate_quadratic,
        "sine": generate_sine,
        "cubic": generate_cubic,
        "sigmoid": generate_sigmoid,
        "cosine+trend": generate_cosine_with_trend,
        "gaussian": generate_gaussian,
        "exponential": generate_exponential,
    }

    # 定义不同的基变换 + 能量组合
    approaches = {
        "Poly+None": {
            "basis": PolynomialBasis(order=5),
            "energy": None,
            "weight": 0
        },
        "Poly+Sparse": {
            "basis": PolynomialBasis(order=6),
            "energy": energy_sparsity,
            "weight": 0.05
        },
        "Poly+LowFreq": {
            "basis": PolynomialBasis(order=8),
            "energy": energy_low_freq_bias,
            "weight": 0.01
        },
        "Fourier+None": {
            "basis": FourierBasis(n_freqs=5),
            "energy": None,
            "weight": 0
        },
        "Fourier+Sparse": {
            "basis": FourierBasis(n_freqs=6),
            "energy": energy_sparsity,
            "weight": 0.03
        },
        "Fourier+LowFreq": {
            "basis": FourierBasis(n_freqs=8),
            "energy": energy_low_freq_bias,
            "weight": 0.005
        },
        "Mixed+Sparse": {
            "basis": MixedBasis(poly_order=4, n_freqs=4),
            "energy": energy_sparsity,
            "weight": 0.03
        },
    }

    sample_sizes = [3, 5, 8, 12, 15, 20, 25, 30]
    results = {}

    # 打印表头
    print(f"\n{'Approach':<15} ", end="")
    for func in functions:
        print(f"{func[:10]:<8} ", end="")
    print("Coverage")

    print("-" * 80)

    for approach_name, config in approaches.items():
        print(f"{approach_name:<15} ", end="", flush=True)

        func_results = {}
        for func_name, gen_fn in functions.items():
            data = gen_fn(60)

            learner = BasisRegressionLearner(
                basis=config["basis"],
                energy_fn=config["energy"],
                energy_weight=config["weight"]
            )

            min_samples, final_mse = learner.find_convergence_point(data, sample_sizes)

            if min_samples:
                print(f"{min_samples:<8} ", end="", flush=True)
                func_results[func_name] = {"samples": min_samples, "mse": final_mse}
            else:
                print(f"{'-':<8} ", end="", flush=True)
                func_results[func_name] = {"samples": None, "mse": None}

        # 统计覆盖率
        learned = sum(1 for d in func_results.values() if d["samples"])
        print(f"{learned}/{len(functions)}")

        results[approach_name] = func_results

    # 保存结果
    output = Path("results/basis_energy_learning.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to: {output}")

    # 分析
    print("\n" + "="*80)
    print("ANALYSIS")
    print("="*80)

    print("\n1. Approach Coverage (learned functions / total):")
    approach_scores = []
    for name, func_data in results.items():
        learned = sum(1 for d in func_data.values() if d["samples"])
        avg = sum(d["samples"] for d in func_data.values() if d["samples"]) / learned if learned > 0 else float('inf')
        approach_scores.append((name, learned, avg))
        print(f"  {name:<15}: {learned}/{len(functions)}, avg {avg:.1f} samples")

    # 排序
    approach_scores.sort(key=lambda x: (-x[1], x[2]))
    print("\n2. Best Approaches:")
    for name, learned, avg in approach_scores[:3]:
        print(f"  Rank: {name} ({learned} functions, {avg:.1f} average samples)")

    # 每个函数的最佳方法
    print("\n3. Best Approach for Each Function:")
    for func_name in functions:
        best = None
        best_samples = float('inf')
        for approach_name, func_data in results.items():
            samples = func_data[func_name].get("samples")
            if samples and samples < best_samples:
                best = approach_name
                best_samples = samples

        if best:
            print(f"  {func_name:<15}: {best[:20]:20} ({best_samples} samples)")
        else:
            print(f"  {func_name:<15}: No approach converged")

    # 关键洞察
    print("\n" + "="*80)
    print("KEY INSIGHTS")
    print("="*80)

    # Quadratic 能学会了？
    quad_approaches = [(n, d.get("samples")) for n, d in results.items() if d.get("quadratic")]
    if quad_approaches:
        print(f"\n✓ Quadratic (二次函数):")
        for name, samples in quad_approaches:
            if samples:
                print(f"  - {name}: {samples} samples")

    # Sine 能学会了？
    sine_approaches = [(n, d.get("samples")) for n, d in results.items() if d.get("sine")]
    if sine_approaches:
        print(f"\n✓ Sine (正弦波):")
        for name, samples in sine_approaches:
            if samples:
                print(f"  - {name}: {samples} samples")

    print("\n4. Human Energy Hypothesis:")
    print("   Humans likely use:")
    print("   • Pattern matching → identify basis (polynomial vs periodic)")
    print("   • Sparse representation → minimal coefficients")
    print("   • Bayesian prior → low-frequency bias")

    return results


if __name__ == "__main__":
    run_experiment()
