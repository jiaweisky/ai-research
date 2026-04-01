"""
完备基验证实验：poly + fourier + exp 能否学会所有常见函数

核心假设：只要基集合足够完备，不需要"发现"基函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path


# ============= 更全面的测试函数集 =============
def generate_linear(n):
    """线性函数"""
    x = np.linspace(-3, 3, n)
    y = 2 * x + 1
    return normalize(x, y)

def generate_quadratic(n):
    """二次函数"""
    x = np.linspace(-3, 3, n)
    y = 0.5 * x**2 - 1
    return normalize(x, y)

def generate_cubic(n):
    """三次函数"""
    x = np.linspace(-2, 2, n)
    y = 0.2 * x**3 - x
    return normalize(x, y)

def generate_quartic(n):
    """四次函数"""
    x = np.linspace(-2, 2, n)
    y = 0.1 * x**4 - 0.5 * x**2
    return normalize(x, y)

def generate_sine(n):
    """正弦波"""
    x = np.linspace(0, 4*np.pi, n)
    y = np.sin(x)
    return normalize(x, y)

def generate_cosine(n):
    """余弦波"""
    x = np.linspace(0, 4*np.pi, n)
    y = np.cos(x)
    return normalize(x, y)

def generate_sine_combo(n):
    """正弦组合: sin(x) + 0.3sin(2x)"""
    x = np.linspace(0, 3*np.pi, n)
    y = np.sin(x) + 0.3 * np.sin(2*x)
    return normalize(x, y)

def generate_damped_sine(n):
    """阻尼正弦: sin(x) * exp(-x/10)"""
    x = np.linspace(0, 6*np.pi, n)
    y = np.sin(x) * np.exp(-x/10)
    return normalize(x, y)

def generate_exponential(n):
    """指数增长: exp(x)"""
    x = np.linspace(-1, 2, n)
    y = np.exp(x)
    return normalize(x, y)

def generate_exponential_decay(n):
    """指数衰减: exp(-x)"""
    x = np.linspace(-1, 3, n)
    y = np.exp(-x)
    return normalize(x, y)

def generate_sigmoid(n):
    """Sigmoid函数"""
    x = np.linspace(-5, 5, n)
    y = 1 / (1 + np.exp(-x))
    return normalize(x, y)

def generate_logistic(n):
    """逻辑增长: 1/(1+exp(-2(x-1)))"""
    x = np.linspace(-2, 4, n)
    y = 1 / (1 + np.exp(-2 * (x - 1)))
    return normalize(x, y)

def generate_gaussian(n):
    """高斯函数: exp(-x²/2)"""
    x = np.linspace(-3, 3, n)
    y = np.exp(-x**2/2)
    return normalize(x, y)

def generate_cosine_trend(n):
    """余弦 + 线性趋势: cos(x) + 0.2x"""
    x = np.linspace(0, 3*np.pi, n)
    y = np.cos(x) + 0.2 * x / np.pi
    return normalize(x, y)

def generate_oscillatory_decay(n):
    """振荡衰减: sin(3x) * exp(-x/5)"""
    x = np.linspace(0, 4*np.pi, n)
    y = np.sin(3*x) * np.exp(-x/5)
    return normalize(x, y)

def generate_piecewise_linear(n):
    """分段线性（近似）"""
    x = np.linspace(-3, 3, n)
    y = np.where(x < 0, x, 2*x)
    return normalize(x, y)

def generate_ramp(n):
    """斜坡函数"""
    x = np.linspace(-2, 2, n)
    y = np.maximum(0, x)
    return normalize(x, y)

def normalize(x, y):
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)


# ============= 完备基集合 =============
class CompleteBasis(nn.Module):
    """完备基：poly + fourier + exp"""

    def __init__(self, poly_order=4, fourier_freqs=5, exp_coeffs=3):
        super().__init__()
        self.poly_order = poly_order
        self.fourier_freqs = fourier_freqs
        self.exp_coeffs = exp_coeffs

    def transform(self, x):
        """
        x: (n,) 或 (n, 2)
        返回: (n, n_basis)
        """
        if x.dim() == 2:
            x_vals = x[:, 0]
        else:
            x_vals = x

        basis_list = []

        # 1. 常数项（DC）
        basis_list.append(torch.ones_like(x_vals))

        # 2. 线性项（已有常数，从x开始）
        basis_list.append(x_vals)

        # 3. 多项式: x², x³, x⁴
        for i in range(2, self.poly_order + 1):
            basis_list.append(x_vals ** i)

        # 4. 傅里叶: sin(kx), cos(kx), k=1..freqs
        for k in range(1, self.fourier_freqs + 1):
            basis_list.append(torch.sin(k * x_vals))
            basis_list.append(torch.cos(k * x_vals))

        # 5. 指数项: exp(αx), α取不同值
        # 使用归一化后的x，系数范围考虑
        for alpha in [0.5, 1.0, 2.0, -0.5, -1.0, -2.0][:self.exp_coeffs]:
            basis_list.append(torch.exp(alpha * x_vals))

        # 6. x * exp(αx) 组合（用于阻尼震荡等）
        for alpha in [0.5, -0.5][:min(2, self.exp_coeffs)]:
            basis_list.append(x_vals * torch.exp(alpha * x_vals))

        return torch.stack(basis_list, dim=-1)

    def basis_names(self):
        names = ['const', 'linear']
        for i in range(2, self.poly_order + 1):
            names.append(f'x^{i}')
        for k in range(1, self.fourier_freqs + 1):
            names.append(f'sin({k}x)')
            names.append(f'cos({k}x)')
        exp_values = [0.5, 1.0, 2.0, -0.5, -1.0, -2.0][:self.exp_coeffs]
        for alpha in exp_values:
            names.append(f'exp({alpha}x)')
        for alpha in exp_values[:min(2, self.exp_coeffs)]:
            names.append(f'x*exp({alpha}x)')
        return names


# ============= 回归学习器 =============
class BasisLearner:
    def __init__(self, basis, l1_weight=0.01):
        self.basis = basis
        self.l1_weight = l1_weight
        self.coeffs = None

    def fit(self, train_data, n_epochs=200):
        x_train = train_data[:, 0]
        y_train = train_data[:, 1]

        # 基变换
        Phi = self.basis.transform(x_train)
        n_basis = Phi.shape[1]

        # 线性回归 + 稀疏约束
        self.coeffs = nn.Parameter(torch.randn(n_basis) * 0.1)
        optimizer = torch.optim.AdamW([self.coeffs], lr=0.1)

        for epoch in range(n_epochs):
            optimizer.zero_grad()
            y_pred = Phi @ self.coeffs

            # MSE 损失
            loss = F.mse_loss(y_pred, y_train)

            # L1 稀疏约束
            loss += self.l1_weight * self.coeffs.abs().sum()

            loss.backward()
            optimizer.step()

    def predict(self, x_test):
        Phi_test = self.basis.transform(x_test)
        return Phi_test @ self.coeffs

    def train_and_evaluate(self, data, train_size, extrapolate_n=5):
        if train_size + extrapolate_n > data.shape[0]:
            return None

        train_data = data[:train_size]
        test_data = data[train_size:train_size + extrapolate_n]

        self.fit(train_data)

        # 外推预测
        x_test = test_data[:, 0]
        y_pred = self.predict(x_test)
        mse = F.mse_loss(y_pred, test_data[:, 1]).item()

        return mse

    def find_convergence_point(self, data, sample_sizes, threshold=0.05):
        for n in sample_sizes:
            if n + 5 > data.shape[0]:
                break

            mse = self.train_and_evaluate(data, n)

            if mse is not None and mse < threshold:
                return n, mse

        return None, None

    def get_dominant_coeffs(self, top_k=5):
        """返回权重最大的K个基函数"""
        if self.coeffs is None:
            return []

        names = self.basis.basis_names()
        coeffs = self.coeffs.detach().abs()

        top_indices = torch.topk(coeffs, min(top_k, len(coeffs))).indices

        result = []
        for idx in top_indices:
            result.append({
                "basis_name": names[idx],
                "coeff_value": self.coeffs[idx].item()
            })
        return result


# ============= 主实验 =============
def run_experiment():
    print("=" * 80)
    print("COMPLETE BASIS VALIDATION: poly + fourier + exp")
    print("=" * 80)

    # 更全面的函数集
    functions = {
        # 多项式族
        "linear": generate_linear,
        "quadratic": generate_quadratic,
        "cubic": generate_cubic,
        "quartic": generate_quartic,

        # 周期族
        "sine": generate_sine,
        "cosine": generate_cosine,
        "sine+2x": generate_sine_combo,

        # 指数族
        "exp(growth)": generate_exponential,
        "exp(decay)": generate_exponential_decay,

        # S型族（近似指数）
        "sigmoid": generate_sigmoid,
        "logistic": generate_logistic,

        # 高斯类（指数的变种）
        "gaussian": generate_gaussian,

        # 混合函数
        "cosine+trend": generate_cosine_trend,
        "damped sine": generate_damped_sine,
        "oscillatory decay": generate_oscillatory_decay,

        # 近似非线性函数
        "ramp": generate_ramp,
        "piecewise": generate_piecewise_linear,
    }

    # 完备基配置
    complete_basis = CompleteBasis(
        poly_order=4,      # 1, x, x², x³, x⁴
        fourier_freqs=5,   # sin(kx), cos(kx), k=1..5
        exp_coeffs=5       # exp(αx) for multiple α
    )

    learner = BasisLearner(complete_basis, l1_weight=0.01)

    sample_sizes = [3, 5, 8, 12, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
    results = {}

    # 基函数信息
    basis_info = {
        "n_basis": len(complete_basis.basis_names()),
        "basis_types": complete_basis.basis_names()
    }
    print(f"\nBasis: {basis_info['n_basis']} total functions")
    print(f"  Poly: order={complete_basis.poly_order}")
    print(f"  Fourier: freqs={complete_basis.fourier_freqs}")
    print(f"  Exp: {complete_basis.exp_coeffs} coefficients\n")

    # 打印表头
    print(f"{'Function':<20} {'Samples':<8} {'MSE':<10} {'Dominant Bases'}")
    print("-" * 80)

    for func_name, gen_fn in functions.items():
        data = gen_fn(100)

        min_samples, final_mse = learner.find_convergence_point(data, sample_sizes)

        if min_samples:
            # 获取主要基函数系数
            learner = BasisLearner(complete_basis, l1_weight=0.01)
            learner.fit(data[:min_samples+5])  # 重新拟合
            dominant = learner.get_dominant_coeffs(top_k=3)
            dominant_names = ", ".join([d['basis_name'] for d in dominant])

            print(f"{func_name:<20} {min_samples:<8} {final_mse:<10.4f} {dominant_names}")
            results[func_name] = {
                "samples": min_samples,
                "mse": final_mse,
                "dominant_bases": dominant_names
            }
        else:
            print(f"{func_name:<20} {'FAIL':<8} {'-':<10} -")
            results[func_name] = {
                "samples": None,
                "mse": None,
                "dominant_bases": None
            }

    # 保存结果
    output = Path("results/complete_basis_validation.json")
    with open(output, "w") as f:
        json.dump({"basis_info": {k: str(v) if isinstance(v, list) else v for k, v in basis_info.items()},
                   "results": results}, f, indent=2)
    print(f"\n✓ Results saved to: {output}")

    # 分析
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    learned = [(name, d["samples"]) for name, d in results.items() if d["samples"]]
    failed = [name for name, d in results.items() if d["samples"] is None]

    print(f"\n1. Success Rate: {len(learned)}/{len(functions)} functions learned")

    if learned:
        avg_samples = sum(s for _, s in learned) / len(learned)
        print(f"   Average samples needed: {avg_samples:.1f}")

        # 按样本数分组
        easy = [(n, s) for n, s in learned if s <= 3]
        medium = [(n, s) for n, s in learned if 4 <= s <= 8]
        hard = [(n, s) for n, s in learned if s > 8]

        print(f"\n2. Function Difficulty:")
        print(f"   Easy (≤3 samples): {len(easy)} - {', '.join(n for n, _ in easy)}")
        print(f"   Medium (4-8 samples): {len(medium)} - {', '.join(n for n, _ in medium)}")
        print(f"   Hard (>8 samples): {len(hard)} - {', '.join(n for n, _ in hard)}")
        print(f"   Failed: {', '.join(failed)}")

        # 基函数使用分析
        print(f"\n3. Basis Usage Pattern:")
        all_bases = set()
        for name, data in results.items():
            if data.get("dominant_bases"):
                for base in data["dominant_bases"].split(", "):
                    all_bases.add(base)

        # 分类统计
        poly_used = sum(1 for b in all_bases if 'x^' in b or 'linear' in b or 'quadratic' in b)
        sine_used = sum(1 for b in all_bases if 'sin' in b)
        cosine_used = sum(1 for b in all_bases if 'cos' in b)
        exp_used = sum(1 for b in all_bases if 'exp' in b)

        print(f"   Poly bases used: {poly_used}")
        print(f"   Sine bases used: {sine_used}")
        print(f"   Cosine bases used: {cosine_used}")
        print(f"   Exp bases used: {exp_used}")

    # 关键结论
    print("\n" + "=" * 80)
    print("KEY CONCLUSION")
    print("=" * 80)

    success_rate = len(learned) / len(functions) * 100
    print(f"\nComplete basis (poly+fourier+exp) success rate: {success_rate:.1f}%")
    print("\nHypothesis: When basis is sufficiently complete,")
    print("  • No need to 'discover' the right basis")
    print("  • Sparsity constraint automatically selects relevant bases")
    print("  • Few-shot learning achieved by overcomplete + sparsity")

    if failed:
        print(f"\nFailed functions suggest: need additional basis types")
        for f in failed:
            print(f"  - {f}: ...")

    return results


if __name__ == "__main__":
    run_experiment()
