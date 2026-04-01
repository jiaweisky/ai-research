"""
自适应基发现实验：不预设基函数，让模型自己"发现"数据的模式

核心思想：人类通过观察数据特征来推断应该用什么基表示
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path


# ============= 测试函数（更复杂） =============
def generate_quadratic(n):
    """二次函数"""
    x = np.linspace(-3, 3, n)
    y = 0.5 * x**2 - 1
    return normalize(x, y)

def generate_sine(n):
    """正弦波"""
    x = np.linspace(0, 4*np.pi, n)
    y = np.sin(x)
    return normalize(x, y)

def generate_sigmoid(n):
    """Sigmoid函数"""
    x = np.linspace(-5, 5, n)
    y = 1 / (1 + np.exp(-x))
    return normalize(x, y)

def generate_gaussian(n):
    """高斯"""
    x = np.linspace(-3, 3, n)
    y = np.exp(-x**2/2)
    return normalize(x, y)

def generate_cosine_plus_linear(n):
    """余弦 + 线性"""
    x = np.linspace(0, 3*np.pi, n)
    y = np.cos(x) + 0.2 * x / np.pi
    return normalize(x, y)

def generate_damped_sine(n):
    """阻尼正弦"""
    x = np.linspace(0, 4*np.pi, n)
    y = np.sin(x) * np.exp(-x/10)
    return normalize(x, y)

def generate_logistic_growth(n):
    """逻辑增长"""
    x = np.linspace(-2, 4, n)
    y = 1 / (1 + np.exp(-2 * (x - 1)))
    return normalize(x, y)

def generate_noisy_sine(n):
    """带噪声的正弦"""
    x = np.linspace(0, 3*np.pi, n)
    y = np.sin(x) + 0.05 * np.random.randn(n)
    return normalize(x, y)

def normalize(x, y):
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)


# ============= 数据特征提取器 =============
class DataFeatureExtractor:
    """提取数据的统计特征，用于推断基函数类型"""

    @staticmethod
    def extract_features(data):
        """
        提取数据特征：
        - 周期性：自相关
        - 单调性：趋势方向
        - 对称性：镜像对称
        - 非线性：二阶差分
        - 非线性度：拟合二次函数的R²
        """
        x = data[:, 0].numpy()
        y = data[:, 1].numpy()

        features = {}

        # 1. 周期性检测（自相关）
        if len(y) > 4:
            autocorr = np.correlate(y - y.mean(), y - y.mean(), mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            if autocorr.max() > 0:
                # 找第一个峰值（排除原点）
                peak_idx = np.argmax(autocorr[1:]) + 1
                features["periodicity"] = autocorr[peak_idx] / autocorr[0]
            else:
                features["periodicity"] = 0
        else:
            features["periodicity"] = 0

        # 2. 单调性（趋势）
        if len(y) > 1:
            trend = np.sign(y[-1] - y[0])
            monotonicity = (np.sign(y[1:] - y[:-1]) == trend).mean()
            features["monotonicity"] = monotonicity * trend
        else:
            features["monotonicity"] = 0

        # 3. 对称性（围绕中心点的镜像对称）
        if len(x) > 2:
            center = np.mean(x)
            left_mask = x <= center
            right_mask = x > center

            if left_mask.sum() > 1 and right_mask.sum() > 1:
                left_y = y[left_mask][::-1]
                right_y = y[right_mask]
                min_len = min(len(left_y), len(right_y))
                if min_len > 1:
                    symmetry = np.corrcoef(left_y[:min_len], right_y[:min_len])[0, 1]
                    features["symmetry"] = symmetry if not np.isnan(symmetry) else 0
                else:
                    features["symmetry"] = 0
            else:
                features["symmetry"] = 0
        else:
            features["symmetry"] = 0

        # 4. 曲率（二阶差分）
        if len(y) > 2:
            curvature = np.abs(y[2:] - 2*y[1:-1] + y[:-2]).mean()
            features["curvature"] = curvature
        else:
            features["curvature"] = 0

        # 5. 高频波动
        if len(y) > 2:
            high_freq = np.abs(np.diff(y)).std() / (np.abs(y).std() + 1e-8)
            features["high_frequency"] = high_freq
        else:
            features["high_frequency"] = 0

        # 6. 变化率一致性
        if len(y) > 2:
            first_diff = np.diff(y)
            rate_consistency = 1 - (np.abs(first_diff[1:] - first_diff[:-1]).mean() /
                                   (np.abs(first_diff).mean() + 1e-8))
            features["rate_consistency"] = np.clip(rate_consistency, 0, 1)
        else:
            features["rate_consistency"] = 0

        return features


# ============= 可学习基生成器 =============
class LearnableBasisGenerator(nn.Module):
    """
    可学习的基函数生成器
    输入数据特征 → 输出基函数权重组合
    """
    def __init__(self, n_basis_functions=6, hidden_dim=32):
        super().__init__()
        self.n_basis = n_basis_functions

        # 特征到基权重的映射
        # 特征维度: periodicity, monotonicity, symmetry, curvature, high_frequency, rate_consistency
        self.feature_to_weights = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_basis_functions),
            nn.Softmax(dim=-1)  # 权重和为1
        )

        # 基函数类型
        # 0: 常数, 1: x, 2: x^2, 3: sin(x), 4: cos(x), 5: sin(2x)
        self.basis_types = ['const', 'linear', 'quadratic', 'sin(x)', 'cos(x)', 'sin(2x)']

    def forward(self, features_tensor, x):
        """
        features_tensor: (batch, 6) 或 (6,)
        x: (n_points,)
        返回: basis_matrix (n_points, n_basis), weights (batch, n_basis)
        """
        if features_tensor.dim() == 1:
            features_tensor = features_tensor.unsqueeze(0)

        # 预测基函数权重
        basis_weights = self.feature_to_weights(features_tensor)  # (batch, n_basis)

        n_points = len(x)
        basis_matrix = torch.zeros(n_points, self.n_basis)

        # 基函数作为列向量
        basis_matrix[:, 0] = 1.0  # 常数
        basis_matrix[:, 1] = x  # 线性
        basis_matrix[:, 2] = x ** 2  # 二次
        basis_matrix[:, 3] = torch.sin(2 * x)  # sin(x)
        basis_matrix[:, 4] = torch.cos(2 * x)  # cos(x)
        basis_matrix[:, 5] = torch.sin(4 * x)  # sin(2x)

        return basis_matrix, basis_weights

    def get_basis_info(self, weights):
        """返回权重最大的基函数类型"""
        if weights.dim() == 1:
            weights = weights.unsqueeze(0)

        info = []
        for w in weights:
            top_idx = torch.argmax(w).item()
            info.append({
                "dominant_basis": self.basis_types[top_idx],
                "weights": {self.basis_types[i]: w[i].item() for i in range(self.n_basis)}
            })
        return info if len(info) > 1 else info[0]


# ============= 自适应学习器 =============
class AdaptiveLearner:
    """自适应学习器：先提取特征，再生成基，最后拟合"""

    def __init__(self, use_learned_basis=True):
        self.feature_extractor = DataFeatureExtractor()
        self.use_learned_basis = use_learned_basis

        if use_learned_basis:
            self.basis_generator = LearnableBasisGenerator(n_basis_functions=6)

        self.coeffs = None
        self.basis_used = None

    def extract_features(self, data):
        """提取数据特征"""
        return self.feature_extractor.extract_features(data)

    def train_and_evaluate(self, data, train_size, extrapolate_n=5, n_epochs=100):
        """训练并评估"""
        if train_size + extrapolate_n > data.shape[0]:
            return None

        train_data = data[:train_size]
        test_data = data[train_size:train_size + extrapolate_n]

        x_train = train_data[:, 0]
        y_train = train_data[:, 1]
        x_test = test_data[:, 0]

        # 提取特征
        features = self.extract_features(train_data)
        features_tensor = torch.tensor([
            features["periodicity"],
            features["monotonicity"],
            features["symmetry"],
            features["curvature"],
            features["high_frequency"],
            features["rate_consistency"]
        ], dtype=torch.float32)

        # 生成基函数
        if self.use_learned_basis:
            with torch.no_grad():
                basis_train, weights = self.basis_generator(features_tensor, x_train)
                basis_test, _ = self.basis_generator(features_tensor, x_test)
            self.basis_used = self.basis_generator.get_basis_info(weights)
        else:
            # 用默认所有基的组合
            basis_train = torch.column_stack([
                torch.ones_like(x_train),
                x_train,
                x_train ** 2,
                torch.sin(2 * x_train),
                torch.cos(2 * x_train),
            ])
            basis_test = torch.column_stack([
                torch.ones_like(x_test),
                x_test,
                x_test ** 2,
                torch.sin(2 * x_test),
                torch.cos(2 * x_test),
            ])

        # 拟合
        n_basis = basis_train.shape[1]
        self.coeffs = nn.Parameter(torch.randn(n_basis) * 0.1)
        optimizer = torch.optim.AdamW([self.coeffs], lr=0.1)

        for epoch in range(n_epochs):
            optimizer.zero_grad()
            y_pred = basis_train @ self.coeffs
            loss = F.mse_loss(y_pred, y_train)

            # 稀疏性约束
            l1_penalty = 0.01 * self.coeffs.abs().sum()
            loss += l1_penalty

            loss.backward()
            optimizer.step()

        # 外推预测
        y_pred_test = basis_test @ self.coeffs
        mse = F.mse_loss(y_pred_test, test_data[:, 1]).item()

        return mse, features

    def find_convergence_point(self, data, sample_sizes, threshold=0.05):
        """找到收敛点"""
        for n in sample_sizes:
            if n + 5 > data.shape[0]:
                break

            mse, features = self.train_and_evaluate(data, n)

            if mse is not None and mse < threshold:
                return n, mse, features

        return None, None, None


# ============= 预训练基生成器 =============
def pretrain_basis_generator():
    """预训练基生成器：让它学会数据特征和基函数的对应关系"""
    print("\nPretraining basis generator...")
    print("-" * 60)

    generator = LearnableBasisGenerator(n_basis_functions=6)
    optimizer = torch.optim.AdamW(generator.parameters(), lr=0.01)

    # 训练数据
    training_data = [
        (generate_quadratic(50), 2),   # quadratic → 二次基
        (generate_sine(50), 3),        # sine → sin基
        (generate_sigmoid(50), 4),    # sigmoid -> 线性
        (generate_cosine_plus_linear(50), 3),  # cosine → sin/cos基
        (generate_gaussian(50), 2),    # gaussian → 二次
    ]

    extractor = DataFeatureExtractor()

    for epoch in range(500):
        total_loss = 0

        for data, target_basis_idx in training_data[:10]:  # 重复采样
            features = extractor.extract_features(data)
            features_tensor = torch.tensor([
                features["periodicity"],
                features["monotonicity"],
                features["symmetry"],
                features["curvature"],
                features["high_frequency"],
                features["rate_consistency"]
            ], dtype=torch.float32).unsqueeze(0)

            x = data[:, 0]
            y = data[:, 1]

            # 获取基权重
            _, weights = generator(features_tensor, x)

            # 损失：希望target_basis_idx的权重最大
            target_one_hot = torch.zeros(6)
            target_one_hot[target_basis_idx] = 1.0

            loss = F.cross_entropy(weights, target_one_hot.unsqueeze(0))
            total_loss += loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1}: loss = {total_loss.item():.4f}")

    print("✓ Pretraining complete\n")
    return generator


# ============= 主实验 =============
def run_experiment():
    """运行完整实验"""
    print("="*80)
    print("ADAPTIVE BASIS DISCOVERY EXPERIMENT")
    print("="*80)

    functions = {
        "quadratic": generate_quadratic,
        "sine": generate_sine,
        "sigmoid": generate_sigmoid,
        "gaussian": generate_gaussian,
        "cosine+trend": generate_cosine_plus_linear,
        "damped sine": generate_damped_sine,
        "logistic": generate_logistic_growth,
        "noisy sine": generate_noisy_sine,
    }

    sample_sizes = [3, 5, 8, 12, 15, 20, 25, 30]

    methods = {
        "AllBasis": AdaptiveLearner(use_learned_basis=False),
        "LearnedBasis": AdaptiveLearner(use_learned_basis=True),
    }

    # 预训练
    methods["LearnedBasis"].basis_generator = pretrain_basis_generator()

    results = {}

    # 打印表头
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS")
    print("="*80)
    print(f"\n{'Function':<15} {'AllBasis':<10} {'LearnedBasis':<12} {'Features Detected'}")

    print("-" * 80)

    for func_name, gen_fn in functions.items():
        data = gen_fn(60)

        func_results = {}
        detected_features = None

        row_str = f"{func_name:<15} "

        for method_name, learner in methods.items():
            min_samples, mse, features = learner.find_convergence_point(data, sample_sizes)

            if min_samples:
                row_str += f"{min_samples}{'s':<4} "
                func_results[method_name] = {"samples": min_samples, "mse": mse}
            else:
                row_str += f"{'-':<6} "
                func_results[method_name] = {"samples": None, "mse": None}

            if detected_features is None and features is not None:
                detected_features = features

        # 显示特征
        if detected_features:
            top_features = sorted(detected_features.items(),
                                key=lambda x: abs(x[1]), reverse=True)[:3]
            feature_str = ", ".join([f"{k[:12]}={v:.2f}" for k, v in top_features])
            row_str += f"{feature_str:<20}"
        else:
            row_str += "-" * 20

        print(row_str)
        func_results["features"] = detected_features
        results[func_name] = func_results

    # 保存结果 - 转换numpy类型
    output = Path("results/adaptive_basis_discovery.json")
    # 辅助函数转换numpy类型
    def convert_types(obj):
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(v) for v in obj]
        elif isinstance(obj, (np.integer, np.floating, np.ndarray)):
            return float(obj) if isinstance(obj, (np.floating, np.ndarray)) else int(obj)
        elif isinstance(obj,torch.Tensor):
            return float(obj.item()) if obj.numel() == 1 else obj.tolist()
        return obj

    with open(output, "w") as f:
        json.dump(convert_types(results), f, indent=2)
    print(f"\n✓ Results saved to: {output}")

    # 分析
    print("\n" + "="*80)
    print("ANALYSIS")
    print("="*80)

    print("\n1. Method Comparison:")
    all_learned = sum(1 for d in results.values() if d["AllBasis"]["samples"])
    learned_learned = sum(1 for d in results.values() if d["LearnedBasis"]["samples"])
    print(f"  AllBasis:     {all_learned}/{len(functions)} functions learned")
    print(f"  LearnedBasis: {learned_learned}/{len(functions)} functions learned")

    print("\n2. Functions Learned by Each Method:")
    for method in ["AllBasis", "LearnedBasis"]:
        learned = [(name, d[method]["samples"]) for name, d in results.items() if d[method]["samples"]]
        if learned:
            avg = sum(s for _, s in learned) / len(learned)
            print(f"  {method}: {len(learned)} functions, avg {avg:.1f} samples")
            for name, samples in learned:
                print(f"    - {name}: {samples} samples")

    print("\n3. Feature Patterns:")
    feature_patterns = {}
    for func_name, data in results.items():
        if data.get("features"):
            features = data["features"]
            pattern = tuple(k for k, v in sorted(features.items(),
                                                key=lambda x: abs(x[1]), reverse=True)[:2])
            feature_patterns.setdefault(pattern, []).append(func_name)

    for pattern, funcs in feature_patterns.items():
        print(f"  Features: {pattern[0][:10]}, {pattern[1][:10]}")
        print(f"    Functions: {', '.join(funcs)}")

    print("\n4. Key Insight:")
    print("   When basis is unknown, humans:")
    print("   • Extract features from data (periodicity, symmetry, curvature)")
    print("   • Match features to known patterns")
    print("   • Apply the corresponding basis with sparsity constraint")

    return results


if __name__ == "__main__":
    run_experiment()
