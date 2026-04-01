"""
样本充分性分析：确定学习函数所需的最小样本量
交叉验证版本 - 用相关性评估学习程度
"""

import torch
import numpy as np
import json
from pathlib import Path


def generate_sine(n_points):
    x = np.linspace(0, 4*np.pi, n_points)
    y = np.sin(x)
    return np.column_stack([x, y])

def generate_sigmoid(n_points):
    x = np.linspace(-6, 6, n_points)
    y = 1 / (1 + np.exp(-x))
    return np.column_stack([x, y])

def generate_quadratic(n_points):
    x = np.linspace(-3, 3, n_points)
    y = 0.5 * x**2 - 1
    return np.column_stack([x, y])

def generate_step(n_points):
    x = np.linspace(-3, 3, n_points)
    y = np.where(x > 0, 1, 0)
    return np.column_stack([x, y])

def generate_gaussian(n_points):
    x = np.linspace(-3, 3, n_points)
    y = np.exp(-x**2/2)
    return np.column_stack([x, y])


def knn_predict(train_data, test_x, k=5):
    """KNN预测"""
    train_x = train_data[:, 0]
    train_y = train_data[:, 1]

    predictions = []
    for tx in test_x:
        dists = torch.abs(train_x - tx)
        # 找k个最近邻（只考虑训练范围内的插值）
        mask = torch.abs(train_x - tx) < 1e8
        valid_dists = dists[mask]
        valid_y = train_y[mask]

        if len(valid_y) < k:
            k_valid = len(valid_y)
        else:
            _, idx = torch.topk(-valid_dists, k)
            valid_y = valid_y[idx]

        # 距离加权
        if len(valid_y) >= 2:
            dists_k = dists[mask][:k]
            weights = torch.exp(-torch.abs(dists_k))
            pred = (weights * valid_y[:k]).sum() / (weights.sum() + 1e-8)
        else:
            pred = valid_y[0] if len(valid_y) == 1 else 0
        predictions.append(pred)

    return torch.tensor(predictions)


def evaluate_with_cv(data, n_train, n_trials=5):
    """交叉验证评估"""
    n_total = data.shape[0]

    correlations = []
    maes = []

    for _ in range(n_trials):
        # 随机选择训练集
        idx = np.random.permutation(n_total)
        train_idx = idx[:n_train]
        test_idx = idx[n_train:]

        train_data = torch.tensor(data[train_idx], dtype=torch.float32)
        test_data = torch.tensor(data[test_idx], dtype=torch.float32)

        # 只预测在训练范围内的测试点（插值而非外推）
        x_train = train_data[:, 0].numpy()
        test_mask = (test_data[:, 0].numpy() >= x_train.min()) & \
                    (test_data[:, 0].numpy() <= x_train.max())

        if test_mask.sum() < 3:
            continue

        test_valid = test_data[test_mask]

        pred = knn_predict(train_data, test_valid[:, 0], k=min(5, n_train // 2 + 1))

        true_vals = test_valid[:, 1].numpy()
        pred_vals = pred.numpy()

        # 相关系数
        if len(true_vals) > 2 and np.std(true_vals) > 1e-6:
            # 手动计算Pearson相关系数
            mean_pred = np.mean(pred_vals)
            mean_true = np.mean(true_vals)
            std_pred = np.std(pred_vals)
            std_true = np.std(true_vals)
            if std_pred > 1e-8 and std_true > 1e-8:
                corr = ((pred_vals - mean_pred) * (true_vals - mean_true)).mean() / (std_pred * std_true)
                correlations.append(corr)

        # MAE (对原始尺度归一化)
        y_range = data[:, 1].max() - data[:, 1].min() + 1e-8
        mae = np.abs(pred_vals - true_vals).mean() / y_range
        maes.append(mae)

    avg_corr = np.mean(correlations) if correlations else -1
    avg_mae = np.mean(maes) if maes else 1

    return avg_corr, avg_mae


def analyze_function(function_name, generator, total_points=100):
    """分析单个函数"""
    print(f"\n{'='*55}")
    print(f"Analyzing: {function_name}")
    print(f"{'='*55}")

    data = generator(total_points)
    sample_sizes = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80]

    results = []

    for n_samples in sample_sizes:
        if n_samples >= total_points - 5:
            break

        corr, mae = evaluate_with_cv(data, n_samples, n_trials=3)

        # 掌握标准：相关系数 > 0.95 AND 归一化MAE < 0.1
        is_sufficient = corr > 0.95 and mae < 0.1

        results.append({
            "n_samples": n_samples,
            "correlation": float(corr),
            "normalized_mae": float(mae),
            "is_sufficient": bool(is_sufficient)
        })

        suff_mark = "✓" if is_sufficient else " "
        print(f"  {n_samples:2d} samples [{suff_mark}] "
              f"corr={corr:.3f}, nMAE={mae:.4f}")

    sufficient_points = [r["n_samples"] for r in results if r["is_sufficient"]]
    min_sufficient = min(sufficient_points) if sufficient_points else None

    if min_sufficient:
        print(f"\n✓ Mastery at: {min_sufficient} samples")
    else:
        max_corr = max(r["correlation"] for r in results)
        print(f"\n✗ Max correlation reached: {max_corr:.3f}")

    return {
        "function": function_name,
        "total_points": total_points,
        "results": results,
        "min_sufficient_samples": min_sufficient,
        "max_correlation": max([r["correlation"] for r in results])
    }


def main():
    """主函数"""
    print("="*60)
    print("SAMPLE SUFFICIENCY ANALYSIS (Cross-Validation)")
    print("="*60)

    functions = {
        "quadratic": generate_quadratic,
        "sigmoid": generate_sigmoid,
        "sine": generate_sine,
        "gaussian": generate_gaussian,
        "step": generate_step,
    }

    all_results = {}

    for func_name, generator in functions.items():
        result = analyze_function(func_name, generator, total_points=100)
        all_results[func_name] = result

    # 保存结果
    output_file = Path("results/sample_sufficiency_cv.json")
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n{'='*60}")
    print(f"✓ Results saved to: {output_file}")

    # 摘要
    print("\n" + "="*60)
    print("SUMMARY: Minimum Samples to Master Function")
    print("="*60)
    print(f"{'Function':<12} {'Samples':<10} {'Max Corr'}")
    print("-"*60)

    notes = {
        "quadratic": "Simple curve",
        "sigmoid": "S-shape",
        "sine": "Periodic",
        "gaussian": "Bell curve",
        "step": "Discontinuous",
    }

    for func_name, data in all_results.items():
        samples = data["min_sufficient_samples"]
        samples_str = str(samples) if samples else ">80"
        max_corr = data["max_correlation"]
        print(f"{func_name:<12} {samples_str:<10} {max_corr:.3f}")

    learned = [d for d in all_results.values() if d["min_sufficient_samples"]]
    if learned:
        avg = sum(d["min_sufficient_samples"] for d in learned) / len(learned)
        print(f"\nAverage (learned): {avg:.1f} samples")

    print("\n" + "-"*60)
    print("Criteria: Correlation > 0.95 AND Normalized MAE < 0.1")
    print("Method: KNN interpolation with cross-validation")

    return all_results


if __name__ == "__main__":
    main()
