"""
增量学习实验v2：基于历史表现的能量权重学习
启发式方法：根据每个能量类型的历史表现动态调整权重
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List
import matplotlib.pyplot as plt


@dataclass
class IncrementalConfig:
    """增量学习配置"""
    max_points: int = 30          # 最大数据点数
    start_points: int = 2         # 起始数据点数
    increment_step: int = 2       # 每次增加的点数
    energy_types: List[str] = field(default_factory=lambda: [
        "baseline", "smooth", "curvature", "elastic", "variational"
    ])


# ============= 位置编码 =============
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
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


# ============= 基础模型 =============
class AutoRegressiveModel(nn.Module):
    def __init__(self, d_model=32, n_layers=2):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(2, d_model)
        self.pos_encoding = SinusoidalPosEmb(d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model, nhead=2, dim_feedforward=d_model*2, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        self.output = nn.Linear(d_model, 2)

    def forward(self, x_seq):
        batch, seq_len, _ = x_seq.shape
        device = x_seq.device
        x = self.embedding(x_seq)
        pos = self.pos_encoding(torch.arange(seq_len, device=device))
        x = x + pos.unsqueeze(0)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        hidden = self.decoder(x, x, tgt_mask=mask)
        output = self.output(hidden)
        return output


# ============= 能量函数 =============
def smooth_energy(f: torch.Tensor) -> torch.Tensor:
    """平滑能量：最小化二阶差分"""
    if f.dim() == 3:
        f = f.squeeze(0)
    if f.shape[1] < 3:
        return torch.tensor(0.0, device=f.device)
    diff = (f[:, 1:-1] - f[:, :-2]) - (f[:, 2:] - f[:, 1:-1])
    return (diff ** 2).mean()


def curvature_energy(f: torch.Tensor) -> torch.Tensor:
    """曲率能量"""
    if f.dim() == 3:
        f = f.squeeze(0)
    if f.shape[1] < 3:
        return torch.tensor(0.0, device=f.device)
    first_deriv = f[:, 1:] - f[:, :-1]
    second_deriv = first_deriv[:, 1:] - first_deriv[:, :-1]
    curvature = second_deriv.abs() / ((1 + first_deriv[:, :-1] ** 2) ** 1.5 + 1e-8)
    return curvature.mean()


def elastic_energy(f: torch.Tensor) -> torch.Tensor:
    """弹性能量：抗拉 + 抗弯"""
    if f.dim() == 3:
        f = f.squeeze(0)
    batch, n = f.shape
    if n < 3:
        return torch.tensor(0.0, device=f.device)

    strain = torch.abs(f[:, 1:] - f[:, :-1]).mean()
    if n >= 4:
        third_diff = (f[:, 3:] - 3*f[:, 2:-1] + 3*f[:, 1:-2] - f[:, :-3])
        bending = (third_diff ** 2).mean()
    else:
        bending = torch.tensor(0.0, device=f.device)

    return strain + 0.1 * bending


def variational_energy(f: torch.Tensor) -> torch.Tensor:
    """变分能量：一阶 + 二阶 + 值"""
    if f.dim() == 3:
        f = f.squeeze(0)
    batch, n = f.shape
    if n < 2:
        return torch.tensor(0.0, device=f.device)

    first_deriv = f[:, 1:] - f[:, :-1]
    term1 = (first_deriv ** 2).mean()

    if n >= 3:
        second_deriv = first_deriv[:, 1:] - first_deriv[:, :-1]
        term2 = (second_deriv ** 2).mean()
    else:
        term2 = torch.tensor(0.0, device=f.device)

    term3 = (f ** 2).mean() * 0.01
    return term1 + 0.1 * term2 + term3


def baseline_energy(f: torch.Tensor) -> torch.Tensor:
    """baseline：纯MSE对应能量=0"""
    return torch.tensor(0.0, device=f.device)


# 能量函数映射
ENERGY_FUNCTIONS = {
    "baseline": baseline_energy,
    "smooth": smooth_energy,
    "curvature": curvature_energy,
    "elastic": elastic_energy,
    "variational": variational_energy,
}


# ============= 能量权重学习器 =============
class EnergyWeightLearner:
    """基于历史表现的能量权重学习器"""

    def __init__(self, energy_types: List[str]):
        self.energy_types = energy_types
        # 历始表现记录
        self.performance_scores = {name: [] for name in energy_types}
        # 当前权重（初始化均匀）
        self.weights = {name: 1.0 / len(energy_types) for name in energy_types}
        # 温度参数（控制权重分布的尖锐度）
        self.temperature = 2.0

    def update_performance(self, energy_name: str, score: float):
        """更新能量类型的性能分数
        分数越高表示该能量类型越好（降低损失更多）"""
        self.performance_scores[energy_name].append(score)

    def recompute_weights(self):
        """根据历史表现重新计算权重"""
        new_weights = {}

        for name in self.energy_types:
            scores = self.performance_scores.get(name, [])
            if not scores:
                # 没有记录时保持当前权重
                new_weights[name] = self.weights[name]
            else:
                # 最近N个分数的加权平均（更重视最近的表现）
                recent_scores = scores[-5:]
                # 分数：平均值
                avg_score = np.mean(recent_scores)
                # 转换为正数（使用exp）
                if avg_score > 0:
                    influence = np.exp(avg_score / self.temperature)
                else:
                    influence = 0.01
                new_weights[name] = influence

        # 归一化
        total = sum(new_weights.values())
        if total > 0:
            self.weights = {name: w / total for name, w in new_weights.items()}
        else:
            # 保持均匀
            self.weights = {name: 1.0 / len(self.energy_types) for name in self.energy_types}

        return self.weights.copy()


# ============= 增量学习实验 =============
class IncrementalLearningExperiment:
    def __init__(self, config: IncrementalConfig):
        self.config = config
        self.weight_learner = EnergyWeightLearner(config.energy_types)
        self.models = {name: AutoRegressiveModel(d_model=32, n_layers=2)
                      for name in config.energy_types}
        self.optimizers = {name: torch.optim.AdamW(model.parameters(), lr=1e-3)
                          for name, model in self.models.items()}

        self.results = {
            "config": {
                "max_points": config.max_points,
                "start_points": config.start_points,
                "increment_step": config.increment_step,
                "energy_types": config.energy_types,
            },
            "stages": []
        }

    def generate_sine_wave(self, n_points: int) -> torch.Tensor:
        x = np.linspace(0, 4*np.pi, n_points)
        y = np.sin(x)
        x = (x - x.mean()) / (x.std() + 1e-8)
        y = (y - y.mean()) / (y.std() + 1e-8)
        return torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)

    def train_single_energy(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                           data: torch.Tensor, energy_type: str, n_epochs: int = 30):
        """训练单个能量配置"""
        model.train()
        losses = []

        for epoch in range(n_epochs):
            epoch_losses = []
            seq_len = data.shape[0]

            for i in range(seq_len - 1):
                x_seq = data[:i+1].unsqueeze(0)
                target = data[i+1:i+2].unsqueeze(0)

                optimizer.zero_grad()

                preds = model(x_seq)[:, -1:, :]
                mse_loss = F.mse_loss(preds, target)

                # 加上能量项
                if seq_len >= 3 and energy_type != "baseline":
                    f_pred = preds[0]
                    e_val = ENERGY_FUNCTIONS[energy_type](f_pred)
                    total_loss = mse_loss + 0.01 * e_val
                else:
                    total_loss = mse_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_losses.append(total_loss.item())

            losses.append(np.mean(epoch_losses))

        return losses[-1]  # 返回最终损失

    def evaluate_model(self, model: nn.Module, data: torch.Tensor,
                      context_len: int, extrapolate_to: int) -> float:
        """评估模型的外推MSE"""
        model.eval()
        with torch.no_grad():
            actual_extrap = min(extrapolate_to, data.shape[0] - context_len)
            if actual_extrap <= 0:
                actual_extrap = 1

            generated = data[:context_len].clone()
            for _ in range(actual_extrap):
                seq = generated.unsqueeze(0)
                pred = model(seq)[:, -1:, :]
                generated = torch.cat([generated, pred[0]])

            true_vals = data[context_len:context_len+actual_extrap]
            pred_vals = generated[context_len:context_len+actual_extrap]
            return F.mse_loss(pred_vals, true_vals).item()

    def run(self):
        """运行增量学习实验"""
        print("\n" + "="*60)
        print("Incremental Learning: Simulating Human Learning")
        print("="*60)

        full_data = self.generate_sine_wave(self.config.max_points)
        n_points = self.config.start_points
        stage_num = 1

        while n_points <= self.config.max_points:
            data = full_data[:n_points]
            print(f"\n--- Stage {stage_num}: {n_points} data points ---")

            # 训练每种能量配置
            stage_results = {}
            for energy_name in self.config.energy_types:
                model = self.models[energy_name]
                optimizer = self.optimizers[energy_name]

                # 训练
                train_loss = self.train_single_energy(model, optimizer, data, energy_name, n_epochs=30)

                # 评估
                train_mse = self._compute_train_mse(model, data)
                extra_mse = self.evaluate_model(model, data,
                                               context_len=min(n_points - 2, n_points // 2),
                                               extrapolate_to=10)

                # 计算综合分数（训练MSE低 + 外推MSE低 = 分数高）
                score = -np.log(train_mse + 0.001) * 0.5 - np.log(extra_mse + 0.001) * 0.5

                self.weight_learner.update_performance(energy_name, score)

                stage_results[energy_name] = {
                    "train_loss": train_loss,
                    "train_mse": train_mse,
                    "extrapolation_mse": extra_mse,
                    "score": score
                }

            # 更新权重
            current_weights = self.weight_learner.recompute_weights()

            # 输出当前权重
            print("\nEnergy Weights:")
            for name, w in sorted(current_weights.items(), key=lambda x: -x[1]):
                if w > 0.05:
                    print(f"  {name:12s}: {w:.4f}")

            # 保存结果
            self.results["stages"].append({
                "stage": stage_num,
                "n_points": n_points,
                "weights": current_weights,
                "results": stage_results,
            })

            n_points += self.config.increment_step
            stage_num += 1

        # 保存结果
        output_file = Path("results/incremental_learning_v2.json")
        with open(output_file, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"\n{'='*60}")
        print(f"Results saved to: {output_file}")

        return self.results

    def _compute_train_mse(self, model: nn.Module, data: torch.Tensor) -> float:
        """计算训练数据的MSE"""
        model.eval()
        with torch.no_grad():
            full_preds = model(data.unsqueeze(0))[0, :, :2]
            return F.mse_loss(full_preds, data).item()

    def visualize(self):
        """可视化结果"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        stages = list(range(1, len(self.results["stages"]) + 1))
        energy_names = list(self.config.energy_types)
        colors = plt.cm.tab10(np.linspace(0, 1, len(energy_names)))

        # 1. 权重演化
        ax = axes[0, 0]
        for name, color in zip(energy_names, colors):
            weights = [s["weights"].get(name, 0) for s in self.results["stages"]]
            ax.plot(stages, weights, marker='o', label=name, color=color, linewidth=2)
        ax.set_xlabel("Learning Stage (Data Points)", fontsize=11)
        ax.set_ylabel("Energy Weight", fontsize=11)
        ax.set_title("Energy Weight Evolution", fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

        # 2. 训练MSE对比
        ax = axes[0, 1]
        for name, color in zip(energy_names, colors):
            mse_values = [s["results"][name]["train_mse"] for s in self.results["stages"]]
            ax.plot(stages, mse_values, marker='o', label=name, color=color, linewidth=2)
        ax.set_xlabel("Learning Stage", fontsize=11)
        ax.set_ylabel("Training MSE", fontsize=11)
        ax.set_title("Training MSE Comparison", fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        # 3. 外推MSE对比
        ax = axes[1, 0]
        for name, color in zip(energy_names, colors):
            mse_values = [s["results"][name]["extrapolation_mse"] for s in self.results["stages"]]
            ax.plot(stages, mse_values, marker='s', label=name, color=color, linewidth=2)
        ax.set_xlabel("Learning Stage", fontsize=11)
        ax.set_ylabel("Extrapolation MSE", fontsize=11)
        ax.set_title("Extrapolation MSE Comparison", fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        # 4. 综合分数
        ax = axes[1, 1]
        for name, color in zip(energy_names, colors):
            scores = [s["results"][name]["score"] for s in self.results["stages"]]
            ax.plot(stages, scores, marker='^', label=name, color=color, linewidth=2)
        ax.set_xlabel("Learning Stage", fontsize=11)
        ax.set_ylabel("Score (higher is better)", fontsize=11)
        ax.set_title("Performance Score Evolution", fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = Path("results/incremental_learning_v2_visualization.png")
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {output_file}")
        plt.close()


def main():
    config = IncrementalConfig(
        max_points=30,
        start_points=4,
        increment_step=4,
        energy_types=["baseline", "smooth", "curvature", "elastic", "variational"]
    )

    experiment = IncrementalLearningExperiment(config)
    results = experiment.run()
    experiment.visualize()

    # 最终分析
    print("\n" + "="*60)
    print("Final Analysis")
    print("="*60)

    final_weights = results["stages"][-1]["weights"]
    print("\nFinal Energy Weights (Learned Implicit Energy):")
    for name, w in sorted(final_weights.items(), key=lambda x: -x[1]):
        print(f"  {name:12s}: {w:.4f}")

    dominant_energy = max(final_weights.items(), key=lambda x: x[1])
    print(f"\nDominant Energy: {dominant_energy[0]} (weight={dominant_energy[1]:.4f})")

    # 分析趋势
    print("\nWeight Evolution Trends:")
    energy_names = list(results["config"]["energy_types"])
    for name in energy_names:
        weights = [s["weights"].get(name, 0) for s in results["stages"]]
        if weights[-1] > 0.3:
            print(f"  {name}: High importance in final stage")
        elif weights[-1] < 0.05:
            print(f"  {name}: Low importance")
        else:
            print(f"  {name}: Moderate importance")

    # 外推表现最好的能量
    print("\nBest Performance by Stage (Extrapolation):")
    for i, stage in enumerate(results["stages"]):
        best = min(stage["results"].items(), key=lambda x: x[1]["extrapolation_mse"])
        print(f"  Stage {i+1} ({stage['n_points']}pts): {best[0]} (MSE={best[1]['extrapolation_mse']:.4f})")


if __name__ == "__main__":
    main()
