"""
增量学习实验：模拟人类逐步学习函数的过程
目标：通过学习能量权重，发现人类使用的隐含能量形式
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Dict, List
import matplotlib.pyplot as plt


@dataclass
class IncrementalConfig:
    """增量学习配置"""
    max_points: int = 30          # 最大数据点数
    start_points: int = 2         # 起始数据点数
    increment_step: int = 2       # 每次增加的点数
    base_energy_types: List[str] = field(default_factory=lambda: [
        "smooth", "curvature", "elastic", "variational", "periodic"
    ])
    learning_rate_energy: float = 0.01  # 新能量权重学习率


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

    def forward(self, x_seq, return_hidden=False):
        batch, seq_len, _ = x_seq.shape
        device = x_seq.device
        x = self.embedding(x_seq)
        pos = self.pos_encoding(torch.arange(seq_len, device=device))
        x = x + pos.unsqueeze(0)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        hidden = self.decoder(x, x, tgt_mask=mask)
        output = self.output(hidden)
        if return_hidden:
            return output, hidden
        return output

    def get_attention(self, x):
        _, hidden = self.forward(x, return_hidden=True)
        attn = torch.softmax(hidden[0] @ hidden[0].T / (self.d_model**0.5 + 1e-8), dim=-1)
        return attn.cpu().numpy()


# ============= 基础能量函数 =============
def smooth_energy(f: torch.Tensor) -> torch.Tensor:
    if f.dim() == 3:
        f = f.squeeze(0)
    if f.shape[1] < 3:
        return torch.tensor(0.0, device=f.device)
    diff = (f[:, 1:-1] - f[:, :-2]) - (f[:, 2:] - f[:, 1:-1])
    return (diff ** 2).mean()


def curvature_energy(f: torch.Tensor) -> torch.Tensor:
    if f.dim() == 3:
        f = f.squeeze(0)
    if f.shape[1] < 3:
        return torch.tensor(0.0, device=f.device)
    first_deriv = f[:, 1:] - f[:, :-1]
    second_deriv = first_deriv[:, 1:] - first_deriv[:, :-1]
    curvature = second_deriv.abs() / ((1 + first_deriv[:, :-1] ** 2) ** 1.5 + 1e-8)
    return curvature.mean()


def elastic_energy(f: torch.Tensor) -> torch.Tensor:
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
    if f.dim() == 3:
        f = f.squeeze(0)
    batch, n = f.shape
    if n < 2:
        return torch.tensor(0.0, device=f.device)

    # 一阶导数项（梯度能量）
    first_deriv = f[:, 1:] - f[:, :-1]
    term1 = (first_deriv ** 2).mean()

    # 二阶导数项（曲率能量）
    if n >= 3:
        second_deriv = first_deriv[:, 1:] - first_deriv[:, :-1]
        term2 = (second_deriv ** 2).mean()
    else:
        term2 = torch.tensor(0.0, device=f.device)

    # 函数值约束项（振幅能量）
    term3 = (f ** 2).mean() * 0.01

    # 权重：一阶项1.0，二阶项0.1，值项0.01
    return term1 + 0.1 * term2 + term3


def periodic_energy(f: torch.Tensor) -> torch.Tensor:
    if f.dim() == 3:
        f = f.squeeze(0)
    batch, n = f.shape
    if n < 4:
        return torch.tensor(0.0, device=f.device)

    boundary = (f[:, -1] - f[:, 0]) ** 2

    mid = n // 2
    if 2 * mid <= n:
        phase = ((f[:, :mid] - f[:, mid:2*mid]) ** 2).mean()
    else:
        phase = torch.tensor(0.0, device=f.device)

    amp_penalty = ((f.max(dim=1)[0] - f.min(dim=1)[0]) ** 2).mean() * 0.01

    return boundary + 0.5 * phase + amp_penalty


# ============= 可学习权重能量系统 =============
class LearnableEnergyWeights(nn.Module):
    """
    可学习的能量权重
    使用softmax确保权重和为1，且始终为正
    温度参数控制权重的"尖锐程度"
    """

    def __init__(self, energy_types: List[str], init_temp: float = 1.0):
        super().__init__()
        self.energy_types = energy_types
        self.n_energies = len(energy_types)
        self.temperature = nn.Parameter(torch.tensor(init_temp))
        self.log_weights = nn.Parameter(torch.zeros(self.n_energies))

        # 基础能量函数映射
        self.energy_functions = {
            "smooth": smooth_energy,
            "curvature": curvature_energy,
            "elastic": elastic_energy,
            "variational": variational_energy,
            "periodic": periodic_energy,
        }

    def get_weights(self) -> Dict[str, float]:
        """获取当前能量权重"""
        with torch.no_grad():
            weights = F.softmax(self.log_weights / (self.temperature.abs() + 1e-8), dim=0)
            return {name: float(w) for name, w in zip(self.energy_types, weights)}

    def set_weights(self, target_weights: Dict[str, float]):
        """直接设置权重（用于对比实验）"""
        with torch.no_grad():
            weights = torch.tensor([target_weights[name] for name in self.energy_types])
            # 反向计算log_weights
            log_w = torch.log(weights * self.temperature.abs() + 1e-10)
            self.log_weights.copy_(log_w)

    def compute_total_energy(self, f: torch.Tensor) -> torch.Tensor:
        """计算加权的总能量"""
        weights = F.softmax(self.log_weights / (self.temperature.abs() + 1e-8), dim=0)

        energies = []
        for i, name in enumerate(self.energy_types):
            e_val = self.energy_functions[name](f)
            energies.append(e_val)

        energies = torch.stack(energies)
        total = (weights.reshape(-1, 1) * energies).sum()
        return total


# ============= 增量学习实验 =============
class IncrementalLearningExperiment:
    def __init__(self, config: IncrementalConfig):
        self.config = config
        self.energy_system = LearnableEnergyWeights(config.base_energy_types)
        self.model = AutoRegressiveModel(d_model=32, n_layers=2)

        # 双优化器：模型参数 + 能量权重
        self.optimizer_model = torch.optim.AdamW(
            self.model.parameters(), lr=1e-3
        )
        self.optimizer_energy = torch.optim.AdamW(
            self.energy_system.parameters(), lr=config.learning_rate_energy
        )

        # 记录每个能量类型的历史表现
        self.energy_performance = {name: [] for name in config.base_energy_types}

        self.results = {
            "config": {
                "max_points": config.max_points,
                "start_points": config.start_points,
                "increment_step": config.increment_step,
                "energy_types": config.base_energy_types,
            },
            "stages": []
        }

    def generate_sine_wave(self, n_points: int) -> torch.Tensor:
        x = np.linspace(0, 4*np.pi, n_points)
        y = np.sin(x)
        x = (x - x.mean()) / (x.std() + 1e-8)
        y = (y - y.mean()) / (y.std() + 1e-8)
        return torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)

    def train_stage(self, data: torch.Tensor, n_epochs: int = 50) -> Dict:
        """训练单个阶段"""
        losses = []
        weight_history = []

        for epoch in range(n_epochs):
            # 记录权重
            weight_history.append(self.energy_system.get_weights())

            # 训练
            self.model.train()
            epoch_losses = []
            seq_len = data.shape[0]

            for i in range(seq_len - 1):
                x_seq = data[:i+1].unsqueeze(0)
                target = data[i+1:i+2].unsqueeze(0)

                self.optimizer_model.zero_grad()
                self.optimizer_energy.zero_grad()

                preds = self.model(x_seq)[:, -1:, :]

                # MSE损失
                mse_loss = F.mse_loss(preds, target)

                # 可学习能量损失 - 明确计算每个能量并加权
                if seq_len >= 3:
                    f_pred = preds.squeeze(0)
                    f_batched = f_pred.unsqueeze(0)

                    weights = F.softmax(self.energy_system.log_weights /
                                      (self.energy_system.temperature.abs() + 1e-8), dim=0)

                    energies = []
                    for name in self.energy_system.energy_types:
                        e_val = self.energy_system.energy_functions[name](f_batched)
                        energies.append(e_val)
                    energies = torch.stack(energies)

                    # 加权能量损失
                    energy_loss = (weights * energies).sum()

                    # 总损失：MSE + alpha * 能量
                    alpha = 0.05  # 增加能量项权重
                    total_loss = mse_loss + alpha * energy_loss

                    # 记录梯度信息（调试）
                    if epoch == 0 and i == 0:
                        total_loss.backward(retain_graph=True)
                        weight_grad = self.energy_system.log_weights.grad
                        if weight_grad is not None:
                            # 确保有梯度
                            pass
                        self.optimizer_model.zero_grad()
                        self.optimizer_energy.zero_grad()
                        total_loss = mse_loss + alpha * energy_loss
                else:
                    total_loss = mse_loss

                total_loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(self.energy_system.parameters(), max_norm=10.0)

                self.optimizer_model.step()
                self.optimizer_energy.step()
                epoch_losses.append(total_loss.item())

            losses.append(np.mean(epoch_losses))

        return {
            "losses": losses,
            "final_weights": weight_history[-1],
            "weight_history": weight_history,
            "final_loss": losses[-1]
        }

    def evaluate(self, data: torch.Tensor, context_len: int, extrapolate_to: int) -> Dict:
        """评估当前阶段的外推能力"""
        self.model.eval()

        # 确保可以外推
        actual_extrap_to = min(extrapolate_to, data.shape[0] - context_len)
        if actual_extrap_to <= 0:
            actual_extrap_to = 1

        with torch.no_grad():
            # 用前context_len个点生成后续actual_extrap_to个点
            generated = data[:context_len].clone()
            for _ in range(actual_extrap_to):
                seq = generated.unsqueeze(0)
                pred = self.model(seq)[:, -1:, :]
                generated = torch.cat([generated, pred[0]])

        # 计算外推误差
        true_vals = data[context_len:context_len+actual_extrap_to]
        pred_vals = generated[context_len:context_len+actual_extrap_to]
        extrapolation_mse = F.mse_loss(pred_vals, true_vals).item()

        return {
            "extrapolation_mse": extrapolation_mse,
            "true_values": true_vals.numpy().tolist(),
            "predicted_values": generated.numpy().tolist(),
            "context_length": context_len,
            "generate_length": actual_extrap_to
        }

    def run(self):
        """运行增量学习实验"""
        print("\n" + "="*60)
        print("增量学习实验：模拟人类逐步学习函数")
        print("="*60)

        # 生成完整数据
        full_data = self.generate_sine_wave(self.config.max_points)

        # 增量学习
        n_points = self.config.start_points

        stage_num = 1
        while n_points <= self.config.max_points:
            print(f"\n--- 阶段 {stage_num}: {n_points} 个数据点 ---")

            # 取前n个点训练
            data = full_data[:n_points]

            # 训练
            train_result = self.train_stage(data, n_epochs=30)

            # 评估
            eval_result = self.evaluate(
                data,
                context_len=min(n_points - 2, n_points // 2),
                extrapolate_to=10
            )

            # 评估整个区间的训练误差
            self.model.eval()
            with torch.no_grad():
                full_preds = self.model(data.unsqueeze(0))[0, :, :2]
                train_mse = F.mse_loss(full_preds, data).item()

            # 输出
            print(f"\n当前能量权重:")
            weights = self.energy_system.get_weights()
            for name, w in sorted(weights.items(), key=lambda x: -x[1]):
                if w > 0.05:  # 只显示有意义的权重
                    print(f"  {name:12s}: {w:6.4f}")

            print(f"\n训练MSE: {train_mse:.4f}")
            print(f"外推MSE: {eval_result['extrapolation_mse']:.4f}")

            # 保存结果
            stage_data = {
                "stage": stage_num,
                "n_points": n_points,
                "train_mse": train_mse,
                "extrapolation_mse": eval_result["extrapolation_mse"],
                "final_weights": train_result["final_weights"],
                "weight_history": train_result["weight_history"],
                "losses": train_result["losses"],
                "predictions": {
                    "true": eval_result["true_values"],
                    "pred": eval_result["predicted_values"]
                }
            }
            self.results["stages"].append(stage_data)

            # 增加点数
            n_points += self.config.increment_step
            stage_num += 1

        # 保存结果
        output_file = Path("results/incremental_learning.json")
        with open(output_file, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"\n{'='*60}")
        print(f"完整结果已保存到: {output_file}")

        return self.results

    def visualize(self):
        """可视化结果"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 权重演化
        ax = axes[0, 0]
        stages = list(range(1, len(self.results["stages"]) + 1))

        energy_names = list(self.results["config"]["energy_types"])
        colors = plt.cm.tab10(np.linspace(0, 1, len(energy_names)))

        for name, color in zip(energy_names, colors):
            weights = [s["final_weights"].get(name, 0) for s in self.results["stages"]]
            ax.plot(stages, weights, marker='o', label=name, color=color, linewidth=2)

        ax.set_xlabel("学习阶段（数据点数）", fontsize=11)
        ax.set_ylabel("能量权重", fontsize=11)
        ax.set_title("能量权重的增量演化过程", fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)

        # 2. 训练MSE vs 外推MSE
        ax = axes[0, 1]
        train_mse = [s["train_mse"] for s in self.results["stages"]]
        extrap_mse = [s["extrapolation_mse"] for s in self.results["stages"]]

        ax.plot(stages, train_mse, 'b-o', label='训练MSE', linewidth=2, markersize=6)
        ax.plot(stages, extrap_mse, 'r-s', label='外推MSE', linewidth=2, markersize=6)

        ax.set_xlabel("学习阶段", fontsize=11)
        ax.set_ylabel("MSE", fontsize=11)
        ax.set_title("学习曲线：训练 vs 外推", fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        # 3. 主导能量的变化
        ax = axes[1, 0]
        dominant_energies = []
        for stage in self.results["stages"]:
            weights = stage["final_weights"]
            dominant = max(weights.items(), key=lambda x: x[1])
            dominant_energies.append(dominant[0])

        # 为每个能量创建标记
        energy_names_sorted = sorted(set(dominant_energies))
        for i, name in enumerate(energy_names_sorted):
            mask = [e == name for e in dominant_energies]
            ax.scatter([stages[j] for j, m in enumerate(mask) if m],
                      [train_mse[j] for j, m in enumerate(mask) if m],
                      c=colors[i], label=name, s=100, alpha=0.7, edgecolors='k')

        ax.set_xlabel("学习阶段", fontsize=11)
        ax.set_ylabel("训练MSE", fontsize=11)
        ax.set_title("主导能量类型演化", fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # 4. 权重热力图
        ax = axes[1, 1]
        weight_matrix = np.zeros((len(energy_names), len(stages)))
        for j, stage in enumerate(self.results["stages"]):
            for i, name in enumerate(energy_names_sorted):
                weight_matrix[i, j] = stage["final_weights"].get(name, 0)

        im = ax.imshow(weight_matrix, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(stages)
        ax.set_yticks(range(len(energy_names_sorted)))
        ax.set_yticklabels(energy_names_sorted)
        ax.set_xlabel("学习阶段", fontsize=11)
        ax.set_ylabel("能量类型", fontsize=11)
        ax.set_title("能量权重热力图", fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='权重值')

        plt.tight_layout()
        output_file = Path("results/incremental_learning_visualization.png")
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"可视化已保存到: {output_file}")
        plt.close()

        # 5. 预测曲线演化（单独的大图）
        self._visualize_predictions()

    def _visualize_predictions(self):
        """可视化预测曲线的演化"""
        full_data = self.generate_sine_wave(self.config.max_points)

        n_stages = len(self.results["stages"])
        n_cols = 3
        n_rows = (n_stages + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        if n_stages == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for i, stage in enumerate(self.results["stages"][:n_stages]):
            ax = axes[i]
            n_points = stage["n_points"]

            # 真实数据
            ax.plot(full_data[:n_points+10, 0], full_data[:n_points+10, 1],
                   'b-', label='True', alpha=0.7, linewidth=2)

            # 预测数据
            preds = np.array(stage["predictions"]["pred"])
            pred_len = min(n_points, len(preds))
            ax.plot(range(pred_len), preds[:pred_len, 1],
                   'r--', label=f'Pred (MSE={stage["train_mse"]:.4f})',
                   alpha=0.7, linewidth=2)

            # 标记训练区间
            ax.axvline(x=n_points-1, color='gray', linestyle=':', alpha=0.5, label='Boundary')

            # 显示主导能量
            dominant = max(stage["final_weights"].items(), key=lambda x: x[1])
            ax.text(0.05, 0.95, f'{n_points}pts\nDom: {dominant[0]}\nw={dominant[1]:.3f}',
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            ax.set_xlabel('x', fontsize=9)
            ax.set_ylabel('f(x)', fontsize=9)
            ax.set_title(f'Stage {i+1}', fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc='upper right')

        # 隐藏多余的子图
        for i in range(n_stages, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        output_file = Path("results/incremental_predictions.png")
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Prediction evolution saved to: {output_file}")
        plt.close()


def main():
    """主函数"""
    config = IncrementalConfig(
        max_points=30,
        start_points=4,
        increment_step=4,
        base_energy_types=["smooth", "curvature", "elastic", "variational", "periodic"],
        learning_rate_energy=0.02
    )

    experiment = IncrementalLearningExperiment(config)
    results = experiment.run()
    experiment.visualize()

    # 打印最终分析
    print("\n" + "="*60)
    print("最终分析")
    print("="*60)

    final_weights = results["stages"][-1]["final_weights"]
    print("\n最终能量权重（人类学到的隐含能量形式）:")
    for name, w in sorted(final_weights.items(), key=lambda x: -x[1]):
        print(f"  {name:12s}: {w:.4f}")

    dominant_energy = max(final_weights.items(), key=lambda x: x[1])
    print(f"\n主导能量类型: {dominant_energy[0]} (权重={dominant_energy[1]:.4f})")

    # 分析趋势
    print("\n权重演化趋势:")
    energy_names = list(results["config"]["energy_types"])
    for name in energy_names:
        weights = [s["final_weights"].get(name, 0) for s in results["stages"]]
        if weights[0] < 0.01 and weights[-1] > 0.1:
            print(f"  {name}: 从几乎为零开始，逐渐增强")
        elif weights[0] > 0.1 and weights[-1] < 0.01:
            print(f"  {name}: 逐渐被其他能量取代")
        elif max(weights) - min(weights) < 0.05:
            print(f"  {name}: 保持稳定")


if __name__ == "__main__":
    main()
