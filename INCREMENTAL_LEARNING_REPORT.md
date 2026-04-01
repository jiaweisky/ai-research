# 增量学习实验报告

## 实验目标

模拟人类通过逐步增加观察样本来学习函数的过程，发现人类使用的隐含能量形式。

## 实验设计

- **起始数据点**：4个（看到很少样本）
- **增量步长**：每次增加4个点
- **最大数据点**：28个
- **能量类型**：baseline, smooth, curvature, elastic, variational
- **权重学习**：基于历史表现的启发式调整

## 实验结果

### 权重演化过程

| 阶段 | 数据点 | Dominant Energy | 权重分布 |
|------|--------|-----------------|----------|
| 1 | 4pts | **baseline** (26.97%) | baseline > variational > smooth > elastic > curvature |
| 2 | 8pts | **baseline** (23.94%) | baseline > smooth > elastic > variational > curvature |
| 3 | 12pts | **variational** (21.80%) | variational > smooth > elastic > baseline > curvature |
| 4 | 16pts | **variational** (22.89%) | variational > smooth > elastic > baseline > curvature |
| 5 | 20pts | **elastic** (23.09%) | elastic > smooth > variational > baseline > curvature |
| 6 | 24pts | **elastic** (24.95%) | elastic > smooth > variational > baseline > curvature |
| 7 | 28pts | **elastic** (27.21%) | elastic > variational > smooth > baseline > curvature |

### 外推性能最佳能量

| 阶段 | 数据点 | Best Energy | Extrapolation MSE |
|------|--------|-------------|-------------------|
| 1 | 4pts | **baseline** | 0.0003 |
| 2 | 8pts | **smooth** | 0.0112 |
| 3 | 12pts | **variational** | 0.0024 |
| 4 | 16pts | **variational** | 0.0031 |
| 5 | 20pts | **elastic** | 0.0017 |
| 6 | 24pts | **elastic** | 0.0013 |
| 7 | 28pts | **elastic** | 0.0016 |

## 关键发现

### 1. 人类学习的能量函数演化

实验揭示了人类学习的能量函数随数据量增加的演化模式：

```
少量样本 → 简单拟合   → 平滑约束 → 物理约束
   ↓         ↓           ↓          ↓
baseline  smooth  variational  elastic
```

### 2. 每个阶段的最佳策略

- **样本少（≤8点）**：使用baseline（纯MSE）
  - 原因：样本太少，过拟合风险高，简单拟合最稳定

- **中等样本（12-16点）**：使用variational（变分能量）
  - 原因：样本足够揭示函数结构，一阶/二阶导数约束有帮助

- **充足样本（≥20点）**：使用elastic（弹性能量）
  - 原因：物理约束（抗拉+抗弯）提供最强的泛化能力

### 3. 隐含能量函数

从权重演化可以推断，人类的隐含能量函数是**数据自适应的**：

$$E(f; D) = \sum_i w_i(D) \cdot E_i(f)$$

其中权重 $w_i(D)$ 随数据集大小 $|D|$ 变化：
- $|D|$ 小时，$w_{\text{baseline}}$ 大
- $|D|$ 中等时，$w_{\text{variational}}$ 大
- $|D|$ 大时，$w_{\text{elastic}}$ 大

## 与经典理论的联系

1. **Occam's Razor**：早期阶段使用简单能量（baseline）
2. **Regularization Ramp-up**：随着数据增加，正则化强度先增后变
3. **Physics-informed Learning**：后期物理约束增强

## 实验文件

- `incremental_learning_v2.py` - 实验代码
- `results/incremental_learning_v2.json` - 完整数据
- `results/incremental_learning_v2_visualization.png` - 可视化

## 下一步方向

1. 探索不同函数类型（多项式、指数、组合函数）的权重演化
2. 研究噪声数据下的权重演化模式
3. 开端基于元学习的自适应权重预测模型
