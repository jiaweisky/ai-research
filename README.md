# LLM学习函数表示

用Transformer注意力机制学习函数f(x)的离散点序列表示。

## 研究问题

1. 纯注意力能否从离散点序列拟合函数？
2. 能量最小化目标对训练效果有何影响？
3. 如何从模型行为反推隐含的能量目标？

## 快速开始

```bash
# 安装依赖
uv sync

# 运行快速实验（9种能量模式）
uv run python quick_test.py

# 运行完整实验
uv run python -m function_llm
```

## 核心结果

### 基础能量模式（3种）
| 能量模式 | 训练MSE | 外推MSE | 注意力分散度 |
|---------|---------|---------|------------|
| baseline | 0.2684 | 0.9540 | 0.0510 |
| smooth | 0.2673 | 1.4211 | 0.0555 |
| curvature | **0.2253** | **0.3636** | 0.0641 |

### 扩展能量模式（9种）- 最新实验
| 能量模式 | 训练MSE | 外推MSE | 注意力分散度 |
|---------|---------|---------|------------|
| baseline | 0.1678 | 1.0606 | 0.0545 |
| smooth | 0.1701 | 1.4053 | 0.0622 |
| curvature | 0.1541 | 1.5264 | 0.0616 |
| **elastic** | 0.1759 | **0.6846** | 0.0602 |
| membrane | 0.3065 | 1.0062 | 0.0540 |
| **variational** | **0.1354** | 0.8483 | 0.0566 |
| periodic | 0.2295 | 1.6770 | 0.0551 |
| sparse | 0.1214 | 0.9120 | 0.0640 |
| sign_change | 0.2617 | 2.1071 | 0.0476 |

**最优结果：**
- **训练拟合最佳**：sparse (MSE = 0.1214) - 稀疏L1正则化
- **外推能力最佳**：elastic (MSE = 0.6846) - 弹性杆能量（拉+弯+扭综合约束）

## 能量函数说明

| 能量类型 | 物理含义 | 公式思想 |
|---------|---------|---------|
| baseline | 纯数据拟合 | L2损失 |
| smooth | 平滑性 | 最小化二阶差分 f''² |
| curvature | 曲率控制 | \|f''\| / (1+|f'|²)^(3/2) |
| **elastic** | 弹性杆 | 应变能 + 弯曲能 + 扭转能 |
| **membrane** | 弹性薄膜 | 张力能 + 面积约束 |
| **variational** | 变分泛函 | α(f')² + β(f'')² + γf² |
| **periodic** | 周期性 | 首尾一致性 + 相位关系 |
| **sparse** | 稀疏性 | L1正则化 |
| **sign_change** | 转折控制 | 限制符号变化次数 |

## 主要发现

1. **变分能量(variational)**: 训练拟合最佳(MSE=0.1354)，综合控制一阶/二阶导数和函数值
2. **弹性能量(elastic)**: 外推能力最佳(MSE=0.6846)，综合物理约束最有效
3. **稀疏能量(sparse)**: 训练拟合优秀(MSE=0.1214)，注意力最分散(std=0.0640)
4. **符号变化能量(sign_change)**: 外推最差(MSE=2.1071)，过度约束转折点
5. **周期能量(periodic)**: 外推能力显著下降(MSE=1.6770)，强制周期性不利于非周期函数拟合

**关键洞察**:
- 适度约束（elastic, variational）提升泛化能力
- 过度约束（sign_change, periodic）损害模式发现
- 稀疏约束（sparse）利于拟合但外推一般

## 可视化成果

- `results/function_comparison.png` - 函数拟合对比 (3×4)
- `results/attention_patterns.png` - 注意力热力图 (3×4)
- `extrapolation_test.png` - 外推行为测试
- `function_learning_results.png` - 训练曲线
- `results/experiment_data.json` - 完整实验数据
- `results/extrapolation_data.json` - 外推测试数据

## 项目结构

```
H:\ai-research\
├── function_llm.py         # 完整实验框架
├── quick_test.py           # 快速验证版（支持9种能量模式）
├── pyproject.toml          # uv项目配置
├── EXPERIMENT_REPORT.md    # 详细实验报告
├── README.md               # 本文件
└── results/                # 实验结果目录
    ├── experiment_data.json       # 训练数据
    ├── extrapolation_data.json    # 外推数据
    └── *.png              # 可视化图片
```

## 环境要求

- Python 3.12+
- PyTorch 2.5.0+
- NumPy 2.0.0+
- Matplotlib 3.9.0+

## 详细文档

完整实验分析请参阅 [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)，包含：
- 实验方法详解
- 每个图片的详细解释
- **能量函数与经典插值方法的数学对应关系**
- Schoenberg自然样条定理验证
- Euler-Lagrange变分原理应用
- 弹性力学能量势能理论验证
- 理论预期 vs 实验结果详细对比
- 下一步研究方向
