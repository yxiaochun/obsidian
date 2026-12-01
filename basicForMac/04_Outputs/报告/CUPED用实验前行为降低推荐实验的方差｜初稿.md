---
创建日期: 2026-11-28
更新日期: 2026-11-28
讲解日期: 2026-11-28
类型: 笔记
标签:
  - 推荐系统
  - 因果推断
来源:
  - https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf
  - https://arxiv.org/html/1803.06336
状态: 待确认
证据强度: 原论文支持控制变量推导，比率指标衔接与数值为解释性示例
---

# CUPED用实验前行为降低推荐实验的方差

## 核心结论与原理

CUPED（Controlled-experiment Using Pre-Experiment Data）用处理前的用户特征解释实验指标的自然波动。用户随机分组后，实验前特征的组间均值差在期望上为零。因此，用共同系数扣除这部分差异，可以降低估计方差。以下公式以按用户随机分流、固定系数和用户均值指标为例。

设 $Y_u$ 为用户 $u$ 在实验期的点击数，$X_u$ 为实验前同长度窗口的点击数。令 $\bar X$ 为两组共同使用的中心值。共同的中心值在计算组间差时抵消。

$$
Y_u^*=Y_u-\theta(X_u-\bar X),\qquad
\widehat\Delta^*=(\bar Y_B-\bar Y_A)-\theta(\bar X_B-\bar X_A)
$$

对固定系数，随机分流给出 $\mathbb E[\bar X_B-\bar X_A]=0$。同一总体内，调整后方差为

$$
\operatorname{Var}(Y^*)=\operatorname{Var}(Y)-2\theta\operatorname{Cov}(X,Y)
+\theta^2\operatorname{Var}(X).
$$

若 $\operatorname{Var}(X)>0$，使上述方差最小的系数及对应方差为

$$
\theta^*=\frac{\operatorname{Cov}(X,Y)}{\operatorname{Var}(X)},\qquad
\operatorname{Var}(Y^*)=\operatorname{Var}(Y)(1-\rho_{XY}^2).
$$

$\rho_{XY}$ 是前后指标的相关系数。这里是单一协变量下的总体方差关系，实际实验的方差改善还取决于两组数据、系数估计与分析设计。

## 算例

| 指标 | A 组 | B 组 |
| --- | ---: | ---: |
| 实验前每用户点击数 | 4.8 | 5.0 |
| 实验期每用户点击数 | 5.0 | 5.3 |

若共同系数 $\theta=0.8$，原始差为 $0.30$ 次点击，调整差为 $0.30-0.8\times0.20=0.14$ 次点击。B 组实验前恰好多出 0.20 次，调整量随实验前的实际组间差变化。其他样本上调整也可能让点估计增大。构造数据仅用于演示。

## 推荐应用与边界

- 可用实验前的人均点击、曝光或访问频次提高生成式召回 A/B 实验对小幅变化的识别能力。协变量应在实验分配生效前确定，覆盖分析人群。新用户的缺失历史可用预先定义的缺失标记或分层处理。
- 对总体 CTR，先保留总点击除以总曝光的比率口径。可用 Delta Method 在用户层线性化比率，再做预实验协变量调整。单用户 CTR 的算术平均对应另一指标。
- CUPED 处理统计噪声。数据丢失、分流异常、跨组干扰和反复窥视分别需要匹配的检查或实验设计。实际分析按随机化单位估计标准误。

## 复习题

1. 为什么可以扣除实验前的组间差？随机分流下这一差异在期望上为零，固定系数的扣除项不会改变期望组间效果。
2. 若前后指标相关系数为 0.6，最优单变量调整后理论方差剩多少？在上述总体假设下剩 64%，标准差剩 80%。

## 来源与关联

- [Deng 等，CUPED 原论文，WSDM 2013](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf)
- [Deng 等，Delta Method 与聚类比率指标，KDD 2018](https://arxiv.org/html/1803.06336)
- [[04_Outputs/报告/推荐AB实验按随机化单位估计CTR的不确定性｜初稿]]
