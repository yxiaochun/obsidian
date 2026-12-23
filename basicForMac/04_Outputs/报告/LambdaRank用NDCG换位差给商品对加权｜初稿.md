---
创建日期: 2026-12-22
更新日期: 2026-12-22
讲解日期: 2026-12-22
类型: 笔记
标签:
  - 推荐系统
  - 生成式推荐
来源:
  - https://proceedings.neurips.cc/paper_files/paper/2006/hash/af44c4c56f385c43f2529f9b1b018f6a-Abstract.html
  - https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html
状态: 待确认
证据强度: 原论文和官方文档支持指标加权排序梯度，推荐适配与数字为教学推演
---

# LambdaRank用NDCG换位差给商品对加权

## 核心结论

LambdaRank 用当前排序中交换两个商品会造成的 NDCG 变化，决定这对商品的排序梯度有多大。适合有分级相关性标签，并且希望训练信号更关注榜首位置的候选排序任务。

## 原理与公式

在同一请求中，令 $y_i$ 为商品 $i$ 的相关性等级，$g_i=2^{y_i}-1$ 为收益，$r_i$ 为按当前分数排序得到的位置。$D_K(r)=1/\log_2(r+1)$ 对前 $K$ 位有效，其余位置取 0。$\mathrm{IDCG}@K$ 为同一候选集按标签理想排序得到的 DCG。理想 DCG 为正时，交换商品 $i,j$ 的权重为

$$
w_{ij}=\left|\Delta\mathrm{NDCG}@K\right|
=\frac{|(g_i-g_j)(D_K(r_i)-D_K(r_j))|}{\mathrm{IDCG}@K}.
$$

对 $y_i>y_j$ 的商品对，用排序分数 $s_i,s_j$ 的差决定更新方向和强度。设 $\sigma>0$ 控制分差的尺度，固定本轮换位权重可以用以下加权 logistic 损失表达该对的梯度。

$$
\ell_{ij}=w_{ij}\log(1+\exp[-\sigma(s_i-s_j)]),\qquad
-\partial_{s_i}\ell_{ij}=\frac{\sigma w_{ij}}{1+\exp[\sigma(s_i-s_j)]}.
$$

较相关商品的分数向上推，较不相关商品接受相反方向的梯度。每轮按最新分数重算位置，当前反向传播把名次权重视作常量。这个过程以换位影响塑造梯度。

## 外卖算例

三个候选的标签为 3、2、0。取 $K=3$，理想 DCG 为 $7+3/\log_2 3\approx8.893$。比较同一对标签为 3 和 0 的商品放在不同位置时的交换影响。数值仅用于教学。

| 当前占据的位置 | 折扣之差的绝对值 | NDCG 换位权重 |
| --- | ---: | ---: |
| 第 1 位和第 2 位 | $1-1/\log_2 3$ | 约 0.291 |
| 第 2 位和第 3 位 | $1/\log_2 3-1/2$ | 约 0.103 |

若两种情境中的模型分差相同，榜首这对的梯度约是后一对的 2.82 倍。

## 生成式推荐中的用法与局限

- 生成式召回返回候选后，可用 LambdaMART 等排序模型作为固定候选池的排序基线。训练按请求分组，标签可来自可信分级标注。原始点击仍受位置与曝光影响，指标权重没有估计曝光倾向。
- 对输出候选分数的生成式重排器，可试验在固定前缀下的辅助成对损失。此时需要明确标签、候选掩码和排名位置的定义。若目标是学习整页套餐搭配，还需提供能体现条件偏好或整页价值的监督。
- 权重依赖截断位置和标签收益映射。候选都在截断之外时，两者换位权重为零。大量候选时还要核对配对采样范围。该目标贴近离线 NDCG，订单等线上增量需单独检验。

## 复习题

1. 同一对商品的相关性差没变，为什么换位权重会变化？当前名次决定交换后折扣变化的大小。
2. 两件商品都在第 10 位之后，交换它们对 NDCG@10 的权重是多少？零，因为两个位置的截断折扣都为零。

## 来源与关联

- [Burges 等，Learning to Rank with Nonsmooth Cost Functions](https://proceedings.neurips.cc/paper_files/paper/2006/hash/af44c4c56f385c43f2529f9b1b018f6a-Abstract.html)
- [XGBoost Learning to Rank 官方文档](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html)
- [[04_Outputs/报告/Recall与NDCG必须结合候选范围评估生成式推荐｜初稿]]
- [[04_Outputs/报告/ListMLE用剩余候选的逐步选择学习商品排序]]
