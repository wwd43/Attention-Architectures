# Attention 发展史与研究路线（2013–2026）

[全仓论文总表](../../papers/README.md) · [七条补充路线与 25 篇原作](extensions.md) · [BibTeX 引用库](../../papers/attention.bib)

生成下一个 token 时，模型还能怎样取回第一句话？全局注意力能重新给每个历史位置打分，稀疏注意力先挑出候选，线性注意力把关联写进可更新的状态。沿着这个问题，可以追踪不同架构怎样在精确读取、记忆容量和计算成本之间做选择。

| 阅读入口 | 内容 |
| --- | --- |
| [发展史与 46 篇精读](history.md) | 从手写合成中的可微对齐到长上下文记忆，按论文版本定位公式、实验表和适用条件。 |
| [39 个架构与算法专题](lineages.md) | 按技术问题看分支，比较相似度、连接范围、KV 表示、更新规则、训练和部署成本。 |
| [2026 年主会研究](venues-2026.md) | 归纳 ICLR、ICML、NeurIPS、ACL、CVPR 共 29 篇论文，按八个研究问题串联。 |
| [151 项论文与技术报告](papers.md) | 按首发年份或会议查原文。索引可直接跳到路线、逐篇笔记及会议解读。 |

## 从一条路线读起

**Linear Attention → DeltaNet → Gated DeltaNet → KDA → Gated DeltaNet-2**

把同一个 key 先后对应的地址从杭州换到苏州。外积累加会把两个值叠在一起。DeltaNet 先读旧值，按误差改写这条关联。Gated DeltaNet 再引入整头遗忘，KDA 细化到各通道，Gated DeltaNet-2 让擦除量和写入量分别可控。公式给出了后两步在什么条件下能退化回前一代。[更新式与推导](lineages.md#route-12) · [2021 年的写入机制](history.md#note-21) · [2024 年的并行算法](history.md#note-33) · [2026 年的其他更新路线](venues-2026.md#memory)

| 继续追问 | 对应章节 |
| --- | --- |
| 选出少量历史块时，怎样发现关键证据被漏掉？ | [训练时选块](lineages.md#route-07) · [稀疏读取的误差控制](venues-2026.md#sparse) |
| 序列压缩、低秩 KV 和递推状态各省了哪一项？ | [序列投影](lineages.md#route-08) · [潜在 KV](lineages.md#route-20) · [复杂度对照](lineages.md#cost) |
| 何时保留全注意力，何时用递推状态？ | [混合层](lineages.md#route-17) · [同一层内选择 token](venues-2026.md#hybrid) |
| 模型配置与消融能否支持架构结论？ | [因果注意力专题的配置核对](../causal-attention/models.md) · [实验与证据边界](../causal-attention/evidence.md) |

## 三张路线图

[按年份看 2017–2026](figures/timeline.svg) · [按研究问题看树状图](figures/tree.svg) · [按热点追溯技术来源](figures/hotspots.svg)

![九个研究热点的历史来源。实线箭头表示扩展或采用，虚线箭头表示同一问题的后续探索，双竖线表示并行方案。](figures/hotspots.svg)

图与综述保留 2026 年 11 月的资料快照。论文索引和会议专题于 2026 年 12 月 15 日核对。正文中的速度和评测数字取自注明版本的作者实验。下载热点图后用浏览器打开 SVG，可点击节点进入对应论文。

## 继续补充

沿用同一 arXiv 编号的修订稿可在原条目下补版本和变化。新增会议论文时，可先按题名和编号检查[索引](papers.md)，再把会议页与相关研究路线相连。其他专题可在 `reviews/` 下独立维护，格式见[贡献指南](../../CONTRIBUTING.md)。
