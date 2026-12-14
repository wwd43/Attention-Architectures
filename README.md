# Attention-Architectures · 注意力架构发展史

**[全仓论文总表 · 215 篇](papers/README.md)** · [按 17 个方向查找](papers/README.md#topics) · [CSV 题录](papers/catalog.csv) · [BibTeX 引用库](papers/attention.bib)

[十年发展树](#tree) · [长上下文的技术分支](#long-context) · [线性记忆的五步演进](#delta) · [模型如何组合这些机制](#models) · [2026 年研究热点](#frontiers) · [论文与专题](#library)

把整句信息挤进一个向量，译到后半句时，模型还能找回开头的词吗？2014 年，Bahdanau 等让解码器每生成一个词，都能回看源句的各个位置。十多年后，面对几十万 token 的上下文，研究者又开始压缩历史。这次，模型可以把一部分信息写进状态，同时保留一些位置，等问题出现后再去查。[早期对齐](reviews/attention-history/history.md#note-02) · [混合注意力](reviews/attention-history/lineages.md#route-17)

想象一条订单记录，**周一填了杭州，周三改成苏州**。要回答“现在寄到哪里”，记住更新后的地址就够了。要回答“周一填的是什么”，还得保留旧记录。两种问法用的是同一段上下文，却分别考验模型的**状态更新**和**历史检索**。

<a name="tree"></a>

## 从对齐到 Transformer，再看 2017–2026 年的分支

**2013–2016 年，模型学会对齐。** Graves 让生成笔迹的网络沿字符序列移动一个软窗口。Bahdanau 用当前翻译状态和源词内容计算相关性，Luong 等比较全局与局部读取。Cheng 等的 LSTMN 又把查询转向同一句话中较早的状态，自注意力已出现在循环网络里。[对齐方法](reviews/attention-history/lineages.md#route-01) · [早期自注意力](reviews/attention-history/lineages.md#route-02)

**2017 年，注意力成为主干。** Transformer 让每个位置用查询 Q 与可见位置的键 K 匹配，再按权重汇总值 V。多头注意力（MHA）让不同的头分别学习匹配关系。自注意力从同一序列生成 Q、K、V，交叉注意力从另一序列取得 K、V。因果掩码则决定当前位置能否看到未来。[Transformer 原文与精读](reviews/attention-history/history.md#note-06)

下图按研究问题分支。**→** 表示机制的扩展或采用，**⇢** 表示同一问题上的后续探索，**∥** 表示并行方案。年份按首次公开时间，会议届次单列。

```text
Transformer（2017）
├─ 谁能读谁
│  ├─ 双向编码 BERT（2018）∥ 因果生成 GPT（2018）
│  └─ 编码器与解码器通过交叉注意力连接 → T5（2019）
├─ 怎样读更长的序列
│  ├─ 选择位置    Sparse Transformer（2019）⇢ NSA ∥ MoBA ∥ DSA（2025）
│  ├─ 共享键值    MHA（2017）→ MQA（2019）→ GQA（2023）
│  ├─ 压缩表示    MHA（2017）→ MLA（2024）
│  └─ 扩展位置    RoPE（2021）→ 位置插值（2023）⇢ LongRoPE（2024）
├─ 怎样把历史写进记忆
│  ├─ 定向改写    Linear Attention（2020）→ DeltaNet（2021）
│  ├─ 控制遗忘    RetNet ∥ GLA（2023）
│  └─ 两者结合    Gated DeltaNet（2024）→ KDA（2025）→ Gated DeltaNet-2（2026）
├─ 怎样运行得更快
│  ├─ 内核计算    FlashAttention（2022）→ FA2（2023）→ FA3（2024）→ FA4（2026）
│  └─ 缓存分配    PagedAttention（2023）
└─ 怎样组合多种读取方式
   ├─ 局部细节 + 长程状态 → Based（2024）
   ├─ 递推状态 + 全局读取 → Kimi Linear（2025）
   └─ 滑窗 + 两种压缩历史 → DeepSeek-V4（2026）
```

[逐年发展图](reviews/attention-history/figures/timeline.svg) · [按问题看研究树](reviews/attention-history/figures/tree.svg) · [语言模型三类骨干](reviews/attention-history/lineages.md#route-03) · [39 个架构与算法专题](reviews/attention-history/lineages.md)

**换一种输入，模型该读什么？** GAT 让图节点读取邻居，ViT 让图像块彼此读取，DETR 让对象查询从图像特征中定位目标，Flamingo 让文本查询读取视觉信息。把“位置”换成音频帧，流式识别还得决定什么时候可以向前移动读取窗口。[视觉、图、语音与多模态](reviews/attention-history/lineages.md#domains)

<a name="long-context"></a>

## 上下文翻倍，哪些成本跟着增长？

2019 年出现的 Sparse Transformer 和 MQA 都想降低长序列的成本。前者减少位置之间的连接，后者让多个头共享键和值。要理解这两项工作为何能同时用在一个模型里，可以分别算一遍读入提示和生成下一个词的开销。[稀疏连接](reviews/attention-history/history.md#note-13) · [多查询注意力](reviews/attention-history/history.md#note-22)

标准因果全注意力处理长度为 $n$ 的提示时，每个头有 $n(n+1)/2$ 对可见位置。长度翻倍，**整段预填充的匹配次数约为四倍**。使用 KV 缓存后，每生成一个 token 只需用新查询读取已有的键和值，**单步读取量和缓存容量约为两倍**。这三个量可以分别优化。[复杂度与适用条件](reviews/attention-history/lineages.md#cost)

| 研究路线 | 方法怎样演进 | 仍要付出的代价 |
| --- | --- | --- |
| [少搬运中间结果](reviews/attention-history/lineages.md#route-27) | FlashAttention 分块计算并在线归一化。FA2 改善并行分工，FA3 重叠搬运与计算，FA4 重新平衡矩阵乘、指数计算和访存。 | 稠密模式仍计算所有可见位置对。 |
| [每个位置少存一些](reviews/attention-history/lineages.md#heads) | MQA 让所有查询头共用一套 KV，GQA 改为组内共享。另一支 MLA 把每个位置的内容 KV 压成一个潜向量，另存位置分量。 | 全局读取仍随历史长度增长。 |
| [每次只读一部分](reviews/attention-history/lineages.md#sparse) | Longformer 用滑窗和全局位置，Reformer 按内容分桶。后来 MoBA 选块，NSA 用压缩摘要辅助选块，DSA 用索引器选 token。 | 先找候选也耗时，漏选的原始细节可能无法取回。 |
| [把多个位置合并](reviews/attention-history/lineages.md#route-08) | Linformer 沿序列轴投影。后来的 DeepSeek-V4 在局部窗口外，把多条历史记录合成更少的条目。 | 合并后，查询只能给合并的条目分配权重。 |
| [把前缀写进状态](reviews/attention-history/lineages.md#linear) | Linear Transformer 使用可分解的相似度，先累加历史统计量。DeltaNet 再让新信息修订旧关联。 | 固定大小的状态要容纳越来越多的关联，相似的键会互相干扰。 |

分页还可以和上面的技术组合。PagedAttention 把逻辑连续的 KV 分配到可分散存放的物理页，减少多请求服务中的缓存碎片。[分页与跨设备计算](reviews/attention-history/lineages.md#route-28)

**能放下更长的文本，就能找到其中的证据吗？** RoPE 用旋转把相对位移引入匹配。位置插值、YaRN、LongRoPE 调整长序列的位置尺度。检验扩窗效果时，可以把同一条证据依次移到开头、中间和结尾，观察答案是否随位置改变。Lost in the Middle 就发现了这种位置敏感性。[位置与扩窗](reviews/attention-history/lineages.md#route-23) · [证据位置实验](reviews/attention-history/history.md#note-12)

<a name="delta"></a>

## 从杭州改到苏州，线性记忆如何更新？

**Linear Attention → DeltaNet → Gated DeltaNet → KDA → Gated DeltaNet-2**

假设用同一个键 $k$ 表示订单号，用值 $v$ 表示地址。先后写入两次，模型怎样处理第一条记录？

| 首次公开 | 写入机制 | 对这笔订单的影响 |
| --- | --- | --- |
| 2020 · [Linear Attention](reviews/attention-history/history.md#note-19) | 把键值外积加进矩阵状态 | 杭州和苏州都会对该键的读数产生贡献。 |
| 2021 · [DeltaNet](reviews/attention-history/history.md#note-21) | 先读旧值，再按预测误差更新 | 可以把这笔订单的读数从杭州推向苏州。 |
| 2024 · [Gated DeltaNet](reviews/attention-history/history.md#note-34) | 每个头先衰减整份旧状态，再按键纠错 | 切换到一批新订单时，可以整体淡化上批记录。 |
| 2025 · [Kimi Delta Attention（KDA）](reviews/attention-history/history.md#note-39) | 把每头一个衰减系数细化到键的各通道 | 同一头里的不同记忆分量可保留不同时间。 |
| 2026 · [Gated DeltaNet-2](reviews/attention-history/history.md#note-42) | 用独立的向量门控制键侧擦除和值侧写入 | 擦除多少旧信息、提交多少新内容可以分开调节。 |

另一条路线研究**遗忘速度**。RetNet 给不同头设定不同的固定衰减率，GLA 让输入决定各分量保留多久。Gated DeltaNet 把遗忘与按键纠错结合起来。2024 年的 DeltaNet 并行算法则用分块矩阵运算加速了 2021 年提出的有序更新。[遗忘门](reviews/attention-history/lineages.md#route-13) · [分块并行算法](reviews/attention-history/history.md#note-33)

<details>
<summary>展开推导 · 为什么能改对一笔订单，却可能影响另一笔？</summary>

令矩阵 $S$ 将键映射到值，$k$ 的长度为 1，步长为 $\beta$。省略外围投影，DeltaNet 的一次更新为

$$
S' = S + \beta (v-Sk)k^\top .
$$

用同一个键读回，得到 $S'k=(1-\beta)Sk+\beta v$。当 $\beta=1$ 时，读数恰好变成新地址。换成另一订单的键 $u$，它的读数变化为

$$
S'u-Su=\beta (v-Sk)(k^\top u).
$$

两个键正交时，另一笔订单的读数保持原值。两个键方向接近时，同一次更新也会影响另一笔。这个简化算例解释了为什么需要分别评测**反复改写同一条关联**和**同时记住许多关联**。[完整门控更新式与特例](reviews/attention-history/lineages.md#route-12) · [容量与干扰实验](reviews/causal-attention/evidence.md)

</details>

<a name="models"></a>

## 2024–2026 年，几条路线怎样汇合？

**局部和全局各记什么？** Based 在近处用滑窗保留细节，用线性状态汇总整个前缀。另一支研究从状态空间模型出发，Mamba-2 说明了特定递推结构与一种带结构化掩码的注意力之间的数学联系。Jamba 则把 Mamba 层和 Transformer 层放进同一个模型。[状态空间对偶](reviews/attention-history/lineages.md#route-16) · [混合骨干](reviews/attention-history/lineages.md#route-17)

**哪些层回看完整历史？** Kimi Linear 的主体按 3 层 KDA 配 1 层全局 MLA 排列，发布的 48B-A3B Instruct 共 20 层 KDA、7 层全注意力，最后一次全局读取在第 27 层。Qwen3.5-0.8B 则安排了 18 层 Gated DeltaNet 和 6 层全注意力。保留全局层的模型仍有随长度增长的 KV 缓存和二次预填充项。[Kimi Linear](reviews/attention-history/history.md#note-39) · [逐层配置核对](reviews/causal-attention/models.md)

**每次回看时，能读到多细的记录？** DeepSeek-V2 用 MLA 减少每个位置的字节数。V3.2 的 DSA 再决定当前查询精读哪些位置。V4 把近处原始 token 放在滑窗里，远处走两种路径，CSA 先压缩再挑选，HCA 以更高的压缩率合并历史，再读遍压缩条目。三代分别改变了每条记录的宽度、每次读取的数量和记录本身的粒度。[V2](reviews/attention-history/history.md#note-26) · [V3.2](reviews/attention-history/history.md#note-40) · [V4](reviews/attention-history/history.md#note-41)

**全局层隔多远放一次？** Kimi Linear 的作者在 16 层、16 头、同等计算预算下做了对照实验。

| KDA 与 MLA 的层数比 | 0∶1 | 1∶1 | 3∶1 | 7∶1 | 15∶1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 验证集困惑度（越低越好） | 5.77 | 5.66 | **5.65** | 5.70 | 5.82 |

随着全局层减少，困惑度先降后升。1∶1 与 3∶1 只差 0.01。要判断这点差异能否稳定复现，还需要多次训练的波动范围。[论文表 1](https://arxiv.org/pdf/2510.26692v2#page=8) · [消融与证据边界](reviews/causal-attention/evidence.md)

<a name="frontiers"></a>

## 2026 年主会在追问什么？

从 ICLR、ICML、NeurIPS、ACL、CVPR 的 29 篇代表作中，可以看到几个更具体的问题。稀疏检索开始核算漏选的代价，线性记忆细化到每次擦写，混合架构把选择从层推进到单个 token。[2026 年主会专题](reviews/attention-history/venues-2026.md)

| 研究方向 | 从已有方法延伸出的具体问题 | 代表工作 |
| --- | --- | --- |
| [稀疏检索](reviews/attention-history/venues-2026.md#sparse) | 选完 top-k 后，怎样估计遗漏的概率质量，哪些头值得补算？ | vAttention、CVSA |
| [KV 缓存](reviews/attention-history/venues-2026.md#cache) | 同一字节预算下，怎样决定哪些位置保留高精度，哪些位置可以驱逐？ | CapKV、KV 输出失真最小化 |
| [记忆容量与更新](reviews/attention-history/venues-2026.md#memory) | 关联太多时，增加多级状态、调整纠错步长、分开擦写各能解决什么？ | Log-Linear Attention、Preconditioned DeltaNet、GDN-2 |
| [混合架构](reviews/attention-history/venues-2026.md#hybrid) | 除了按层混合，能否在同一层决定哪些 token 保留给 softmax 精读？ | NAtS-L、STILL、NHA |
| [长度外推](reviews/attention-history/venues-2026.md#length) | 位置范围扩展后，如何防止大量无关位置分走注意力？ | ASEntmax、Tree RoPE |
| [注意力汇聚与门控](reviews/attention-history/venues-2026.md#sinks) | 某些 token 为何总获得高权重？输出门怎样改变激活和梯度分布？ | Attention Attractors、Attention Sinks as Spectral Spikes |
| [算子与数值稳定性](reviews/attention-history/venues-2026.md#systems) | 理论上少算的部分能省下多少实际时间？低精度分块更新的误差如何控制？ | FlexLA、TileSparse、三角矩阵求逆 |
| [视频生成](reviews/attention-history/venues-2026.md#video) | 相邻帧里，重复的查询和键值能否一起减少，训练时怎样计算梯度？ | AdaCluster、BSA |

<details>
<summary>展开图解 · 沿九条技术路线回看近期热点的来源</summary>

![注意力热点的历史路线，按稀疏检索、缓存压缩、记忆写入、混合骨干等问题排列](reviews/attention-history/figures/hotspots.svg)

[打开原图](reviews/attention-history/figures/hotspots.svg)

</details>

<a name="library"></a>

## 论文与专题

两份专题索引分别收录 151 篇和 76 篇，其中 37 篇重合。合并后有 190 篇，再补入 25 篇原始工作。每篇在总表中占一行，题名链接指向原文或已核对的出版页，右栏可以跳到对应笔记。[统一索引](papers/README.md) · [补充路线](reviews/attention-history/extensions.md)

| 顺着一个问题读 | 从早期工作到近期研究 |
| --- | --- |
| 怎样学会修改一条记忆 | [1992 年快权重](papers/README.md#schmidhuber1992) ⇢ [Delta 写入](papers/README.md#ax2102-11174) → [Gated DeltaNet](papers/README.md#ax2412-06464) → [KDA](papers/README.md#ax2510-26692) → [擦写解耦](papers/README.md#ax2605-22791) |
| 多层解码时，哪些东西可以共用 | [按头共享](papers/README.md#cache) ⇢ [跨层共享 KV](reviews/attention-history/extensions.md#sharing) ⇢ [复用位置或索引表示](papers/README.md#sharing) |
| 如何判断一个头对答案的作用 | [替代分布与删除干预](reviews/attention-history/extensions.md#explain) ⇢ [头剪枝与归纳头](reviews/attention-history/extensions.md#heads) ⇢ [混合层中的查询干预](papers/README.md#ax2611-01909) |
| 长度翻倍后，答案还找得到吗 | [证据位置](papers/README.md#ax2307-03172) ⇢ [复制与检索](papers/README.md#eval) ⇢ [双语长文理解](reviews/attention-history/extensions.md#eval) |

| 想查什么 | 入口 |
| --- | --- |
| 一篇论文何时提出，原文在哪里 | [发展史专题](reviews/attention-history/README.md) · [151 项论文与技术报告](reviews/attention-history/papers.md) · [46 篇精读](reviews/attention-history/history.md) |
| 自回归模型如何存、查、改写历史 | [因果注意力综述](reviews/causal-attention/README.md) · [按路线查论文](reviews/causal-attention/papers.md) · [检索与取样](reviews/causal-attention/method.md) |
| 哪些结论有实验和代码支持 | [关键对照实验](reviews/causal-attention/evidence.md) · [公开模型配置](reviews/causal-attention/models.md) · [待验证问题](reviews/causal-attention/questions.md) |

发展图保留 2026 年 11 月的资料快照。论文索引、会议专题和模型配置核对至 2026 年 12 月 14 日。各专题保留各自的阅读版本。总表按作品去重，首发年与会议年分列。

## 协作

新增内容可放入 `reviews/<topic>/`，在对应专题的 README 添加链接。新专题在上表登记一行，新增论文可按贡献指南同步到总表。[贡献指南](CONTRIBUTING.md)
