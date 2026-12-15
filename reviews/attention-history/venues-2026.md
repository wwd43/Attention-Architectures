# 2026 年五场主会的 Attention 研究

[全仓论文总表](../../papers/README.md) · [专题首页](README.md) · [发展史](history.md) · [架构谱系](lineages.md) · **2026 年主会** · [论文索引](papers.md)

按会议届次选取 29 篇主会论文，按八个研究问题归纳会议摘要。11 篇在 2025 年首次提交 arXiv，12 篇在 2026 年首次提交，6 篇按会议月份索引。每篇题名链接指向会议记录，已核对的预印本另列首次提交月。题录核对至 2026 年 12 月 15 日。[按时间读各分支](../../README.md#contents)

[稀疏检索与误差控制](#sparse) · [KV 缓存与精度分配](#cache) · [线性注意力的记忆容量与写入规则](#memory) · [混合架构怎样选择精读位置](#hybrid) · [长度外推与证据定位](#length) · [注意力汇聚与门控](#sinks) · [算子实现与数值稳定性](#systems) · [视频扩散的时空稀疏性](#video)

<a name="sparse"></a>

## 稀疏检索与误差控制

选得快和选得准需要不同的证据。固定读取预算后，还应检查候选打分成本、遗漏概率质量及补算延迟。 [对应发展路线](lineages.md#route-07)

<a name="paper-61048"></a>

**ICML · [Scout Before You Attend: Sketch-and-Walk Sparse Attention for Efficient LLM Inference](https://icml.cc/virtual/2026/poster/61048)** · [OpenReview](https://openreview.net/forum?id=uCLVPafHqd) · [arXiv 首版 2026-02](https://arxiv.org/abs/2602.07397)

Sketch & Walk 用低成本投影近似注意力分数，再沿层间路径汇总影响，筛选预填充与解码所需的块。

<a name="paper-10006397"></a>

**ICLR · [vAttention: Verified Sparse Attention via Sampling](https://iclr.cc/virtual/2026/poster/10006397)** · [OpenReview](https://openreview.net/forum?id=zzTDulLys0) · [arXiv 首版 2025-10](https://arxiv.org/abs/2510.05688)

vAttention 把 top-k 与随机采样结合。少数位置占绝大部分权重时优先保留高分项，权重较平坦时采样更有用。概率保证针对近似误差。

<a name="paper-155083"></a>

**NeurIPS · [Coverage-Verified Sparse Attention: Closed-Loop Quality Control for Long-Context LLM Decoding](https://neurips.cc/virtual/2026/poster/155083)** · [OpenReview](https://openreview.net/forum?id=8Z6u3YSO1c) · [arXiv 首版 2026-11](https://arxiv.org/abs/2611.10634)

CVSA 依据已选位置覆盖的 softmax 概率质量决定是否接受当前结果，覆盖不足的头再执行修正。

<a name="paper-acl46"></a>

**ACL · [RoBSA: RoPE-based Blockwise Sparse Multi-head Latent Attention](https://aclanthology.org/2026.acl-long.46/)**

RoBSA 针对 MLA 解码，利用解耦的 RoPE 分量逐块筛选候选。移植到普通多头注意力时需重新检查位置分量的可分离性。

<a name="cache"></a>

## KV 缓存与精度分配

缓存预算有三种用法。可以少留位置、为不同位置分配不同精度，也可以只压缩等待复用的缓存。每步都参与解码的 KV 和闲置前缀要分开测。 [对应发展路线](lineages.md#route-29)

<a name="paper-66558"></a>

**ICML · [Rethinking KV Cache Eviction via a Unified Information-Theoretic Objective](https://icml.cc/virtual/2026/poster/66558)** · [OpenReview](https://openreview.net/forum?id=2fPbFUJ87k) · [arXiv 首版 2026-04](https://arxiv.org/abs/2604.25975)

CapKV 在注意力的线性高斯近似下推导保留子集的信息容量目标，再用统计杠杆分数近似选择要留下的 KV。

<a name="paper-153808"></a>

**NeurIPS · [KV Cache Compression via Attention Output Distortion Minimization](https://neurips.cc/virtual/2026/poster/153808)** · [OpenReview](https://openreview.net/forum?id=IZ1HIOsJHX)

以注意力输出失真作为目标，对每个 token 分配位宽。分配 0 bit 表示驱逐，从而把驱逐和量化放进同一预算。

<a name="paper-10008708"></a>

**ICLR · [KV Cache Transform Coding for Compact Storage in LLM Inference](https://iclr.cc/virtual/2026/poster/10008708)** · [OpenReview](https://openreview.net/forum?id=aNVKROYpLB) · [arXiv 首版 2025-11](https://arxiv.org/abs/2511.01815)

KVTC 对可复用的缓存依次做 PCA 去相关、自适应量化和熵编码。需要连同恢复缓存的时间衡量复用收益。

<a name="memory"></a>

## 线性注意力的记忆容量与写入规则

同一 key 被重复修改时，先看旧值怎样擦除。大量不同 key 竞争状态时，再看状态容量。模型宽度相同仍可能拥有不同的记忆字节数。 [对应发展路线](lineages.md#route-12)

<a name="paper-10011646"></a>

**ICLR · [MoM: Linear Sequence Modeling with Mixture-of-Memories](https://iclr.cc/virtual/2026/poster/10011646)** · [OpenReview](https://openreview.net/forum?id=3PdOq8Rgue) · [arXiv 首版 2025-02](https://arxiv.org/abs/2502.13685)

MoM 让路由网络把词元分配到多份独立的记忆中。比较固定单状态与多状态时，既要算每步更新了多少状态，也要算所有状态合计占用多少字节。[2025 年首发稿与精读](history.md#note-37)

<a name="paper-10010352"></a>

**ICLR · [Mamba-3: Improved Sequence Modeling using State Space Principles](https://iclr.cc/virtual/2026/poster/10010352)** · [OpenReview](https://openreview.net/forum?id=HwCvaJOiCj) · [arXiv 首版 2026-03](https://arxiv.org/abs/2603.15569)

Mamba-3 从状态空间模型出发，结合离散化改进、复数状态和多输入多输出递推，研究状态跟踪与推理效率。它为线性注意力提供了另一类递推基线。比较时可以固定状态字节数，分别测跟踪和精确查找。[状态空间模型与注意力的联系](lineages.md#route-16)

<a name="paper-10007581"></a>

**ICLR · [Log-Linear Attention](https://iclr.cc/virtual/2026/poster/10007581)** · [OpenReview](https://openreview.net/forum?id=mOJgZWkXKW) · [arXiv 首版 2025-06](https://arxiv.org/abs/2506.04761)

Log-Linear Attention 用对数增长的多级状态保存历史，并给出可并行的计算形式。论文将其应用到 Mamba-2 和 Gated DeltaNet。[首发稿及版本](https://arxiv.org/abs/2506.04761)

<a name="paper-63733"></a>

**ICML · [Preconditioned DeltaNet: Curvature-aware Sequence Modeling for Linear Recurrences](https://icml.cc/virtual/2026/poster/63733)** · [OpenReview](https://openreview.net/forum?id=UC6YiTOeKb) · [arXiv 首版 2026-04](https://arxiv.org/abs/2604.21100)

Preconditioned DeltaNet 把记忆更新看作在线最小二乘，引入对角预条件信息，使 DeltaNet、GDN 和 KDA 的更新利用目标函数的曲率。

<a name="paper-148191"></a>

**NeurIPS · [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://neurips.cc/virtual/2026/poster/148191)** · [arXiv 首版 2026-05](https://arxiv.org/abs/2605.22791)

Gated DeltaNet-2 让 key 侧擦除与 value 侧写入由不同的向量门控制。把两门约束为同一标量就能恢复 KDA 的状态更新。[原论文精读](history.md#note-42)

<a name="paper-65832"></a>

**ICML · [Kalman Linear Attention: Parallel Bayesian Filtering For Efficient Language Modeling and State Tracking](https://icml.cc/virtual/2026/poster/65832)** · [OpenReview](https://openreview.net/forum?id=9h7sSJe4jN) · [arXiv 首版 2026-02](https://arxiv.org/abs/2602.10743)

Kalman Linear Attention 在信息形式下重写贝叶斯滤波，用关联扫描并行传播状态和不确定性。

<a name="paper-154073"></a>

**NeurIPS · [Exact Flow Linear Attention: Exact Solution from Continuous-Time Dynamics](https://neurips.cc/virtual/2026/poster/154073)** · [OpenReview](https://openreview.net/forum?id=GOjRwLmiSD) · [arXiv 首版 2025-12](https://arxiv.org/abs/2512.12602)

Exact Flow Linear Attention 从连续时间动力学推导 delta 更新的积分形式，研究单步离散化如何影响写入。

<a name="hybrid"></a>

## 混合架构怎样选择精读位置

模型可以按层选择线性算子，也可以在同一层内分别对待不同 token。对照实验要同时记录保留下来的精确 KV 数和线性状态大小。 [对应发展路线](lineages.md#route-17)

<a name="paper-10009449"></a>

**ICLR · [Distilling to Hybrid Attention Models via KL-Guided Layer Selection](https://iclr.cc/virtual/2026/poster/10009449)** · [OpenReview](https://openreview.net/forum?id=RzbsHcFqIf) · [arXiv 首版 2025-12](https://arxiv.org/abs/2512.20569)

从预训练 softmax 模型出发，用少量训练估计每层重要性，再选择要蒸馏成线性注意力的层。

<a name="paper-62207"></a>

**ICML · [Neural Attention Search Linear: Towards Adaptive Token-Level Hybrid Attention Models](https://icml.cc/virtual/2026/poster/62207)** · [OpenReview](https://openreview.net/forum?id=igB9562BZJ) · [arXiv 首版 2026-02](https://arxiv.org/abs/2602.03681)

NAtS-L 在同一层中学习哪些 token 保留给 softmax 读取，哪些交给 Gated DeltaNet 汇总。

<a name="paper-149260"></a>

**NeurIPS · [STILL: Selecting Tokens for Intra-Layer Hybrid Attention to Linearize LLMs](https://neurips.cc/virtual/2026/poster/149260)** · [OpenReview](https://openreview.net/forum?id=rgEJDjkYDK) · [arXiv 首版 2026-02](https://arxiv.org/abs/2602.02180)

STILL 从滑窗计算估计显著性，给高显著性 token 保留稀疏 softmax 路径，其余上下文走线性汇总。

<a name="paper-acl176"></a>

**ACL · [Native Hybrid Attention for Efficient Sequence Modeling](https://aclanthology.org/2026.acl-long.176/)** · [arXiv 首版 2025-10](https://arxiv.org/abs/2510.07019)

NHA 用线性递推更新长期 KV 槽，并将其与短期滑窗内的 token 放进同一次 softmax，查询可按头分配权重。

<a name="length"></a>

## 长度外推与证据定位

改变测试长度时，可以同时测每个位置的语言建模损失和多条证据检索。两类指标分别暴露分布变化与地址混淆。 [对应发展路线](lineages.md#route-23)

<a name="paper-10009641"></a>

**ICLR · [Long-Context Generalization with Sparse Attention](https://iclr.cc/virtual/2026/poster/10009641)** · [OpenReview](https://openreview.net/forum?id=PsB6Lynznk) · [arXiv 首版 2025-06](https://arxiv.org/abs/2506.16640)

ASEntmax 在稀疏归一化中学习温度，研究上下文增长时无关位置积累的概率质量。

<a name="paper-62833"></a>

**ICML · [Softplus Attention with Re-weighting Boosts Length Extrapolation in Large Language Models](https://icml.cc/virtual/2026/poster/62833)** · [OpenReview](https://openreview.net/forum?id=cmTjoiRyyr) · [arXiv 首版 2025-01](https://arxiv.org/abs/2501.13428)

用 Softplus、L1 归一化和动态缩放处理分数，再通过重加权突出高权重位置。

<a name="paper-155984"></a>

**NeurIPS · [Tree Rotary Positional Encoding for Extreme Length Extrapolation from Scratch](https://neurips.cc/virtual/2026/poster/155984)** · [OpenReview](https://openreview.net/forum?id=1NNDe1C284)

Tree Rotary Positional Encoding 把绝对位置分解成多尺度分量，配套偏移训练。原文分别报告长序列困惑度和密钥检索。

<a name="sinks"></a>

## 注意力汇聚与门控

部分 token 在许多查询上持续获得高权重。解释这种现象需要同时观察前向特征、注意力列和训练梯度。 [对应发展路线](lineages.md#route-21)

<a name="paper-acl51"></a>

**ACL · [Exploring Attention Attractors in Large Language Models](https://aclanthology.org/2026.acl-long.51/)**

分析高权重 token 在不同层中的分布，考察它们汇聚前文信息的作用及其与特定激活维度的关系。

<a name="paper-153587"></a>

**NeurIPS · [Attention Sinks as Spectral Spikes: A Mechanism Analysis of Gated Attention](https://neurips.cc/virtual/2026/poster/153587)** · [arXiv 首版 2026-11](https://arxiv.org/abs/2611.20403)

把注意力汇聚对应到协方差谱中的突出模态，分析在缩放点积注意力之后加门怎样影响前向表示及反向梯度集中。

<a name="systems"></a>

## 算子实现与数值稳定性

同一稀疏比例可以产生不同访存和计算成本。比较时要列明掩码、精度、芯片、上下文长度和测量范围。 [对应发展路线](lineages.md#route-18)

<a name="paper-10009893"></a>

**ICLR · [FlexLinearAttention: Compiling a Unified Abstraction into Scalable Kernels for Linear Attention](https://iclr.cc/virtual/2026/poster/10009893)** · [OpenReview](https://openreview.net/forum?id=N4jJQvQSiN)

FlexLA 将线性注意力拆成块内计算、块间状态传播和输出合并，自动生成融合计算与通信的内核。

<a name="paper-61955"></a>

**ICML · [TileSparse: Arithmetic-Intensity-Aware Sparse Attention for Compute-Bound LLM Decoding](https://icml.cc/virtual/2026/poster/61955)** · [OpenReview](https://openreview.net/forum?id=lK2AzLDJal)

TileSparse 将查询头与 key 一起纳入稀疏选择，按真实计算块预算优化受计算限制的解码。

<a name="paper-150772"></a>

**NeurIPS · [Fast and Stable Triangular Inversion for Delta-Rule Linear Transformers](https://neurips.cc/virtual/2026/poster/150772)** · [arXiv 首版 2026-05](https://arxiv.org/abs/2605.21325)

分析 delta 规则分块训练中的三角矩阵求逆，对比直接法和迭代法的数值稳定性及低精度硬件表现。

<a name="paper-10009074"></a>

**ICLR · [Long-Context Attention Benchmark: From Kernel Efficiency to Distributed Context Parallelism](https://iclr.cc/virtual/2026/poster/10009074)** · [OpenReview](https://openreview.net/forum?id=W7sVYFJAEp) · [arXiv 首版 2025-10](https://arxiv.org/abs/2510.17896)

统一比较注意力内核与跨设备上下文并行策略，展示掩码、序列长度和设备规模如何影响结果。

<a name="video"></a>

## 视频扩散的时空稀疏性

相邻帧中既有重复查询，也有重复 KV。训练时稀疏化还需要考虑梯度，推理时聚类则要计入额外调度成本。 [对应发展路线](lineages.md#route-36)

<a name="paper-cvpr"></a>

**CVPR · [AdaCluster: Adaptive Query-Key Clustering for Sparse Attention in Video Generation](https://openaccess.thecvf.com/content/CVPR2026/html/Tan_AdaCluster_Adaptive_Query-Key_Clustering_for_Sparse_Attention_in_Video_Generation_CVPR_2026_paper.html)** · [arXiv 首版 2026-04](https://arxiv.org/abs/2604.18348)

AdaCluster 在推理时分别按角度和欧氏距离聚类查询与键，适应不同层的 token 分布。

<a name="paper-154292"></a>

**NeurIPS · [Bidirectional Sparse Attention for Faster Video Diffusion Training](https://neurips.cc/virtual/2026/poster/154292)** · [arXiv 首版 2025-09](https://arxiv.org/abs/2509.01085)

BSA 同时跳过局部冗余查询、选取相关 KV 块，然后补齐输出位置，并配套前向和反向内核。
