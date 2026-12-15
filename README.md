# Attention-Architectures · 注意力架构发展史

**[研究方向](#contents)**　·　[发展树](#tree)　·　[早期编年](#early)　·　[五个模型系列](#models)　·　[主会热点与开放问题](#frontiers)　·　[论文总索引](#library)　·　[来源统计与引用](#sources)

一笔订单，周一的收货地址是杭州，周三改成了苏州。问“现在寄到哪里”，只要记住更新后的地址。问“周一填的是什么”，就得找回修改前的记录。这两个问题分别考验模型**更新当前状态**和**检索历史原文**的能力。

<a name="contents"></a>

本页收录 **215 篇论文与技术报告**。1992–2022 年的 81 篇按年代讲述，2023–2026 年的 134 篇按研究问题分为 10 个方向。每个分支按年月展开。**160 篇（74.4%）有会议或期刊出处**。[查看逐年来源统计](#sources)

| 研究方向 | 篇数 | 细分分支 |
| --- | ---: | --- |
| **[注意力计算机制](#mechanism)** | 7 | [打分函数与多头交互](#scores) · [分数门与输出门](#gating) · [稀疏归一化与长度外推](#normalization) |
| **[稀疏注意力](#sparse)** | 28 | [窗口、膨胀连接与逐头跨度](#patterns) · [已有模型的动态筛选](#dynamic) · [原生稀疏与可训练路由](#native) · [压缩记录、树检索与原词锚点](#hierarchy) · [跨层与跨查询索引复用](#routing) · [采样估计、漏选诊断与补算](#verification) |
| **[线性注意力与关联记忆](#linear)** | 20 | [核特征与局部模式](#kernel) · [固定衰减与输入相关遗忘](#decay) · [Delta Rule、门控纠错与单步表达能力](#delta-rule) · [更新步长、曲率与不确定性](#step) · [槽位、多份记忆与状态压缩](#slots) · [对数增长的分层记忆](#loglinear) |
| **[状态空间模型与递推架构](#ssm)** | 6 | [选择性状态空间与结构化对偶](#mamba) · [RWKV 的时间混合与矩阵状态](#rwkv) |
| **[KV Cache 共享与压缩](#cache)** | 16 | [按头共享、潜变量与张量分解](#representation) · [跨层共享 KV](#kv-layers) · [位置驱逐与被删内容的补偿](#eviction) · [量化、闲置缓存与按位置分配位宽](#precision) |
| **[混合注意力与架构搜索](#hybrid)** | 14 | [按层混合、局部窗口与前馈专家](#mix-layers) · [模型转换与自适应选层](#search) · [层内融合与逐词路由](#mix-tokens) · [沿网络深度读取](#depth) |
| **[位置编码与长上下文](#context)** | 14 | [RoPE 插值、分频缩放与多尺度位置](#position) · [跨段压缩、在线学习与历史块检索](#long-memory) · [证据位置、字面匹配与全文理解](#evaluation) |
| **[注意力算子、并行与推理系统](#systems)** | 13 | [精确注意力与 GPU 流水线](#flash) · [精度、可编程掩码与稀疏内核](#kernels) · [递推分块、内核生成与数值稳定性](#parallel) · [分页缓存、上下文并行与多设备测量](#serving) |
| **[理论容量、机制解释与因果干预](#theory)** | 12 | [头的分工、注意力汇聚与表示分析](#attractors) · [关联回忆、理论容量与训练信号](#capacity) · [混合模型中的答案存储、寻址与输出控制](#interventions) |
| **[视觉、多模态与视频生成](#multimodal)** | 4 | [从视觉查询到图文联合注意力](#vision-language) · [视频扩散的时空稀疏性](#video) |

[早期基础](#early)　·　[2023 年 · 19 篇](#y2023)　·　[2024 年 · 36 篇](#y2024)　·　[2025 年 · 27 篇](#y2025)　·　[2026 年 · 52 篇](#y2026)　·　[五条跨年路线](#bridges)

点击论文名可查完整题录，点击下方的刊会名或 arXiv 编号可读对应版本。年表默认按 arXiv 首次提交月排序，若会议更早或仅有出版记录，按标注的「会」「刊」「报告」月份排列。同月并列。以 [Titans](#ax2501-00663) 为例，预印本在 2024 年 12 月提交，会议版收录于 NeurIPS 2025。

<a name="tree"></a>

### 注意力架构发展树

**翻译长句时，怎样找回源词？** 早期的循环编码器–解码器把整句压进固定向量，句子越长，越难保留所有细节。2014 年，Bahdanau 等让解码器每翻译一个词都能回看源句。2017 年，Transformer 又让同一序列里的位置直接交换信息，注意力由连接编码器与解码器的接口，变成了主干中的序列运算。[对齐与自注意力](#origins) · [Transformer](#transformer)

**每次都回看全文，代价有多大？** 2019 年的 Sparse Transformer 减少位置之间的连接，MQA 减少每个位置的键值缓存。2020 年的 Linear Transformer 把前缀累积成固定状态。2022 年的 FlashAttention 保留全部可见位置对，通过减少显存往返加速。[四种成本](#long-context)

**压缩历史时，哪些细节值得留下？** 2023 年的长文实验发现，模型即使读得下全文，也可能漏掉中间的证据。2024–2025 年，Based、Jamba 和 Kimi Linear 以不同方式组合压缩状态与逐位置读取。2026 年的研究进一步通过替换缓存、干预查询，检验答案存在哪里、哪个环节负责找到它。[有效长度](#evaluation) · [模型组合](#models) · [缓存与查询干预](#interventions)

**→** 表示后者明确采用或扩展前者的机制，**⇢** 串起同一问题在不同时期的解法，**∥** 表示并列方案，**+** 表示组合。年份按正文收录时间。各条路线可以在同一个模型中汇合。

```text
注意力怎样读取和保留信息？
├─ 从对齐到主干
│  ├─ 跨序列读取   Graves（2013）⇢ Bahdanau（2014）→ Luong（2015）⇢ Transformer 交叉注意力
│  ├─ 序列内交互   LSTMN（2016）⇢ Transformer 多头自注意力（2017）
│  └─ 语言模型     Transformer → GPT（因果）∥ BERT（双向）∥ T5（编码器与解码器）
├─ 匹配权重怎样形成？
│  ├─ 打分与读出   Talking-Heads（2020）⇢ Differential Transformer（2024）⇢ Multi-Token Attention（2025）
│  ├─ 归一化       sparsemax（2016）→ entmax（2019）→ ASEntmax（2025）
│  └─ 门控位置     FoX（归一化前）∥ Gated Attention（读出后），均为 2025 年
├─ 逐位置读取时，哪些位置值得计算？
│  ├─ 固定连接     Sparse Transformer（2019）⇢ Longformer ∥ BigBird（2020）
│  ├─ 按内容筛选   Reformer（2020）⇢ Landmark（2023）⇢ NSA ∥ MoBA ∥ DSA（2025）
│  ├─ 压缩再读取   Linformer（2020，序列投影）⇢ DeepSeek-V4（2026，CSA ∥ HCA）
│  ├─ 复用筛选     DSA → IndexCache（2026，复用下标）
│  └─ 检查漏选     vAttention（采样估计）∥ CVSA（检查覆盖率并补算）
├─ 怎样减少键值缓存和重复索引？
│  ├─ 按头共享     MHA（2017）→ MQA（2019）→ GQA（2023）
│  ├─ 压缩表示     MLA（2024，联合压缩 KV）∥ TPA（2025，张量分解）
│  ├─ 保留与量化   H₂O（2023，驱逐）∥ KIVI（2024，量化）⇢ 联合分配位宽（2026）
│  ├─ 跨层共享     YOCO（2024，共用 KV）→ You Only Index Once（2026，再共用路由）
│  └─ 压缩索引     MLA 的潜表示思路 → LatentIndex（2026，各层独立打分）
├─ 怎样把前缀写成可更新的状态？
│  ├─ 写入规则     快权重（1992）⇢ Linear Transformer（2020）→ DeltaNet（2021）
│  ├─ 遗忘速度     RetNet（固定多尺度）∥ GLA（输入相关逐维衰减），均为 2023 年
│  ├─ 状态空间     S4（2021）⇢ Mamba（2023）→ Mamba-2（2024）→ Mamba-3（2026）
│  ├─ 两路汇合     Mamba-2 式衰减 + DeltaNet 纠错 → Gated DeltaNet（GDN，2024）→ KDA（2025）
│  ├─ 擦写与表达   KDA → GDN-2（分开擦写）∥ Complex KDA（扩展旋转能力）
│  ├─ 多份记忆     GLA 或 Gated DeltaNet + 内容路由 → MoM（2025）
│  └─ 多级记忆     Log-Linear Attention（2025）→ Bilateral Log-Linear（2026）
├─ 同时保留状态和原始位置
│  ├─ 局部读取     线性状态 + 滑窗 → Based（2024）
│  ├─ 按层混合     Mamba + 注意力 → Jamba（2024）
│  │               KDA + MLA → Kimi Linear（2025）
│  └─ 层内混合     NAtS-L ∥ STILL（按词路由）∥ NHA（槽位与原词一起归一化）
├─ 怎样降低执行开销
│  ├─ 片上分块     Online Softmax（2018）⇢ 分块自注意力（2021）⇢ FlashAttention 1 → 2 → 3 → 4
│  └─ 分布与服务   Ring Attention（分布式传块）∥ PagedAttention（缓存分页）
├─ 位置与评测
│  ├─ 扩展已有模型 RoPE（2021）→ 位置插值（2023）⇢ YaRN ∥ LongRoPE
│  ├─ 从头训练     ALiBi（2021，距离偏置）∥ Tree RoPE（2026，多尺度旋转）
│  └─ 有效长度     Lost in the Middle ⇢ RULER ⇢ NoLiMa ⇢ LongBench Pro
├─ 怎样验证信息存在哪里？
│  ├─ 容量与读出   Zoology（2023）⇢ Repeat After Me（2024）⇢ Eliciting Recall（2026）
│  └─ 因果干预     拆分缓存 ∥ 交换状态 ∥ 分别干预查询和键（2026）
└─ 换一种输入，谁在查询谁？
   ├─ 图像块交互   ViT → Swin Transformer ∥ TimeSformer
   ├─ 对象查询     DETR → Deformable DETR
   ├─ 图文接口     Show, Attend and Tell ⇢ Flamingo ∥ BLIP-2
   ├─ 扩散去噪     ViT → DiT ⇢ MMDiT
   ├─ 图邻居排序   GAT → GATv2
   └─ 流式对齐     单调对齐 → MoChA
```

[按键改写的五步演进](#delta) · [跨层共享与路由](#sharing) · [2026 年八个热点的来路](#frontiers)

[逐年发展图](reviews/attention-history/figures/timeline.svg) · [架构树原图](reviews/attention-history/figures/tree.svg) · [39 个架构与算法专题](reviews/attention-history/lineages.md)

<a name="early"></a>

## 第一部分　早期研究（1992–2022 年，81 篇）

| 年代 | 篇数 | 这一阶段解决了什么问题 |
| --- | ---: | --- |
| [1992–2016](#origins) | 14 | 快权重、视觉注视与翻译对齐如何实现按内容读写？ |
| [2017–2018](#transformer) | 14 | 自注意力怎样成为主干，又怎样用于编码和生成？ |
| [2019](#y2019) | 13 | 哪些连接和头可以减少？高权重能解释预测吗？ |
| [2020](#y2020) | 15 | 稀疏连接、低秩投影和核方法分别节省哪一步？ |
| [2021](#y2021) | 17 | 怎样表示相对位置、改写关联、跨段读取？ |
| [2022](#y2022) | 8 | 保留精确打分时，如何减少显存读写？ |

<a name="origins"></a>

### 1992–2016 年 · 从存储关联到动态对齐

1992 年的快权重让网络学习怎样改写一组权重，后来可用它解释线性注意力怎样存储关联。另一条路线从对齐出发。Graves 用移动窗口决定笔迹写到哪个字符，Bahdanau 用当前内容重新匹配源词，Luong 比较全局和局部读取。2016 年的 LSTMN 在一句话内部回看先前的隐状态，查询与被查询的内容来自同一序列。[跨序列对齐](reviews/attention-history/lineages.md#route-01) · [早期自注意力](reviews/attention-history/lineages.md#route-02)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 1992-01 · 刊 | <a name="schmidhuber1992"></a>[快权重记忆](papers/README.md#schmidhuber1992)<br>[Neural Computation 1992](https://doi.org/10.1162/neco.1992.4.1.131) | 让慢速网络学习怎样改写另一组快速变化的连接权重，把短期记忆放进权重矩阵。 |
| 2013-08 | <a name="ax1308-0850"></a>[Graves 手写生成](papers/README.md#ax1308-0850)<br>[arXiv 1308.0850](https://arxiv.org/abs/1308.0850) | 用可微的高斯混合窗口沿文本向前移动，让笔迹生成速度与字符位置自动对齐。 |
| 2014-06 | <a name="ax1406-6247"></a>[RAM](papers/README.md#ax1406-6247)<br>[NeurIPS 2014](https://proceedings.neurips.cc/paper_files/paper/2014/hash/3e456b31302cf8210edd4029292a40ad-Abstract.html) · [arXiv 1406.6247](https://arxiv.org/abs/1406.6247) | 用循环网络决定下一次看哪里，以强化学习训练离散的注视动作，逐步识别图像。 |
| 2014-09 | <a name="ax1409-0473"></a>[Bahdanau 加性注意力](papers/README.md#ax1409-0473)<br>[ICLR 2015](https://www.iclr.cc/archive/www/doku.php%3Fid=iclr2015:main.html#conference_oral_presentations) · [arXiv 1409.0473](https://arxiv.org/abs/1409.0473) | 每生成一个译词，都用解码状态给源词打分并加权求和，让长句能按需回读。 |
| 2014-10 | <a name="ax1410-5401"></a>[Neural Turing Machine](papers/README.md#ax1410-5401)<br>[arXiv 1410.5401](https://arxiv.org/abs/1410.5401) | 将控制器与外部存储矩阵分开，按内容和位置寻址，学习读取、擦除和写入。 |
| 2015-02 | <a name="ax1502-03044"></a>[Show, Attend and Tell](papers/README.md#ax1502-03044)<br>[ICML 2015](https://proceedings.mlr.press/v37/xuc15.html) · [arXiv 1502.03044](https://arxiv.org/abs/1502.03044) | 生成图像描述时逐词选择视觉区域，对比连续加权的软注意力与采样区域的硬注意力。 |
| 2015-03 | <a name="ax1503-08895"></a>[End-to-End Memory Networks](papers/README.md#ax1503-08895)<br>[NeurIPS 2015](https://proceedings.neurips.cc/paper_files/paper/2015/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html) · [arXiv 1503.08895](https://arxiv.org/abs/1503.08895) | 把支持事实存入记忆，多轮执行查询、加权读取和更新，使后一次检索利用前一次的结果。 |
| 2015-06 | <a name="ax1506-03340"></a>[Attentive Reader](papers/README.md#ax1506-03340)<br>[NeurIPS 2015](https://proceedings.neurips.cc/paper_files/paper/2015/hash/afdec7005cc9f14302cd0474fd0f3c96-Abstract.html) · [arXiv 1506.03340](https://arxiv.org/abs/1506.03340) | 用问题表示给文章各位置打分，汇总与答案有关的段落信息，完成篇章填空。 |
| 2015-08 | <a name="ax1508-04025"></a>[Luong 注意力](papers/README.md#ax1508-04025)<br>[EMNLP 2015](https://aclanthology.org/D15-1166/) · [arXiv 1508.04025](https://arxiv.org/abs/1508.04025) | 比较点积、双线性等打分函数，提出两类读取方式，分别覆盖整个源句和预测位置附近的窗口。 |
| 2016-01 | <a name="ax1601-06733"></a>[LSTMN](papers/README.md#ax1601-06733)<br>[EMNLP 2016](https://aclanthology.org/D16-1053/) · [arXiv 1601.06733](https://arxiv.org/abs/1601.06733) | 把先前的隐状态保存在记忆带上，当前词按内容回看同一句中的早期词，形成循环式自注意力。 |
| 2016-02 | <a name="ax1602-02068"></a>[Sparsemax](papers/README.md#ax1602-02068)<br>[ICML 2016](https://proceedings.mlr.press/v48/martins16.html) · [arXiv 1602.02068](https://arxiv.org/abs/1602.02068) | 把分数投影到概率单纯形，使部分位置的权重精确为零，并给出训练所需的梯度。 |
| 2016-06 | <a name="ax1606-01933"></a>[Decomposable Attention](papers/README.md#ax1606-01933)<br>[EMNLP 2016](https://aclanthology.org/D16-1244/) · [arXiv 1606.01933](https://arxiv.org/abs/1606.01933) | 把自然语言推断拆成跨句软对齐、局部比较和全句汇总，展示显式词间匹配的作用。 |
| 2016-10 | <a name="ax1610-06258"></a>[Fast Weights](papers/README.md#ax1610-06258)<br>[NeurIPS 2016](https://proceedings.neurips.cc/paper_files/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html) · [arXiv 1610.06258](https://arxiv.org/abs/1610.06258) | 累加并衰减近期隐状态的外积，使循环网络能凭当前内容找回相似的近期活动。 |
| 2016-11 | <a name="ax1611-01603"></a>[BiDAF](papers/README.md#ax1611-01603)<br>[ICLR 2017](https://www.iclr.cc/archive/www/doku.php%3Fid=iclr2017:conference_posters.html#monday_afternoon_april_24th_430pm_to_630pm) · [arXiv 1611.01603](https://arxiv.org/abs/1611.01603) | 从同一张相似度表计算段落到问题、问题到段落两路注意力，为每个段落词构造问题相关表示。 |

<a name="transformer"></a>

### 2017–2018 年 · 注意力成为网络主干

早期自注意力仍依附于循环网络。Transformer 用多头自注意力在位置之间传递信息，使训练时同一层的各个位置可以并行计算。每个头用查询 **Q** 与可见位置的键 **K** 匹配，再按权重汇总值 **V**。自注意力从同一序列生成三者，交叉注意力从另一组表示取 K 和 V。[Transformer 精读](reviews/attention-history/history.md#note-06)

这个区别解释了随后出现的三类语言模型。GPT 用因果掩码限制每个词只能看当前和过去的位置，BERT 用双向编码器利用左右语境，2019 年的 T5 则保留编码器和解码器，由交叉注意力连接输入与输出。[三类骨干](reviews/attention-history/lineages.md#route-03)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2017-03 | <a name="ax1703-03130"></a>[Self-Attentive Sentence Embedding](papers/README.md#ax1703-03130)<br>[ICLR 2017](https://www.iclr.cc/archive/www/doku.php%3Fid=iclr2017:conference_posters.html#tuesday_morning_april_25th_1030am_to_1230pm) · [arXiv 1703.03130](https://arxiv.org/abs/1703.03130) | 用多组可学习的权重把一句话汇聚成多个向量，以惩罚项鼓励各组关注不同内容。 |
| 2017-04 | <a name="ax1704-00784"></a>[Monotonic Attention](papers/README.md#ax1704-00784)<br>[ICML 2017](https://proceedings.mlr.press/v70/raffel17a.html) · [arXiv 1704.00784](https://arxiv.org/abs/1704.00784) | 训练时计算单调对齐的期望，在线解码时沿输入单向扫描，使模型能边接收边输出。 |
| 2017-06 | <a name="ax1706-03762"></a>[Transformer](papers/README.md#ax1706-03762)<br>[NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) · [arXiv 1706.03762](https://arxiv.org/abs/1706.03762) | 用多头缩放点积注意力（MHA）构成编码器和解码器，统一序列内部交互、因果生成和跨序列读取。 |
| 2017-09 | <a name="ax1709-01507"></a>[SE / SENet](papers/README.md#ax1709-01507)<br>[IEEE TPAMI 2020](https://doi.org/10.1109/TPAMI.2019.2913372) · [arXiv 1709.01507](https://arxiv.org/abs/1709.01507) | 先把各特征图汇聚成通道描述，再预测通道门值，按输入调整各通道的强弱。 |
| 2017-10 | <a name="ax1710-10903"></a>[GAT](papers/README.md#ax1710-10903)<br>[ICLR 2018](https://openreview.net/forum?id=rJXMpikCZ) · [arXiv 1710.10903](https://arxiv.org/abs/1710.10903) | 只在节点的邻域内计算和归一化权重，让图上的消息传递随相邻节点的特征变化。 |
| 2017-11 | <a name="ax1711-07971"></a>[Non-local Networks](papers/README.md#ax1711-07971)<br>[CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Non-Local_Neural_Networks_CVPR_2018_paper.html) · [arXiv 1711.07971](https://arxiv.org/abs/1711.07971) | 用全局位置间的相似度加权汇总特征，让图像或视频中相距很远的两点直接交互。 |
| 2017-12 | <a name="ax1712-05382"></a>[MoChA](papers/README.md#ax1712-05382)<br>[ICLR 2018](https://openreview.net/forum?id=Hko85plCW) · [arXiv 1712.05382](https://arxiv.org/abs/1712.05382) | 先单调确定读到哪里，再回看边界附近的一小块输入，在流式对齐中保留局部软选择。 |
| 2018-03 | <a name="ax1803-02155"></a>[Shaw 相对位置表示](papers/README.md#ax1803-02155)<br>[NAACL 2018](https://aclanthology.org/N18-2074/) · [arXiv 1803.02155](https://arxiv.org/abs/1803.02155) | 在键和值中加入可学习的相对距离表示，让同一对词的交互能随间距改变。 |
| 2018-05 | <a name="ax1805-02867"></a>[Online Softmax](papers/README.md#ax1805-02867)<br>[arXiv 1805.02867](https://arxiv.org/abs/1805.02867) | 一次扫描同步更新最大分数与指数和，合并不同分块时校正尺度，为分块 softmax 奠定基础。 |
| 2018-06 · 报告 | <a name="gpt2018"></a>[GPT](papers/README.md#gpt2018)<br>[OpenAI 2018 技术报告](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | 先用因果 Transformer 预测下一个词，再用监督数据微调，把同一套解码器迁移到多种理解任务。 |
| 2018-07 | <a name="ax1807-06521"></a>[CBAM](papers/README.md#ax1807-06521)<br>[ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.html) · [arXiv 1807.06521](https://arxiv.org/abs/1807.06521) | 依次估计通道权重和空间权重，让卷积特征同时选择哪些通道重要、哪些区域值得保留。 |
| 2018-10 | <a name="ax1810-00825"></a>[Set Transformer](papers/README.md#ax1810-00825)<br>[ICML 2019](https://proceedings.mlr.press/v97/lee19d.html) · [arXiv 1810.00825](https://arxiv.org/abs/1810.00825) | 设计对集合元素排列等变的注意力模块，用少量诱导点中转元素间交互，再汇聚成固定输出。 |
| 2018-10 | <a name="ax1810-04805"></a>[BERT](papers/README.md#ax1810-04805)<br>[NAACL 2019](https://aclanthology.org/N19-1423/) · [arXiv 1810.04805](https://arxiv.org/abs/1810.04805) | 通过遮盖词预测训练双向 Transformer 编码器，使同一个词的表示同时利用左右上下文。 |
| 2018-12 | <a name="ax1812-01243"></a>[Efficient Attention](papers/README.md#ax1812-01243)<br>[WACV 2021](https://openaccess.thecvf.com/content/WACV2021/html/Shen_Efficient_Attention_Attention_With_Linear_Complexities_WACV_2021_paper.html) · [arXiv 1812.01243](https://arxiv.org/abs/1812.01243) | 用矩阵乘法结合律先聚合键值，说明缩放归一化下的等价重排，并提出分开归一化的近似方案。 |

<a name="y2019"></a>

### 2019 年 · 长序列成本与注意力解释

Sparse Transformer 减少需要匹配的位置对，MQA 减少反复读取的 KV 头数。同期的解释性研究则发现，即使输出差不多，形成它的注意力权重也可能相差很大。研究者开始直接改动权重或屏蔽整个注意力头，观察预测如何变化。[解释与剪枝实验](reviews/attention-history/extensions.md#explain)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2019-01 | <a name="ax1901-02860"></a>[Transformer-XL](papers/README.md#ax1901-02860)<br>[ACL 2019](https://aclanthology.org/P19-1285/) · [arXiv 1901.02860](https://arxiv.org/abs/1901.02860) | 缓存上一段的隐状态供下一段读取，用相对位置区分不同段的词，延长跨段依赖。 |
| 2019-02 | <a name="ax1902-10186"></a>[Attention is not Explanation](papers/README.md#ax1902-10186)<br>[NAACL 2019](https://aclanthology.org/N19-1357/) · [arXiv 1902.10186](https://arxiv.org/abs/1902.10186) | 找到能维持相近预测的不同注意力分布，并对照梯度归因，揭示单看高权重解释预测的局限。 |
| 2019-04 | <a name="ax1904-10509"></a>[Sparse Transformer](papers/README.md#ax1904-10509)<br>[arXiv 1904.10509](https://arxiv.org/abs/1904.10509) | 用局部、跨步等稀疏连接分解全局交互，使远处位置能经少数层交换信息，并配套稀疏内核。 |
| 2019-05 | <a name="ax1905-05702"></a>[entmax](papers/README.md#ax1905-05702)<br>[ACL 2019](https://aclanthology.org/P19-1146/) · [arXiv 1905.05702](https://arxiv.org/abs/1905.05702) | 用一族可调的概率映射连接 softmax 与 sparsemax，在翻译和形态变化任务中学习稀疏对齐和输出。 |
| 2019-05 | <a name="ax1905-09418"></a>[Voita 等 · 专门化注意力头](papers/README.md#ax1905-09418)<br>[ACL 2019](https://aclanthology.org/P19-1580/) · [arXiv 1905.09418](https://arxiv.org/abs/1905.09418) | 识别关注相对位置、句法关系或低频词的头，用可训练门观察剪枝时哪些专门功能被保留。 |
| 2019-05 | <a name="ax1905-10650"></a>[Michel 等 · 多头冗余](papers/README.md#ax1905-10650)<br>[NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html) · [arXiv 1905.10650](https://arxiv.org/abs/1905.10650) | 在推理时逐头屏蔽并测量性能变化，发现受测模型中部分注意力头可同时移除，敏感性因层而异。 |
| 2019-06 | <a name="ax1906-03731"></a>[Is Attention Interpretable?](papers/README.md#ax1906-03731)<br>[ACL 2019](https://aclanthology.org/P19-1282/) · [arXiv 1906.03731](https://arxiv.org/abs/1906.03731) | 依次删除或扰动注意力项，比较按权重和按梯度排序时改变预测所需的干预量。 |
| 2019-08 | <a name="ax1908-04211"></a>[On Identifiability](papers/README.md#ax1908-04211)<br>[ICLR 2020](https://iclr.cc/virtual_2020/poster_BJg1f6EFDB.html) · [arXiv 1908.04211](https://arxiv.org/abs/1908.04211) | 从值矩阵的零空间说明多套权重可产生相同输出，提出提取真正作用于输出的有效注意力。 |
| 2019-08 | <a name="ax1908-04626"></a>[Attention is not not Explanation](papers/README.md#ax1908-04626)<br>[EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1002/) · [arXiv 1908.04626](https://arxiv.org/abs/1908.04626) | 引入均匀权重、多次随机初始化和对抗式训练等对照，要求把解释标准和模型训练条件一起说明。 |
| 2019-08 | <a name="ax1909-00015"></a>[Adaptive entmax](papers/README.md#ax1909-00015)<br>[EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1223/) · [arXiv 1909.00015](https://arxiv.org/abs/1909.00015) | 让每个头单独学习 entmax 的形状参数，使稀疏度随层和头的任务分工而变。 |
| 2019-10 | <a name="ax1910-10683"></a>[T5](papers/README.md#ax1910-10683)<br>[JMLR 2020](https://www.jmlr.org/papers/v21/20-074.html) · [arXiv 1910.10683](https://arxiv.org/abs/1910.10683) | 将翻译、分类、问答统一为文本到文本生成，系统比较预训练目标与编码器、解码器结构。 |
| 2019-11 | <a name="ax1911-02150"></a>[MQA](papers/README.md#ax1911-02150)<br>[arXiv 1911.02150](https://arxiv.org/abs/1911.02150) | 保留多个查询头，让它们共享一套键和值，降低逐词解码时反复读取历史缓存的带宽需求。 |
| 2019-11 | <a name="ax1911-05507"></a>[Compressive Transformer](papers/README.md#ax1911-05507)<br>[ICLR 2020](https://iclr.cc/virtual_2020/poster_SylKikSYDH.html) · [arXiv 1911.05507](https://arxiv.org/abs/1911.05507) | 把从短期缓存中淘汰的旧状态压缩后另存一层，让模型同时读取近期细节和远期摘要。 |

<a name="y2020"></a>

### 2020 年 · 高效注意力分成多条路线

把同一篇长文交给三种模型，Longformer 给每个词一扇局部窗口和少量全局入口，Linformer 把整段键值投影到更少的位置，Linear Transformer 则把可分解的键值特征先累加起来。三者分别改变**连接、序列长度、历史表示**。最后一种使自回归模型可以把历史压进固定大小的矩阵，也引出了下一年的问题，同一个键再次出现时怎样更新旧值？[稀疏连接与投影](reviews/attention-history/lineages.md#sparse) · [核分解](reviews/attention-history/lineages.md#route-11)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2020-01 | <a name="ax2001-04451"></a>[Reformer](papers/README.md#ax2001-04451)<br>[ICLR 2020](https://iclr.cc/virtual_2020/poster_rkgNKkHtvB.html) · [arXiv 2001.04451](https://arxiv.org/abs/2001.04451) | 用局部敏感哈希把相似位置分到同一桶，再在桶附近计算注意力，结合可逆层降低训练内存。 |
| 2020-03 | <a name="ax2003-02436"></a>[Talking-Heads](papers/README.md#ax2003-02436)<br>[arXiv 2003.02436](https://arxiv.org/abs/2003.02436) | 在 softmax 前混合不同头的分数，归一化后再混合权重，使各头能交换匹配信息。 |
| 2020-03 | <a name="ax2003-05997"></a>[Routing Transformer](papers/README.md#ax2003-05997)<br>[TACL 2021](https://aclanthology.org/2021.tacl-1.4/) · [arXiv 2003.05997](https://arxiv.org/abs/2003.05997) | 用在线聚类把内容相近的查询和键路由到同一组，随输入改变长距离连接。 |
| 2020-04 | <a name="ax2004-05150"></a>[Longformer](papers/README.md#ax2004-05150)<br>[arXiv 2004.05150](https://arxiv.org/abs/2004.05150) | 让多数位置只看邻近滑窗，少数全局位置与全篇通信，使长文编码的连接数随长度近似线性增长。 |
| 2020-05 | <a name="ax2005-00928"></a>[Attention Rollout / Flow](papers/README.md#ax2005-00928)<br>[ACL 2020](https://aclanthology.org/2020.acl-main.385/) · [arXiv 2005.00928](https://arxiv.org/abs/2005.00928) | 将残差连接纳入跨层权重连乘或网络流估计，追踪高层表示对输入词的依赖，并与消融对照。 |
| 2020-05 | <a name="ax2005-08100"></a>[Conformer](papers/README.md#ax2005-08100)<br>[Interspeech 2020](https://www.isca-archive.org/interspeech_2020/gulati20_interspeech.html) · [arXiv 2005.08100](https://arxiv.org/abs/2005.08100) | 在语音编码器中组合卷积与自注意力，分别捕捉局部声学模式和长距离语境。 |
| 2020-05 | <a name="ax2005-12872"></a>[DETR](papers/README.md#ax2005-12872)<br>[ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/832_ECCV_2020_paper.php) · [arXiv 2005.12872](https://arxiv.org/abs/2005.12872) | 让一组可学习的对象查询从图像特征读取目标，用二分匹配训练无序的检测结果集合。 |
| 2020-05 | <a name="ax2005-14165"></a>[GPT-3](papers/README.md#ax2005-14165)<br>[NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html) · [arXiv 2005.14165](https://arxiv.org/abs/2005.14165) | 在大规模因果语言模型上比较零样本、单样本和少样本提示，展示仅靠上下文示例适应任务的能力。 |
| 2020-06 | <a name="ax2006-04768"></a>[Linformer](papers/README.md#ax2006-04768)<br>[arXiv 2006.04768](https://arxiv.org/abs/2006.04768) | 沿序列轴把键和值投影到较少的代表位置，缩小每个查询需要匹配的矩阵宽度。 |
| 2020-06 | <a name="ax2006-16236"></a>[Linear Transformer](papers/README.md#ax2006-16236)<br>[ICML 2020](https://proceedings.mlr.press/v119/katharopoulos20a.html) · [arXiv 2006.16236](https://arxiv.org/abs/2006.16236) | 用可分解核把键值外积和归一化量累积成前缀状态，实现整段线性计算与逐步递推解码。 |
| 2020-07 | <a name="ax2008-02217"></a>[Modern Hopfield](papers/README.md#ax2008-02217)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/2657) · [arXiv 2008.02217](https://arxiv.org/abs/2008.02217) | 从现代 Hopfield 网络的能量函数推导关联记忆更新，说明一次连续检索如何对应 softmax 注意力。 |
| 2020-07 | <a name="ax2007-14062"></a>[BigBird](papers/README.md#ax2007-14062)<br>[NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/c8512d142a2d849725f31a9a7a361ab9-Abstract.html) · [arXiv 2007.14062](https://arxiv.org/abs/2007.14062) | 在局部窗口与全局位置之外添加随机连接，为远距离信息提供更多路径，并分析稀疏网络的表达能力。 |
| 2020-09 | <a name="ax2009-14794"></a>[Performer](papers/README.md#ax2009-14794)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/2726) · [arXiv 2009.14794](https://arxiv.org/abs/2009.14794) | 用正交正随机特征近似指数点积核，先汇总键值再读取，以特征维数调节成本与近似误差。 |
| 2020-10 | <a name="ax2010-04159"></a>[Deformable DETR](papers/README.md#ax2010-04159)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/3105) · [arXiv 2010.04159](https://arxiv.org/abs/2010.04159) | 让每个查询围绕参考点预测少量多尺度采样位置及权重，集中读取与目标相关的图像特征。 |
| 2020-10 | <a name="ax2010-11929"></a>[ViT](papers/README.md#ax2010-11929)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/3013) · [arXiv 2010.11929](https://arxiv.org/abs/2010.11929) | 把图像切成小块并投影成 token，用标准 Transformer 编码器学习图像块之间的全局关系。 |

<a name="y2021"></a>

### 2021 年 · 相对位置、可改写记忆与状态空间

Schlag 等把 2020 年的线性注意力与早期快权重联系起来。简单累加会把同一订单的新旧地址叠在一起，DeltaNet 在写入前先按订单号读出旧地址，只写入预测误差。同期的 S4 从状态空间模型出发研究长程递推，这两条路线在 2024 年的 Gated DeltaNet 汇合。[快权重与纠错](reviews/attention-history/history.md#note-21) · [两种更新的汇合](#delta)

位置表示也出现分支。RoPE 旋转查询和键，让点积反映相对位移。ALiBi 直接给分数加上距离偏置。2023 年的位置插值与 YaRN 主要处理已有 RoPE 模型扩窗时遇到的尺度变化。[位置表示与外推](reviews/attention-history/lineages.md#route-22)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2021-02 | <a name="ax2102-03902"></a>[Nyströmformer](papers/README.md#ax2102-03902)<br>[AAAI 2021](https://ojs.aaai.org/index.php/AAAI/article/view/17664) · [arXiv 2102.03902](https://arxiv.org/abs/2102.03902) | 用少量代表查询和键构造三组小矩阵，经近似伪逆重建注意力的作用，减少全位置交互。 |
| 2021-02 | <a name="ax2102-05095"></a>[TimeSformer](papers/README.md#ax2102-05095)<br>[ICML 2021](https://proceedings.mlr.press/v139/bertasius21a.html) · [arXiv 2102.05095](https://arxiv.org/abs/2102.05095) | 将视频块之间的注意力拆成同一空间位置沿时间交互、同一帧内沿空间交互两步。 |
| 2021-02 | <a name="ax2102-11174"></a>[DeltaNet 写入规则](papers/README.md#ax2102-11174)<br>[ICML 2021](https://proceedings.mlr.press/v139/schlag21a.html) · [arXiv 2102.11174](https://arxiv.org/abs/2102.11174) | 将线性注意力解释为快权重记忆，写入前先读出旧值，只把新旧差值沿当前键方向写回。 |
| 2021-03 | <a name="ax2103-02143"></a>[RFA](papers/README.md#ax2103-02143)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/3213) · [arXiv 2103.02143](https://arxiv.org/abs/2103.02143) | 用随机特征分解近似注意力核，使因果读取可递推，并研究用门控衰减历史贡献。 |
| 2021-03 | <a name="ax2103-03206"></a>[Perceiver](papers/README.md#ax2103-03206)<br>[ICML 2021](https://proceedings.mlr.press/v139/jaegle21a.html) · [arXiv 2103.03206](https://arxiv.org/abs/2103.03206) | 用固定规模的潜在查询交叉读取高维输入，把多轮自注意力留在较短的潜在序列中。 |
| 2021-03 | <a name="ax2103-03404"></a>[Pure Attention](papers/README.md#ax2103-03404)<br>[ICML 2021](https://proceedings.mlr.press/v139/dong21a.html) · [arXiv 2103.03404](https://arxiv.org/abs/2103.03404) | 证明在特定假设下，仅堆叠自注意力会使各位置表示迅速趋同，解释残差和前馈层的作用。 |
| 2021-03 | <a name="ax2103-14030"></a>[Swin Transformer](papers/README.md#ax2103-14030)<br>[ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html) · [arXiv 2103.14030](https://arxiv.org/abs/2103.14030) | 在局部窗口内计算注意力，相邻层移动窗口边界，让原本隔开的图像块逐层交换信息。 |
| 2021-04 | <a name="ax2104-09864"></a>[RoFormer / RoPE](papers/README.md#ax2104-09864)<br>[Neurocomputing 2024](https://doi.org/10.1016/j.neucom.2023.127063) · [arXiv 2104.09864](https://arxiv.org/abs/2104.09864) | 按位置旋转查询和键的二维分量，使两者的点积自然包含相对位移，给出 RoPE 的构造。 |
| 2021-05 | <a name="ax2105-14491"></a>[GATv2](papers/README.md#ax2105-14491)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6366) · [arXiv 2105.14491](https://arxiv.org/abs/2105.14491) | 调换线性变换与非线性打分的次序，解除原版 GAT 中邻居排序对查询节点的限制。 |
| 2021-06 | <a name="ax2106-01540"></a>[Luna](papers/README.md#ax2106-01540)<br>[NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/14319d9cfc6123106878dc20b94fbaf3-Abstract.html) · [arXiv 2106.01540](https://arxiv.org/abs/2106.01540) | 用较短的辅助序列先打包长输入，再由原位置查询解包，分两次交叉注意力传递全局信息。 |
| 2021-07 | <a name="ax2107-14795"></a>[Perceiver IO](papers/README.md#ax2107-14795)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6269) · [arXiv 2107.14795](https://arxiv.org/abs/2107.14795) | 用输出查询指定要预测的坐标、类别或模态，让同一潜在表示能解码成不同形状的输出。 |
| 2021-08 | <a name="ax2108-12409"></a>[ALiBi](papers/README.md#ax2108-12409)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6261) · [arXiv 2108.12409](https://arxiv.org/abs/2108.12409) | 直接按距离给注意力分数施加线性惩罚，让不同头以不同斜率偏好近邻，并测试长度外推。 |
| 2021-10 | <a name="ax2110-02488"></a>[ABC](papers/README.md#ax2110-02488)<br>[ACL 2022](https://aclanthology.org/2022.acl-long.515/) · [arXiv 2110.02488](https://arxiv.org/abs/2110.02488) | 把历史键值映射到固定数量的记忆槽，用写入规则控制每个槽容纳哪些历史信息。 |
| 2021-10 | <a name="ax2111-00396"></a>[S4](papers/README.md#ax2111-00396)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6959) · [arXiv 2111.00396](https://arxiv.org/abs/2111.00396) | 利用结构化状态矩阵高效计算长卷积，使状态空间模型可以并行训练并在推理时递推。 |
| 2021-12 | <a name="ax2112-04426"></a>[RETRO](papers/README.md#ax2112-04426)<br>[ICML 2022](https://proceedings.mlr.press/v162/borgeaud22a.html) · [arXiv 2112.04426](https://arxiv.org/abs/2112.04426) | 用已读文本块检索外部语料中的近邻，再通过分块交叉注意力把检索内容接入语言模型。 |
| 2021-12 | <a name="ax2112-05682"></a>[Rabe 与 Staats · 分块自注意力](papers/README.md#ax2112-05682)<br>[arXiv 2112.05682](https://arxiv.org/abs/2112.05682) | 分块计算和合并局部归一化结果，说明精确自注意力可以避开完整的二次规模中间矩阵。 |
| 2021-12 | <a name="ax2112-10752"></a>[Latent Diffusion](papers/README.md#ax2112-10752)<br>[CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.html) · [arXiv 2112.10752](https://arxiv.org/abs/2112.10752) | 在压缩后的图像潜空间去噪，通过交叉注意力把文本等条件传给图像特征。 |

<a name="y2022"></a>

### 2022 年 · 精确计算、外部记忆与跨模态生成

这一年有两个容易混淆的名字。**FLASH** 用块内注意力和跨块线性汇总改变模型的读取方式。**FlashAttention** 重新安排标准注意力的计算与数据搬运，保留稠密模式下的全部可见位置对。

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2022-02 | <a name="ax2202-08791"></a>[cosFormer](papers/README.md#ax2202-08791)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6040) · [arXiv 2202.08791](https://arxiv.org/abs/2202.08791) | 用非负特征映射配合可分解的余弦距离权重，让线性注意力保留对近处位置的偏好。 |
| 2022-02 | <a name="ax2202-10447"></a>[FLASH / GAU](papers/README.md#ax2202-10447)<br>[ICML 2022](https://proceedings.mlr.press/v162/hua22a.html) · [arXiv 2202.10447](https://arxiv.org/abs/2202.10447) | 以门控注意力单元简化特征混合，块内计算细粒度交互，块间通过线性汇总交换信息。 |
| 2022-02 | <a name="hawthorne22a"></a>[Perceiver AR](papers/README.md#hawthorne22a)<br>[ICML 2022](https://proceedings.mlr.press/v162/hawthorne22a.html) · [arXiv 2202.07765](https://arxiv.org/abs/2202.07765) | 用末尾位置构造潜在查询，按因果掩码读取长前缀，再在较短的潜在序列上生成后续内容。 |
| 2022-03 | <a name="ax2203-08913"></a>[Memorizing Transformers](papers/README.md#ax2203-08913)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6064) · [arXiv 2203.08913](https://arxiv.org/abs/2203.08913) | 把历史键值存进外部近邻索引，查询时联合读取远处的相似记录与当前局部上下文。 |
| 2022-04 | <a name="ax2204-14198"></a>[Flamingo](papers/README.md#ax2204-14198)<br>[NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html) · [arXiv 2204.14198](https://arxiv.org/abs/2204.14198) | 将多帧视觉特征重采样为少量向量，在语言模型层间插入门控交叉注意力处理交错图文。 |
| 2022-05 | <a name="ax2205-14135"></a>[FlashAttention](papers/README.md#ax2205-14135)<br>[NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) · [arXiv 2205.14135](https://arxiv.org/abs/2205.14135) | 在片上分块完成打分、在线归一化与值汇总，反向传播重算局部结果，减少显存读写。 |
| 2022-09 | <a name="ax2209-11895"></a>[Induction Heads](papers/README.md#ax2209-11895)<br>[arXiv 2209.11895](https://arxiv.org/abs/2209.11895) | 研究能按此前出现的模式续写的归纳头，追踪其形成时间与上下文学习能力变化的关系。 |
| 2022-12 | <a name="ax2212-09748"></a>[DiT](papers/README.md#ax2212-09748)<br>[ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.html) · [arXiv 2212.09748](https://arxiv.org/abs/2212.09748) | 让 Transformer 在带噪潜空间图像块上执行去噪，比较条件注入方式和模型规模的影响。 |

<a name="long-context"></a>

#### 进入近期研究前，先算一次长上下文的成本

标准因果全注意力读入长度为 $n$ 的提示时，每头有 $n(n+1)/2$ 对可见位置，这个阶段叫**预填充**。使用 KV 缓存后，每生成一个新 token，只需用新查询读取当前可见的键和值，这个阶段叫**解码**。固定层数、头数和维度，长度翻倍后，整段匹配量约为四倍，单步解码读取量和 KV 容量约为两倍。[计算量与存储量推导](reviews/attention-history/lineages.md#cost)

| 具体改动 | 主要节省什么 | 仍要付出什么代价 |
| --- | --- | --- |
| FlashAttention 分块归一化 | 显存与片上存储之间的搬运量 | 稠密预填充仍要计算所有可见位置对 |
| MQA / GQA 共享头，MLA 压缩内容 | 每个位置的 KV 字节数 | 全局层仍要访问随长度增长的记录 |
| 滑窗、选块、选词 | 主注意力精读的位置数 | 需要支付筛选成本，窗口或候选以外的细节可能丢失 |
| 线性递推 | 用固定大小的矩阵汇总前缀 | 相近的键竞争有限状态，写入时可能相互干扰 |

[返回研究方向](#contents) · [进入近期研究](#recent)

<a name="recent"></a>

## 第二部分　现代注意力研究（2023–2026 年，134 篇）

[按细分分支跳转](#contents)　·　[复杂度对照](#scaling)　·　[跨年对照](#bridges)　·　[按年份查论文](#years)

M、B、T 分别表示百万、十亿、万亿。48B-A3B 表示模型共有 480 亿参数，每个词元激活约 30 亿。实验数字由论文作者报告。比较速度时要看测量的是筛选、注意力算子、整步解码还是完整请求。

每个方向先列技术路线，再按分支追踪论文。[箭头含义](#tree)沿用总图。各分支末尾的对照问题是可以进一步检验的研究设想。

<a name="scaling"></a>

**上下文变长时，哪一项还会增长？** 设历史长度为 $n$，窗口宽度为 $w$，最多精读 $k$ 个位置。固定层数、头数、特征维度与数值精度。下表比较单层的增长量级，缓存列只计生成时持续保留的历史，临时打分矩阵另计。

| 读取方式 | 整段预填充 | 单步解码 | 持久状态或 KV | 条件与代价 |
| --- | --- | --- | --- | --- |
| [全局注意力](#flash) | $O(n^2)$ | $O(n)$ | $O(n)$ | FlashAttention 减少数据搬运，GQA 与 MLA 缩小每条记录。 |
| [滚动滑窗](#patterns) | $O(nw)$ | $O(w)$ | $O(w)$ | 仅保留最近 $w$ 个位置，远端信息要经过中间层传递。 |
| [逐词筛选再精读](#native) | $O(n^2+nk)$ | $O(n+k)$ | $O(n)$ | 逐词扫描全部可见前缀，分别列出打分和精读两项，另计 top-k 选择开销。 |
| [固定大小的递推](#linear) | $O(n)$ | $O(1)$ | $O(1)$ | 固定状态大小，历史关联竞争同一份空间。 |
| [对数分层](#loglinear) | $O(n\log n)$ | $O(\log n)$ | $O(\log n)$ | 块长固定，以更多状态提高历史分辨率。 |

若一个混合模型有 $L_g$ 层全局注意力和 $L_r$ 层固定递推，设每个全局层每词元的实际 KV 字节为 $b$，每个递推层的状态字节为 $s$，单请求的历史存储就是 $L_g n b + L_r s$。当两项相等时，$n=L_r s/(L_g b)$。这解释了为什么只知道全局层占比，还算不出哪种模型更省显存。[成本推导](reviews/attention-history/lineages.md#cost) · [模型对照](#models)

<a name="mechanism"></a>

### 1. 注意力计算机制（7 篇）

**一个位置得到多少权重，读出的内容又有多少进入下一层？** 把一次读取拆成三步。先用查询和键算分数，再把分数变成权重，最后对值加权求和。设 $s_{ij}=q_i^\top k_j/\sqrt{d}$，标准读出为 $o_i=\sum_j \mathrm{softmax}(s_i)_j v_j$。改变分数、改变归一化、改变读出后的门，即使都能减小某个词的影响，作用位置也不同。

```text
匹配    Transformer（2017）⇢ Differential Transformer（2024）∥ 多词元匹配 ∥ 结构化打分（2025）
门控    GAU（2022）⇢ FoX（分数）∥ Gated Attention（输出，2025）
归一化  sparsemax（2016）→ entmax（2019）→ ASEntmax（2025）
        softmax ⇢ Softplus Attention（2025）
```

[打分函数与多头交互](#scores) · [分数门与输出门](#gating) · [稀疏归一化与长度外推](#normalization)

<a name="scores"></a>

#### 1.1　打分函数与多头交互

原文有两处“订单已修改”，只有一处紧跟正确的订单号。[Talking-Heads](#ax2003-02436) 让多个头交换信息。后来的方法分别用两张图抵消背景、借相邻词对分辨短语，或改变双线性打分可保留的输入方向。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-10 | <a name="ax2410-05258"></a>[Differential Transformer](papers/README.md#ax2410-05258)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/29792) · [arXiv 2410.05258](https://arxiv.org/abs/2410.05258) | 用两组查询和键分别算出两张 softmax 权重图，按可学习系数相减后再读取值。共同偏高的背景项可以相消，差分权重也可以为负，改变了标准注意力只能正向加权的限制。 |
| 2025-04 | <a name="ax2504-00927"></a>[Multi-Token Attention](papers/README.md#ax2504-00927)<br>[COLM 2025](https://openreview.net/forum?id=Z3L35tQTEg) · [arXiv 2504.00927](https://arxiv.org/abs/2504.00927) | 两处都出现同一个词时，区分它们的线索可能落在相邻词上。Multi-Token Attention 沿查询位置、键位置和注意力头等维度做卷积，让多个相邻词对的匹配信号共同影响一条连接的权重。<br>作者以标准 Transformer 为基线，分别测常规语言建模和从长文中定位相关片段的能力。后者尤其受益，因为一次匹配可以利用短语在两端的上下文。 |
| 2025-07 · 会 | <a name="kuang25a"></a>[结构化矩阵打分](papers/README.md#kuang25a)<br>[ICML 2025](https://proceedings.mlr.press/v267/kuang25a.html) · [arXiv 2509.07963](https://arxiv.org/abs/2509.07963) | 标准点积在高维输入上可能丢掉有用方向，也很难按距离分配不同计算量。作者用块张量列车（BTT）构造高秩双线性打分，用多层低秩矩阵（MLR）让近邻和远处使用不同计算预算。<br>高维上下文回归实验固定算量考察信息保留。语言建模实验利用局部性，比较 MLR、标准注意力和滑窗方案随计算预算增加时的损失变化。 |

**对照问题**　若把区分两段文字的线索从相邻词移到远处，卷积带来的收益还剩多少？固定头数和计算预算，同时比较单词、短语和跨段消歧。

<a name="gating"></a>

#### 1.2　分数门与输出门

FoX 在归一化前调低部分旧位置的分数，被削弱的概率可以重新分给其他位置。Gated Attention 在读出后调节通道幅度。[GDN](#ax2412-06464) 则改动留给下一步的记忆，三种门作用在不同的量上。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-03 | <a name="ax2503-02130"></a>[Forgetting Transformer / FoX](papers/README.md#ax2503-02130)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/28268) · [arXiv 2503.02130](https://arxiv.org/abs/2503.02130) | FoX 把输入相关的遗忘门引入 softmax 注意力。一个旧词元的未归一化权重乘以途中各门的乘积，等价于在打分上加一串对数门值。因此即使距离相同，跨过不同内容的两条连接也可受到不同程度的衰减。<br>这一形式兼容 FlashAttention，可省去显式位置编码。作者在长文任务和“大海捞针”上与 Transformer、Mamba-2、HGRN2 和 DeltaNet 比较远程查找。 |
| 2025-05 | <a name="ax2505-06708"></a>[Gated Attention](papers/README.md#ax2505-06708)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/120216) · [arXiv 2505.06708](https://arxiv.org/abs/2505.06708) | 作者改变门的位置、粒度和激活函数，在缩放点积注意力（SDPA）读完值以后，用查询相关的 sigmoid 门逐元素调节各头输出，并观察训练稳定性、极端激活和首词权重。<br>15A2B MoE 训练 400B 词元后，基线平均困惑度为 6.026。多用约 201M 参数扩充查询头得到 5.953，等量参数用于输出门得到 5.761。这个对照检验了额外参数能解释多少改进（[表 1](https://arxiv.org/pdf/2505.06708v1#page=4)）。 |

**对照问题**　保持输入和参数预算一致，同时记录首词权重、读出向量的范数和下个词的损失。哪项变化更能预测训练稳定性？[汇聚与梯度实证](#attractors)

<a name="normalization"></a>

#### 1.3　稀疏归一化与长度外推

一个目标位置分数为 s，另有 m 个干扰位置的分数都为 0，标准 softmax 分给目标的概率为 $e^s/(e^s+m)$。分数差固定时，干扰项越多，目标权重越低。[entmax](#ax1905-05702) 允许部分概率恰好为零，另一条路线保留正权重再调节分布。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-01 | <a name="icml2026-62833"></a>[Softplus Attention](papers/README.md#icml2026-62833)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/62833) · [arXiv 2501.13428](https://arxiv.org/abs/2501.13428) | Softplus Attention 把归一化和突出高分位置分成两步。先用 Softplus 得到正权重，做 L1 归一化，再按熵的变化动态缩放并重新加权，让长序列中的关键位置仍能获得较大权重。<br>作者分别评测长文检索和下一词预测。在论文的长度外推设置里，输入增至训练长度的 16 倍时验证损失仍接近原水平。检索实验另测远处目标能否被准确找回。 |
| 2025-06 | <a name="iclr2026-10009641"></a>[ASEntmax](papers/README.md#iclr2026-10009641)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10009641) · [arXiv 2506.16640](https://arxiv.org/abs/2506.16640) | 长度增加时，大量低分位置合计会分走可观的概率。ASEntmax 给能产生精确零权重的 entmax 加入可学习温度，使不同任务能在集中匹配少量模式和广泛汇总之间调整。<br>作者与 softmax、长度缩放 softmax 和固定温度 entmax 对照。合成任务报告最高外推到训练长度的 1,000 倍，语言建模则在 8 倍训练长度上比较困惑度和检索准确率。 |

**对照问题**　在位置编码相同的模型上增加无关片段，比较目标权重、困惑度和精确检索率。需要综合多条证据时，更尖锐的分布还会有帮助吗？[位置编码](#position)

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [稀疏注意力](#sparse)

<a name="sparse"></a>

### 2. 稀疏注意力（28 篇）

**哪些位置值得精读，选择错了怎样发现？** 模型可以预先规定连接，也可以读到查询后再决定。以单个查询为单位，先数筛选器看了多少候选，再数主注意力精读了多少条记录，最后检查遗漏的证据会让答案改变多少。

```text
连接范围  Sparse Transformer（2019）⇢ LongNet ∥ Mistral（2023）⇢ MoA（2024）
推理选块  Quest ∥ MInference（2024）⇢ FlexPrefill ∥ XAttention（2025）⇢ DTS（2026）
原生稀疏  Landmark（2023）⇢ NSA ∥ MoBA ∥ DSA（2025）⇢ MSA → MSA2（2026）
分层检索  压缩与精读 ⇢ CSA ∥ RecSA ∥ NCA（2026）
复用路由  DSA → IndexCache（2026）    YOCO → You Only Index Once（2026）
误差控制  采样估计（2025）⇢ 覆盖率校验 ∥ 逐头修复（2026）
```

[窗口、膨胀连接与逐头跨度](#patterns) · [已有模型的动态筛选](#dynamic) · [原生稀疏与可训练路由](#native) · [压缩记录、树检索与原词锚点](#hierarchy) · [跨层与跨查询索引复用](#routing) · [采样估计、漏选诊断与补算](#verification)

<a name="patterns"></a>

#### 2.1　窗口、膨胀连接与逐头跨度

早期的 [Longformer](#ax2004-05150) 在局部窗口外设置全局位置。LongNet 把远距离连接分散到多个尺度，Mistral 用层数扩大信息传播范围，MoA 则允许不同头覆盖不同跨度。一次直接读到原词与经过多层传递得到上下文，保留的细节可能不同。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-07 | <a name="ax2307-02486"></a>[LongNet](papers/README.md#ax2307-02486)<br>[arXiv 2307.02486](https://arxiv.org/abs/2307.02486) | 把序列分段，并让不同分支随片段长度增加采样间隔。近处分支密集交互，远处分支以较少连接跨越大范围，多个尺度组合后可在较少层数内传递长距离信息。 |
| 2023-10 | <a name="ax2310-06825"></a>[Mistral 7B](papers/README.md#ax2310-06825)<br>[arXiv 2310.06825](https://arxiv.org/abs/2310.06825) | 在同一解码器中组合 GQA、滑动窗口和滚动缓存，预填充时按块处理长提示。每层只直接读取邻近位置，叠加多层后信息能传播得更远，远处原词则需要经中间层传递。 |
| 2024-06 | <a name="ax2406-14909"></a>[MoA / Mixture of Attention Spans](papers/README.md#ax2406-14909)<br>[COLM 2025](https://openreview.net/forum?id=n3rZJrWPLE) · [arXiv 2406.14909](https://arxiv.org/abs/2406.14909) | 不同头需要回看的范围差别很大。MoA 在校准数据上评估各层各头的窗口长度及其随输入长度变化的规则，把有限的总读取预算留给最依赖长距离信息的头。 |

**对照问题**　固定每层可见位置数，移动证据与答案之间的距离。最短传递路径相同时，窗口、跳步和逐头分配对随机字符串复制的影响有多大？

<a name="dynamic"></a>

#### 2.2　已有模型的动态筛选

预填充时，一整段查询同时可见，能用样本估计成片的高分区域。逐词解码时，当前查询需要快速找到该读的缓存页。Quest 和 RoBSA 重点解决后者，MInference、FlexPrefill、XAttention 和 DTS 重点压低前者的成本。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-06 | <a name="ax2406-10774"></a>[Quest](papers/README.md#ax2406-10774)<br>[ICML 2024](https://proceedings.mlr.press/v235/tang24l.html) · [arXiv 2406.10774](https://arxiv.org/abs/2406.10774) | 预先记录每页键向量各通道的最大值与最小值。解码时根据当前查询估算每页可能达到的最高分，仅从高分页面加载 KV。页越大，索引越小，但分数上界可能更宽松。 |
| 2024-07 | <a name="ax2407-02490"></a>[MInference](papers/README.md#ax2407-02490)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5dfbe6f5671e82c76841ba687a8a9ecb-Abstract-Conference.html) · [arXiv 2407.02490](https://arxiv.org/abs/2407.02490) | 先离线识别不同头适合的稀疏模式，例如垂直线与斜线、块状区域。预填充时再根据当前输入决定实际要算的索引，并调用对应内核，减少处理整段长提示的时间。 |
| 2025-02 | <a name="ax2502-20766"></a>[FlexPrefill](papers/README.md#ax2502-20766)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/29811) · [arXiv 2502.20766](https://arxiv.org/abs/2502.20766) | 已有模型读入长提示、执行预填充时，FlexPrefill 先根据当前输入逐头判断，哪些头可以沿用预设的列与斜线模式，哪些头需要按查询单独选块。<br>再按估计权重从高到低累加，达到设定的覆盖阈值才停止。相同长度、相同阈值下，权重分散的头会读更多位置。预算随提示内容变化，实际速度还受模式判别和生成索引的开销影响。 |
| 2025-03 | <a name="ax2503-16428"></a>[XAttention](papers/README.md#ax2503-16428)<br>[ICML 2025](https://proceedings.mlr.press/v267/xu25ag.html) · [arXiv 2503.16428](https://arxiv.org/abs/2503.16428) | 逐块精算分数再选块会耗掉稀疏化节省的时间。XAttention 在每个局部打分矩阵上沿反对角线抽样，让少量样本覆盖不同的查询行和键列，再用累计分数选出需要完整计算的块。<br>论文在语言任务 RULER、LongBench，视频理解 VideoMME 和视频生成 VBench 上检查质量。长度 256K 时，预填充阶段的注意力计算相对 FlashInfer 实现的 FlashAttention 最高加速 13.5 倍。 |
| 2026-02 | <a name="icml2026-61048"></a>[Sketch & Walk](papers/README.md#icml2026-61048)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/61048) · [arXiv 2602.07397](https://arxiv.org/abs/2602.07397) | 有些位置对当前查询的直接权重很低，却通过中间位置影响了后续层。Sketch & Walk 先用 Hadamard 随机投影估算打分，再沿层间路径累积间接影响，以累计分数选择高分块。<br>同一套免训练逻辑用于提示预填充和逐步解码。作者报告在保留约 20% 注意力连接时，多项任务的准确率接近稠密基线，并以 FlashAttention-2 对照包含筛选在内的注意力耗时。 |
| 2026-07 · 会 | <a name="acl2026-acl46"></a>[RoBSA](papers/README.md#acl2026-acl46)<br>[ACL 2026](https://aclanthology.org/2026.acl-long.46/) | RoBSA 利用 MLA 将旋转位置分量单独保存的设计。在逐词解码时，先用这部分较小的表示为历史块评分，再让完整注意力读取入选块。各层可采用不同的筛选策略，转换时无需重新训练。<br>论文以长上下文全注意力为对照，报告解码阶段端到端最高 2.55 倍加速。迁移到其他骨干时，首先要看其位置分量能否独立取出并用于筛选。 |
| 2026-11 | <a name="ax2611-25938"></a>[DTS / Delta-Based Tile Scoring](papers/README.md#ax2611-25938)<br>[arXiv 2611.25938](https://arxiv.org/abs/2611.25938) | DTS 比较局部相邻 Q、K 向量的变化，选取代表点给计算块打分。候选确定后，再用原始 Q、K、V 计算注意力。局部扫描可按与计算块对齐的分区并行执行。<br>Llama-3.1-8B-Instruct 在 128K 下，评分流程相对 XAttention 缩短 38%。另在四张 H100、512K 下，预填充速度约为采用 FlashAttention-2 的 PyTorch 全注意力基线的 3.3 倍。 |

**对照问题**　用同一个模型测相同长度的文档查找和跨段总结。按固定密度或累计概率选块，哪种方式更能稳定首词延迟和最差样本的准确率？[系统计时与内核](#systems)

<a name="native"></a>

#### 2.3　原生稀疏与可训练路由

Landmark 为块建立入口。NSA 让压缩摘要参与读出，MoBA 用均值选块，DSA 逐词选取，MSA 则按查询组分配块预算。DSA 在 2025 年 9 月随 V3.2-Exp 亮相，表中按 12 月提交的技术报告排列。[模型版本](reviews/attention-history/lineages.md#route-26)

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-05 | <a name="ax2305-16300"></a>[Landmark Attention](papers/README.md#ax2305-16300)<br>[NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ab05dc8bf36a9f66edbff6992ec86f56-Abstract-Conference.html) · [arXiv 2305.16300](https://arxiv.org/abs/2305.16300) | 每个文本块末尾插入一个地标 token，通过它学习当前查询对整块内容的需求。推理时可以先看地标，再将相关块调回做细粒度读取，把检索单位从单个词扩展到连续片段。 |
| 2025-02 | <a name="ax2502-11089"></a>[Native Sparse Attention / NSA](papers/README.md#ax2502-11089)<br>[ACL 2025](https://aclanthology.org/2025.acl-long.1126/) · [arXiv 2502.11089](https://arxiv.org/abs/2502.11089) | NSA 同时读三路历史。压缩分支汇总远文并提供选块分数，选择分支取回入选块的原始词元，滑窗分支保留近邻。共享 KV 的查询头共同选块，减少各头各自取数造成的重复访存。<br>作者用 260B 个词元训练了 27B 参数的模型。一组配置选 16 个块，每块 64 个词元，另设 512 词元窗口。精读分支的预算固定，压缩分支仍需遍历随历史增长的摘要。 |
| 2025-02 | <a name="ax2502-13189"></a>[MoBA](papers/README.md#ax2502-13189)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117997) · [arXiv 2502.13189](https://arxiv.org/abs/2502.13189) | MoBA 把历史切成等长块，查询与每块的平均键做内积，选出得分最高的若干块。模型精读这些块以及当前块内的可见前缀，路由直接使用已有的 Q、K。<br>作者固定 75% 稀疏度改变块大小，又在 1.5B 模型、30B 训练词元上比较全程稠密、全程稀疏和最后 10% 切回稠密。按位置看损失，能发现长序列尾部被全局均值掩盖的退化。 |
| 2025-12 | <a name="ax2512-02556"></a>[DeepSeek-V3.2 / DSA](papers/README.md#ax2512-02556)<br>DeepSeek-AI 2025 技术报告 · [arXiv 2512.02556](https://arxiv.org/abs/2512.02556) | DSA 在 MLA 之前加轻量索引器，逐个给历史位置打分，主注意力最多精读 2,048 个位置。训练先冻结主干，让索引器拟合稠密注意力分布，再切换到稀疏读取并继续训练，让主干适应筛选后的输入。<br>固定精读预算后，索引器仍要扫描每个查询的可见前缀，整段预填充保留二次项。2026 年的 IndexCache 从跨层复用入手，减少反复扫描的次数。 |
| 2026-06 | <a name="ax2606-13392"></a>[MiniMax Sparse Attention](papers/README.md#ax2606-13392)<br>[arXiv 2606.13392](https://arxiv.org/abs/2606.13392) | MiniMax Sparse Attention（MSA）在每个 GQA 组内独立选块。轻量索引分支用辅助 KL 损失学习块的重要性，主分支精算入选块。局部块也占读取预算，块布局与 GPU 内核一起设计。<br>作者以 109B 模型对照 GQA。图 4 采用 1M 上下文，每组选 16 块、每块 128 个词元。注意力计算量降至约 1/28.4，H800 上预填充和解码的注意力计算分别加速 14.2 倍和 7.6 倍。 |
| 2026-12 | <a name="ax2612-07395"></a>[MiniMax Sparse Attention 2 / MSA2](papers/README.md#ax2612-07395)<br>[arXiv 2612.07395](https://arxiv.org/abs/2612.07395) | MSA2 主分支采用共享 KV 的 MQA，增加查询头和头维度以提高计算利用率。索引分支取多头分数的最大值筛块，学习压缩索引键，并提前两层启动部分筛选和加载，让访存与主计算重叠。<br>部署在 MiniMax-M4 后，每层每词元 KV 缓存降至 M3 的四分之一。论文还分别测量 FP8 稀疏算子的吞吐和整个预填充阶段的耗时，以定位剩余的索引开销。 |

**只保留 2,048 个位置，还要打多少分？** 以一条长 131,072 个词元的序列通过一层因果注意力为例。为便于比较，假设每个查询都从可见前缀选词，计入当前位置，忽略头数和每对向量的维度。块索引一行统计查询与块的配对数。

| 计算环节 | 一次预填充的配对数 | 哪些方法改变这项开销？ |
| --- | ---: | --- |
| 全前缀逐词打分 | 131,072 × 131,073 ÷ 2，约 85.90 亿 | [DSA](#ax2512-02556) 把这一步交给轻量索引器。[StreamIndex](#ax2605-02568) 分块合并候选，减少同时保存的分数。 |
| 每次最多精读 2,048 个位置 | 前 2,048 个查询可见的前缀更短，合计约 2.66 亿 | [IndexCache](#ax2603-12201) 复用下标，减少多层重复筛选。各层仍分别对入选位置计算主注意力。 |
| 按 128 个词元分块打分 | 128 × (1 + 2 + … + 1,024)，约 6,717 万对 | 这是每个查询都打分到当前块的示意计数。[MSA](#ax2606-13392) 用 16 个块实现每组 2,048 个词元的读取预算。 |

前两行分别估算 DSA 的筛选和精读，第三行演示换用块索引后要给多少个候选打分。同样精读 2,048 个词元，逐词选择可以分散到 2,048 处，按块选择则一次带回连续的 128 个词元。后者更容易连续访存，也可能把无关邻居一起读回来。[DSA 的逐词预算](https://arxiv.org/pdf/2512.02556v1#page=4) · [MSA 图 4 的块配置](https://arxiv.org/pdf/2606.13392#page=12)

再往后看，[V4 的 CSA](#ax2606-19348) 读回压缩记录，[RecSA](#ax2611-07232) 只展开部分树分支。每对向量的维度、筛选开销、数据搬运和执行重叠程度都会影响延迟。[MSA2 分阶段计时](#index-cost)

<a name="index-cost"></a>

**少读了很多词，时间花到哪里去了？** MSA2 论文在大模型上固定新增 16K token，测量压缩索引键之前的预填充时间。已有历史从 64K 增至 1008K 时，索引器耗时从 27.5 ms 增至 268.3 ms，占比从 16.6% 升到 66.0%。如果索引耗时固定，即便省去全部其他计算，总耗时也最多减少约 34%。这解释了论文为何还要压缩索引键并提前启动筛选。[论文表 6](https://arxiv.org/pdf/2612.07395v1#page=18) · [分阶段计时](reviews/causal-attention/evidence.md)

**对照问题**　固定每头精读词元数，分别统计命中率、各头读取位置的并集和内核延迟。关键证据很短时，连续读块的带宽优势能否弥补稀释效应？

<a name="hierarchy"></a>

#### 2.4　压缩记录、树检索与原词锚点

如果只选一次就丢掉了订单号，后面的层还有哪些线索？V4 的 CSA 从压缩记录里选，HCA 遍读更粗的摘要。RecSA 给未展开的子树留下摘要，NCA 把少量重要原词保留下来。三者提供了不同的回查粒度。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-04 | <a name="ax2606-19348"></a>[DeepSeek-V4 / CSA 与 HCA](papers/README.md#ax2606-19348)<br>DeepSeek-AI 2026 技术报告 · [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) | DeepSeek-V4 用滑窗保留近处原词，远处交替使用两种有损压缩。CSA 先把相邻词元合成记录，再从中选取相关项。HCA 压缩得更强，直接遍读剩余摘要。两条路径保留的记录数都随历史增长。<br>1M 上下文下，V4-Pro 每生成一个词元的等价 FP8 运算量和 KV 缓存字节数分别为 V3.2 的 27% 和 10%。这些差异同时受架构、规模和精度变化影响。 |
| 2026-11 | <a name="ax2611-07232"></a>[Recursive Sparse Attention / RecSA](papers/README.md#ax2611-07232)<br>[arXiv 2611.07232](https://arxiv.org/abs/2611.07232) | RecSA 为历史 KV 建树，查询自顶向下展开少数分支，把精确词元和未展开分支的摘要一起归一化。固定分支数和每级预算时，单次搜索量随长度对数增长，底层 KV 仍需保存。<br>从 Qwen3-4B 出发，在 32K 长度追加训练 0.62B 词元后，1M RULER 均分为 60.5，Dense+DCA 为 40.0。各分项仅测 16 个样本，变量跟踪为 95.0，多键检索 MK3 只有 6.2。 |
| 2026-11 | <a name="ax2612-00550"></a>[Native Compressed Attention / NCA](papers/README.md#ax2612-00550)<br>[arXiv 2612.00550](https://arxiv.org/abs/2612.00550) | NCA 在块内保留高分词元作为锚点，将其余内容合成摘要，再按各头对压缩的敏感度分配锚点。三个 4B 模型各训练 2,000 步，新增参数占 0.2%–1.4%。<br>在 Qwen3.5-4B、四倍压缩下，NCA 与均匀变体 uNCA 的 RULER 分别为 95.35、92.31，LongBench 分别为 51.34、51.79。同一压缩率下，两项任务对非均匀分配的反应不同（[表 3](https://arxiv.org/pdf/2612.00550v1#page=11)）。 |

**对照问题**　同一段历史随后可能被问到日期、地址或总金额。固定总缓存字节，哪种表示能减少最差一次回答的损失？[多次查询的对照设计](reviews/causal-attention/questions.md)

<a name="routing"></a>

#### 2.5　跨层与跨查询索引复用

在 [DSA](#ax2512-02556) 中，主注意力已经少读了很多位置，轻量索引器仍要反复扫描前缀。后续工作从三处减少重复计算，分别是沿用下标、共享可重排的表示、让相似查询先共用候选池。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-03 | <a name="ax2603-12201"></a>[IndexCache](papers/README.md#ax2603-12201)<br>[COLM 2026](https://openreview.net/forum?id=74886M5htU) · [arXiv 2603.12201](https://arxiv.org/abs/2603.12201) | IndexCache 让少数层重算 DSA 索引，后续层复用入选下标，各自用自己的查询计算权重。免训练方案搜索在哪些层刷新，训练适配方案用一组层的平均注意力分布蒸馏保留下来的索引器。<br>30B 模型的免训练对照中，均匀保留四分之一索引器使长文平均分从 50.2 降到 43.0。维持相同数量、改用搜索布局后回到 49.9，刷新位置影响了大部分分差（[表 2–3](https://arxiv.org/pdf/2603.12201v1#page=8)）。 |
| 2026-06 | <a name="ax2606-06467"></a>[You Only Index Once](papers/README.md#ax2606-06467)<br>[arXiv 2606.06467](https://arxiv.org/abs/2606.06467) | YOCO 的多个交叉解码层共用 KV，每层仍可各自搜索。CLSA 再把词元级 top-k 选择提到这些层之前，只运行一次索引器。后续各层可以给候选赋不同权重，重新选择的范围受同一组下标限制。<br>作者在短文、长文和 128K 推理中分别检查质量、解码速度与整体吞吐。共享 KV 降低缓存存储，共享下标节省逐层扫描，两项收益可以同时出现。 |
| 2026-08 | <a name="ax2608-01662"></a>[LongCat Sparse Attention](papers/README.md#ax2608-01662)<br>[arXiv 2608.01662](https://arxiv.org/abs/2608.01662) | LongCat Sparse Attention 分别处理 DSA 的三种成本。把分散的 KV 整理为连续访存单元，用跨层蒸馏让相邻层复用索引，再通过分级筛选缩小精排范围。前两项改变数据布局和重复次数，第三项减少打分对象。<br>作者在 69B-A3B 到 560B-A27B 模型上与全注意力比较通用和长文任务，报告两类成绩接近，并将原生训练的上下文扩展至 1M。 |
| 2026-09 | <a name="ax2609-07306"></a>[RouteRelay](papers/README.md#ax2609-07306)<br>[arXiv 2609.07306](https://arxiv.org/abs/2609.07306) | RouteRelay 让少数层完整选块，中间层只重评上一层入选块和少量接近入选或随机抽取的候选。若候选超过原集合最低分，才为该查询行重新搜索。<br>在层间打分变化由小到大的三组实验中，重搜比例分别为 25.0%、55.4%、78.2%，路由召回均至少为 99.99%。未融合的 CPU 实现仍慢于稠密矩阵乘，整理查询行和更新候选也要耗时。 |
| 2026-10 | <a name="ax2610-04635"></a>[LatentIndex](papers/README.md#ax2610-04635)<br>[arXiv 2610.04635](https://arxiv.org/abs/2610.04635) | LatentIndex 用组内首层的隐状态构造低维索引缓存，把各层解码历史键的变换移到查询端，让不同层在同一份表示上独立选词。分层版本先筛出公共候选池，再交给各层重排。<br>四层共享时，DeepSeek-V3.2 的索引缓存逻辑容量减少 61.1%。这项节省针对筛选所用的键，主注意力后续仍要读取入选位置对应的 KV。 |
| 2026-11 | <a name="ax2611-12956"></a>[ADIndex](papers/README.md#ax2611-12956)<br>[arXiv 2611.12956](https://arxiv.org/abs/2611.12956) | 同层的相邻查询常找回相同词元，重合程度又随层变化。ADIndex 逐层校准查询组大小和候选预算，用组级蒸馏训练索引器。组内共享一次前缀扫描的结果，每个查询再单独精排。<br>论文在 DeepSeek-V3.2 和 GLM-5.1 上评测。256K 时预填充和解码内核最高分别加速 6.22 倍、3.40 倍。另在 128K 测得端到端服务加速 1.54 倍。 |

<a name="sharing"></a>

**第一层选了第 20 个词，第二层能否改选第 80 个词？**

假设查询时第 20 个词和第 80 个词都可见，第一层的候选集合只包含第 20 个词。

| 共享对象 | 第二层可以怎样选择？ | 代表工作 |
| --- | --- | --- |
| 历史键值 KV | 可以。各层的查询不同，能给同一份历史打出不同分数。 | [YOCO](#ax2405-05254) ∥ [CLA](#ax2405-12981) |
| 首层选出的下标 | 如果第 80 个词未入选，直接复用集合的层就看不到它。刷新索引后才可能重新选中。 | [DSA](#ax2512-02556) → [IndexCache](#ax2603-12201) |
| KV 和入选下标 | 仍读第 20 个词。交叉解码层共用 KV 和候选集合，省去重复筛选。 | [YOCO](#ax2405-05254) → [You Only Index Once](#ax2606-06467) |
| 用于打分的潜在表示 | 可以重新打分。分层版本的选择范围限于首层提出的候选池。 | [LatentIndex](#ax2610-04635) |

同样每四层一组，LatentIndex 论文在 RULER 128K 上比较两种复用方式。IndexCache 换成 LatentIndex 后，DeepSeek-V3.2 从 93.59 升至 94.22，GLM-5 从 90.15 升至 96.81。逐层重选的收益随骨干而变。[原文表 1–2](https://arxiv.org/pdf/2610.04635v1#page=7) · [跨层共享实验](reviews/causal-attention/evidence.md)

**对照问题**　当相邻层的选择越来越不一致，按固定间隔刷新、按查询行刷新和共享后重排，哪一种能在相同延迟下减少真正影响答案的漏选？

<a name="verification"></a>

#### 2.6　采样估计、漏选诊断与补算

遗漏的概率质量相同，输出误差也可能相差很大。设遗漏集合的概率质量为 $p$，对保留部分和遗漏部分分别归一化，得到两个加权均值 $y_A$ 和 $y_B$。在打分和值固定、两组均非空时，完整读出与稀疏读出的差为 $y-y_A=p(y_B-y_A)$。[分解与实验设计](reviews/causal-attention/questions.md)

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-10 | <a name="iclr2026-10006397"></a>[vAttention](papers/README.md#iclr2026-10006397)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10006397) · [arXiv 2510.05688](https://arxiv.org/abs/2510.05688) | 当注意力集中在少数位置时，精算高分项容易覆盖大部分权重。分布平坦时，大量低分项的总贡献仍很大。vAttention 把 top-k 与随机采样结合，估计未精算部分的贡献，并对近似误差给出概率保证。<br>作者在 Llama-3.1-8B-Instruct 和 DeepSeek-R1-Distill-Llama-8B 上测 RULER-HARD，又用最长 32K 的生成实验检查多步解码质量。误差保证针对注意力近似。 |
| 2026-11 | <a name="ax2611-21917"></a>[Lost in a Few Heads](papers/README.md#ax2611-21917)<br>[arXiv 2611.21917](https://arxiv.org/abs/2611.21917) | 固定读块预算后，作者用精确选择作参照，定位因块平均而遗漏关键词元的头，再让少数头恢复全注意力，或只在解码时修正评分。<br>InfLLM-V2-8B、32K 下，指定头恢复全注意力后，多键检索 MK3 从 63.1 升到 96.0，常见词抽取 CWE 从 45.5 降到 33.9。只在解码修正评分时，两项分别为 85.6 和 45.6（[表 3](https://arxiv.org/pdf/2611.21917v2#page=11)）。 |
| 2026-11 | <a name="neurips2026-155083"></a>[Coverage-Verified Sparse Attention / CVSA](papers/README.md#neurips2026-155083)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155083) · [arXiv 2611.10634](https://arxiv.org/abs/2611.10634) | CVSA 在每次解码中先做一次稀疏读取，再检查入选位置覆盖的 softmax 概率质量。覆盖足够的头直接接受结果，其余头补算遗漏部分，用覆盖率作为混合权重修正输出。<br>作者在 7B 和 70B 模型上测 LongBench，与稠密注意力的差距在 1.13 分内。改变接受阈值时，质量波动为 0.14 分。阈值还决定同一步里需要补算多少个头。 |

**对照问题**　遗漏 10% 的概率时，若两组值均值相同，误差为零。若两组均值相距 10，输出误差的范数为 1。能否在读取遗漏值之前估计这项差异，以决定哪些头值得补算？

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [线性注意力与关联记忆](#linear)

<a name="linear"></a>

### 3. 线性注意力与关联记忆（20 篇）

**怎样压缩前缀、定向改写并减少关联之间的干扰？** 以同一订单改地址为例，模型需要先匹配订单号，再擦掉旧地址、写入新地址。核函数决定哪些键容易混淆，更新规则决定干扰有多大，记忆布局决定多少条关联竞争同一份空间。

```text
线性读出  Linear Transformer（2020）⇢ Hedgehog ∥ 长短卷积（2024）
遗忘速度  RetNet ∥ GLA（2023）
定向改写  DeltaNet（2021）
          ├─→ 块并行算法（2024）
          ├─→ DeltaProduct（2025，多步变换）
          └─→ GDN（2024）→ KDA（2025）
                           ├─→ GDN-2（2026，分开擦写）
                           └─→ Complex KDA（2026，旋转）
步长控制  连续写入的闭式解（2025）∥ 贝叶斯滤波 ∥ 预条件更新（2026）
记忆布局  GSA（2024）→ GSA2（2026）    Log-Linear（2025）→ 双侧分层（2026）
```

[核特征与局部模式](#kernel) · [固定衰减与输入相关遗忘](#decay) · [Delta Rule、门控纠错与单步表达能力](#delta-rule) · [更新步长、曲率与不确定性](#step) · [槽位、多份记忆与状态压缩](#slots) · [对数增长的分层记忆](#loglinear)

<a name="kernel"></a>

#### 3.1　核特征与局部模式

当相似度能分解为 $\phi(q)^\top\phi(k)$，可以先累计 $S=\sum_j v_j\phi(k_j)^\top$，再计算 $S\phi(q)$。归一化版本还需累计键特征和。[Performer](#ax2009-14794) 近似指数核，Hedgehog 学习匹配分布，卷积路线则补充邻近或跨尺度模式。[线性读出的分子与分母](reviews/attention-history/lineages.md#route-11)

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-02 | <a name="ax2402-04347"></a>[Hedgehog](papers/README.md#ax2402-04347)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/19452) · [arXiv 2402.04347](https://arxiv.org/abs/2402.04347) | 直接替换 softmax 的特征映射常会让注意力过于平坦，甚至改变候选排序。Hedgehog 学习能保留尖峰和排序的可分解特征，通过模仿已有注意力分布把预训练层转换为线性形式。 |
| 2024-06 | <a name="liu24ak"></a>[CHELA / Short-Long Convolutions](papers/README.md#liu24ak)<br>[ICML 2024](https://proceedings.mlr.press/v235/liu24ak.html) · [arXiv 2406.08128](https://arxiv.org/abs/2406.08128) | 提出 CHELA，以短卷积和长卷积提供不同尺度的距离偏好，线性注意力负责按内容选择。配合分块、分层的因果实现，检验在语言建模与长序列任务中两类机制能否互补。 |

**对照问题**　固定特征维度，分别测相似度排序、最大权重和最终复制准确率。近邻卷积能补回多少因核近似而失去的顺序信息？

<a name="decay"></a>

#### 3.2　固定衰减与输入相关遗忘

在仅有标量衰减的简化递推里，旧写入经过 m 步后还剩原来的 $\alpha^m$。RetNet 让不同头使用不同时间尺度，GLA 把衰减细化到当前输入和通道。后续 [GDN](#ax2412-06464) 将遗忘与按键修订合并。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-07 | <a name="ax2307-08621"></a>[RetNet](papers/README.md#ax2307-08621)<br>[arXiv 2307.08621](https://arxiv.org/abs/2307.08621) | 为不同头指定不同的指数衰减率，让各头保留不同时间尺度的历史。利用衰减的可分解性，把同一保留机制写成并行、逐步递推和分块递推三种形式，分别服务训练与生成。 |
| 2023-12 | <a name="ax2312-06635"></a>[门控线性注意力 / GLA](papers/README.md#ax2312-06635)<br>[ICML 2024](https://proceedings.mlr.press/v235/yang24ab.html) · [arXiv 2312.06635](https://arxiv.org/abs/2312.06635) | RetNet 为不同头预设衰减率，GLA 让当前输入决定各个通道遗忘多少。每步先缩放旧矩阵，再累加新的键值外积。用分块计算和局部高精度运算兼顾训练吞吐与长连乘的数值稳定性。 |

**对照问题**　让两条记录相隔同样多的词元，只改变中间是否出现“取消订单”。哪种机制能快速遗忘已取消的记录，同时保留其他订单？

<a name="delta-rule"></a>

#### 3.3　Delta Rule、门控纠错与单步表达能力

2021 年，[DeltaNet](#ax2102-11174) 定义了按预测误差写入的规则。2024 年 6 月的工作解决了如何并行执行，12 月的 GDN 又把整头遗忘与按键纠错结合。2025 年，DeltaProduct 允许一个词元连续更新多次，KDA 把遗忘控制细化到通道。KDA 的后续又分出独立擦写与旋转表示两支。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-06 | <a name="ax2406-06484"></a>[DeltaNet 并行算法](papers/README.md#ax2406-06484)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d13a3eae72366e61dfdc7eea82eeb685-Abstract-Conference.html) · [arXiv 2406.06484](https://arxiv.org/abs/2406.06484) | 连续的 delta 写入依赖前一步读数，直接实现需要串行更新。论文用紧凑 WY 表示组织一系列有序低秩变换，让一块内的更新可并行计算，使 2021 年提出的写入规则更容易大规模训练。 |
| 2024-12 | <a name="ax2412-06464"></a>[Gated DeltaNet / GDN](papers/README.md#ax2412-06464)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/28219) · [arXiv 2412.06464](https://arxiv.org/abs/2412.06464) | 把每头一个的遗忘门与按键纠错结合。先衰减整份旧状态，再读出当前键对应的值并按误差修订，既能清理一段过时历史，也能定向改写某条关联。论文比较了不同干扰类型下的召回。 |
| 2025-02 | <a name="ax2502-10297"></a>[DeltaProduct](papers/README.md#ax2502-10297)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117900) · [arXiv 2502.10297](https://arxiv.org/abs/2502.10297) | DeltaNet 对一个词元做一次定向修订，DeltaProduct 允许同一词元连续做多次广义 Householder 变换。若做 h 次，单步转移可写成对角矩阵加秩至多为 h 的修正项。<br>作者在有限精度下分析能跟踪的状态变换，并在状态跟踪、长度外推和语言建模上对比 DeltaNet。增加 h 能在一步里组合更多方向的变化，也增加每个词元的更新量。 |
| 2025-10 | <a name="ax2510-26692"></a>[Kimi Linear / KDA](papers/README.md#ax2510-26692)<br>Kimi Team 2025 技术报告 · [arXiv 2510.26692](https://arxiv.org/abs/2510.26692) | KDA 把 Gated DeltaNet 每头一个的遗忘系数细化到键的各通道。一次写入前，部分通道可保留旧信息，另一些通道快速衰减，再沿当前键的方向纠错。分块算法利用对角加低秩的转移结构并行训练。<br>Kimi Linear 主体采用三层 KDA 配一层全局 MLA，周期性回到逐词检索。在 1M 上下文、批量为 1 的测试中，预填充和逐词解码相对全 MLA 分别加速约 2.9 倍、2.2 倍。 |
| 2026-05 | <a name="ax2605-22791"></a>[Gated DeltaNet-2](papers/README.md#ax2605-22791)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/148191) · [arXiv 2605.22791](https://arxiv.org/abs/2605.22791) | KDA 用同一标量控制本次纠错中擦除和写入的幅度。GDN-2 在保留通道衰减的同时，给键侧擦除和值侧写入各配一个向量门。把两门约束为同一标量即可还原 KDA，论文给出对应的分块前向和反向算法。<br>在 1.3B 参数、100B FineWeb-Edu 词元的对照中，改进在 RULER 多键检索上尤其明显。作者另测了纯递推和保留全注意力层的混合配置。 |
| 2026-09 | <a name="ax2609-24797"></a>[Complex KDA](papers/README.md#ax2609-24797)<br>[UniReps Workshop 2026](https://openreview.net/forum?id=oH87e50jhD) · [arXiv 2609.24797](https://arxiv.org/abs/2609.24797) | Complex KDA 把通道门的范围扩至 [−1, 1]，把纠错系数扩至 [0, 2]。负门值能翻转方向，与一次 delta 反射组合即可表示二维旋转，单步转移仍有对角加秩一结构。<br>在 S₃、S₄ 群运算跟踪和周期音频续写实验中，同时放宽两种范围的长度外推表现最好。常规语言建模成绩与 KDA 基线接近，周期状态跟踪更能显示这种变化的效果。 |

**不同检索题会改变方法排序。** 在 Gated DeltaNet 论文的 1.3B 模型、零样本 S-NIAH 4K 实验中，找口令时 DeltaNet 得到 99.0 分，Gated DeltaNet 得到 91.4 分。改成从正文找数字，两者分别为 18.6 和 92.2 分。干扰内容和目标形式都会影响遗忘机制的收益。[原文表 2](https://arxiv.org/pdf/2412.06464v3#page=5) · [不同目标与长度的对照](reviews/causal-attention/evidence.md)

<a name="delta"></a>

**五种写入规则怎样处理地址变更？**

| 年份 | 机制 | 同一笔订单从杭州改到苏州时会发生什么？ |
| --- | --- | --- |
| 2020 | [Linear Attention](reviews/attention-history/history.md#note-19) | 两次写入都累加到矩阵，读回时可能同时含有两个地址。 |
| 2021 | [DeltaNet](reviews/attention-history/history.md#note-21) | 先读出旧地址，再根据与苏州的差异修订这个订单号对应的内容。 |
| 2024 | [Gated DeltaNet](reviews/attention-history/history.md#note-34) | 在定向纠错前衰减整个头的记忆，适合切换到新的一批订单。 |
| 2025 | [KDA](reviews/attention-history/history.md#note-39) | 同一头内各键通道可以有不同保留时间，允许部分记忆分量衰减得更慢。 |
| 2026 | [Gated DeltaNet-2](reviews/attention-history/history.md#note-42) | 分别调节沿键方向擦除多少旧内容，以及值的各分量写入多少新内容。 |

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

**对照问题**　固定状态字节数和训练词元数，把反复改写同一个键、在相似键之间查找、周期状态跟踪分开测。增加更新次数和放宽门的取值范围，分别能改善哪一项？

<a name="step"></a>

#### 3.4　更新步长、曲率与不确定性

同一条新证据要写多重？Exact Flow 求解连续写入方程，卡尔曼滤波衡量旧估计和新观测各有多可靠，预条件法参考各个方向累积的曲率。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-12 | <a name="neurips2026-154073"></a>[Exact Flow Linear Attention](papers/README.md#neurips2026-154073)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154073) · [arXiv 2512.12602](https://arxiv.org/abs/2512.12602) | 常见 delta 更新可看成连续写入动力学的一步显式欧拉近似。Exact Flow 利用秩一结构直接求出这段动力学的闭式解，消除该步的离散化误差，同时保持参数量、线性时间和分块并行形式。<br>作者用受扰动和高能量输入测试数值稳定性，再在语言建模与 MAD 合成任务上对照欧拉更新和状态空间模型。这里精确求解的是给定的连续更新方程。 |
| 2026-02 | <a name="icml2026-65832"></a>[Kalman Linear Attention](papers/README.md#icml2026-65832)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/65832) · [arXiv 2602.10743](https://arxiv.org/abs/2602.10743) | Kalman Linear Attention 在记忆值之外保留估计的不确定性。旧估计越可靠，新观测带来的修订通常越小。相同的输入残差在不同历史下因此可以触发不同强度的写入。<br>作者把卡尔曼滤波改写成信息形式，让相邻时间段的更新满足结合律，可用并行扫描训练。论文以现代状态空间模型和门控线性注意力为基线，评测离散词元操作与状态跟踪。 |
| 2026-04 | <a name="icml2026-63733"></a>[Preconditioned DeltaNet](papers/README.md#icml2026-63733)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/63733) · [arXiv 2604.21100](https://arxiv.org/abs/2604.21100) | 把写入键值关联看作在线最小二乘拟合时，不同键方向累积的观测量不同，统一步长可能让某些方向被过度修改。作者从精确预条件推导线性注意力与 delta 规则的联系，再用对角近似降低曲率估计成本。<br>论文给出 DeltaNet、GDN 和 KDA 的分块并行版本，在 340M 和 1B 模型上比较合成回忆与语言建模，检查按方向校正步长的收益。 |

**对照问题**　保持状态大小相近，分别增加重复键、观测噪声和输入幅度。哪种修正减少了覆盖旧值的次数，哪种主要避免单步更新失稳？

<a name="slots"></a>

#### 3.5　槽位、多份记忆与状态压缩

早期的 [ABC](#ax2110-02488) 探索有限记忆。GSA 和 GSA2 用槽位连接键和值，MoM 把写入分流到独立矩阵，CyFA 用相对年龄区分记录。SPARE 进一步问，每个矩阵实际需要保留多少维。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-09 | <a name="ax2409-07146"></a>[Gated Slot Attention / GSA](papers/README.md#ax2409-07146)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d3f39e51f5f634fb16cc3e658f8512b9-Abstract-Conference.html) · [arXiv 2409.07146](https://arxiv.org/abs/2409.07146) | 把记忆拆成从键到槽位、从槽位到值两步。查询先在有限个槽位上归一化，再读取槽中的内容，输入相关的遗忘门控制旧信息留多久，使槽数成为可调的记忆预算。 |
| 2025-02 | <a name="ax2502-13685"></a>[Mixture-of-Memories / MoM](papers/README.md#ax2502-13685)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10011646) · [arXiv 2502.13685](https://arxiv.org/abs/2502.13685) | 多条关联写进同一矩阵时，后写的内容可能覆盖旧记录。MoM 为 GLA 或 Gated DeltaNet 配置多份独立记忆，按内容路由词元，让共享记忆接收整条序列。<br>默认有四份可路由状态，每步更新其中两份和一份共享状态。作者改变记忆数、共享分支和路由负载来评估召回。算每步写入量要计三份，算常驻状态空间要计五份。 |
| 2026-09 | <a name="ax2609-36259"></a>[Cyclic Flow Attention / CyFA](papers/README.md#ax2609-36259)<br>[arXiv 2609.36259](https://arxiv.org/abs/2609.36259) | CyFA 用可学习的时钟同步移动键槽和值槽，把新内容写入相对年龄为零的槽位，再按内容查找。切换到绝对时钟坐标后，可用两组标量衰减递推实现同一运算，支持分块并行。<br>400M 模型消融中，槽数从 63 增到 127、255 时，召回均分依次为 26.68、33.25、34.83。固定时钟也会降低成绩，槽位数量和移动速度都会影响能分辨的历史（[表 4](https://arxiv.org/pdf/2609.36259v1#page=10)）。 |
| 2026-10 | <a name="ax2610-02816"></a>[Gated Slot Attention-2 / GSA2](papers/README.md#ax2610-02816)<br>[arXiv 2610.02816](https://arxiv.org/abs/2610.02816) | GSA2 将关联拆成“键到槽位”和“槽位到值”两段。前段用门控 Oja 规则修正键如何找到槽位，后段用门控 delta 规则改写该槽位返回的内容。两段共用同一套槽位表示。<br>在约 1.3B 参数、100B FineWeb-Edu 词元的实验中，作者对比单侧校正、两侧同规则和两侧互补规则，并改变槽数。默认 128 槽综合表现较好，双侧更新也增加了实际计算开销。 |
| 2026-11 | <a name="ax2611-07552"></a>[SPARE](papers/README.md#ax2611-07552)<br>[arXiv 2611.07552](https://arxiv.org/abs/2611.07552) | SPARE 用校准键估计各层各头的子空间，分配不同的秩，在压缩坐标里直接读写递推状态，并补偿投影改变键方向后引入的写入偏差。<br>首版表 1 用 1.3B 纯 Gated DeltaNet 做 512 道四选一查找题。原始 48 MiB 状态准确率为 70.51%，压至 6 MiB 后，SPARE 得到 56.84%，同预算直接裁剪坐标得到 23.44%（[首版表 1](https://arxiv.org/pdf/2611.07552v1#page=6)）。 |

**对照问题**　每步只激活两份状态与总共只保存两份状态占用的空间不同。固定全部常驻状态的字节数，多份低秩矩阵和单份高秩矩阵谁更能保留相似键？

<a name="loglinear"></a>

#### 3.6　对数增长的分层记忆

从固定矩阵转向按时间尺度分层，能把不同年龄的记录分开。固定特征宽度与块长时，单步读取量和状态数从常数增长到 $O(\log n)$，整段计算为 $O(n\log n)$。双侧版本再把一套层级锚在序列开头。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-06 | <a name="ax2506-04761"></a>[Log-Linear Attention](papers/README.md#ax2506-04761)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10007581) · [arXiv 2506.04761](https://arxiv.org/abs/2506.04761) | 固定大小的递推状态把远近信息写在一起。Log-Linear Attention 把最近的片段分开保存，较早的片段逐级合并，查询能从多个时间尺度读取历史。<br>固定特征宽度和块长，采用论文给出的增长规则时，状态数量和单步读取量随长度 n 对数增长，整段计算为 O(n log n)。作者在 Mamba-2 与 Gated DeltaNet 上实现了以矩阵乘为主的并行版本。 |
| 2026-11 | <a name="ax2611-18974"></a>[Bilateral Log-Linear Attention](papers/README.md#ax2611-18974)<br>[arXiv 2611.18974](https://arxiv.org/abs/2611.18974) | 原始 Log-Linear Attention 对近期内容保留更多细节。双侧版本新增一套以序列起点为锚的层级，合并两支因果读出，让开头和近邻都有较细分辨率。固定宽度和块长时，状态数仍按对数增长。<br>相对单向版本，多查询关联回忆（MQAR）平均准确率从 76.37% 升至 96.12%。在参数量近似匹配、长度 6,144 的六项 RULER 查找测试中，均分从 26.97% 升至 50.03%。 |

**对照问题**　当开头和结尾都有细粒度记录，位于中间的证据会怎样？固定总状态字节，再移动同一组键值对，能分离额外容量与分辨率分配的贡献。[证据位置实验](#evaluation)

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [状态空间模型与递推架构](#ssm)

<a name="ssm"></a>

### 4. 状态空间模型与递推架构（6 篇）

**固定大小的状态如何兼顾训练并行和逐步生成？** 把递推简写为 $h_t=A_t h_{t-1}+B_t x_t$，读出为 $y_t=C_t h_t$。过去输入对当前输出的影响由写入、沿途转移和当前读出共同决定。转移具有特定结构时，可以在训练时按块计算同一依赖关系，生成时只更新状态。[状态空间与注意力的联系](reviews/attention-history/lineages.md#route-16)

```text
状态空间  S4（2021）⇢ Mamba（2023）→ Mamba-2 / SSD（2024）→ Mamba-3（2026）
时间混合  RWKV（2023）→ RWKV-5/6（2024）→ RWKV-7（2025）
```

[选择性状态空间与结构化对偶](#mamba) · [RWKV 的时间混合与矩阵状态](#rwkv)

<a name="mamba"></a>

#### 4.1　选择性状态空间与结构化对偶

从 [S4](#ax2111-00396) 出发，Mamba 让输入决定何时写入与保留。Mamba-2 的 SSD 把特定递推展开为半可分矩阵，连接递推与结构化因果注意力。Mamba-3 进一步研究离散化与旋转能表示什么状态变化。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-12 | <a name="ax2312-00752"></a>[Mamba](papers/README.md#ax2312-00752)<br>[COLM 2024](https://openreview.net/forum?id=tEYskw1VY2) · [arXiv 2312.00752](https://arxiv.org/abs/2312.00752) | 让状态空间模型的写入、读出和离散化步长随输入变化，使模型能选择何时记住一个符号、何时忽略干扰。通过硬件感知的并行扫描训练这种输入相关的递推。 |
| 2024-05 | <a name="ax2405-21060"></a>[Mamba-2 / SSD](papers/README.md#ax2405-21060)<br>[ICML 2024](https://proceedings.mlr.press/v235/dao24a.html) · [arXiv 2405.21060](https://arxiv.org/abs/2405.21060) | 通过半可分矩阵，建立特定选择性状态空间模型与结构化掩码注意力之间的对偶。Mamba-2 每头使用标量乘单位阵的状态转移，块内做矩阵乘，块间传状态，兼顾训练并行与递推解码。 |
| 2026-03 | <a name="ax2603-15569"></a>[Mamba-3](papers/README.md#ax2603-15569)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10010352) · [arXiv 2603.15569](https://arxiv.org/abs/2603.15569) | Mamba-3 从状态空间模型的离散化推导更灵活的递推，用复数状态表示旋转，再以多输入多输出（MIMO）更新提高硬件利用率。论文同时测状态跟踪、检索和语言建模。<br>在 1.5B 规模上，基础版本的下游平均准确率比受测 Gated DeltaNet 高 0.6 个百分点，MIMO 版再提高 1.2 个百分点。另一个状态大小实验中，用 Mamba-2 一半的状态规模获得了相近困惑度。 |

**对照问题**　控制每层状态字节和训练预算，分别测周期跟踪、随机查找和逐词解码延迟。复数状态在周期任务上的收益能否延伸到自然文本？[另一种旋转机制](#delta-rule)

<a name="rwkv"></a>

#### 4.2　RWKV 的时间混合与矩阵状态

RWKV 的主线是让历史如何进入当前表示。早期按时间衰减聚合，5/6 引入矩阵状态和动态混合，7 允许根据当前上下文移除一条旧关联。它和 [GDN](#ax2412-06464) 都用到了定向纠错，门与投影的组织方式各异。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-05 | <a name="ax2305-13048"></a>[RWKV](papers/README.md#ax2305-13048)<br>[Findings of EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.936/) · [arXiv 2305.13048](https://arxiv.org/abs/2305.13048) | 以带时间衰减的键值加权和混合历史，再由当前输入控制输出。训练时可以沿序列并行，生成时只更新固定大小的状态，论文还验证了这类循环模型向更大参数规模扩展的可行性。 |
| 2024-04 | <a name="ax2404-05892"></a>[RWKV-5/6](papers/README.md#ax2404-05892)<br>[COLM 2024](https://openreview.net/forum?id=soz1SEiPeq) · [arXiv 2404.05892](https://arxiv.org/abs/2404.05892) | RWKV-5 将时间混合的记忆扩展为多头矩阵状态，RWKV-6 进一步让混合系数和衰减随输入改变。前者扩展同一头内能表示的关联，后者允许同一通道按内容调节保留时间。 |
| 2025-03 | <a name="ax2503-14456"></a>[RWKV-7](papers/README.md#ax2503-14456)<br>[COLM 2025](https://openreview.net/forum?id=ayB1PACN5j) · [arXiv 2503.14456](https://arxiv.org/abs/2503.14456) | RWKV-7 用广义 delta 规则更新矩阵状态。向量门控制旧状态衰减，上下文决定学习率，移除旧关联和写入新内容可以沿不同方向进行。这样一次更新就能改变状态的方向，同时支持并行训练。<br>论文分别分析形式语言中的状态跟踪能力和真实语料上的语言建模。作者公布了 3.1T 词元的多语语料清单，并训练四个规模从 0.19B 到 2.9B 的模型。 |

**对照问题**　固定每步读写量，连续更新同一个键和一次写入大量不同键时，动态衰减与定向擦除各自减少了哪些错误？[关联回忆与容量](#capacity)

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [KV Cache 共享与压缩](#cache)

<a name="cache"></a>

### 5. KV Cache 共享与压缩（16 篇）

**同一份历史要存几份、留多长、每条用几位？** SnapKV 挑位置，MLA 压缩单个位置的表示，YOCO、LCKV 和 CLA 减少层与层之间的重复存储。可以把一份常规缓存展开成四个乘数来读这些论文，分别是**独立缓存层数 × 保留位置数 × 每位置元素数 × 每元素字节数**。共享、驱逐、低秩投影和量化各自动了不同的乘数。

```text
头与表示  MHA（2017）→ MQA（2019）→ GQA（2023）    MLA（2024）∥ TPA（2025）
跨层共享  YOCO ∥ LCKV ∥ CLA（2024）⇢ KV 与路由联合共享（2026）
保留位置  H₂O ∥ StreamingLLM（2023）⇢ LESS ∥ SnapKV（2024）⇢ CapKV（2026）
数值精度  KIVI（2024）⇢ KVTC（2025）∥ ODM-KV（2026）
```

[按头共享、潜变量与张量分解](#representation) · [跨层共享 KV](#kv-layers) · [位置驱逐与被删内容的补偿](#eviction) · [量化、闲置缓存与按位置分配位宽](#precision)

<a name="representation"></a>

#### 5.1　按头共享、潜变量与张量分解

GQA 让多个查询头共用一组键值，H₂O 进一步决定留下哪些历史位置。用一个简化例子看两者的差别。若有 32 个查询头，K 与 V 的头维度均为 128，每个元素 2 字节，则标准 MHA 每层每个 token 需要 16 KiB 的 KV。改成 8 组 GQA 后是 4 KiB，改成单组 MQA 是 512 B。H₂O 改变的是这个数字还要乘以多少个位置。算例仅计 K 与 V 张量。[共享方式与公式](reviews/attention-history/lineages.md#heads)

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-05 | <a name="ax2305-13245"></a>[GQA](papers/README.md#ax2305-13245)<br>[EMNLP 2023](https://aclanthology.org/2023.emnlp-main.298/) · [arXiv 2305.13245](https://arxiv.org/abs/2305.13245) | MQA 让所有查询头共用一套 KV，GQA 则把查询头分组，组内共享。作者还把原有多头模型的键值投影按组平均，再继续训练，让已有检查点也能调节解码带宽与模型质量的取舍。 |
| 2024-05 | <a name="ax2405-04434"></a>[DeepSeek-V2 / MLA](papers/README.md#ax2405-04434)<br>DeepSeek-AI 2024 技术报告 · [arXiv 2405.04434](https://arxiv.org/abs/2405.04434) | MLA 把同一位置各头的内容键值联合压缩成低维向量，另存携带 RoPE 的位置分量。解码时可将部分升维映射并入查询和输出投影，使每个位置占用更少缓存，同时还能逐位置打分。 |
| 2024-12 | <a name="ax2412-19437"></a>[DeepSeek-V3](papers/README.md#ax2412-19437)<br>DeepSeek-AI 2024 技术报告 · [arXiv 2412.19437](https://arxiv.org/abs/2412.19437) | 将 MLA 用在大规模混合专家语言模型中，并结合负载均衡、多 token 预测和低精度训练。报告展示了压缩 KV 如何与专家并行及训练系统协同，整模型成绩同时受到这些设计的影响。 |
| 2025-01 | <a name="ax2501-06425"></a>[Tensor Product Attention / TPA](papers/README.md#ax2501-06425)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119152) · [arXiv 2501.06425](https://arxiv.org/abs/2501.06425) | TPA 把每个词元的多头 Q、K、V 写成若干个外积之和。每一项有一个描述各个头的向量和一个描述通道的向量，两者都由当前输入生成。解码时只缓存 K、V 的因子。<br>以一个有 H 个头、每头 d 维的键为例，秩为 r 时需存 r(H+d) 个数，完整键需 Hd 个。作者在兼容 RoPE 的 T6 模型上与 MHA、MQA、GQA 和 MLA 比较困惑度与下游成绩。 |

**压缩 KV 对精度有多大影响？** DeepSeek-V2 附录 D 的小型 MoE 对照里，MHA 换成 MLA 后，每个 token 的缓存元素从 110.6K 降到 15.6K，MMLU 从 48.7 变为 50.0。两者分别激活 2.5B 和 2.4B 参数，同为 1.33T 训练 token。论文比较 MQA、GQA 和 MHA 时另用了约 7B 的稠密模型，四种方法的名次需要在同一骨干上比较。[原文表 8–9](https://arxiv.org/pdf/2405.04434v5#page=31) · [完整实验条件](reviews/causal-attention/evidence.md)

**对照问题**　GQA 复用整组键值，MLA 与 TPA 保留不同形式的因子。固定实际缓存字节并计入恢复表示的计算，哪种设计在不同批量下更快？[MLA 表示探针](#attractors)

<a name="kv-layers"></a>

#### 5.2　跨层共享 KV

缓存共享要先回答哪一层产生键值。YOCO 让上层从同一份历史读，CLA 让相邻层成组共享，LCKV 则涉及下层如何使用上层提供的历史。训练时能否一次并行生成这些键值，取决于依赖方向。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-05 | <a name="ax2405-05254"></a>[YOCO](papers/README.md#ax2405-05254)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html) · [arXiv 2405.05254](https://arxiv.org/abs/2405.05254) | 先由下半部的自解码器产生一份全局 KV，再让上半部各层通过交叉注意力重复查询。提示预填充在构建共享缓存后即可提前结束，省去为每个上层分别生成整段缓存的工作。 |
| 2024-05 | <a name="ax2405-10637"></a>[LCKV](papers/README.md#ax2405-10637)<br>[ACL 2024](https://aclanthology.org/2024.acl-long.602/) · [arXiv 2405.10637](https://arxiv.org/abs/2405.10637) | 将多数层的查询接到少数上层产生的 KV 上，减少需要独立缓存的层数。由于较低层会依赖较高层的历史表示，作者设计了相应的训练和预填充方法来处理跨层依赖。 |
| 2024-05 | <a name="ax2405-12981"></a>[CLA](papers/README.md#ax2405-12981)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9e23d020c18e4c40d81c6a0fc7a46f68-Abstract-Conference.html) · [arXiv 2405.12981](https://arxiv.org/abs/2405.12981) | 让相邻层沿用同一层生成的键和值，同时各自生成查询。跨层共享可以与 GQA 的组内共享叠加，一项减少独立缓存的层数，另一项减少每层的 KV 头数。 |
| 2024-10 | <a name="ax2410-14442"></a>[跨层 KV 共享对照](papers/README.md#ax2410-14442)<br>[NAACL 2025](https://aclanthology.org/2025.naacl-short.34/) · [arXiv 2410.14442](https://arxiv.org/abs/2410.14442) | 把跨层 KV 共享方案按哪些层产生缓存、哪些查询读取缓存放进同一套对照。强压缩时，受测模型中共享上层 KV 的方案质量较好，同时增加训练成本和预填充延迟。 |

**对照问题**　在共享层数相同的设置中，谁需要重复执行部分预填充？若各层仍可以重新选择位置，共享表示的损失比直接共享下标小多少？[逐层重选算例](#sharing)

<a name="eviction"></a>

#### 5.3　位置驱逐与被删内容的补偿

H₂O 看历史累计权重，StreamingLLM 保护起始位置，SnapKV 从提示末段推断后续需要。LESS 额外维护一份递推摘要，CapKV 关注保留集合能覆盖多少不同的信息方向。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-06 | <a name="ax2306-14048"></a>[H₂O](papers/README.md#ax2306-14048)<br>[NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html) · [arXiv 2306.14048](https://arxiv.org/abs/2306.14048) | 观察到少数历史位置反复获得较高注意力。H₂O 在固定缓存预算内保留近期位置和累计权重较大的旧位置，逐步驱逐其余 KV。很久以后才首次被问及的内容更容易受损。 |
| 2023-09 | <a name="ax2309-17453"></a>[StreamingLLM](papers/README.md#ax2309-17453)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/18794) · [arXiv 2309.17453](https://arxiv.org/abs/2309.17453) | 发现即使开头几个词语义很弱，很多头仍长期给它们分配权重。把这些汇聚位置与最近的滑窗一起保留，可稳定流式生成的困惑度。窗口外已丢弃的正文仍然无法逐词回查。 |
| 2024-02 | <a name="dong24f"></a>[LESS](papers/README.md#dong24f)<br>[ICML 2024](https://proceedings.mlr.press/v235/dong24f.html) · [arXiv 2402.09398](https://arxiv.org/abs/2402.09398) | 当逐位置缓存驱逐旧词时，把这些词的贡献写入固定大小的递推状态。后续查询同时读取留下的精确 KV 和被驱逐内容的近似摘要，缓解需要综合许多历史位置时的信息损失。 |
| 2024-04 | <a name="ax2404-14469"></a>[SnapKV](papers/README.md#ax2404-14469)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract-Conference.html) · [arXiv 2404.14469](https://arxiv.org/abs/2404.14469) | 用提示末尾的一小段查询估计各头在生成时可能回看的位置，再通过池化保留高分位置及其邻域。压缩发生在生成开始前，选择效果取决于末段查询能否代表后续需求。 |
| 2026-04 | <a name="icml2026-66558"></a>[CapKV](papers/README.md#icml2026-66558)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/66558) · [arXiv 2604.25975](https://arxiv.org/abs/2604.25975) | 多条 KV 即使各自权重都高，也可能只传递相近信息。CapKV 在注意力的线性高斯近似下，以保留子集和预测之间的互信息为目标，用对数行列式衡量整组记录覆盖的信息方向。<br>实际驱逐时用统计杠杆分数近似选择，降低逐个尝试子集的成本。作者用同一目标解释多种已有策略，并在多模型长文任务中比较固定缓存预算下的生成质量。 |

**对照问题**　若第一次提问后再问完全不同的细节，第一问选出的缓存会损失多少信息？把共享前缀下多次查询的最差成绩与平均成绩一起记录。

<a name="precision"></a>

#### 5.4　量化、闲置缓存与按位置分配位宽

KIVI 面向每一步正在读写的键和值，KVTC 利用请求暂停时的编码机会，ODM-KV 让不同位置分配不同位宽，分配零位即可驱逐。三者需要计入的解码恢复成本不同。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-02 | <a name="ax2402-02750"></a>[KIVI](papers/README.md#ax2402-02750)<br>[ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html) · [arXiv 2402.02750](https://arxiv.org/abs/2402.02750) | 键的异常值往往集中在固定通道，值的分布则更适合逐 token 处理。KIVI 对两者采用不同的分组方式做低比特量化，保留一段高精度近期缓存，在已有模型上减少解码显存。 |
| 2025-11 | <a name="iclr2026-10008708"></a>[KVTC](papers/README.md#iclr2026-10008708)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10008708) · [arXiv 2511.01815](https://arxiv.org/abs/2511.01815) | 对话暂停后，前缀 KV 可能要长时间等待复用。KVTC 先用主成分分析去除通道相关性，再按分量分配量化精度，最后用熵编码压缩，等请求恢复时解码还原。<br>作者在 Llama 3、Mistral NeMo 和 R1-Qwen 2.5 上评测推理与长文任务，报告部分配置可压缩约 20 倍。服务端节省的是闲置缓存的保存和传输空间，复用延迟还包括恢复时间。 |
| 2026-12 · 会 | <a name="neurips2026-153808"></a>[KV 压缩与输出失真最小化](papers/README.md#neurips2026-153808)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153808) | ODM-KV 用一阶扰动估计每条 KV 压缩后会引起多大的注意力输出变化，在平均位宽预算内按位置分配精度。分配 0 bit 就相当于驱逐，删除和量化可以联合优化。<br>在 Llama-3.1-8B-Instruct 与 Qwen3-8B 的 LongBench、RULER 评测中，平均 2 bit 的成绩接近统一 4 bit。平均降至 1 bit 时，相对统一量化和直接驱逐的优势更明显。 |

**对照问题**　把量化参数、未压缩尾部和混合位宽的索引一同计入，平均 2 bit 能节省多少显存？缓存反复恢复时，需要多少次前缀复用才能抵消编码耗时？

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [混合注意力与架构搜索](#hybrid)

<a name="hybrid"></a>

### 6. 混合注意力与架构搜索（14 篇）

**在哪些层和哪些词元上保留逐位置读取？** 问“现在寄到哪里”可以读压缩后的最新状态，问“周一写的是什么”可能需要原文。混合模型把有限的精读预算分给不同层、不同词元，有些还允许当前层从早期层直接取回特征。

```text
层间混合  线性记忆 + 滑窗 → Based（2024）    Mamba + Transformer → Jamba（2024）
          KDA + MLA → Kimi Linear（2025）    稀疏 + 线性 → MiniCPM-SALA（2026）
布局选择  混合比例实验 ∥ KL 选层（2025）⇢ 滑窗选层 ∥ DASH（2026）
层内混合  NHA（融合槽位与原词，2025）∥ STILL ∥ NAtS-L（逐词路由，2026）
跨层聚合  AttnRes ⇢ Depth Hybrid Attention（2026）
```

[按层混合、局部窗口与前馈专家](#mix-layers) · [模型转换与自适应选层](#search) · [层内融合与逐词路由](#mix-tokens) · [沿网络深度读取](#depth)

<a name="mix-layers"></a>

#### 6.1　按层混合、局部窗口与前馈专家

Based 给线性摘要配局部窗口，Jamba 和 Samba 将状态空间模型与注意力组合。前馈 MoE 决定调用哪些参数，[MoM](#ax2502-13685) 选择更新哪份记忆，[MoBA](#ax2502-13189) 选择读取哪些历史块。三者的路由对象各异。[Kimi Linear](#ax2510-26692) 又把全局层比例与实际吞吐放在一起比较。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-02 | <a name="ax2402-18668"></a>[Based](papers/README.md#ax2402-18668)<br>[ICML 2024](https://proceedings.mlr.press/v235/arora24a.html) · [arXiv 2402.18668](https://arxiv.org/abs/2402.18668) | 用二阶 Taylor 特征汇总整个前缀，再用小滑窗保留局部细节。作者分别改变特征维度与窗口宽度，测量在给定状态字节数下可以找回多少关联，以及生成吞吐会受到多大影响。 |
| 2024-03 | <a name="ax2403-19887"></a>[Jamba](papers/README.md#ax2403-19887)<br>[arXiv 2403.19887](https://arxiv.org/abs/2403.19887) | 将多数 Mamba 层与少量 Transformer 层交错排列，再在部分前馈层使用混合专家。递推层控制长序列状态开销，注意力层保留逐位置访问，专家路由则调节每个 token 使用的参数量。 |
| 2024-06 | <a name="ax2406-07522"></a>[Samba](papers/README.md#ax2406-07522)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/29115) · [arXiv 2406.07522](https://arxiv.org/abs/2406.07522) | 让选择性状态空间层负责跨窗口传播，让滑窗注意力层负责近期词之间的精细匹配。作者在短序列训练后延长测试输入，分别观察语言建模损失和记忆检索随距离的变化。 |
| 2025-03 | <a name="ax2503-05447"></a>[Linear-MoE](papers/README.md#ax2503-05447)<br>[ICLR SCOPE Workshop 2025](https://openreview.net/forum?id=HKIvuZxGbl) · [arXiv 2503.05447](https://arxiv.org/abs/2503.05447) | Linear-MoE 在同一训练框架中组合线性序列层、全注意力层和前馈专家。序列层决定词元能读到哪些历史，专家路由决定处理该词元时调用哪些前馈参数。<br>作者使用 15B 和 100B 两档训练词元预算，混合配置每四层放一层标准 Transformer-MoE，通常优于纯线性配置。单张 A800 80GB、批量 16 的小模型实验中，Basic LA 的解码优势在 16K 以后更明显。 |
| 2025-07 | <a name="ax2507-06457"></a>[Hybrid Linear Attention](papers/README.md#ax2507-06457)<br>[arXiv 2507.06457](https://arxiv.org/abs/2507.06457) | 作者训练 72 个模型，在六种线性机制、五种混合比例下考察增加全注意力层的收益。两档实验分别用 340M 参数和 20B 训练词元、1.3B 参数和 100B 训练词元。<br>纯线性模型的排名在混合后会变化。改变层比例时，平均语言建模损失相对平稳，关联回忆却对全注意力层数量更敏感。选配比要同时看整体预测和需要精确找回旧值的位置。 |

**对照问题**　全局层减半时，整段计算仍包含全局层的二次项。固定总训练算量，怎样分配层数与宽度才能兼顾下一词预测和多键查找？[Kimi 层比例与分任务实验](#kimi)

<a name="search"></a>

#### 6.2　模型转换与自适应选层

给定一个预训练模型，先决定哪些层保留全局读取，再让替换后的结构适应新输入。候选可按检索成绩、输出分布偏移或可微目标来选。选层成本、转换后的即时损失和继续训练后能恢复多少，是三个不同的量。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-12 | <a name="iclr2026-10009449"></a>[KL-Guided Layer Selection](papers/README.md#iclr2026-10009449)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10009449) · [arXiv 2512.20569](https://arxiv.org/abs/2512.20569) | 预训练 Transformer 转成混合模型时，先用少量通用文本训练，通过输出分布的 KL 散度估计替换各层的敏感度，据此决定哪些层改用线性注意力。<br>选层后依次迁移注意力权重、对齐隐藏状态、匹配输出分布并短暂微调。作者将这种方法与固定比例均匀插层、依赖专用诊断数据的选层方法对照，检查通用语料上的敏感度能否预测最终表现。 |
| 2026-02 | <a name="ax2602-11761"></a>[MiniCPM-SALA](papers/README.md#ax2602-11761)<br>MiniCPM Team 2026 技术报告 · [arXiv 2602.11761](https://arxiv.org/abs/2602.11761) | MiniCPM-SALA 从已有 Transformer 转换出 9B 混合模型。选层算法按约 1∶3 配置 InfLLM-V2 稀疏层和 Lightning Attention 线性层，配合混合位置编码 HyPE 与继续训练，让部分层保留远程精读能力。<br>作者估算转换训练较从头训练节省约 75% 成本。在单张 A6000D、256K 输入的测试中，推理速度最高达到全注意力对照的 3.5 倍。 |
| 2026-02 | <a name="ax2602-15763"></a>[GLM-5](papers/README.md#ax2602-15763)<br>GLM-5-Team 2026 技术报告 · [arXiv 2602.15763](https://arxiv.org/abs/2602.15763) | GLM-5 采用 DSA。报告还用 40 层 GLM-9B 做架构选择实验，比较固定交替滑窗、搜索滑窗位置和递推混合，分别测直接转换与继续训练后的变化。<br>在追加训练后的 128K 评测中，搜索滑窗与 SimpleGDN 在 RULER 上分别为 69.59、67.03 分，在 RepoQA 上分别为 51.17、58.50 分。任务改变后两者排名互换，层位搜索所用的任务也影响判断。 |
| 2026-05 | <a name="ax2605-20936"></a>[DASH](papers/README.md#ax2605-20936)<br>[arXiv 2605.20936](https://arxiv.org/abs/2605.20936) | 全注意力层与线性层放在哪里，逐个布局重新训练代价很高。DASH 先让候选算子对齐教师模型，再冻结骨干和候选权重，只优化控制逐层选择的连续参数，最后确定离散架构。<br>作者报告一次搜索使用 12.3M 词元，在单张 RTX Pro 6000 上约需 20 分钟。评估从原始检查点转成可用模型的总成本，还要计入前期候选对齐和选定结构后的蒸馏。 |

**只换层位会怎样？** GLM-5 报告在 40 层 GLM-9B 上保留一半全局层，另一半使用 4,096 词元滑窗。固定交替与搜索层位在直接转换后的 RULER 128K 上分别为 6.51 和 53.95 分。以 64K 长度继续训练 190B token 后，分数变成 44.93 和 69.59。搜索与评测都用了 RULER 任务族，换任务后还需单独比较。[原文表 4–5](https://arxiv.org/pdf/2602.15763v2#page=6) · [HELMET 与 RepoQA 对照](reviews/causal-attention/evidence.md)

**对照问题**　如果用 RULER 选择层位，再用代码库查找和真实文档问答评测，同一布局是否仍然领先？继续训练预算增加时，固定交替与搜索布局的差距怎样变化？

<a name="mix-tokens"></a>

#### 6.3　层内融合与逐词路由

NHA 把长期槽位和短期原词放在同一份归一化分布里。NAtS-L 与 STILL 把决策前移，先决定哪些词值得留下独立 KV。路由发生在写入时还是查询时，决定了做选择时能看到多少信息。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-10 | <a name="acl2026-acl176"></a>[Native Hybrid Attention / NHA](papers/README.md#acl2026-acl176)<br>[ACL 2026](https://aclanthology.org/2026.acl-long.176/) · [arXiv 2510.07019](https://arxiv.org/abs/2510.07019) | NHA 用线性递推更新长期键值槽，把槽位与短期滑窗内逐词保存的 KV 放进同一次 softmax。每个词元、每个头都可以按当前查询在两类记忆之间分配权重，省去额外的融合参数。<br>改变各层窗口大小就能调整保留多少原始记录。作者在关联回忆和常识推理上与 Transformer 及其他混合模型比较，还验证了把已有预训练模型转换成这种结构的可行性。 |
| 2026-02 | <a name="icml2026-62207"></a>[NAtS-L](papers/README.md#icml2026-62207)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/62207) · [arXiv 2602.03681](https://arxiv.org/abs/2602.03681) | 与 Kimi Linear 的按层分工相比，NAtS-L 将决定细化到同层的单个词元。路由器学习哪些信息只在近期有用，可交给 Gated DeltaNet 汇总，哪些信息未来还要精确查找，需要单独保存 KV。<br>搜索对象由层数比例变成不同词元的处理方式。即使两段提示等长，它们保留的逐词记录数也可以不同，因此评估时要同时看召回表现和实际缓存量。 |
| 2026-02 | <a name="neurips2026-149260"></a>[STILL](papers/README.md#neurips2026-149260)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149260) · [arXiv 2602.02180](https://arxiv.org/abs/2602.02180) | STILL 利用滑窗内的注意力计算估计词元的全局显著性，把重要位置留下供稀疏 softmax 精读，其余内容交给线性分支汇总，适合转换已有预训练模型。<br>为减轻转换带来的特征变化，NP-Map 分开处理向量方向和长度，再把预训练表示的范数补回。训练和推理都采用分块并行与延迟选择，实验分别检查常识推理和长文检索。 |

**同一笔订单，哪一步决定还能不能看到旧地址？** [Kimi Linear](#ax2510-26692) 先在架构里指定保留完整记录的层。[NAtS-L](#icml2026-62207) 在词元经过这一层时决定要不要为它保留独立 KV。[NHA](#acl2026-acl176) 给近期原词留出窗口，等问题出现时，再让查询在窗口与长期槽位之间分配权重。地址一旦移出窗口，后续查询能否找到它便取决于槽位里还保留了哪些细节。

**对照问题**　固定每层平均缓存字节，先写入一段历史，再随机决定追问最新值还是旧值。显著性选择和滑窗保留分别在哪种提问下容易漏掉证据？

<a name="depth"></a>

#### 6.4　沿网络深度读取

序列注意力在同一层寻找过去的位置，深度注意力在同一位置选择过去的层。AttnRes 改变残差如何汇总，DHA 进一步区分不同类型的层，处理混合模型里表示来源不同的问题。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-03 | <a name="ax2603-15031"></a>[Attention Residuals / AttnRes](papers/README.md#ax2603-15031)<br>Kimi Team 2026 技术报告 · [arXiv 2603.15031](https://arxiv.org/abs/2603.15031) | PreNorm 残差逐层等权累加，深层中新输出相对已有表示的占比会缩小。AttnRes 在同一词元的不同深度上做 softmax，让每层按内容选择早期输出。分块版先在组内累加，再跨组读取，减少保存和搬运中间表示的开销。<br>作者将其用于总参数 48B、激活 3B 的 Kimi Linear，预训练 1.4T 词元，观察到不同深度的输出幅度和梯度分布更均匀。 |
| 2026-12 | <a name="ax2612-09634"></a>[Depth Hybrid Attention](papers/README.md#ax2612-09634)<br>[arXiv 2612.09634](https://arxiv.org/abs/2612.09634) | 混合模型中，全注意力层和递推层保存历史的方式不同。DHA 在沿时间读取之前，先按注意力类型把浅层特征分组保存，再为各类层分别设计跨层路由，选择当前词元要复用的早期表示。<br>这种设计增加了同一位置能访问的网络深度，同时控制沿时间增长的缓存。作者在多种混合骨干上，用短文和长文基准分别与全注意力、常规混合架构对照。 |

**对照问题**　固定时间方向的 KV 预算，再计入前向和反向中保留的跨层表示。按层类型分组后，哪些深度的特征对长文检索最重要？[模型中的组合](#kimi)

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [位置编码与长上下文](#context)

<a name="context"></a>

### 7. 位置编码与长上下文（14 篇）

**怎样扩展位置范围，历史由谁保存，又怎样测出真正可用的长度？** 长文中的证据可能从未进入缓存，也可能已经存下、却因位置或匹配方式而找不到。先看模型如何表示距离，再看跨段记忆保留了什么，最后用只改变证据位置或字面重合程度的实验定位问题。

```text
位置范围  RoPE（2021）→ 位置插值（2023）⇢ YaRN（2023）∥ LongRoPE（2024）∥ Tree RoPE（2026）
跨段记忆  Transformer-XL（2019）⇢ Infini-attention ∥ TTT ∥ Titans（2024）
检索原文  RETRO（2021）∥ Memorizing Transformers（2022）⇢ GCA（2024）
有效长度  Lost in the Middle ∥ LongBench（2023）⇢ RULER（2024）⇢ NoLiMa（2025）⇢ LongBench Pro（2026）
```

[RoPE 插值、分频缩放与多尺度位置](#position) · [跨段压缩、在线学习与历史块检索](#long-memory) · [证据位置、字面匹配与全文理解](#evaluation)

<a name="position"></a>

#### 7.1　RoPE 插值、分频缩放与多尺度位置

对 [RoPE](#ax2104-09864) 的位置坐标统一缩小，能把远端位置映回训练范围，也会缩小相邻位置的相位差。YaRN 和 LongRoPE 让不同频率或维度承担不同的缩放量。Tree RoPE 从训练时就组合多个尺度的位置分量。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-06 | <a name="ax2306-15595"></a>[位置插值 / PI](papers/README.md#ax2306-15595)<br>[arXiv 2306.15595](https://arxiv.org/abs/2306.15595) | 线性缩小长序列的位置坐标，使 RoPE 看到的最大位置落回训练范围，再用长样本短暂微调。代价是相邻位置的相位差也随之缩小，由此引出后续按频率分别缩放的方案。 |
| 2023-08 | <a name="ax2309-00071"></a>[YaRN](papers/README.md#ax2309-00071)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/17499) · [arXiv 2309.00071](https://arxiv.org/abs/2309.00071) | 统一压缩位置会同时影响近距离顺序和远距离范围。YaRN 按 RoPE 频率分段处理，高频保留更多局部变化，低频承担更多插值，并调整注意力尺度以适应更长的序列。 |
| 2024-02 | <a name="ax2402-13753"></a>[LongRoPE](papers/README.md#ax2402-13753)<br>[ICML 2024](https://proceedings.mlr.press/v235/ding24i.html) · [arXiv 2402.13753](https://arxiv.org/abs/2402.13753) | 搜索各旋转维度适合的插值比例，并允许开头一段位置采取不同处理。结合分阶段扩窗与短上下文回调，研究怎样在扩大最大位置范围的同时保留短文能力。 |
| 2026-12 · 会 | <a name="neurips2026-155984"></a>[Tree RoPE](papers/README.md#neurips2026-155984)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155984) | Tree RoPE 把位置拆成多个尺度的分量，组合各分量产生旋转编码，再通过位置偏移训练让模型见到更多相位组合。长文外推可以复用短序列中学过的局部位置关系。<br>1.2B 模型从头以长度 512 训练，32K 困惑度从标准 RoPE 的 4,532.21 降到 149.96。另测口令查找，8K 准确率为 58.4%，16K 为 38.1%。两项指标分别衡量预测和精确查找。 |

**对照问题**　保持模型、训练长度和适配词元数可比，同时报告短句顺序辨认、长文困惑度及口令查找。最大可输入长度增加后，哪个距离段先出现精度下降？

<a name="long-memory"></a>

#### 7.2　跨段压缩、在线学习与历史块检索

从 [Transformer-XL](#ax1901-02860) 的段间复用和 [RETRO](#ax2112-04426) 的外部检索出发，模型有两种办法回看远处。前者可把跨段内容写入统计量或在线更新的参数，后者可把相关原文调回有限窗口。GCA 还让后续预测损失直接训练历史块检索器。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-04 | <a name="ax2404-07143"></a>[Infini-attention](papers/README.md#ax2404-07143)<br>[arXiv 2404.07143](https://arxiv.org/abs/2404.07143) | 在当前片段内做因果 softmax 注意力，把旧片段写入固定大小的矩阵记忆。可学习的门融合两路读数，让新查询同时利用近处原文与远处摘要，跨段历史共享同一份容量。 |
| 2024-07 | <a name="ax2407-04620"></a>[TTT](papers/README.md#ax2407-04620)<br>[ICML 2025](https://proceedings.mlr.press/v267/sun25h.html) · [arXiv 2407.04620](https://arxiv.org/abs/2407.04620) | 把隐状态设成一个小模型的参数，每读入一段内容就用自监督目标更新这些参数，再用更新后的模型回答查询。比较线性层和多层感知机两种记忆，并以小批量更新提高并行度。 |
| 2024-10 | <a name="hu25v"></a>[Causal Retrieval / GCA](papers/README.md#hu25v)<br>[ICML 2025](https://proceedings.mlr.press/v267/hu25v.html) · [arXiv 2410.01651](https://arxiv.org/abs/2410.01651) | Grouped Cross Attention 把文本切成块，用已经读完的内容检索更早的历史块，再把检索结果放进固定窗口，辅助预测后续词元。检索器直接从后续词的自回归损失学习，训练时遵守因果顺序。<br>在长度达到训练长度 1,000 倍的 16M 口令查找实验中，准确率接近满分。该任务只需返回一条指定记录，跨多个远端片段综合推理还需要单独评测。 |
| 2024-12 | <a name="ax2501-00663"></a>[Titans](papers/README.md#ax2501-00663)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119639) · [arXiv 2501.00663](https://arxiv.org/abs/2501.00663) | 用在线更新的神经网络保存长期记忆，按新输入引起的预测误差调节写入，并用动量与遗忘控制更新。比较把长期记忆接成额外上下文、门控分支或独立层三种方案。 |

**对照问题**　把订单地址先后改三次，分别问最新值、每次变更和原句。固定查询耗时后，哪类问题最需要保留能逐字回读的历史？[稀疏选择](#native)

<a name="evaluation"></a>

#### 7.3　证据位置、字面匹配与全文理解

位置插值扩展了模型可接受的输入范围。把同一份证据从文章开头移到中间，再移到末尾，就能测出模型对位置的依赖。把单篇问答换成多文档综合，考验的还包括能否把几处证据联系起来。Lost in the Middle 和 LongBench 分别给出了这两种检验方式。 RULER 控制合成任务的复杂度，NoLiMa 减少词面重合，LongBench Pro 进一步标记解题是否需要整篇材料。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-07 | <a name="ax2307-03172"></a>[Lost in the Middle](papers/README.md#ax2307-03172)<br>[TACL 2024](https://aclanthology.org/2024.tacl-1.9/) · [arXiv 2307.03172](https://arxiv.org/abs/2307.03172) | 在多文档问答和键值查找中保持答案内容固定，只改变证据在上下文中的位置。多个受测模型在开头或末尾表现更好，中间更差，揭示只报告最大窗口会掩盖位置敏感性。 |
| 2023-08 | <a name="ax2308-14508"></a>[LongBench](papers/README.md#ax2308-14508)<br>[ACL 2024](https://aclanthology.org/2024.acl-long.172/) · [arXiv 2308.14508](https://arxiv.org/abs/2308.14508) | 将中英文的 21 个数据集整理成六类长上下文任务，覆盖单文档与多文档问答、摘要、少样本学习、合成任务及代码。模型可以在同一框架下比较定位证据、整合材料和续写代码的能力。 |
| 2024-04 | <a name="ax2404-06654"></a>[RULER](papers/README.md#ax2404-06654)<br>[COLM 2024](https://openreview.net/forum?id=kIoBbc76Sy) · [arXiv 2404.06654](https://arxiv.org/abs/2404.06654) | 将单次查找扩展到多条线索、多次查询、多跳追踪和聚合。实验可以独立增加序列长度与任务难度，据此测量某个模型达到指定质量时真正可用的上下文长度。 |
| 2024-12 | <a name="ax2412-15204"></a>[LongBench v2](papers/README.md#ax2412-15204)<br>[ACL 2025](https://aclanthology.org/2025.acl-long.183/) · [arXiv 2412.15204](https://arxiv.org/abs/2412.15204) | 用跨文档理解、长对话、代码仓库等场景的多选题考察长文推理。论文比较直接作答、检索辅助和增加推理过程等设置，追踪模型能否把分散证据组合成正确判断。 |
| 2025-02 | <a name="ax2502-05167"></a>[NoLiMa](papers/README.md#ax2502-05167)<br>[ICML 2025](https://proceedings.mlr.press/v267/modarressi25a.html) · [arXiv 2502.05167](https://arxiv.org/abs/2502.05167) | 传统“大海捞针”常在问题和原文里重复同一罕见词。NoLiMa 减少这种字面重合，要求模型先推断隐含关联，再从大量干扰段落中找出证据。作者用各模型自己的短文本成绩作为基线。<br>上下文增至 32K 时，13 个模型中有 11 个的成绩跌至各自基线的一半以下。GPT-4o 从 99.3% 降至 69.7%，说明即使短文中能解出关联，拉长文本仍会增加定位难度。 |
| 2026-01 | <a name="ax2601-02872"></a>[LongBench Pro](papers/README.md#ax2601-02872)<br>[arXiv 2601.02872](https://arxiv.org/abs/2601.02872) | 一段 128K 的材料可能只需查一句话，也可能要综合全篇。LongBench Pro 将 1,500 个中英文样本按全文或局部依赖、六档长度和四档难度标注，覆盖 8K–256K、11 类主任务和 25 类子任务。<br>在 46 个受测模型中，能稳定完成任务的长度通常短于标称窗口，同一模型的中英文表现也可能分化。按证据范围拆分结果，能进一步判断困难出在定位还是综合。 |

**对照问题**　给同一事实写出逐字匹配与语义转述两种问题，分别放在开头、中间和末尾。位置造成的损失在弱字面匹配时是否扩大？[记忆与读出实验](#capacity)

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [注意力算子、并行与推理系统](#systems)

<a name="systems"></a>

### 8. 注意力算子、并行与推理系统（13 篇）

**理论节省的运算量，在哪个执行阶段能换来实际速度？** 预填充同时处理大批查询，解码则反复读取历史。对照要固定硬件、精度、批量和序列长度，并分开记录筛选耗时、注意力耗时、首词延迟和整次请求耗时。

```text
精确计算  Online Softmax（2018）⇢ FlashAttention（2022）→ FA2（2023）→ FA3（2024）→ FA4（2026）
算子优化  SageAttention ∥ FlexAttention（2024）⇢ StreamIndex ∥ TileSparse（2026）
递推并行  Lightning Attention-2 ∥ DeltaNet 并行算法（2024）⇢ FlexLA ∥ 三角求逆（2026）
分布服务  PagedAttention ∥ Ring Attention（2023）⇢ 多设备长序列基准（2025）
```

[精确注意力与 GPU 流水线](#flash) · [精度、可编程掩码与稀疏内核](#kernels) · [递推分块、内核生成与数值稳定性](#parallel) · [分页缓存、上下文并行与多设备测量](#serving)

<a name="flash"></a>

#### 8.1　精确注意力与 GPU 流水线

借助 [Online Softmax](#ax1805-02867) 的分块归一化，[FlashAttention](#ax2205-14135) 可以边读一块键值边更新输出，省去把整张分数矩阵写回显存。后续版本分别针对线程分工、异步重叠和指数运算吞吐做优化。稠密模式下的可见位置对数仍为二次量级。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-07 | <a name="ax2307-08691"></a>[FlashAttention-2](papers/README.md#ax2307-08691)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/17889) · [arXiv 2307.08691](https://arxiv.org/abs/2307.08691) | 把长序列的不同查询块分给更多线程块，减少非矩阵乘运算，并让线程束各自处理部分查询，降低交换中间结果的开销。在小批量、长序列情况下也能让更多计算单元参与工作。 |
| 2024-07 | <a name="ax2407-08608"></a>[FlashAttention-3](papers/README.md#ax2407-08608)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html) · [arXiv 2407.08608](https://arxiv.org/abs/2407.08608) | 针对 Hopper 的异步矩阵乘与数据搬运能力，重叠计算、传输和 softmax 操作。进一步用分块量化与抑制异常值影响的变换支持 FP8，分别测量速度和相对高精度参考的误差。 |
| 2026-03 | <a name="ax2603-05451"></a>[FlashAttention-4](papers/README.md#ax2603-05451)<br>[MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/ae8b0b5838ba510daff1198474e7b984-Abstract-Conference.html) · [arXiv 2603.05451](https://arxiv.org/abs/2603.05451) | Blackwell 的矩阵乘提速后，指数运算和中间数据搬运占比上升。FA4 重排异步流水，用软件分担部分指数运算，按需重缩放 softmax，并利用片上张量存储和双线程块协作减少反向传播通信。<br>在 B200、BF16 下，论文报告注意力内核最高达到 1,613 TFLOP/s，相对 cuDNN 9.13 和 Triton 的最高加速分别为 1.3 倍与 2.7 倍。算法仍计算全部可见位置对。 |

**对照问题**　固定头维和因果掩码，分别测前向和反向。GPU 的矩阵乘变快后，指数、共享内存和线程同步哪一项最先成为瓶颈？

<a name="kernels"></a>

#### 8.2　精度、可编程掩码与稀疏内核

SageAttention 改变数值精度，FlexAttention 将掩码和打分规则编译成内核，StreamIndex 限制索引器的中间存储，TileSparse 调节真正执行的矩阵块。相同稀疏率下，块是否连续、是否对齐硬件都会影响用时。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-10 | <a name="ax2410-02367"></a>[SageAttention](papers/README.md#ax2410-02367)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/29829) · [arXiv 2410.02367](https://arxiv.org/abs/2410.02367) | 先对键做平滑处理，降低异常值给量化带来的误差，再用 INT8 计算查询与键的乘积。把不同计算环节分配给合适的精度，研究现有模型在推理时能获得的内核提速。 |
| 2024-12 | <a name="ax2412-05496"></a>[FlexAttention](papers/README.md#ax2412-05496)<br>[MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/hash/61a9278dfef5f871b5e472389f8d6fa1-Abstract-Conference.html) · [arXiv 2412.05496](https://arxiv.org/abs/2412.05496) | 将用户定义的分数变换与可跳过的块掩码交给编译器，自动生成融合内核。研究者可以用同一接口实现滑窗、相对偏置或文档隔离，并利用已知的空块减少实际计算。 |
| 2026-05 | <a name="ax2605-02568"></a>[StreamIndex](papers/README.md#ax2605-02568)<br>[arXiv 2605.02568](https://arxiv.org/abs/2605.02568) | 索引器即使只返回少数下标，也可能先生成庞大的打分矩阵。StreamIndex 分块打分，持续合并每块的 top-k，只保留当前领先的候选，并与全量打分结果核对入选集合。<br>单张 H200、长度 262,144、模拟 V4-Flash 维度，配合同一 TileLang 注意力核时，全量保存分数的版本显存不足，分块版峰值 18.56 GB、耗时 1.97 秒。测量范围是单层索引与注意力计算。 |
| 2026-07 · 会 | <a name="icml2026-61955"></a>[TileSparse](papers/README.md#icml2026-61955)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/61955) | MLA 等架构中，多个查询头共用一个键，各头对它的需求仍有差异。TileSparse 同时筛选查询头和键，按硬件执行的矩阵块计算预算，把省下的乘法用于读取更多重要词元。<br>分级方案让不同键对应不同数量的查询头，并通过自动调优选择布局。作者报告一组配置减少 40.8% 的注意力计算量，保留全注意力约 99% 的准确率，主要面向计算吞吐受限的解码。 |

**对照问题**　把索引器、稀疏矩阵乘和输出合并分别计时。降低峰值显存后，能否用更大批量提高吞吐，同时满足单请求延迟？[索引配对数估算](#native)

<a name="parallel"></a>

#### 8.3　递推分块、内核生成与数值稳定性

块内并行处理局部关系，块间传递有限状态，就能把许多串行步骤改成矩阵乘。[DeltaNet 并行算法](#ax2406-06484) 中沿键更新具有先后依赖，分块后还要处理三角系统。求解误差能随状态跨块传播。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-01 | <a name="ax2401-04658"></a>[Lightning Attention-2](papers/README.md#ax2401-04658)<br>OpenNLPLab 2024 技术报告 · [arXiv 2401.04658](https://arxiv.org/abs/2401.04658) | 因果掩码会阻碍直接用结合律重排整段计算。该算法把对角块内的可见位置交给矩阵乘，较早块的贡献通过递推状态传入，在长序列上减少逐词扫描和中间结果搬运。 |
| 2026-04 · 会 | <a name="iclr2026-10009893"></a>[FlexLA](papers/README.md#iclr2026-10009893)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10009893) | FlexLA 将线性注意力拆成块内计算、跨块状态传播和合并输出。编译器从高层 PyTorch 表达式生成融合内核，在矩阵块粒度安排计算与通信，减少主机同步。<br>作者既比较多种更新规则生成的内核与手工优化实现，也用标量门控线性注意力在 128 张 GPU 上扩展至 1,600 万词元，报告接近线性的并行扩展效率。后一个实验限定了递推类型。 |
| 2026-05 | <a name="neurips2026-150772"></a>[Delta 规则的三角矩阵求逆](papers/README.md#neurips2026-150772)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/150772) · [arXiv 2605.21325](https://arxiv.org/abs/2605.21325) | 把一段有先后依赖的 delta 更新改成并行矩阵乘时，需要处理块内三角矩阵的逆。论文比较直接法和迭代法，逐项分析矩阵乘数量、舍入误差累积及低精度执行时的稳定性。<br>在 NPU 上，作者报告三角求逆子程序相对 SGLang 实现最高加速 4.3 倍，并另测整层性能和端到端模型精度。求逆在层内的耗时占比决定总体收益。 |

**对照问题**　固定低精度格式、块长和输入，逐步增加块数，把递推参考值、并行读出误差和最终损失画在同一长度轴上。哪种算法最先出现持续偏移？

<a name="serving"></a>

#### 8.4　分页缓存、上下文并行与多设备测量

PagedAttention 处理多个请求怎样共享物理显存，Ring Attention 处理一条长序列怎样跨设备计算。前者着眼于空间利用率和并发量，后者着眼于计算与通信能否重叠。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-09 | <a name="ax2309-06180"></a>[PagedAttention](papers/README.md#ax2309-06180)<br>[SOSP 2023](https://doi.org/10.1145/3600006.3613165) · [arXiv 2309.06180](https://arxiv.org/abs/2309.06180) | 把每个请求逻辑上连续的 KV 映射到按需分配的物理块。vLLM 借此减少预留空间与碎片，并让共享前缀的生成分支复用缓存块，主要收益体现在同时服务更多请求。 |
| 2023-10 | <a name="ax2310-01889"></a>[Ring Attention](papers/README.md#ax2310-01889)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/18463) · [arXiv 2310.01889](https://arxiv.org/abs/2310.01889) | 将长序列分散到多台设备，每台保留自己的查询，沿环接收并转发其他设备的键值块。用分块归一化合并局部结果，让通信与计算重叠，合起来仍覆盖全部可见位置。 |
| 2025-10 | <a name="iclr2026-10009074"></a>[Long-Context Attention Benchmark](papers/README.md#iclr2026-10009074)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10009074) · [arXiv 2510.17896](https://arxiv.org/abs/2510.17896) | 同一稀疏掩码在单卡上能跳过许多矩阵块，多卡时却可能需要跨设备搬运 KV。该基准把单设备稠密与稀疏内核、分布式上下文并行方案接到同一测试接口。<br>作者分别改变掩码形状、序列长度和设备数，最大规模为 96 张 GPU。固定掩码比较扩展效率，再固定设备数比较不同掩码，可以区分本地计算节省与通信、负载不均带来的开销。 |

**对照问题**　固定总词元数，把一条长请求拆成许多短请求，分页碎片和设备通信分别怎样变化？同时报告每请求延迟与总吞吐，才能看清服务负载的影响。

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [理论容量、机制解释与因果干预](#theory)

<a name="theory"></a>

### 9. 理论容量、机制解释与因果干预（12 篇）

**答错一次检索题，怎样区分写不下、没学会和找不到？** 一张注意力图能显示权重集中在哪里。要判断某个位置携带什么信息，可以先用探针读取，再替换缓存或重算查询，观察答案是否随之改变。容量证明、训练干预和推理干预分别回答不同的问题。

```text
表示分析  头部专门化（2019）⇢ 归纳头（2022）⇢ MLA 探针 ∥ 汇聚位置 ∥ 谱分析（2026）
记忆容量  MQAR（2023）⇢ 复制任务（2024）⇢ 训练信号 ∥ 容量构造 ∥ 远端收益（2026）
混合分工  拆开缓存 ⇢ 交换状态 ⇢ 干预查询与键 ⇢ 分析目标匹配与复制（2026）
```

[头的分工、注意力汇聚与表示分析](#attractors) · [关联回忆、理论容量与训练信号](#capacity) · [混合模型中的答案存储、寻址与输出控制](#interventions)

<a name="attractors"></a>

#### 9.1　头的分工、注意力汇聚与表示分析

早期研究讨论 [注意力权重的解释力](#ax1902-10186) 和 [归纳头](#ax2209-11895)。后续实验检查 MLA 的潜向量能否解出实体，常见词是否汇聚了前文，以及 [输出门](#ax2505-06708) 怎样改变激活和梯度集中的方向。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-07 | <a name="ax2607-23054"></a>[Through the Bottleneck](papers/README.md#ax2607-23054)<br>[arXiv 2607.23054](https://arxiv.org/abs/2607.23054) | MLA 把内容压入潜向量，同时单独保存旋转位置分量。作者在一个 114M 参数的 MLA 模型上，用奇异值分解测各层有效秩，用线性探针读出实体身份，再干预相应表示检查预测变化。<br>受测模型中，负责匹配并续写重复模式的归纳头集中在第 12 层，第 15 层同时出现最高有效秩和最强干预效应。这些层号来自单个小模型，跨规模时需要重新定位。 |
| 2026-07 · 会 | <a name="acl2026-acl51"></a>[Attention Attractors](papers/README.md#acl2026-acl51)<br>[ACL 2026](https://aclanthology.org/2026.acl-long.51/) | 作者追踪不同查询反复赋予高权重的位置，逐层统计这些词的分布，检查它们是否汇总了前文、汇总的信息又如何参与后续预测。<br>受测模型中，许多吸引注意力的词是 the 一类自身语义较弱的常用词，获得的权重与特定激活维度相关。判断一个位置的作用时，既要看原词语义，也要看深层表示已从前文收集了什么。 |
| 2026-11 | <a name="ax2611-20403"></a>[Attention Sinks as Spectral Spikes](papers/README.md#ax2611-20403)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153587) · [arXiv 2611.20403](https://arxiv.org/abs/2611.20403) | 若许多查询都给开头位置高权重，多个输出会反复混入相近的值向量。作者在表示的协方差谱中追踪这些共同方向形成的尖峰，分析 SDPA 后的输出门怎样改变它们的强度。<br>前向测量中，门控削弱异常方向，提高有效秩。反向测量中，经过首词值向量的梯度受到抑制。两组观察把注意力汇聚、表示集中和训练时的梯度变化联系起来。 |

**对照问题**　同一个位置获得很高权重时，屏蔽该位置、替换它的值、只改变输出门，哪种操作对下一词影响最大？三种干预分别改变了可见集合、内容和输出幅度。

<a name="capacity"></a>

#### 9.2　关联回忆、理论容量与训练信号

精确重建一个向量、从候选中选出正确值、自由生成整段原文，分别考验向量误差、候选排序和连续读出。MQAR 控制关联数和间隔，复制实验控制可借助的语言规律。后续研究再检查特定表示可实现的容量与模型实际学到的容量。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-12 | <a name="ax2312-04927"></a>[Zoology / MQAR](papers/README.md#ax2312-04927)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/18860) · [arXiv 2312.04927](https://arxiv.org/abs/2312.04927) | 把语言建模损失拆到需要回忆前文关联的词上，发现这些词能解释受测注意力模型与门控卷积模型之间的大部分差距。提出多查询关联回忆任务 MQAR，单独改变键值对的数量和间隔。 |
| 2024-02 | <a name="ax2402-01032"></a>[Repeat After Me](papers/README.md#ax2402-01032)<br>[ICML 2024](https://proceedings.mlr.press/v235/jelassi24a.html) · [arXiv 2402.01032](https://arxiv.org/abs/2402.01032) | 把复述一段随机字符串作为可分析的任务。作者在给定精度与状态预算的假设下推导固定状态模型的复制限制，构造能按位置取回字符的浅层 Transformer，并用合成和实际复制任务验证差异。 |
| 2026-11 | <a name="ax2611-32969"></a>[Eliciting Recall](papers/README.md#ax2611-32969)<br>[arXiv 2611.32969](https://arxiv.org/abs/2611.32969) | 作者从普通预测位置中分离出需要回想罕见二元组的位置。在约 340M 参数、15B 训练词元实验中，这些位置只占约 1.7%。间隔至少 512 时，KDA 相对 softmax 的平均损失多出 0.33 nat。<br>保持架构、训练词元数和步数固定，增加句子重复或提高相关位置的损失权重，都能改善回忆任务，常规语言建模略有代价。训练信号会影响模型能用上多少记忆容量（[表 1](https://arxiv.org/pdf/2611.32969v1#page=4)）。 |
| 2026-12 | <a name="ax2612-03155"></a>[Linear Attention Has Superlinear Capacity](papers/README.md#ax2612-03155)<br>[arXiv 2612.03155](https://arxiv.org/abs/2612.03155) | 对累加键值外积的线性注意力，作者允许设计表示，但要求同一套表示适用于所有键值配对。键和值都是 d 维时，精确重建完整向量的容量为 d。<br>若允许容差内重建，或只要求正确候选距离最近，论文分别给出 $\Omega(d^{5/4})$ 和 $\Omega(d^{3/2})$ 的容量下界。这些是特定表示的构造结果，预训练能否学到相应编码仍需实验验证。 |
| 2026-12 | <a name="ax2612-13325"></a>[What Exact Recall Costs](papers/README.md#ax2612-13325)<br>[arXiv 2612.13325](https://arxiv.org/abs/2612.13325) | 作者限制 Gemma-3-1B 的四个全局层只看起始词和最近 1,024 个位置，用相对全文增加的损失衡量远程信息的价值。在每份 16,384 词元的教育网页和 Python 文本上，精确重复匹配分别恢复 12% 和 38% 的远程收益。<br>若先给全部远端键打分，再让每头保留最高的 128 个，恢复比例达 96% 和 99%。后者先支付了全量打分成本，用来诊断理想选择能找回多少信息（[实验设置与结果](https://arxiv.org/pdf/2612.13325v1#page=3)）。 |

**对照问题**　固定模型和总训练词元，仅改变稀有重复片段的损失权重。若首词命中提升而整段生成仍失败，主要损失来自第一次寻址还是后续续写？[训练信号分项](reviews/causal-attention/evidence.md)

<a name="interventions"></a>

#### 9.3　混合模型中的答案存储、寻址与输出控制

两份订单只改地址，交换 KV 后看模型回答哪个城市。再固定历史，只改问题问的是“最初”还是“现在”，干预递推层传给全局头的查询。前一项追踪值来自哪里，后一项检查谁帮助找到那条记录。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-09 | <a name="ax2609-04434"></a>[Recall and Control](papers/README.md#ax2609-04434)<br>[Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2061/) · [arXiv 2609.04434](https://arxiv.org/abs/2609.04434) | 在 Qwen3.5-4B 和 Falcon-H1-3B 上，作者预填充后只保留逐词 KV 或递推状态，再把两个提示的两类缓存交叉配对，检查回答的内容和语言分别跟随哪一端。<br>精确检索时，只留 KV 可保留完整模型准确率的 64%–98%，只留递推状态则降到零。控制输出语言时，只留 KV 的准确率约为 1%。交换实验中，答案值主要跟随 KV，语言主要跟随递推状态。 |
| 2026-09 | <a name="ax2609-33093"></a>[How Linear Attention Remembers](papers/README.md#ax2609-33093)<br>[arXiv 2609.33093](https://arxiv.org/abs/2609.33093) | 作者对含不同事实的两段提示交换指定状态，再观察答案是否切换。对纯递推模型，还分别改变经过的词元数、后续写入数量和新旧写入方向的重合程度，区分时间衰减与写入干扰。<br>在受测范围内，后续写入与旧记忆重叠时更容易破坏召回，单纯拉长间隔的影响较小。加入全注意力层后，直接决定答案身份的信息主要转移到逐词 KV 中。 |
| 2026-11 | <a name="ax2611-01909"></a>[Who Asks, Who Answers](papers/README.md#ax2611-01909)<br>[arXiv 2611.01909](https://arxiv.org/abs/2611.01909) | 在 Qwen3.5 和 Granite 4.0 的查找任务中，早期模块保留词元身份，后续递推模块在最后一个位置构造要查找的目标，全注意力头据此生成查询并读取对应值。<br>把寻址表示移植到询问另一个键的提示中，97%–99% 的受测样例随之改变检索目标。作者还比较六个规模的 Qwen3.5，发现较大模型会把这一步分散到多个依次引导读取的模块。 |
| 2026-12 | <a name="ax2612-01267"></a>[递推层与全局层的分工](papers/README.md#ax2612-01267)<br>[arXiv 2612.01267](https://arxiv.org/abs/2612.01267) | 作者在受控混合模型和 Qwen3.5 上干预局部移位与递推状态，发现它们帮助把前文线索拼成目标键，再由全局注意力匹配和复制。去除残差流的共享均值还能减小键和递推状态的偏移。<br>配套压缩实验把递推状态从 48.0 MiB 减至 12.4 MiB。固定输入下，Qwen3.5-4B 和 9B 与原模型的下一词首选一致率分别为 98.78% 和 98.80%，衡量的是单步预测。 |

**答案由 KV 携带，递推层还做了什么？** 在 How Linear Attention Remembers 的受控混合 GDN 实验中，替换 KV 恢复了超过 99% 的供体效应，这个比例衡量替换状态引起的答案变化。Who Asks, Who Answers 干预 Qwen3.5-9B 的特定读取头，移除上游递推块影响后，重算 Q 使目标选择性从 5.45 降至 1.36，只重算 K 时为 4.80。两组实验分别定位了答案的载体和构造查询的路径。[状态替换图 6](https://arxiv.org/pdf/2609.33093v1#page=7) · [查询干预图 4](https://arxiv.org/pdf/2611.01909v1#page=7)

**对照问题**　当输出语言、取值规则和目标事实同时变化时，能否分别定位承担三种功能的路径？先用相同输入的自替换检查干预，再对自然文档做交叉替换。[实验设计](reviews/causal-attention/questions.md)

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [视觉、多模态与视频生成](#multimodal)

<a name="multimodal"></a>

### 10. 视觉、多模态与视频生成（4 篇）

**图像和文字由谁查询谁，视频中哪些交互可以省下？** 图像可拆成图块，视频还多出时间维。图文模型要决定两种表示在哪里交换信息，视频扩散模型需要在多轮去噪中反复处理相近帧。两类架构都要在交互次数和细节保留之间取舍。

```text
视觉骨干  ViT（2020）→ Swin ∥ TimeSformer（2021）
图文接口  Flamingo（2022）⇢ BLIP-2（2023）∥ MMDiT（2024）
视频扩散  DiT（2022）⇢ BSA（训练稀疏化，2025）∥ AdaCluster（推理聚类，2026）
```

[从视觉查询到图文联合注意力](#vision-language) · [视频扩散的时空稀疏性](#video)

<a name="vision-language"></a>

#### 10.1　从视觉查询到图文联合注意力

在 [ViT](#ax2010-11929) 的图块表示和 [Flamingo](#ax2204-14198) 的跨模态接口之后，BLIP-2 用少量查询把图像压缩成语言模型能读的表示。MMDiT 在生成过程中让图文位置进入共同的注意力计算，双方都能吸收对方的信息。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-01 | <a name="ax2301-12597"></a>[BLIP-2](papers/README.md#ax2301-12597)<br>[ICML 2023](https://proceedings.mlr.press/v202/li23q.html) · [arXiv 2301.12597](https://arxiv.org/abs/2301.12597) | 图像编码器和语言模型都冻结时，怎样把视觉内容交给语言模型？Q-Former 用少量可学习查询提取图像信息，先训练图文对齐，再把查询输出投影成语言模型能读取的视觉提示。 |
| 2024-03 | <a name="ax2403-03206"></a>[MMDiT](papers/README.md#ax2403-03206)<br>[ICML 2024](https://proceedings.mlr.press/v235/esser24a.html) · [arXiv 2403.03206](https://arxiv.org/abs/2403.03206) | 文本和带噪图像块分别使用自己的投影权重，再把两组查询、键和值放入一次联合注意力。这样两种模态可以双向交换信息，同时各自保留适合本模态的参数。 |

**对照问题**　先固定输入分辨率和视觉词元预算，再改变目标大小与数量。少量视觉查询在哪些场景最容易漏掉小字、遮挡物或局部关系？

<a name="video"></a>

#### 10.2　视频扩散的时空稀疏性

早期的 [TimeSformer](#ax2102-05095) 拆开时间与空间交互，[DiT](#ax2212-09748) 将 Transformer 用于去噪。BSA 在训练时同时减少要计算的查询及每个查询要看的块。AdaCluster 在推理时利用查询和键的相似性。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-09 | <a name="neurips2026-154292"></a>[Bidirectional Sparse Attention / BSA](papers/README.md#neurips2026-154292)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154292) · [arXiv 2509.01085](https://arxiv.org/abs/2509.01085) | 视频扩散训练中，BSA 跳过局部冗余查询，按每个查询的统计阈值选 KV 块，再填回缺失的输出位置。配套 Triton 内核同时支持前向和反向传播。<br>Wan2.1-1.3B、153,600 词元下，注意力算子加速 17.79 倍。另一组单张 H100 80GB 实验计入筛选、填回、反向和优化器后，一步由 10.40 秒缩至 1.68 秒，约 6.20 倍。VBench 总分为 81.36，全注意力为 81.43。 |
| 2026-04 | <a name="cvpr2026-cvpr"></a>[AdaCluster](papers/README.md#cvpr2026-cvpr)<br>[CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Tan_AdaCluster_Adaptive_Query-Key_Clustering_for_Sparse_Attention_in_Video_Generation_CVPR_2026_paper.html) · [arXiv 2604.18348](https://arxiv.org/abs/2604.18348) | 视频扩散模型在不同层的词元分布变化明显。AdaCluster 以角度相似性聚类查询、以欧氏距离聚类键，再按当前层的分布调整簇数和筛选阈值，只对重要簇投入更多计算。<br>作者在单张 A40 上测试 CogVideoX-2B、HunyuanVideo 和 Wan-2.1，比较生成质量与推理延迟。各模型报告的最高加速介于 1.67 倍和 4.31 倍之间，整个过程无需重训。 |

**对照问题**　把静态镜头、快速运动和镜头切换分开评测。注意力算子加速能转化成多少完整训练步或整段生成的加速？运动边界的细节是否先受损？

[返回研究方向](#contents)　·　[年份索引](#years)　·　下一节 [模型架构](#models)

<a name="models"></a>

## 第三部分　五个模型系列怎样组合这些机制

[DeepSeek](#deepseek) · [Qwen](#qwen) · [Kimi](#kimi) · [GLM](#glm) · [MiniMax](#minimax)

模型层数和头数取自仓库在 2026 年 12 月 14 日核对的语言主干配置。相邻版本经常同时改变参数规模、数据和推理实现，单项机制的影响要看同一骨干的消融。[逐层配置与实现](reviews/causal-attention/models.md) · [原始配置与文件指纹](reviews/causal-attention/model-sources.csv)

| 模型系列 | 代表配置 | 比较时要数什么？ |
| --- | --- | --- |
| DeepSeek | MLA ⇢ DSA ⇢ CSA 与 HCA | 每条记录的字节数、精读条数、每条代表多少原词 |
| Qwen | Gated DeltaNet + 周期性全注意力 | 递推状态的大小、全局层数与 KV 头数 |
| Kimi | KDA + MLA，部分配置加入输出门和 AttnRes | 沿时间的历史读取与沿深度的残差读取 |
| GLM | DSA 与跨层索引复用 | 实际运行索引器的层数、每层读取的位置数 |
| MiniMax | MSA ⇢ MSA2 | 每组读取的块数、索引开销与主分支吞吐 |

<a name="deepseek"></a>

### DeepSeek · 从压窄每条 KV 到压缩远端序列

DeepSeek 先后改动了三个量。V2 的 MLA 减少每个位置的缓存字节数，V3 沿用 MLA。V3.2 的 DSA 进一步限制主注意力精读的位置数。V4 保留近邻滑窗，远处先把多个位置合并成记录，CSA 从中筛选，HCA 遍读压缩率更高的摘要。[V2 的 MLA](#ax2405-04434) · [V3.2 的索引器](#ax2512-02556) · [V4 的两种压缩](#ax2606-19348)

在发布配置中，V3.2 每次最多选 2,048 个历史位置。V4-Flash 和 V4-Pro 的 CSA 上限分别为 512 和 1,024 个压缩条目，另有长度 128 的近邻窗口。若暂按每四个词元形成一条记录估算，2,048 个词元只产生 512 条记录。此时 Flash 的 CSA 预算足以覆盖全部压缩记录，想比较选择器优劣，需要把序列拉长到候选超过预算的区间。[压缩率与因果边界](reviews/causal-attention/models.md)

<a name="qwen"></a>

### Qwen · 同样的 3∶1 配比，哪些参数还会变？

| 语言主干 | 线性层 | 全注意力层 | 全注意力查询头 / KV 头 |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 18 | 6 | 8 / 2 |
| Qwen3.5-397B-A17B | 45 | 15 | 32 / 2 |
| Qwen3.6-35B-A3B | 30 | 10 | 16 / 2 |

三个配置都在第 4、8、12… 层安排全注意力。即使层数比例均为 3∶1，模型深度和每头状态仍会改变总占用。Qwen3.5 的递推层调节旧状态和写入强度，全注意力分支还用门控制读出。前者会改变下一步的记忆，后者直接影响当前输出。[逐层配置](reviews/causal-attention/models.md) · [三种门的作用](#gating) · [查询形成的干预实验](#interventions)

<a name="kimi"></a>

### Kimi · KDA 与全局 MLA 如何配比？

在 [Kimi Linear / KDA](#ax2510-26692) 中，KDA 控制每个通道保留旧记忆的时间，MLA 周期性读取逐位置历史。Kimi K2.6 的公开配置采用 MLA。K3 列出 69 层 KDA 和 24 层 Gated MLA，并引入 [AttnRes](#ax2603-15031)。下列实验来自 Kimi Linear 报告，比较不同布局、任务及批量。[模型配置与层位](reviews/causal-attention/models.md)

**保留多少全局层？** Kimi Linear 在 16 层、16 头、同等计算预算下对照了五种配比。下表中困惑度越低越好。[论文表 1](https://arxiv.org/pdf/2510.26692v2#page=8)

| KDA 与 MLA 层数比 | 0∶1 | 1∶1 | 3∶1 | 7∶1 | 15∶1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 验证集困惑度 | 5.77 | 5.66 | **5.65** | 5.70 | 5.82 |

在这组对照里，1∶1 和 3∶1 只差 0.01，判断差异是否稳定还需看多次训练的波动。实际发布的 48B-A3B Instruct 配置共 27 层，20 层 KDA、7 层全注意力，最后一次全局读取位于第 27 层。[配置逐层核对](reviews/causal-attention/models.md)

**同样训练 1.4T 词元，换任务后谁领先？** Kimi Linear 报告对照了全局 MLA、Gated DeltaNet 混合模型（GDN-H）和 Kimi Linear。前两项取自短上下文评测，后三项取自扩展至 128K 后的长文评测。各项分数越高越好。[原文表 3](https://arxiv.org/pdf/2510.26692v2#page=11) · [原文表 5](https://arxiv.org/pdf/2510.26692v2#page=12)

| 架构 | MMLU-Pro | EvalPlus | RULER | RepoQA | LongBench V2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全局 MLA | 47.2 | 59.5 | 81.3 | 63.0 | **36.1** |
| GDN-H 混合 | 47.9 | **63.1** | 80.5 | 63.0 | 32.6 |
| Kimi Linear | **51.0** | 60.2 | **84.3** | **68.5** | 35.0 |

同样面对代码，EvalPlus 评测生成的程序能否通过测试，RepoQA 要从代码库中找出目标函数。前者由 GDN-H 领先，后者由 Kimi Linear 领先。

**同一模型为何有两种加速比？** 1M 上下文时，图 7 在 8 张 H800 上固定批量为 1，逐词解码相对全 MLA 加速约 2.2 倍。图 1 允许 Kimi Linear 利用省下的缓存增大批量，将总耗时分摊到更多输出词元上，图中标注的解码加速为 6.3 倍。[图 7 的单请求计时](https://arxiv.org/pdf/2510.26692v2#page=13) · [图 1 的批量设置](https://arxiv.org/pdf/2510.26692v2#page=1)

<a name="glm"></a>

### GLM · 哪些层要全局访问，哪些层要重新索引？

先看 [GLM-5](#ax2602-15763) 的 GLM-9B 选层实验。固定交替和搜索布局都保留一半全局层，变的是哪些层能回看整个前缀。再看 GLM-5.2，78 层里有 21 层重新筛选、57 层沿用已有下标。沿用下标的层仍会计算自己的注意力权重。两种做法分别调整可见范围与刷新频率。[滑窗选层对照](#search) · [跨层复用](#routing) · [GLM-5.1 与 5.2 配置](reviews/causal-attention/models.md)

<a name="minimax"></a>

### MiniMax · 从按组选择历史块到压低筛选成本

在 MiniMax-M3 的 60 层配置中，前三层未启用稀疏标志，其余 57 层启用。[MSA](#ax2606-13392) 每组至多选择 16 个 128 词元块，局部块也占用预算。M4 的 [MSA2](#ax2612-07395) 在每个注意力层使用新方案，压缩索引键并提前安排筛选与加载。读块数相同，历史变长仍可能让索引主导预填充时间。[M3 发布配置](reviews/causal-attention/models.md) · [MSA2 分阶段计时](#index-cost)

[返回研究方向](#contents) · [比较关键消融](reviews/causal-attention/evidence.md)

<a name="frontiers"></a>

## 第四部分　2026 年主会热点与开放问题

<a name="bridges"></a>

### 五条跨年路线 · 从 2025 年追到 2026 年

| 问题 | 2025 年的做法 | 2026 年继续追问什么？ |
| --- | --- | --- |
| 怎样找到散在长文中的证据？ | [NSA](#ax2502-11089) 以压缩分数选块，[MoBA](#ax2502-13189) 用块均值路由，[DSA](#ax2512-02556) 逐词选取。 | [IndexCache](#ax2603-12201) 能少算几次索引？[Lost in a Few Heads](#ax2611-21917) 定位谁漏掉了关键词，[CVSA](#neurips2026-155083) 研究怎样当场补算。 |
| 怎样改写旧记录并保留远端细节？ | [KDA](#ax2510-26692) 控制每个通道遗忘多快，[Log-Linear](#ax2506-04761) 按时间尺度组织记忆。 | [GDN-2](#ax2605-22791) 分开控制擦除和写入，[双侧分层](#ax2611-18974) 让开头与近邻都保有细节。两者分别改变写入规则和记忆布局。 |
| 哪些信息需要逐词保存？ | [混合比例实验](#ax2507-06457) 比较保留多少全局层，[Kimi Linear](#ax2510-26692) 让全局层定期读回原词。 | [GLM-5](#ax2602-15763) 比较层位，[NAtS-L](#icml2026-62207) 细化到单个词元。[缓存交换](#ax2609-33093) 和[查询干预](#ax2611-01909) 检查各类层在检索中分担哪一步。 |
| 标称长度有多少真正用得上？ | [NoLiMa](#ax2502-05167) 去掉字面匹配捷径，要求根据隐含关联找证据。 | [LongBench Pro](#ax2601-02872) 区分局部查找与全文综合。[Eliciting Recall](#ax2611-32969) 检查训练信号，[远端收益实验](#ax2612-13325) 量化找回原文对预测的帮助。 |
| 筛选本身花多少时间？ | [FlexPrefill](#ax2502-20766) 让预算随输入变化，[XAttention](#ax2503-16428) 用抽样降低估分成本。 | [DTS](#ax2611-25938) 怎样选代表点？[RouteRelay](#ax2609-07306) 怎样判断哪些查询行值得重算？[MSA2](#ax2612-07395) 还要把多少筛选和搬运提前执行？ |

### 2026 年主会的八个热点从哪里来？

下表沿每个问题回看早期解法、留下的瓶颈和 2026 年的代表工作。点击方法名可跳到本页对应论文。按会议届次选入 29 篇。其中 11 篇在 2025 年首次提交 arXiv，12 篇在 2026 年首次提交，另 6 篇按会期排列。[主会专题与原始出处](reviews/attention-history/venues-2026.md)

| 研究方向 | 早期解法与后续瓶颈 | 2026 年主会论文怎样推进 |
| --- | --- | --- |
| [稀疏检索](reviews/attention-history/venues-2026.md#sparse) | [Sparse Transformer](#ax1904-10509) 预设少量连接，[MoBA](#ax2502-13189) 和 [DSA](#ax2512-02556) 改为按查询选块或选词。预算相同，漏掉的概率质量仍可能差很多。 | [Sketch & Walk](#icml2026-61048) 和 [RoBSA](#acl2026-acl46) 降低候选打分成本。[vAttention](#iclr2026-10006397) 用采样控制近似误差，[CVSA](#neurips2026-155083) 检查覆盖率再补算。 |
| [KV 缓存](reviews/attention-history/venues-2026.md#cache) | [H₂O](#ax2306-14048) 选留哪些词，[KIVI](#ax2402-02750) 决定怎样量化。固定总字节数后，留多少词和每个词用多少位会互相制约。 | [CapKV](#icml2026-66558) 估计保留子集的信息容量，[输出失真最小化](#neurips2026-153808) 将驱逐和量化一起优化。[KVTC](#iclr2026-10008708) 压缩等待复用的缓存。 |
| [记忆容量与更新](reviews/attention-history/venues-2026.md#memory) | [线性注意力](#ax2006-16236) 将前缀累加到一个矩阵，[DeltaNet](#ax2102-11174) 允许修订。大量关联互相干扰和单条关联写错，需要不同的处理。 | [MoM](#ax2502-13685) 按内容分流，[Log-Linear](#ax2506-04761) 按时间分层。[GDN-2](#ax2605-22791) 分开擦写，[预条件更新](#icml2026-63733) 和 [Exact Flow](#neurips2026-154073) 调整更新步长与积分方式。[Kalman](#icml2026-65832) 追踪不确定性，[Mamba-3](#ax2603-15569) 改进状态转移。 |
| [混合架构](reviews/attention-history/venues-2026.md#hybrid) | [Jamba](#ax2403-19887) 与 [Kimi Linear](#ax2510-26692) 按层组合递推和全局注意力。全局层仍须为所有位置维护记录。 | [KL 选层](#iclr2026-10009449) 判断哪些层适合转换。[NAtS-L](#icml2026-62207) 和 [STILL](#neurips2026-149260) 在层内挑选精读位置，[NHA](#acl2026-acl176) 则让长期槽位和近期原词共同竞争权重。 |
| [长度外推](reviews/attention-history/venues-2026.md#length) | [RoPE](#ax2104-09864) 和 [位置插值](#ax2306-15595) 处理位置范围。即使距离可表示，大量低分项也会分走权重，这又关联到 [entmax](#ax1905-05702) 的稀疏归一化。 | [Tree RoPE](#neurips2026-155984) 重新分解位置并从头训练。[ASEntmax](#iclr2026-10009641) 与 [Softplus Attention](#icml2026-62833) 改变归一化和重加权，处理随长度增长的权重分散。 |
| [汇聚与门控](reviews/attention-history/venues-2026.md#sinks) | [StreamingLLM](#ax2309-17453) 利用起始位置吸收权重的现象维持流式生成。[Gated Attention](#ax2505-06708) 发现输出门能缓解汇聚。哪些激活和梯度参与了这一变化？ | [Attention Attractors](#acl2026-acl51) 追踪信息汇聚和特征维度，[Spectral Spikes](#ax2611-20403) 研究协方差谱与梯度怎样随门控变化。 |
| [执行与数值稳定性](reviews/attention-history/venues-2026.md#systems) | [FlashAttention](#ax2205-14135) 给稠密计算分块，[DeltaNet 并行算法](#ax2406-06484) 给递推分块。到了真实硬件上，块大小、通信和低精度误差都会改变收益。 | [长上下文基准](#iclr2026-10009074) 比较单卡到多卡的开销，[TileSparse](#icml2026-61955) 按实际矩阵块分配预算。[FlexLA](#iclr2026-10009893) 自动生成线性内核，[三角求逆](#neurips2026-150772) 分析低精度稳定性。 |
| [视频生成](reviews/attention-history/venues-2026.md#video) | [TimeSformer](#ax2102-05095) 分开处理时间与空间。[DiT](#ax2212-09748) 把 Transformer 用于去噪。视频扩散需在多步去噪中反复处理相似帧。 | [AdaCluster](#cvpr2026-cvpr) 在推理时聚类相似查询和键。[BSA](#neurips2026-154292) 在训练时同时减少查询和键值块，并为跳过的位置补齐输出。 |

<details>
<summary>展开图解 · 沿九条技术路线回看近期热点的来源</summary>

![注意力热点的历史路线，按稀疏检索、缓存压缩、记忆写入、混合骨干等问题排列](reviews/attention-history/figures/hotspots.svg)

[打开原图](reviews/attention-history/figures/hotspots.svg)

</details>

### 哪些问题可以用对照实验继续追踪？

| 研究问题 | 已有观察 | 下一步怎样检验？ |
| --- | --- | --- |
| 记住事实，却答错版本，错误发生在哪里？ | [缓存与查询干预](#interventions) 分别追踪答案值与查询路径。 | 固定事实只换取值规则，再固定规则只换事实。分别替换查询、键和值，检查哪种干预会使答案切换。 |
| 索引漏选何时值得补算？ | [逐头修复](#verification) 对多键查找和常见词抽取的影响方向不同。 | 在遗漏概率相同的查询中比较值向量差异，再恢复候选集合，观察真实预测损失是否下降。 |
| 未来问题未知时，哪些记录应保留原词？ | [非均匀压缩](#hierarchy) 在不同任务上的收益有差异。 | 给同一历史安排多个独立问题。固定最终缓存字节数，比较写入时压缩、首问后压缩和逐问压缩的最差成绩及总耗时。 |

[完整设计与判别条件](reviews/causal-attention/questions.md) · [原始实验表格](reviews/causal-attention/evidence.md) · [返回研究方向](#contents)

<a name="library"></a>

## 第五部分　论文总索引与专题

<a name="years"></a>

### 按年份查找论文

早期 81 篇可在[早期编年](#early)直接顺读。下方列出 134 篇近期论文，点击简称跳到对应分支的详细摘要。

[1992–2016](#origins) · [2017–2018](#transformer) · [2019](#y2019) · [2020](#y2020) · [2021](#y2021) · [2022](#y2022) · [2023](#y2023) · [2024](#y2024) · [2025](#y2025) · [2026](#y2026) · [来源统计与引用](#sources)

<a name="y2023"></a>

#### 2023 年（19 篇）

| 月份 | 论文与技术报告 |
| --- | --- |
| 1 月 | [BLIP-2](#ax2301-12597) |
| 5 月 | [RWKV](#ax2305-13048) · [GQA](#ax2305-13245) · [Landmark Attention](#ax2305-16300) |
| 6 月 | [H₂O](#ax2306-14048) · [Position Interpolation](#ax2306-15595) |
| 7 月 | [LongNet](#ax2307-02486) · [Lost in the Middle](#ax2307-03172) · [RetNet](#ax2307-08621) · [FlashAttention-2](#ax2307-08691) |
| 8 月 | [LongBench](#ax2308-14508) · [YaRN](#ax2309-00071) |
| 9 月 | [PagedAttention](#ax2309-06180) · [StreamingLLM](#ax2309-17453) |
| 10 月 | [Ring Attention](#ax2310-01889) · [Mistral 7B](#ax2310-06825) |
| 12 月 | [Mamba](#ax2312-00752) · [Zoology](#ax2312-04927) · [GLA](#ax2312-06635) |

<a name="y2024"></a>

#### 2024 年（36 篇）

| 月份 | 论文与技术报告 |
| --- | --- |
| 1 月 | [Lightning Attention-2](#ax2401-04658) |
| 2 月 | [Repeat After Me](#ax2402-01032) · [KIVI](#ax2402-02750) · [Hedgehog](#ax2402-04347) · [LESS](#dong24f) · [LongRoPE](#ax2402-13753) · [Based](#ax2402-18668) |
| 3 月 | [MMDiT](#ax2403-03206) · [Jamba](#ax2403-19887) |
| 4 月 | [RWKV-5/6](#ax2404-05892) · [RULER](#ax2404-06654) · [Infini-attention](#ax2404-07143) · [SnapKV](#ax2404-14469) |
| 5 月 | [DeepSeek-V2 / MLA](#ax2405-04434) · [YOCO](#ax2405-05254) · [LCKV](#ax2405-10637) · [CLA](#ax2405-12981) · [Mamba-2 / SSD](#ax2405-21060) |
| 6 月 | [DeltaNet 并行算法](#ax2406-06484) · [Samba](#ax2406-07522) · [Short-Long Convolutions](#liu24ak) · [Quest](#ax2406-10774) · [MoA](#ax2406-14909) |
| 7 月 | [MInference](#ax2407-02490) · [TTT](#ax2407-04620) · [FlashAttention-3](#ax2407-08608) |
| 9 月 | [Gated Slot Attention / GSA](#ax2409-07146) |
| 10 月 | [Causal Retrieval](#hu25v) · [SageAttention](#ax2410-02367) · [Differential Transformer](#ax2410-05258) · [跨层 KV 对照](#ax2410-14442) |
| 12 月 | [FlexAttention](#ax2412-05496) · [Gated DeltaNet / GDN](#ax2412-06464) · [LongBench v2](#ax2412-15204) · [DeepSeek-V3](#ax2412-19437) · [Titans](#ax2501-00663) |

<a name="y2025"></a>

#### 2025 年（27 篇）

| 月份 | 论文与技术报告 |
| --- | --- |
| <a name="selection-2025"></a>1 月 | [TPA](#ax2501-06425) · [Softplus Attention](#icml2026-62833) |
| 2 月 | [NoLiMa](#ax2502-05167) · [DeltaProduct](#ax2502-10297) · [NSA](#ax2502-11089) · [MoBA](#ax2502-13189) · [MoM](#ax2502-13685) · [FlexPrefill](#ax2502-20766) |
| <a name="gates-2025"></a>3 月 | [FoX](#ax2503-02130) · [Linear-MoE](#ax2503-05447) · [RWKV-7](#ax2503-14456) · [XAttention](#ax2503-16428) |
| 4 月 | [Multi-Token Attention](#ax2504-00927) |
| 5 月 | [Gated Attention](#ax2505-06708) |
| 6 月 | [Log-Linear Attention](#ax2506-04761) · [ASEntmax](#iclr2026-10009641) |
| <a name="hybrids-2025"></a>7 月 | [Hybrid Linear Attention](#ax2507-06457) · [结构化打分](#kuang25a) |
| 9 月 | [BSA](#neurips2026-154292) |
| 10 月 | [vAttention](#iclr2026-10006397) · [NHA](#acl2026-acl176) · [Long-Context Attention Benchmark](#iclr2026-10009074) · [Kimi Linear / KDA](#ax2510-26692) |
| 11 月 | [KVTC](#iclr2026-10008708) |
| 12 月 | [DeepSeek-V3.2 / DSA](#ax2512-02556) · [Exact Flow Linear Attention](#neurips2026-154073) · [KL-Guided Layer Selection](#iclr2026-10009449) |

<a name="y2026"></a>

#### 2026 年（52 篇）

| 月份 | 论文与技术报告 |
| --- | --- |
| <a name="q1"></a>1 月 | [LongBench Pro](#ax2601-02872) |
| 2 月 | [STILL](#neurips2026-149260) · [NAtS-L](#icml2026-62207) · [Sketch & Walk](#icml2026-61048) · [Kalman Linear Attention](#icml2026-65832) · [MiniCPM-SALA](#ax2602-11761) · [GLM-5](#ax2602-15763) |
| 3 月 | [FlashAttention-4](#ax2603-05451) · [IndexCache](#ax2603-12201) · [AttnRes](#ax2603-15031) · [Mamba-3](#ax2603-15569) |
| <a name="q2"></a>4 月 | [AdaCluster](#cvpr2026-cvpr) · [Preconditioned DeltaNet](#icml2026-63733) · [CapKV](#icml2026-66558) · [DeepSeek-V4 / CSA、HCA](#ax2606-19348) · [FlexLA](#iclr2026-10009893) |
| 5 月 | [StreamIndex](#ax2605-02568) · [DASH](#ax2605-20936) · [三角矩阵求逆](#neurips2026-150772) · [Gated DeltaNet-2](#ax2605-22791) |
| 6 月 | [You Only Index Once](#ax2606-06467) · [MiniMax Sparse Attention](#ax2606-13392) |
| <a name="jul"></a>7 月 | [Through the Bottleneck](#ax2607-23054) · [RoBSA](#acl2026-acl46) · [Attention Attractors](#acl2026-acl51) · [TileSparse](#icml2026-61955) |
| <a name="late-summer"></a>8 月 | [LongCat Sparse Attention](#ax2608-01662) |
| 9 月 | [Recall and Control](#ax2609-04434) · [RouteRelay](#ax2609-07306) · [Complex KDA](#ax2609-24797) · [How Linear Attention Remembers](#ax2609-33093) · [CyFA](#ax2609-36259) |
| <a name="autumn"></a>10 月 | [GSA2](#ax2610-02816) · [LatentIndex](#ax2610-04635) |
| 11 月 | [Who Asks, Who Answers](#ax2611-01909) · [RecSA](#ax2611-07232) · [SPARE](#ax2611-07552) · [CVSA](#neurips2026-155083) · [ADIndex](#ax2611-12956) · [Bilateral Log-Linear Attention](#ax2611-18974) · [Attention Sinks as Spectral Spikes](#ax2611-20403) · [Lost in a Few Heads](#ax2611-21917) · [DTS](#ax2611-25938) · [Eliciting Recall](#ax2611-32969) · [NCA](#ax2612-00550) |
| <a name="dec"></a>12 月 | [混合层分工](#ax2612-01267) · [Superlinear Capacity](#ax2612-03155) · [MSA2](#ax2612-07395) · [Depth Hybrid Attention](#ax2612-09634) · [What Exact Recall Costs](#ax2612-13325) · [KV 输出失真最小化](#neurips2026-153808) · [Tree RoPE](#neurips2026-155984) |

<a name="sources"></a>

### 来源统计与引用

**160 篇有会议或期刊出处**（74.4%），其中 153 篇也有 arXiv 版本。同一工作只计一次。

| 年表分组 | 会议论文 | 期刊 | Workshop | 技术报告 | 仅登记 arXiv | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1992–2022 | 65 | 5 | 0 | 1 | 10 | 81 |
| 2023 | 14 | 1 | 0 | 0 | 4 | 19 |
| 2024 | 31 | 0 | 0 | 3 | 2 | 36 |
| 2025 | 23 | 0 | 1 | 2 | 1 | 27 |
| 2026 | 21 | 0 | 1 | 4 | 26 | 52 |
| 合计 | 154 | 6 | 2 | 10 | 43 | 215 |

按**年表时间**分组。会议论文以会议名单或论文集为准，含 152 篇主会和 2 篇 Findings。Workshop 单列。模型与技术报告归入报告栏。「仅登记 arXiv」表示当前只核到预印本，出版状态待核实。例如 [DTS](#ax2611-25938) 的作者在 arXiv 备注中写明 DATE 2027 已录用，本表等正式记录发布后再更新出处。

**为什么年表和主会专题篇数不同？** 2026 年表的 52 篇中有 21 篇会议论文。按会议届次查 2026 年，共有 32 篇，另 11 篇在 2025 年就有预印本。主会专题选读其中 29 篇，其余三篇分别是 [FlashAttention-4](#ax2603-05451)（MLSys）、[IndexCache](#ax2603-12201)（COLM）和 [Recall and Control](#ax2609-04434)（EMNLP Findings）。

**如何引用跨年论文？** [RoFormer](#ax2104-09864) 按 2021 年 4 月的预印本进入发展树，期刊引用采用 *Neurocomputing* 2024 年第 568 卷。[结构化矩阵打分](#kuang25a) 在 ICML 2025 的会期早于 9 月提交的 arXiv 版，年表采用 7 月。CSV 的 `year`、`month` 和 `date_source` 记录排序依据，`pub_year` 记录所引版本年份。[CSV 题录](papers/catalog.csv) · [BibTeX](papers/attention.bib)

**如何查原始实验？** 会议版与预印本可能有不同题名、署名和页码。例如 [FlashAttention-4](#ax2603-05451) 的 BibTeX 采用 MLSys 论文集署名，精读笔记按所引 arXiv 版本定位。复核数字时请使用笔记标明的版本。[FlashAttention-4 实验定位](reviews/attention-history/history.md#note-28)

### 阅读专题

[全仓论文总表](papers/README.md)沿用 17 个题录分类，覆盖全部年代。上文的 10 个方向用于组织近期研究，跨方向论文按主要贡献归入一处。发展史专题收录 151 篇，因果注意力专题收录 76 篇，其中 37 篇重合，再加入 25 篇补充原作，共计 215 篇独立文献。

| 阅读目的 | 入口 |
| --- | --- |
| 沿一条架构路线追原作与公式 | [发展史专题](reviews/attention-history/README.md) · [原作时间索引](reviews/attention-history/papers.md) · [46 篇精读](reviews/attention-history/history.md) · [七条补充路线](reviews/attention-history/extensions.md) |
| 查自回归模型怎样存、查和改写历史 | [因果注意力综述](reviews/causal-attention/README.md) · [原文章节与表格定位](reviews/causal-attention/papers.md) · [文献检索方法](reviews/causal-attention/method.md) |
| 比较训练条件、消融与实现 | [关键对照实验](reviews/causal-attention/evidence.md) · [公开模型配置](reviews/causal-attention/models.md) · [待验证问题](reviews/causal-attention/questions.md) |

本页覆盖截至 **2026 年 12 月 14 日** 的仓库收录文献，发展路线与题录于 **2026 年 12 月 15 日** 复核。实测数字取自原论文，在各自实验条件下比较。图形版发展树与时间线保留 2026 年 11 月的资料快照。

[按 17 个题录分类查论文](papers/README.md#topics) · [CSV 题录](papers/catalog.csv) · [BibTeX 引用库](papers/attention.bib) · [关键对照实验](reviews/causal-attention/evidence.md)

补充论文时，先在总表登记题录，根据主要贡献选择一个分支，按月份插入摘要，再把简称加入年份索引。若研究横跨多个问题，其他分支可用同一引用键链接到正文。独立专题放在 `reviews/<topic>/`。[贡献指南](CONTRIBUTING.md) · [返回研究方向](#contents)
