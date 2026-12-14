# Attention-Architectures · 注意力架构发展史

[发展树](#tree)　|　**[早期研究 · 1992–2022](#early)**　|　**[近期研究 · 2023–2026](#recent)**　|　[2026 年主会热点](#frontiers)　|　[论文与专题](#library)

一笔订单，周一的收货地址是杭州，周三改成了苏州。问“现在寄到哪里”，只要记住更新后的地址。问“周一填的是什么”，就得找回修改前的记录。这两个问题分别考验模型**更新当前状态**和**检索历史原文**的能力。

**翻译长句时，怎样找回源词？** 早期的循环编码器–解码器把整句压进固定向量，句子越长，越难保留所有细节。2014 年，Bahdanau 等让解码器每翻译一个词都能回看源句。2017 年，Transformer 又让同一序列里的位置直接交换信息，注意力由连接编码器与解码器的接口，变成了主干中的序列运算。[对齐与自注意力](#origins) · [Transformer](#transformer)

**每次都回看全文，代价有多大？** 2019 年的 Sparse Transformer 减少位置之间的连接，MQA 减少每个位置的键值缓存。2020 年的 Linear Transformer 把前缀累积成固定状态。2022 年的 FlashAttention 保留全部可见位置对，通过减少显存往返加速。[四种成本](#long-context)

**压缩历史时，哪些细节值得留下？** 2023 年的长文实验发现，模型即使读得下全文，也可能漏掉中间的证据。2024–2025 年，Based、Jamba 和 Kimi Linear 以不同方式组合压缩状态与逐位置读取。2026 年的研究进一步通过替换缓存、干预查询，检验答案存在哪里、哪个环节负责找到它。[有效长度](#y2023) · [模型组合](#models) · [缓存与查询干预](#late-summer)

<a name="contents"></a>

| 按时间读 | 篇数 | 这一阶段解决了什么问题 |
| --- | ---: | --- |
| [1992–2016](#origins) | 14 | 快权重、视觉注视与翻译对齐如何实现按内容读写？ |
| [2017–2018](#transformer) | 14 | 自注意力怎样成为主干，又怎样用于编码和生成？ |
| [2019](#y2019) | 13 | 哪些连接和头可以减少？高权重能解释预测吗？ |
| [2020](#y2020) | 15 | 稀疏连接、低秩投影和核方法分别节省哪一步？ |
| [2021](#y2021) | 17 | 怎样表示相对位置、改写关联、跨段读取？ |
| [2022](#y2022) | 8 | 保留精确打分时，如何减少显存读写？ |
| [2023](#y2023) | 19 | 扩窗、KV 缓存与递推状态如何支撑长文本生成？ |
| [2024](#y2024) | 35 | MLA 压缩什么？DeltaNet 怎样并行训练？混合模型如何分工？ |
| [2025](#y2025) | 19 | 模型能否在训练中学会选块、选词和按通道遗忘？ |
| [2026](#y2026) | 61 | 如何减少重复索引、发现漏选、定位答案究竟存在哪一层？ |

**215 篇论文与技术报告，每篇在年表中列一次。** 点击方法名可查完整题名、作者、引用键和专题笔记，方法名下的出处链接直达论文或出版页。时间优先取 arXiv 首次提交月，标有「会」「刊」「报告」的条目采用所引会议、期刊或报告的月份。同月工作并列，出版年份单独显示。例如 Titans 在 2024 年 12 月提交，发表于 NeurIPS 2025。

[按 17 个方向查论文](papers/README.md#topics) · [CSV 题录](papers/catalog.csv) · [BibTeX 引用库](papers/attention.bib) · [关键对照实验](reviews/causal-attention/evidence.md)

<a name="tree"></a>

### 注意力架构发展树

**→** 表示后者明确采用或扩展前者的机制，**⇢** 串起同一问题在不同时期的解法，**∥** 表示并列方案，**+** 表示组合。年份按下方年表。各条路线可以在同一个模型中汇合。

```text
注意力怎样读取和保留信息？
├─ 从对齐到主干
│  ├─ 跨序列读取   Graves（2013）⇢ Bahdanau（2014）→ Luong（2015）⇢ Transformer 交叉注意力
│  ├─ 序列内交互   LSTMN（2016）⇢ Transformer 多头自注意力（2017）
│  └─ 语言模型     Transformer → GPT（因果）∥ BERT（双向）∥ T5（编码器与解码器）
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

<a name="origins"></a>

### 1992–2016 年 · 从存储关联到动态对齐

1992 年的快权重让网络学习怎样改写一组权重，后来可用它解释线性注意力怎样存储关联。另一条路线从对齐出发。Graves 用移动窗口决定笔迹写到哪个字符，Bahdanau 用当前内容重新匹配源词，Luong 比较全局和局部读取。2016 年的 LSTMN 在一句话内部回看先前的隐状态，查询与被查询的内容来自同一序列。[跨序列对齐](reviews/attention-history/lineages.md#route-01) · [早期自注意力](reviews/attention-history/lineages.md#route-02)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 1992-01 · 刊 | [快权重记忆](papers/README.md#schmidhuber1992)<br>[Neural Computation 1992](https://doi.org/10.1162/neco.1992.4.1.131) | 让慢速网络学习怎样改写另一组快速变化的连接权重，把短期记忆放进权重矩阵。 |
| 2013-08 | [Graves 手写生成](papers/README.md#ax1308-0850)<br>[arXiv 1308.0850](https://arxiv.org/abs/1308.0850) | 用可微的高斯混合窗口沿文本向前移动，让笔迹生成速度与字符位置自动对齐。 |
| 2014-06 | [RAM](papers/README.md#ax1406-6247)<br>[NeurIPS 2014](https://proceedings.neurips.cc/paper_files/paper/2014/hash/3e456b31302cf8210edd4029292a40ad-Abstract.html) | 用循环网络决定下一次看哪里，以强化学习训练离散的注视动作，逐步识别图像。 |
| 2014-09 | [Bahdanau 加性注意力](papers/README.md#ax1409-0473)<br>[arXiv 1409.0473](https://arxiv.org/abs/1409.0473) | 每生成一个译词，都用解码状态给源词打分并加权求和，让长句能按需回读。 |
| 2014-10 | [Neural Turing Machine](papers/README.md#ax1410-5401)<br>[arXiv 1410.5401](https://arxiv.org/abs/1410.5401) | 将控制器与外部存储矩阵分开，按内容和位置寻址，学习读取、擦除和写入。 |
| 2015-02 | [Show, Attend and Tell](papers/README.md#ax1502-03044)<br>[ICML 2015](https://proceedings.mlr.press/v37/xuc15.html) | 生成图像描述时逐词选择视觉区域，对比连续加权的软注意力与采样区域的硬注意力。 |
| 2015-03 | [End-to-End Memory Networks](papers/README.md#ax1503-08895)<br>[NeurIPS 2015](https://proceedings.neurips.cc/paper_files/paper/2015/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html) | 把支持事实存入记忆，多轮执行查询、加权读取和更新，使后一次检索利用前一次的结果。 |
| 2015-06 | [Attentive Reader](papers/README.md#ax1506-03340)<br>[NeurIPS 2015](https://proceedings.neurips.cc/paper_files/paper/2015/hash/afdec7005cc9f14302cd0474fd0f3c96-Abstract.html) | 用问题表示给文章各位置打分，汇总与答案有关的段落信息，完成篇章填空。 |
| 2015-08 | [Luong 注意力](papers/README.md#ax1508-04025)<br>[EMNLP 2015](https://aclanthology.org/D15-1166/) | 比较点积、双线性等打分函数，提出两类读取方式，分别覆盖整个源句和预测位置附近的窗口。 |
| 2016-01 | [LSTMN](papers/README.md#ax1601-06733)<br>[EMNLP 2016](https://aclanthology.org/D16-1053/) | 把先前的隐状态保存在记忆带上，当前词按内容回看同一句中的早期词，形成循环式自注意力。 |
| 2016-02 | [Sparsemax](papers/README.md#ax1602-02068)<br>[ICML 2016](https://proceedings.mlr.press/v48/martins16.html) | 把分数投影到概率单纯形，使部分位置的权重精确为零，并给出训练所需的梯度。 |
| 2016-06 | [Decomposable Attention](papers/README.md#ax1606-01933)<br>[EMNLP 2016](https://aclanthology.org/D16-1244/) | 把自然语言推断拆成跨句软对齐、局部比较和全句汇总，展示显式词间匹配的作用。 |
| 2016-10 | [Fast Weights](papers/README.md#ax1610-06258)<br>[NeurIPS 2016](https://proceedings.neurips.cc/paper_files/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html) | 累加并衰减近期隐状态的外积，使循环网络能凭当前内容找回相似的近期活动。 |
| 2016-11 | [BiDAF](papers/README.md#ax1611-01603)<br>[arXiv 1611.01603](https://arxiv.org/abs/1611.01603) | 从同一张相似度表计算段落到问题、问题到段落两路注意力，为每个段落词构造问题相关表示。 |

<a name="transformer"></a>

### 2017–2018 年 · 注意力成为网络主干

早期自注意力仍依附于循环网络。Transformer 用多头自注意力在位置之间传递信息，使训练时同一层的各个位置可以并行计算。每个头用查询 **Q** 与可见位置的键 **K** 匹配，再按权重汇总值 **V**。自注意力从同一序列生成三者，交叉注意力从另一组表示取 K 和 V。[Transformer 精读](reviews/attention-history/history.md#note-06)

这个区别解释了随后出现的三类语言模型。GPT 用因果掩码限制每个词只能看当前和过去的位置，BERT 用双向编码器利用左右语境，2019 年的 T5 则保留编码器和解码器，由交叉注意力连接输入与输出。[三类骨干](reviews/attention-history/lineages.md#route-03)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2017-03 | [Self-Attentive Sentence Embedding](papers/README.md#ax1703-03130)<br>[arXiv 1703.03130](https://arxiv.org/abs/1703.03130) | 用多组可学习的权重把一句话汇聚成多个向量，以惩罚项鼓励各组关注不同内容。 |
| 2017-04 | [Monotonic Attention](papers/README.md#ax1704-00784)<br>[ICML 2017](https://proceedings.mlr.press/v70/raffel17a.html) | 训练时计算单调对齐的期望，在线解码时沿输入单向扫描，使模型能边接收边输出。 |
| 2017-06 | [Transformer](papers/README.md#ax1706-03762)<br>[NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) | 用多头缩放点积注意力（MHA）构成编码器和解码器，统一序列内部交互、因果生成和跨序列读取。 |
| 2017-09 | [SE / SENet](papers/README.md#ax1709-01507)<br>[arXiv 1709.01507](https://arxiv.org/abs/1709.01507) | 先把各特征图汇聚成通道描述，再预测通道门值，按输入调整各通道的强弱。 |
| 2017-10 | [GAT](papers/README.md#ax1710-10903)<br>[arXiv 1710.10903](https://arxiv.org/abs/1710.10903) | 只在节点的邻域内计算和归一化权重，让图上的消息传递随相邻节点的特征变化。 |
| 2017-11 | [Non-local Networks](papers/README.md#ax1711-07971)<br>[arXiv 1711.07971](https://arxiv.org/abs/1711.07971) | 用全局位置间的相似度加权汇总特征，让图像或视频中相距很远的两点直接交互。 |
| 2017-12 | [MoChA](papers/README.md#ax1712-05382)<br>[arXiv 1712.05382](https://arxiv.org/abs/1712.05382) | 先单调确定读到哪里，再回看边界附近的一小块输入，在流式对齐中保留局部软选择。 |
| 2018-03 | [Shaw 相对位置表示](papers/README.md#ax1803-02155)<br>[NAACL 2018](https://aclanthology.org/N18-2074/) | 在键和值中加入可学习的相对距离表示，让同一对词的交互能随间距改变。 |
| 2018-05 | [Online Softmax](papers/README.md#ax1805-02867)<br>[arXiv 1805.02867](https://arxiv.org/abs/1805.02867) | 一次扫描同步更新最大分数与指数和，合并不同分块时校正尺度，为分块 softmax 奠定基础。 |
| 2018-06 · 报告 | [GPT](papers/README.md#gpt2018)<br>[OpenAI 2018](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | 先用因果 Transformer 预测下一个词，再用监督数据微调，把同一套解码器迁移到多种理解任务。 |
| 2018-07 | [CBAM](papers/README.md#ax1807-06521)<br>[arXiv 1807.06521](https://arxiv.org/abs/1807.06521) | 依次估计通道权重和空间权重，让卷积特征同时选择哪些通道重要、哪些区域值得保留。 |
| 2018-10 | [Set Transformer](papers/README.md#ax1810-00825)<br>[ICML 2019](https://proceedings.mlr.press/v97/lee19d.html) | 设计对集合元素排列等变的注意力模块，用少量诱导点中转元素间交互，再汇聚成固定输出。 |
| 2018-10 | [BERT](papers/README.md#ax1810-04805)<br>[NAACL 2019](https://aclanthology.org/N19-1423/) | 通过遮盖词预测训练双向 Transformer 编码器，使同一个词的表示同时利用左右上下文。 |
| 2018-12 | [Efficient Attention](papers/README.md#ax1812-01243)<br>[arXiv 1812.01243](https://arxiv.org/abs/1812.01243) | 用矩阵乘法结合律先聚合键值，说明缩放归一化下的等价重排，并提出分开归一化的近似方案。 |

<a name="y2019"></a>

### 2019 年 · 长序列成本与注意力解释

Sparse Transformer 减少需要匹配的位置对，MQA 减少反复读取的 KV 头数。同期的解释性研究则发现，即使输出差不多，形成它的注意力权重也可能相差很大。研究者开始直接改动权重或屏蔽整个注意力头，观察预测如何变化。[解释与剪枝实验](reviews/attention-history/extensions.md#explain)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2019-01 | [Transformer-XL](papers/README.md#ax1901-02860)<br>[ACL 2019](https://aclanthology.org/P19-1285/) | 缓存上一段的隐状态供下一段读取，用相对位置区分不同段的词，延长跨段依赖。 |
| 2019-02 | [Attention is not Explanation](papers/README.md#ax1902-10186)<br>[NAACL 2019](https://aclanthology.org/N19-1357/) | 找到能维持相近预测的不同注意力分布，并对照梯度归因，揭示单看高权重解释预测的局限。 |
| 2019-04 | <a name="ax1904-10509"></a>[Sparse Transformer](papers/README.md#ax1904-10509)<br>[arXiv 1904.10509](https://arxiv.org/abs/1904.10509) | 用局部、跨步等稀疏连接分解全局交互，使远处位置能经少数层交换信息，并配套稀疏内核。 |
| 2019-05 | <a name="ax1905-05702"></a>[entmax](papers/README.md#ax1905-05702)<br>[ACL 2019](https://aclanthology.org/P19-1146/) | 用一族可调的概率映射连接 softmax 与 sparsemax，在翻译和形态变化任务中学习稀疏对齐和输出。 |
| 2019-05 | [Voita 等 · 专门化注意力头](papers/README.md#ax1905-09418)<br>[ACL 2019](https://aclanthology.org/P19-1580/) | 识别关注相对位置、句法关系或低频词的头，用可训练门观察剪枝时哪些专门功能被保留。 |
| 2019-05 | [Michel 等 · 多头冗余](papers/README.md#ax1905-10650)<br>[NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html) | 在推理时逐头屏蔽并测量性能变化，发现受测模型中部分注意力头可同时移除，敏感性因层而异。 |
| 2019-06 | [Is Attention Interpretable?](papers/README.md#ax1906-03731)<br>[ACL 2019](https://aclanthology.org/P19-1282/) | 依次删除或扰动注意力项，比较按权重和按梯度排序时改变预测所需的干预量。 |
| 2019-08 | [On Identifiability](papers/README.md#ax1908-04211)<br>[ICLR 2020](https://arxiv.org/abs/1908.04211) | 从值矩阵的零空间说明多套权重可产生相同输出，提出提取真正作用于输出的有效注意力。 |
| 2019-08 | [Attention is not not Explanation](papers/README.md#ax1908-04626)<br>[EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1002/) | 引入均匀权重、多次随机初始化和对抗式训练等对照，要求把解释标准和模型训练条件一起说明。 |
| 2019-08 | [Adaptive entmax](papers/README.md#ax1909-00015)<br>[EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1223/) | 让每个头单独学习 entmax 的形状参数，使稀疏度随层和头的任务分工而变。 |
| 2019-10 | [T5](papers/README.md#ax1910-10683)<br>[JMLR 2020](https://www.jmlr.org/papers/v21/20-074.html) | 将翻译、分类、问答统一为文本到文本生成，系统比较预训练目标与编码器、解码器结构。 |
| 2019-11 | [MQA](papers/README.md#ax1911-02150)<br>[arXiv 1911.02150](https://arxiv.org/abs/1911.02150) | 保留多个查询头，让它们共享一套键和值，降低逐词解码时反复读取历史缓存的带宽需求。 |
| 2019-11 | [Compressive Transformer](papers/README.md#ax1911-05507)<br>[ICLR 2020](https://arxiv.org/abs/1911.05507) | 把从短期缓存中淘汰的旧状态压缩后另存一层，让模型同时读取近期细节和远期摘要。 |

<a name="y2020"></a>

### 2020 年 · 高效注意力分成多条路线

把同一篇长文交给三种模型，Longformer 给每个词一扇局部窗口和少量全局入口，Linformer 把整段键值投影到更少的位置，Linear Transformer 则把可分解的键值特征先累加起来。三者分别改变**连接、序列长度、历史表示**。最后一种使自回归模型可以把历史压进固定大小的矩阵，也引出了下一年的问题，同一个键再次出现时怎样更新旧值？[稀疏连接与投影](reviews/attention-history/lineages.md#sparse) · [核分解](reviews/attention-history/lineages.md#route-11)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2020-01 | [Reformer](papers/README.md#ax2001-04451)<br>[ICLR 2020](https://arxiv.org/abs/2001.04451) | 用局部敏感哈希把相似位置分到同一桶，再在桶附近计算注意力，结合可逆层降低训练内存。 |
| 2020-03 | [Talking-Heads](papers/README.md#ax2003-02436)<br>[arXiv 2003.02436](https://arxiv.org/abs/2003.02436) | 在 softmax 前混合不同头的分数，归一化后再混合权重，使各头能交换匹配信息。 |
| 2020-03 | [Routing Transformer](papers/README.md#ax2003-05997)<br>[arXiv 2003.05997](https://arxiv.org/abs/2003.05997) | 用在线聚类把内容相近的查询和键路由到同一组，随输入改变长距离连接。 |
| 2020-04 | [Longformer](papers/README.md#ax2004-05150)<br>[arXiv 2004.05150](https://arxiv.org/abs/2004.05150) | 让多数位置只看邻近滑窗，少数全局位置与全篇通信，使长文编码的连接数随长度近似线性增长。 |
| 2020-05 | [Attention Rollout / Flow](papers/README.md#ax2005-00928)<br>[ACL 2020](https://aclanthology.org/2020.acl-main.385/) | 将残差连接纳入跨层权重连乘或网络流估计，追踪高层表示对输入词的依赖，并与消融对照。 |
| 2020-05 | [Conformer](papers/README.md#ax2005-08100)<br>[arXiv 2005.08100](https://arxiv.org/abs/2005.08100) | 在语音编码器中组合卷积与自注意力，分别捕捉局部声学模式和长距离语境。 |
| 2020-05 | [DETR](papers/README.md#ax2005-12872)<br>[arXiv 2005.12872](https://arxiv.org/abs/2005.12872) | 让一组可学习的对象查询从图像特征读取目标，用二分匹配训练无序的检测结果集合。 |
| 2020-05 | [GPT-3](papers/README.md#ax2005-14165)<br>[NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html) | 在大规模因果语言模型上比较零样本、单样本和少样本提示，展示仅靠上下文示例适应任务的能力。 |
| 2020-06 | [Linformer](papers/README.md#ax2006-04768)<br>[arXiv 2006.04768](https://arxiv.org/abs/2006.04768) | 沿序列轴把键和值投影到较少的代表位置，缩小每个查询需要匹配的矩阵宽度。 |
| 2020-06 | <a name="ax2006-16236"></a>[Linear Transformer](papers/README.md#ax2006-16236)<br>[ICML 2020](https://proceedings.mlr.press/v119/katharopoulos20a.html) | 用可分解核把键值外积和归一化量累积成前缀状态，实现整段线性计算与逐步递推解码。 |
| 2020-07 | [Modern Hopfield](papers/README.md#ax2008-02217)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/2657) | 从现代 Hopfield 网络的能量函数推导关联记忆更新，说明一次连续检索如何对应 softmax 注意力。 |
| 2020-07 | [BigBird](papers/README.md#ax2007-14062)<br>[NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/c8512d142a2d849725f31a9a7a361ab9-Abstract.html) | 在局部窗口与全局位置之外添加随机连接，为远距离信息提供更多路径，并分析稀疏网络的表达能力。 |
| 2020-09 | [Performer](papers/README.md#ax2009-14794)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/2726) | 用正交正随机特征近似指数点积核，先汇总键值再读取，以特征维数调节成本与近似误差。 |
| 2020-10 | [Deformable DETR](papers/README.md#ax2010-04159)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/3105) | 让每个查询围绕参考点预测少量多尺度采样位置及权重，集中读取与目标相关的图像特征。 |
| 2020-10 | [ViT](papers/README.md#ax2010-11929)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/3013) | 把图像切成小块并投影成 token，用标准 Transformer 编码器学习图像块之间的全局关系。 |

<a name="y2021"></a>

### 2021 年 · 相对位置、可改写记忆与状态空间

Schlag 等把 2020 年的线性注意力与早期快权重联系起来。简单累加会把同一订单的新旧地址叠在一起，DeltaNet 在写入前先按订单号读出旧地址，只写入预测误差。同期的 S4 从状态空间模型出发研究长程递推，这两条路线在 2024 年的 Gated DeltaNet 汇合。[快权重与纠错](reviews/attention-history/history.md#note-21) · [两种更新的汇合](#delta)

位置表示也出现分支。RoPE 旋转查询和键，让点积反映相对位移。ALiBi 直接给分数加上距离偏置。2023 年的位置插值与 YaRN 主要处理已有 RoPE 模型扩窗时遇到的尺度变化。[位置表示与外推](reviews/attention-history/lineages.md#route-22)

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2021-02 | [Nyströmformer](papers/README.md#ax2102-03902)<br>[arXiv 2102.03902](https://arxiv.org/abs/2102.03902) | 用少量代表查询和键构造三组小矩阵，经近似伪逆重建注意力的作用，减少全位置交互。 |
| 2021-02 | <a name="ax2102-05095"></a>[TimeSformer](papers/README.md#ax2102-05095)<br>[ICML 2021](https://proceedings.mlr.press/v139/bertasius21a.html) | 将视频块之间的注意力拆成同一空间位置沿时间交互、同一帧内沿空间交互两步。 |
| 2021-02 | <a name="ax2102-11174"></a>[DeltaNet 写入规则](papers/README.md#ax2102-11174)<br>[ICML 2021](https://proceedings.mlr.press/v139/schlag21a.html) | 将线性注意力解释为快权重记忆，写入前先读出旧值，只把新旧差值沿当前键方向写回。 |
| 2021-03 | [RFA](papers/README.md#ax2103-02143)<br>[ICLR 2021](https://iclr.cc/virtual/2021/poster/3213) | 用随机特征分解近似注意力核，使因果读取可递推，并研究用门控衰减历史贡献。 |
| 2021-03 | [Perceiver](papers/README.md#ax2103-03206)<br>[ICML 2021](https://proceedings.mlr.press/v139/jaegle21a.html) | 用固定规模的潜在查询交叉读取高维输入，把多轮自注意力留在较短的潜在序列中。 |
| 2021-03 | [Pure Attention](papers/README.md#ax2103-03404)<br>[ICML 2021](https://proceedings.mlr.press/v139/dong21a.html) | 证明在特定假设下，仅堆叠自注意力会使各位置表示迅速趋同，解释残差和前馈层的作用。 |
| 2021-03 | [Swin Transformer](papers/README.md#ax2103-14030)<br>[arXiv 2103.14030](https://arxiv.org/abs/2103.14030) | 在局部窗口内计算注意力，相邻层移动窗口边界，让原本隔开的图像块逐层交换信息。 |
| 2021-04 | <a name="ax2104-09864"></a>[RoFormer / RoPE](papers/README.md#ax2104-09864)<br>[arXiv 2104.09864](https://arxiv.org/abs/2104.09864) | 按位置旋转查询和键的二维分量，使两者的点积自然包含相对位移，给出 RoPE 的构造。 |
| 2021-05 | [GATv2](papers/README.md#ax2105-14491)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6366) | 调换线性变换与非线性打分的次序，解除原版 GAT 中邻居排序对查询节点的限制。 |
| 2021-06 | [Luna](papers/README.md#ax2106-01540)<br>[NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/14319d9cfc6123106878dc20b94fbaf3-Abstract.html) | 用较短的辅助序列先打包长输入，再由原位置查询解包，分两次交叉注意力传递全局信息。 |
| 2021-07 | [Perceiver IO](papers/README.md#ax2107-14795)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6269) | 用输出查询指定要预测的坐标、类别或模态，让同一潜在表示能解码成不同形状的输出。 |
| 2021-08 | [ALiBi](papers/README.md#ax2108-12409)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6261) | 直接按距离给注意力分数施加线性惩罚，让不同头以不同斜率偏好近邻，并测试长度外推。 |
| 2021-10 | [ABC](papers/README.md#ax2110-02488)<br>[arXiv 2110.02488](https://arxiv.org/abs/2110.02488) | 把历史键值映射到固定数量的记忆槽，用写入规则控制每个槽容纳哪些历史信息。 |
| 2021-10 | [S4](papers/README.md#ax2111-00396)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6959) | 利用结构化状态矩阵高效计算长卷积，使状态空间模型可以并行训练并在推理时递推。 |
| 2021-12 | [RETRO](papers/README.md#ax2112-04426)<br>[arXiv 2112.04426](https://arxiv.org/abs/2112.04426) | 用已读文本块检索外部语料中的近邻，再通过分块交叉注意力把检索内容接入语言模型。 |
| 2021-12 | [Rabe 与 Staats · 分块自注意力](papers/README.md#ax2112-05682)<br>[arXiv 2112.05682](https://arxiv.org/abs/2112.05682) | 分块计算和合并局部归一化结果，说明精确自注意力可以避开完整的二次规模中间矩阵。 |
| 2021-12 | [Latent Diffusion](papers/README.md#ax2112-10752)<br>[arXiv 2112.10752](https://arxiv.org/abs/2112.10752) | 在压缩后的图像潜空间去噪，通过交叉注意力把文本等条件传给图像特征。 |

<a name="y2022"></a>

### 2022 年 · 精确计算、外部记忆与跨模态生成

这一年有两个容易混淆的名字。**FLASH** 用块内注意力和跨块线性汇总改变模型的读取方式。**FlashAttention** 重新安排标准注意力的计算与数据搬运，保留稠密模式下的全部可见位置对。

| 时间 | 论文与出处 | 核心贡献 |
| --- | --- | --- |
| 2022-02 | [cosFormer](papers/README.md#ax2202-08791)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6040) | 用非负特征映射配合可分解的余弦距离权重，让线性注意力保留对近处位置的偏好。 |
| 2022-02 | [FLASH / GAU](papers/README.md#ax2202-10447)<br>[arXiv 2202.10447](https://arxiv.org/abs/2202.10447) | 以门控注意力单元简化特征混合，块内计算细粒度交互，块间通过线性汇总交换信息。 |
| 2022-03 | [Memorizing Transformers](papers/README.md#ax2203-08913)<br>[ICLR 2022](https://iclr.cc/virtual/2022/poster/6064) | 把历史键值存进外部近邻索引，查询时联合读取远处的相似记录与当前局部上下文。 |
| 2022-04 | [Flamingo](papers/README.md#ax2204-14198)<br>[NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html) | 将多帧视觉特征重采样为少量向量，在语言模型层间插入门控交叉注意力处理交错图文。 |
| 2022-05 | <a name="ax2205-14135"></a>[FlashAttention](papers/README.md#ax2205-14135)<br>[NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) | 在片上分块完成打分、在线归一化与值汇总，反向传播重算局部结果，减少显存读写。 |
| 2022-07 · 会 | [Perceiver AR](papers/README.md#hawthorne22a)<br>[ICML 2022](https://proceedings.mlr.press/v162/hawthorne22a.html) | 用末尾位置构造潜在查询，按因果掩码读取长前缀，再在较短的潜在序列上生成后续内容。 |
| 2022-09 | [Induction Heads](papers/README.md#ax2209-11895)<br>[arXiv 2209.11895](https://arxiv.org/abs/2209.11895) | 研究能按此前出现的模式续写的归纳头，追踪其形成时间与上下文学习能力变化的关系。 |
| 2022-12 | <a name="ax2212-09748"></a>[DiT](papers/README.md#ax2212-09748)<br>[arXiv 2212.09748](https://arxiv.org/abs/2212.09748) | 让 Transformer 在带噪潜空间图像块上执行去噪，比较条件注入方式和模型规模的影响。 |

<a name="long-context"></a>

#### 进入近期研究前，先算一次长上下文的成本

标准因果全注意力读入长度为 $n$ 的提示时，每头有 $n(n+1)/2$ 对可见位置，这个阶段叫**预填充**。使用 KV 缓存后，每生成一个新 token，只需用新查询读取当前可见的键和值，这个阶段叫**解码**。固定层数、头数和维度，长度翻倍后，整段匹配量约为四倍，单步解码读取量和 KV 容量约为两倍。[计算量与存储量推导](reviews/attention-history/lineages.md#cost)

| 具体改动 | 主要节省什么 | 仍要付出什么代价 |
| --- | --- | --- |
| FlashAttention 分块归一化 | 显存与片上存储之间的搬运量 | 稠密预填充仍要计算所有可见位置对 |
| MQA / GQA 共享头，MLA 压缩内容 | 每个位置的 KV 字节数 | 全局层仍要访问随长度增长的记录 |
| 滑窗、选块、选词 | 主注意力精读的位置数 | 需要支付筛选成本，窗口或候选以外的细节可能丢失 |
| 线性递推 | 用固定大小的矩阵汇总前缀 | 相近的键竞争有限状态，写入时可能相互干扰 |

[返回年表](#contents) · [进入近期研究](#recent)

<a name="recent"></a>

## 第二部分　近期研究（2023–2026 年，134 篇）

[2023 · 扩窗与解码](#y2023)　→　[2024 · 压缩与混合](#y2024)　→　[2025 · 选择与门控](#y2025)　→　[2026 · 索引、验证与分工](#y2026)

<a name="y2023"></a>

### 2023 年 · 长上下文从位置范围走向有效读取（19 篇）

#### 1–6 月 · 一份缓存要存多少、留多久？

GQA 让多个查询头共用一组键值，H₂O 进一步决定留下哪些历史位置。用一个简化例子看两者的差别。若有 32 个查询头，K 与 V 的头维度均为 128，每个元素 2 字节，则标准 MHA 每层每个 token 需要 16 KiB 的 KV。改成 8 组 GQA 后是 4 KiB，改成单组 MQA 是 512 B。H₂O 改变的是这个数字还要乘以多少个位置。算例仅计 K 与 V 张量。[共享方式与公式](reviews/attention-history/lineages.md#heads)

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-01 | [BLIP-2](papers/README.md#ax2301-12597)<br>[ICML 2023](https://proceedings.mlr.press/v202/li23q.html) | 图像编码器和语言模型都冻结时，怎样把视觉内容交给语言模型？Q-Former 用少量可学习查询提取图像信息，先训练图文对齐，再把查询输出投影成语言模型能读取的视觉提示。 |
| 2023-05 | [RWKV](papers/README.md#ax2305-13048)<br>[arXiv 2305.13048](https://arxiv.org/abs/2305.13048) | 以带时间衰减的键值加权和混合历史，再由当前输入控制输出。训练时可以沿序列并行，生成时只更新固定大小的状态，论文还验证了这类循环模型向更大参数规模扩展的可行性。 |
| 2023-05 | [GQA](papers/README.md#ax2305-13245)<br>[EMNLP 2023](https://aclanthology.org/2023.emnlp-main.298/) | MQA 让所有查询头共用一套 KV，GQA 则把查询头分组，组内共享。作者还把原有多头模型的键值投影按组平均，再继续训练，让已有检查点也能调节解码带宽与模型质量的取舍。 |
| 2023-05 | [Landmark Attention](papers/README.md#ax2305-16300)<br>[arXiv 2305.16300](https://arxiv.org/abs/2305.16300) | 每个文本块末尾插入一个地标 token，通过它学习当前查询对整块内容的需求。推理时可以先看地标，再将相关块调回做细粒度读取，把检索单位从单个词扩展到连续片段。 |
| 2023-06 | <a name="ax2306-14048"></a>[H₂O](papers/README.md#ax2306-14048)<br>[NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html) | 观察到少数历史位置反复获得较高注意力。H₂O 在固定缓存预算内保留近期位置和累计权重较大的旧位置，逐步驱逐其余 KV。很久以后才首次被问及的内容更容易受损。 |
| 2023-06 | <a name="ax2306-15595"></a>[位置插值 / PI](papers/README.md#ax2306-15595)<br>[arXiv 2306.15595](https://arxiv.org/abs/2306.15595) | 线性缩小长序列的位置坐标，使 RoPE 看到的最大位置落回训练范围，再用长样本短暂微调。代价是相邻位置的相位差也随之缩小，由此引出后续按频率分别缩放的方案。 |

#### 7–9 月 · 模型能读完，也能找到中间那句话吗？

位置插值扩展了模型可接受的输入范围。把同一份证据从文章开头移到中间，再移到末尾，就能测出模型对位置的依赖。把单篇问答换成多文档综合，考验的还包括能否把几处证据联系起来。Lost in the Middle 和 LongBench 分别给出了这两种检验方式。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-07 | [LongNet](papers/README.md#ax2307-02486)<br>[arXiv 2307.02486](https://arxiv.org/abs/2307.02486) | 把序列分段，并让不同分支随片段长度增加采样间隔。近处分支密集交互，远处分支以较少连接跨越大范围，多个尺度组合后可在较少层数内传递长距离信息。 |
| 2023-07 | [Lost in the Middle](papers/README.md#ax2307-03172)<br>[TACL 2024](https://aclanthology.org/2024.tacl-1.9/) | 在多文档问答和键值查找中保持答案内容固定，只改变证据在上下文中的位置。多个受测模型在开头或末尾表现更好，中间更差，揭示只报告最大窗口会掩盖位置敏感性。 |
| 2023-07 | [RetNet](papers/README.md#ax2307-08621)<br>[arXiv 2307.08621](https://arxiv.org/abs/2307.08621) | 为不同头指定不同的指数衰减率，让各头保留不同时间尺度的历史。利用衰减的可分解性，把同一保留机制写成并行、逐步递推和分块递推三种形式，分别服务训练与生成。 |
| 2023-07 | [FlashAttention-2](papers/README.md#ax2307-08691)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/17889) | 把长序列的不同查询块分给更多线程块，减少非矩阵乘运算，并让线程束各自处理部分查询，降低交换中间结果的开销。在小批量、长序列情况下也能让更多计算单元参与工作。 |
| 2023-08 | [LongBench](papers/README.md#ax2308-14508)<br>[ACL 2024](https://aclanthology.org/2024.acl-long.172/) | 将中英文的 21 个数据集整理成六类长上下文任务，覆盖单文档与多文档问答、摘要、少样本学习、合成任务及代码。模型可以在同一框架下比较定位证据、整合材料和续写代码的能力。 |
| 2023-08 | [YaRN](papers/README.md#ax2309-00071)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/17499) | 统一压缩位置会同时影响近距离顺序和远距离范围。YaRN 按 RoPE 频率分段处理，高频保留更多局部变化，低频承担更多插值，并调整注意力尺度以适应更长的序列。 |
| 2023-09 | [PagedAttention](papers/README.md#ax2309-06180)<br>[arXiv 2309.06180](https://arxiv.org/abs/2309.06180) | 把每个请求逻辑上连续的 KV 映射到按需分配的物理块。vLLM 借此减少预留空间与碎片，并让共享前缀的生成分支复用缓存块，主要收益体现在同时服务更多请求。 |
| 2023-09 | <a name="ax2309-17453"></a>[StreamingLLM](papers/README.md#ax2309-17453)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/18794) | 发现即使开头几个词语义很弱，很多头仍长期给它们分配权重。把这些汇聚位置与最近的滑窗一起保留，可稳定流式生成的困惑度。窗口外已丢弃的正文仍然无法逐词回查。 |

#### 10–12 月 · 保留原文、保留窗口，还是只保留状态？

Ring Attention 把序列分到多台设备，沿环传递键值块，仍计算全部可见位置对。Mistral 让每层直接读取一个短窗口。Mamba 与 GLA 把更早的内容写进递推状态。Zoology 提出一个能拉开这些模型差距的测试，先给出许多键值对，再陆续询问多个键对应的值。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2023-10 | [Ring Attention](papers/README.md#ax2310-01889)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/18463) | 将长序列分散到多台设备，每台保留自己的查询，沿环接收并转发其他设备的键值块。用分块归一化合并局部结果，让通信与计算重叠，合起来仍覆盖全部可见位置。 |
| 2023-10 | [Mistral 7B](papers/README.md#ax2310-06825)<br>[arXiv 2310.06825](https://arxiv.org/abs/2310.06825) | 在同一解码器中组合 GQA、滑动窗口和滚动缓存，预填充时按块处理长提示。每层只直接读取邻近位置，叠加多层后信息能传播得更远，远处原词则需要经中间层传递。 |
| 2023-12 | [Mamba](papers/README.md#ax2312-00752)<br>[arXiv 2312.00752](https://arxiv.org/abs/2312.00752) | 让状态空间模型的写入、读出和离散化步长随输入变化，使模型能选择何时记住一个符号、何时忽略干扰。通过硬件感知的并行扫描训练这种输入相关的递推。 |
| 2023-12 | [Zoology / MQAR](papers/README.md#ax2312-04927)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/18860) | 把语言建模损失拆到需要回忆前文关联的词上，发现这些词能解释受测注意力模型与门控卷积模型之间的大部分差距。提出多查询关联回忆任务 MQAR，单独改变键值对的数量和间隔。 |
| 2023-12 | [门控线性注意力 / GLA](papers/README.md#ax2312-06635)<br>[ICML 2024](https://proceedings.mlr.press/v235/yang24ab.html) | RetNet 为不同头预设衰减率，GLA 让当前输入决定各个通道遗忘多少。每步先缩放旧矩阵，再累加新的键值外积。用分块计算和局部高精度运算兼顾训练吞吐与长连乘的数值稳定性。 |

[返回年表](#contents) · [2024 年](#y2024)

<a name="y2024"></a>

### 2024 年 · 压缩键值、跨层共享与混合建模（35 篇）

#### 1–3 月 · 固定大小的状态能否逐字复述？

要原样复制一串随机字符，模型几乎无法借助语言规律补全遗漏。Repeat After Me 用这道题分析固定状态的容量，Based 和 Jamba 则给出了两种保留细节的办法，分别加入局部窗口和少量全局注意力层。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-01 | [Lightning Attention-2](papers/README.md#ax2401-04658)<br>[arXiv 2401.04658](https://arxiv.org/abs/2401.04658) | 因果掩码会阻碍直接用结合律重排整段计算。该算法把对角块内的可见位置交给矩阵乘，较早块的贡献通过递推状态传入，在长序列上减少逐词扫描和中间结果搬运。 |
| 2024-02 | [Repeat After Me](papers/README.md#ax2402-01032)<br>[ICML 2024](https://proceedings.mlr.press/v235/jelassi24a.html) | 把复述一段随机字符串作为可分析的任务。作者在给定精度与状态预算的假设下推导固定状态模型的复制限制，构造能按位置取回字符的浅层 Transformer，并用合成和实际复制任务验证差异。 |
| 2024-02 | <a name="ax2402-02750"></a>[KIVI](papers/README.md#ax2402-02750)<br>[ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html) | 键的异常值往往集中在固定通道，值的分布则更适合逐 token 处理。KIVI 对两者采用不同的分组方式做低比特量化，保留一段高精度近期缓存，在已有模型上减少解码显存。 |
| 2024-02 | [Hedgehog](papers/README.md#ax2402-04347)<br>[ICLR 2024](https://iclr.cc/virtual/2024/poster/19452) | 直接替换 softmax 的特征映射常会让注意力过于平坦，甚至改变候选排序。Hedgehog 学习能保留尖峰和排序的可分解特征，通过模仿已有注意力分布把预训练层转换为线性形式。 |
| 2024-02 | [LongRoPE](papers/README.md#ax2402-13753)<br>[ICML 2024](https://proceedings.mlr.press/v235/ding24i.html) | 搜索各旋转维度适合的插值比例，并允许开头一段位置采取不同处理。结合分阶段扩窗与短上下文回调，研究怎样在扩大最大位置范围的同时保留短文能力。 |
| 2024-02 | [Based](papers/README.md#ax2402-18668)<br>[ICML 2024](https://proceedings.mlr.press/v235/arora24a.html) | 用二阶 Taylor 特征汇总整个前缀，再用小滑窗保留局部细节。作者分别改变特征维度与窗口宽度，测量在给定状态字节数下可以找回多少关联，以及生成吞吐会受到多大影响。 |
| 2024-03 | [MMDiT](papers/README.md#ax2403-03206)<br>[ICML 2024](https://proceedings.mlr.press/v235/esser24a.html) | 文本和带噪图像块分别使用自己的投影权重，再把两组查询、键和值放入一次联合注意力。这样两种模态可以双向交换信息，同时各自保留适合本模态的参数。 |
| 2024-03 | <a name="ax2403-19887"></a>[Jamba](papers/README.md#ax2403-19887)<br>[arXiv 2403.19887](https://arxiv.org/abs/2403.19887) | 将多数 Mamba 层与少量 Transformer 层交错排列，再在部分前馈层使用混合专家。递推层控制长序列状态开销，注意力层保留逐位置访问，专家路由则调节每个 token 使用的参数量。 |

#### 4–5 月 · 同一段历史究竟要存几份？

SnapKV 挑位置，MLA 压缩单个位置的表示，YOCO、LCKV 和 CLA 减少层与层之间的重复存储。可以把一份常规缓存展开成四个乘数来读这些论文，分别是**独立缓存层数 × 保留位置数 × 每位置元素数 × 每元素字节数**。共享、驱逐、低秩投影和量化各自动了不同的乘数。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-04 | [RWKV-5/6](papers/README.md#ax2404-05892)<br>[arXiv 2404.05892](https://arxiv.org/abs/2404.05892) | RWKV-5 将时间混合的记忆扩展为多头矩阵状态，RWKV-6 进一步让混合系数和衰减随输入改变。前者扩展同一头内能表示的关联，后者允许同一通道按内容调节保留时间。 |
| 2024-04 | [RULER](papers/README.md#ax2404-06654)<br>[arXiv 2404.06654](https://arxiv.org/abs/2404.06654) | 将单次查找扩展到多条线索、多次查询、多跳追踪和聚合。实验可以独立增加序列长度与任务难度，据此测量某个模型达到指定质量时真正可用的上下文长度。 |
| 2024-04 | [Infini-attention](papers/README.md#ax2404-07143)<br>[arXiv 2404.07143](https://arxiv.org/abs/2404.07143) | 在当前片段内做因果 softmax 注意力，把旧片段写入固定大小的矩阵记忆。可学习的门融合两路读数，让新查询同时利用近处原文与远处摘要，跨段历史共享同一份容量。 |
| 2024-04 | [SnapKV](papers/README.md#ax2404-14469)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract-Conference.html) | 用提示末尾的一小段查询估计各头在生成时可能回看的位置，再通过池化保留高分位置及其邻域。压缩发生在生成开始前，选择效果取决于末段查询能否代表后续需求。 |
| 2024-05 | <a name="ax2405-04434"></a>[DeepSeek-V2 / MLA](papers/README.md#ax2405-04434)<br>[arXiv 2405.04434](https://arxiv.org/abs/2405.04434) | MLA 把同一位置各头的内容键值联合压缩成低维向量，另存携带 RoPE 的位置分量。解码时可将部分升维映射并入查询和输出投影，使每个位置占用更少缓存，同时还能逐位置打分。 |
| 2024-05 | <a name="ax2405-05254"></a>[YOCO](papers/README.md#ax2405-05254)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html) | 先由下半部的自解码器产生一份全局 KV，再让上半部各层通过交叉注意力重复查询。提示预填充在构建共享缓存后即可提前结束，省去为每个上层分别生成整段缓存的工作。 |
| 2024-05 | [LCKV](papers/README.md#ax2405-10637)<br>[arXiv 2405.10637](https://arxiv.org/abs/2405.10637) | 将多数层的查询接到少数上层产生的 KV 上，减少需要独立缓存的层数。由于较低层会依赖较高层的历史表示，作者设计了相应的训练和预填充方法来处理跨层依赖。 |
| 2024-05 | <a name="ax2405-12981"></a>[CLA](papers/README.md#ax2405-12981)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9e23d020c18e4c40d81c6a0fc7a46f68-Abstract-Conference.html) | 让相邻层沿用同一层生成的键和值，同时各自生成查询。跨层共享可以与 GQA 的组内共享叠加，一项减少独立缓存的层数，另一项减少每层的 KV 头数。 |
| 2024-05 | [Mamba-2 / SSD](papers/README.md#ax2405-21060)<br>[ICML 2024](https://proceedings.mlr.press/v235/dao24a.html) | 通过半可分矩阵，建立特定选择性状态空间模型与结构化掩码注意力之间的对偶。Mamba-2 每头使用标量乘单位阵的状态转移，块内做矩阵乘，块间传状态，兼顾训练并行与递推解码。 |

**压缩 KV 对精度有多大影响？** DeepSeek-V2 附录 D 的小型 MoE 对照里，MHA 换成 MLA 后，每个 token 的缓存元素从 110.6K 降到 15.6K，MMLU 从 48.7 变为 50.0。两者分别激活 2.5B 和 2.4B 参数，同为 1.33T 训练 token。论文比较 MQA、GQA 和 MHA 时另用了约 7B 的稠密模型，四种方法的名次需要在同一骨干上比较。[原文表 8–9](https://arxiv.org/pdf/2405.04434v5#page=31) · [完整实验条件](reviews/causal-attention/evidence.md)

#### 6–7 月 · 有序更新如何并行，稀疏读取怎样执行？

2021 年的 DeltaNet 已定义怎样按键改写。2024 年 6 月的论文解决了训练时的顺序依赖，让一块内的多次改写可以并行计算。Quest 与 MInference 的难点在筛选时机，前者为每个新查询选缓存页，后者为整段提示确定稀疏区域。FlashAttention-3 则研究稠密计算中哪些步骤可以重叠。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-06 | <a name="ax2406-06484"></a>[DeltaNet 并行算法](papers/README.md#ax2406-06484)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d13a3eae72366e61dfdc7eea82eeb685-Abstract-Conference.html) | 连续的 delta 写入依赖前一步读数，直接实现需要串行更新。论文用紧凑 WY 表示组织一系列有序低秩变换，让一块内的更新可并行计算，使 2021 年提出的写入规则更容易大规模训练。 |
| 2024-06 | [Samba](papers/README.md#ax2406-07522)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/29115) | 让选择性状态空间层负责跨窗口传播，让滑窗注意力层负责近期词之间的精细匹配。作者在短序列训练后延长测试输入，分别观察语言建模损失和记忆检索随距离的变化。 |
| 2024-06 | [Quest](papers/README.md#ax2406-10774)<br>[ICML 2024](https://proceedings.mlr.press/v235/tang24l.html) | 预先记录每页键向量各通道的最大值与最小值。解码时根据当前查询估算每页可能达到的最高分，仅从高分页面加载 KV。页越大，索引越小，但分数上界可能更宽松。 |
| 2024-06 | [MoA / Mixture of Attention Spans](papers/README.md#ax2406-14909)<br>[arXiv 2406.14909](https://arxiv.org/abs/2406.14909) | 不同头需要回看的范围差别很大。MoA 在校准数据上评估各层各头的窗口长度及其随输入长度变化的规则，把有限的总读取预算留给最依赖长距离信息的头。 |
| 2024-07 | [MInference](papers/README.md#ax2407-02490)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5dfbe6f5671e82c76841ba687a8a9ecb-Abstract-Conference.html) | 先离线识别不同头适合的稀疏模式，例如垂直线与斜线、块状区域。预填充时再根据当前输入决定实际要算的索引，并调用对应内核，减少处理整段长提示的时间。 |
| 2024-07 | [TTT](papers/README.md#ax2407-04620)<br>[ICML 2025](https://proceedings.mlr.press/v267/sun25h.html) | 把隐状态设成一个小模型的参数，每读入一段内容就用自监督目标更新这些参数，再用更新后的模型回答查询。比较线性层和多层感知机两种记忆，并以小批量更新提高并行度。 |
| 2024-07 | [FlashAttention-3](papers/README.md#ax2407-08608)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html) | 针对 Hopper 的异步矩阵乘与数据搬运能力，重叠计算、传输和 softmax 操作。进一步用分块量化与抑制异常值影响的变换支持 FP8，分别测量速度和相对高精度参考的误差。 |
| 2024-07 · 会 | [LESS](papers/README.md#dong24f)<br>[ICML 2024](https://proceedings.mlr.press/v235/dong24f.html) | 当逐位置缓存驱逐旧词时，把这些词的贡献写入固定大小的递推状态。后续查询同时读取留下的精确 KV 和被驱逐内容的近似摘要，缓解需要综合许多历史位置时的信息损失。 |
| 2024-07 · 会 | [CHELA / Short-Long Convolutions](papers/README.md#liu24ak)<br>[ICML 2024](https://proceedings.mlr.press/v235/liu24ak.html) | 提出 CHELA，以短卷积和长卷积提供不同尺度的距离偏好，线性注意力负责按内容选择。配合分块、分层的因果实现，检验在语言建模与长序列任务中两类机制能否互补。 |

#### 9–12 月 · 给旧记忆、匹配权重和新写入分别加控制

GSA 在有限槽位间分配记忆，Differential Transformer 允许两张权重图相互抵消。12 月的 Gated DeltaNet（GDN）把 Mamba-2 式的整头衰减和 DeltaNet 的按键纠错合到一次更新中。前者能快速淡化整批旧记录，后者可沿指定键的方向修订其中一条。[写入规则与退化关系](reviews/attention-history/lineages.md#route-12)

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2024-09 | [Gated Slot Attention / GSA](papers/README.md#ax2409-07146)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d3f39e51f5f634fb16cc3e658f8512b9-Abstract-Conference.html) | 把记忆拆成从键到槽位、从槽位到值两步。查询先在有限个槽位上归一化，再读取槽中的内容，输入相关的遗忘门控制旧信息留多久，使槽数成为可调的记忆预算。 |
| 2024-10 | [SageAttention](papers/README.md#ax2410-02367)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/29829) | 先对键做平滑处理，降低异常值给量化带来的误差，再用 INT8 计算查询与键的乘积。把不同计算环节分配给合适的精度，研究现有模型在推理时能获得的内核提速。 |
| 2024-10 | [Differential Transformer](papers/README.md#ax2410-05258)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/29792) | 用两组查询和键分别算出两张 softmax 权重图，按可学习系数相减后再读取值。共同偏高的背景项可以相消，差分权重也可以为负，改变了标准注意力只能正向加权的限制。 |
| 2024-10 | [跨层 KV 共享对照](papers/README.md#ax2410-14442)<br>[arXiv 2410.14442](https://arxiv.org/abs/2410.14442) | 把跨层 KV 共享方案按哪些层产生缓存、哪些查询读取缓存放进同一套对照。强压缩时，受测模型中共享上层 KV 的方案质量较好，同时增加训练成本和预填充延迟。 |
| 2024-12 | [FlexAttention](papers/README.md#ax2412-05496)<br>[arXiv 2412.05496](https://arxiv.org/abs/2412.05496) | 将用户定义的分数变换与可跳过的块掩码交给编译器，自动生成融合内核。研究者可以用同一接口实现滑窗、相对偏置或文档隔离，并利用已知的空块减少实际计算。 |
| 2024-12 | [Gated DeltaNet / GDN](papers/README.md#ax2412-06464)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/28219) | 把每头一个的遗忘门与按键纠错结合。先衰减整份旧状态，再读出当前键对应的值并按误差修订，既能清理一段过时历史，也能定向改写某条关联。论文比较了不同干扰类型下的召回。 |
| 2024-12 | [LongBench v2](papers/README.md#ax2412-15204)<br>[arXiv 2412.15204](https://arxiv.org/abs/2412.15204) | 用跨文档理解、长对话、代码仓库等场景的多选题考察长文推理。论文比较直接作答、检索辅助和增加推理过程等设置，追踪模型能否把分散证据组合成正确判断。 |
| 2024-12 | [DeepSeek-V3](papers/README.md#ax2412-19437)<br>[arXiv 2412.19437](https://arxiv.org/abs/2412.19437) | 将 MLA 用在大规模混合专家语言模型中，并结合负载均衡、多 token 预测和低精度训练。报告展示了压缩 KV 如何与专家并行及训练系统协同，整模型成绩同时受到这些设计的影响。 |
| 2024-12 | [Titans](papers/README.md#ax2501-00663)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119639) | 用在线更新的神经网络保存长期记忆，按新输入引起的预测误差调节写入，并用动量与遗忘控制更新。比较把长期记忆接成额外上下文、门控分支或独立层三种方案。 |

**不同检索题会改变方法排序。** 在 Gated DeltaNet 论文的 1.3B 模型、零样本 S-NIAH 4K 实验中，找口令时 DeltaNet 得到 99.0 分，Gated DeltaNet 得到 91.4 分。改成从正文找数字，两者分别为 18.6 和 92.2 分。干扰内容和目标形式都会影响遗忘机制的收益。[原文表 2](https://arxiv.org/pdf/2412.06464v3#page=5) · [不同目标与长度的对照](reviews/causal-attention/evidence.md)

[返回年表](#contents) · [2025 年](#y2025)

<a name="y2025"></a>

### 2025 年 · 让模型学习选择和遗忘（19 篇）

#### 1–2 月 · 先选块还是先压缩？

2024 年的 MInference 给已有模型的预填充挑选稀疏区域。2025 年的 NSA 与 MoBA 把选择放进可训练的架构。假设一页文档只有一个词直接决定答案。MoBA 用块平均键决定是否打开这一页，NSA 还会把压缩摘要交给主模型读取。块代表越粗，选块越便宜，关键单词也越容易被周围内容稀释。NoLiMa 更进一步，让问题与原文尽量少用相同词语，检验语义线索能否引导检索。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-01 | [Tensor Product Attention / TPA](papers/README.md#ax2501-06425)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119152) | 把每个 token 的多头查询、键和值分解成少数几对随输入变化的因子，分别描述头之间和通道之间的结构。解码时缓存键值因子，所需空间随分解秩调整，保留了不同头产生不同表示的能力。 |
| 2025-02 | [NoLiMa](papers/README.md#ax2502-05167)<br>[ICML 2025](https://proceedings.mlr.press/v267/modarressi25a.html) | 问题和证据如果共享一个罕见词，模型可以靠字面匹配找到答案。NoLiMa 刻意减少这种重合，要求模型先推断隐含关联再定位证据，暴露了部分模型在长距离语义检索上的性能下降。 |
| 2025-02 | [DeltaProduct](papers/README.md#ax2502-10297)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117900) | 让一个 token 连续执行多次广义 Householder 变换，扩大单步状态转移能表示的操作范围。通过改变每步变换次数，检验模型处理旋转、置换等状态跟踪任务的能力及额外成本。 |
| 2025-02 | [Native Sparse Attention / NSA](papers/README.md#ax2502-11089)<br>[arXiv 2502.11089](https://arxiv.org/abs/2502.11089) | 把历史分成三个并行读取分支。压缩分支概览远处内容并提供选块线索，选择分支精读入选块的原始 token，滑窗分支保留近邻。三路联合训练，使模型从训练时就适应稀疏访问。 |
| 2025-02 | <a name="ax2502-13189"></a>[MoBA](papers/README.md#ax2502-13189)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117997) | 对历史等长分块，以每块键的均值作为代表，当前查询挑选少量高分块并保留所在块的因果前缀。路由直接使用已有的查询和键，块大小决定一次选择能带回多少邻近内容。 |
| 2025-02 | <a name="ax2502-13685"></a>[Mixture-of-Memories / MoM](papers/README.md#ax2502-13685)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10011646) | 路由器按内容把 token 分配给多份独立的递推记忆，只更新选中的矩阵，另设共享记忆接收整条序列。分开写入能减少无关关联相互覆盖，同时增加需要常驻的状态总量。 |
| 2025-02 | [FlexPrefill](papers/README.md#ax2502-20766)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/29811) | 预填充长提示时，先估计当前输入下各头的注意力分布，再决定采用何种稀疏模式、保留多少块。相同长度的两段文本可以得到不同预算，注意力分散的头有机会读取更多位置。 |

#### 3–6 月 · 同样叫门控，门放在哪里？

FoX 在归一化前削弱部分历史位置的分数，Gated Attention 控制读完以后各通道输出多少，RWKV-7 和 Gated DeltaNet 则直接改写留给下一步的状态。三处操作分别影响**这一次选谁、这一次输出什么、下一次还能读到什么**。[打分和门控](reviews/attention-history/lineages.md#route-21) · [状态更新](reviews/attention-history/lineages.md#route-12)

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-03 | [Forgetting Transformer / FoX](papers/README.md#ax2503-02130)<br>[ICLR 2025](https://iclr.cc/virtual/2025/poster/28268) | 将输入相关的遗忘门引入 softmax 注意力。历史位置到当前查询之间经过的门值共同调节该位置的未归一化权重，模型可以根据中途出现的内容改变远处信息的影响范围。 |
| 2025-03 | [Linear-MoE](papers/README.md#ax2503-05447)<br>[arXiv 2503.05447](https://arxiv.org/abs/2503.05447) | 在统一训练框架里组合线性序列层、全注意力层和前馈专家，比较多种线性算子及混合方式。前两类层决定怎样读取历史，专家路由决定当前 token 使用哪些前馈参数，两者可以分别调整。 |
| 2025-03 | [RWKV-7](papers/README.md#ax2503-14456)<br>[arXiv 2503.14456](https://arxiv.org/abs/2503.14456) | 用带向量门的广义 delta 规则改写矩阵记忆，让衰减、移除旧关联和写入新内容可以沿不同方向进行。论文结合状态跟踪任务与语言建模，研究这种单步更新能表示哪些序列变换。 |
| 2025-03 | [XAttention](papers/README.md#ax2503-16428)<br>[ICML 2025](https://proceedings.mlr.press/v267/xu25ag.html) | 从打分矩阵的局部反对角线上抽样，用样本的累计分数估计整个块的重要性。采样覆盖块内不同的查询行和键列，筛选后才计算完整入选块，降低长提示预填充的筛选开销。 |
| 2025-04 | [Multi-Token Attention](papers/README.md#ax2504-00927)<br>[arXiv 2504.00927](https://arxiv.org/abs/2504.00927) | 在查询、键和头等维度引入卷积，让相邻词对共同决定当前位置的匹配权重。当单个词在多处重复时，周围几个词组成的短语可以帮助模型分辨真正相关的片段。 |
| 2025-05 | <a name="ax2505-06708"></a>[Gated Attention](papers/README.md#ax2505-06708)<br>[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/120216) | 系统改变门的位置、粒度和激活函数，发现给各头的缩放点积注意力输出加查询相关的 sigmoid 门效果较好。作者进一步观察训练稳定性、极端激活以及开头位置持续吸收高权重的现象。 |
| 2025-06 | <a name="ax2506-04761"></a>[Log-Linear Attention](papers/README.md#ax2506-04761)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10007581) | 把历史按时间尺度分层，近处片段单独保留，较老片段逐级合并。状态数量随序列长度对数增长，用额外记忆换取更细的远近区分，并给出 Mamba-2 和 Gated DeltaNet 上的并行实现。 |

#### 7–12 月 · 哪些层还值得逐位置读取？

对原始记录的访问可以隔几层发生一次，也可以每层只看部分候选。Kimi Linear 主要调节两类层的配置，DeepSeek-V3.2 则在读取之前加一道索引。DSA 在 9 月随 V3.2-Exp 亮相，年表采用 12 月提交的 V3.2 技术报告。[模型版本与时间线](reviews/attention-history/lineages.md#route-26)

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2025-07 | [Hybrid Linear Attention](papers/README.md#ax2507-06457)<br>[arXiv 2507.06457](https://arxiv.org/abs/2507.06457) | 训练 72 个模型，比较六种线性机制及不同全注意力占比。纯线性设置下表现领先的方法，混合后排名会改变。增加全注意力层对关联回忆的影响，在所测条件下比对平均语言建模损失更明显。 |
| 2025-07 · 会 | [Causal Retrieval / GCA](papers/README.md#hu25v)<br>[ICML 2025](https://proceedings.mlr.press/v267/hu25v.html) | 提出 Grouped Cross Attention，将文本切成块，用已读块检索相关的历史块，放进固定窗口辅助后续生成。检索器直接从后续词的预测损失学习，在因果约束下训练怎样调回远处信息。 |
| 2025-07 · 会 | [结构化矩阵打分](papers/README.md#kuang25a)<br>[ICML 2025](https://proceedings.mlr.press/v267/kuang25a.html) | 用块张量列车（BTT）和多层低秩矩阵（MLR）构造高秩或距离相关的双线性打分。在高维上下文回归和语言建模中，分别检验保留更多输入方向、给近邻分配更多计算会怎样改变学习效果。 |
| 2025-10 | <a name="ax2510-26692"></a>[Kimi Linear / KDA](papers/README.md#ax2510-26692)<br>[arXiv 2510.26692](https://arxiv.org/abs/2510.26692) | KDA 将每头一个的遗忘系数细化到键的各通道，让同一头内的信息具有不同寿命。Kimi Linear 在主干中每三层 KDA 配一层全局 MLA，让模型周期性地回到逐位置检索。 |
| 2025-12 | <a name="ax2512-02556"></a>[DeepSeek-V3.2 / DSA](papers/README.md#ax2512-02556)<br>[arXiv 2512.02556](https://arxiv.org/abs/2512.02556) | DSA 用轻量索引器为历史位置打分，主注意力只读取最多 2,048 个入选位置。论文给出稠密预热和稀疏适配流程。索引器本身仍扫描历史，因此整段预填充还含二次增长的计算项。 |

**保留多少全局层？** Kimi Linear 在 16 层、16 头、同等计算预算下对照了五种配比。下表中困惑度越低越好。[论文表 1](https://arxiv.org/pdf/2510.26692v2#page=8)

| KDA 与 MLA 层数比 | 0∶1 | 1∶1 | 3∶1 | 7∶1 | 15∶1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 验证集困惑度 | 5.77 | 5.66 | **5.65** | 5.70 | 5.82 |

在这组对照里，1∶1 和 3∶1 只差 0.01，判断差异是否稳定还需看多次训练的波动。实际发布的 48B-A3B Instruct 配置共 27 层，20 层 KDA、7 层全注意力，最后一次全局读取位于第 27 层。[配置逐层核对](reviews/causal-attention/models.md)

[返回年表](#contents) · [2026 年](#y2026)

<a name="y2026"></a>

### 2026 年 · 定位丢失的证据，测量检索成本（61 篇）

[1–3 月](#q1) · [4–6 月](#q2) · [7 月](#jul) · [8–9 月](#late-summer) · [10–11 月](#autumn) · [12 月](#dec) · [五场主会](#frontiers)

<a name="q1"></a>

#### 1–3 月 · 哪些层值得替换，哪些计算可以复用？

2025 年的 DSA 把主注意力的精读集合限制在少量位置，索引器仍要在每层重复扫描历史。2026 年的 IndexCache 利用相邻层选中位置相似的现象，研究隔几层重新选择一次还能保住关键证据。混合模型也需要选层，GLM-5 报告直接测量了全局层放在不同位置的影响。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-01 | [LongBench Pro](papers/README.md#ax2601-02872)<br>[arXiv 2601.02872](https://arxiv.org/abs/2601.02872) | 收集 1,500 个中英文长上下文样本，长度从 8K 到 256K，覆盖 11 类主要任务。把是否需要全文、输入长度和难度分别标注，可以区分局部定位失败与跨全文综合失败。 |
| 2026-02 | [MiniCPM-SALA](papers/README.md#ax2602-11761)<br>[arXiv 2602.11761](https://arxiv.org/abs/2602.11761) | 从已有 Transformer 检查点出发，选择哪些层保留稀疏读取，哪些改成线性递推。用约 1∶3 的 InfLLM-V2 与 Lightning Attention 配比，结合混合位置编码和继续训练，研究低成本架构转换。 |
| 2026-02 | [GLM-5](papers/README.md#ax2602-15763)<br>[arXiv 2602.15763](https://arxiv.org/abs/2602.15763) | 在 GLM-9B 上对照固定交替滑窗、搜索滑窗层位和递推混合，并分别报告直接转换及继续训练后的结果。即使全局层数量相同，放在哪几层也会显著改变长距离检索成绩。 |
| 2026-03 | [FlashAttention-4](papers/README.md#ax2603-05451)<br>[arXiv 2603.05451](https://arxiv.org/abs/2603.05451) | Blackwell 上矩阵乘加速后，指数运算和中间数据搬运占据更高比例。FA4 重排异步流水，部分指数用软件计算，按需重缩放，并利用片上张量存储与协作线程块降低反向传播的通信成本。 |
| 2026-03 | <a name="ax2603-12201"></a>[IndexCache](papers/README.md#ax2603-12201)<br>[arXiv 2603.12201](https://arxiv.org/abs/2603.12201) | 相邻层经常选中相近的历史位置。IndexCache 只在部分层重新运行索引器，其余层复用已选位置并用自己的查询读取。作者比较免训练的层位搜索和多层蒸馏，量化少运行索引器的代价。 |
| 2026-03 | [Attention Residuals / AttnRes](papers/README.md#ax2603-15031)<br>[arXiv 2603.15031](https://arxiv.org/abs/2603.15031) | 把查询的范围从序列位置扩展到网络深度。每层根据当前表示选择先前各层输出的混合权重，分块版本先在组内累加再跨组读取，减少保存和搬运全部中间层输出的开销。 |
| 2026-03 | <a name="ax2603-15569"></a>[Mamba-3](papers/README.md#ax2603-15569)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10010352) | 从状态空间离散化出发，改进连续动力学到离散更新的近似，引入复数状态表示旋转，并用多输入多输出递推提高计算利用率。论文分别考察状态跟踪能力和实际推理速度。 |

**只换层位会怎样？** GLM-5 报告在 40 层 GLM-9B 上保留一半全局层，另一半使用 4,096 词元滑窗。固定交替与搜索层位在直接转换后的 RULER 128K 上分别为 6.51 和 53.95 分。以 64K 长度继续训练 190B token 后，分数变成 44.93 和 69.59。搜索与评测都用了 RULER 任务族，换任务后还需单独比较。[原文表 4–5](https://arxiv.org/pdf/2602.15763v2#page=6) · [HELMET 与 RepoQA 对照](reviews/causal-attention/evidence.md)

<a name="q2"></a>

#### 4–6 月 · 远处的原文保留到什么粒度？

DeepSeek-V2 压缩的是每个位置的内容，V3.2 决定精读哪些位置。V4 把多个远端位置合并成一条记录，进一步改变了检索单位。固定状态模型面对另一种损失，写入新信息时可能破坏旧关联。5 月的 GDN-2 将擦除旧值与写入新值分开控制。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-04 · 会 | <a name="iclr2026-10006397"></a>[vAttention](papers/README.md#iclr2026-10006397)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10006397) | 当权重集中于少数位置时优先精算高分项，当权重分散时通过随机采样估计剩余贡献。将两者结合，给稀疏读出相对完整注意力的近似误差提供概率保证，研究不同头和查询上的估计可靠性。 |
| 2026-04 · 会 | <a name="iclr2026-10008708"></a>[KVTC](papers/README.md#iclr2026-10008708)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10008708) | 面向等待下一轮请求复用的前缀缓存，先用主成分分析去除特征相关性，再自适应量化和熵编码。这样可减少闲置缓存的存储与传输量，重新使用时还需支付解码恢复的成本。 |
| 2026-04 · 会 | <a name="iclr2026-10009074"></a>[Long-Context Attention Benchmark](papers/README.md#iclr2026-10009074)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10009074) | 用统一的测试设置比较单设备稠密与稀疏内核、多设备上下文并行方案。通过改变掩码、序列长度和设备规模，分析局部内核加速在何种情况下会被跨设备通信抵消。 |
| 2026-04 · 会 | <a name="iclr2026-10009449"></a>[KL-Guided Layer Selection](papers/README.md#iclr2026-10009449)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10009449) | 先用少量通用文本训练，根据输出分布的 KL 散度估计替换各层的敏感度，再挑选适合转换成线性注意力的层。后续通过隐藏状态与输出分布对齐，把已有模型蒸馏成混合架构。 |
| 2026-04 · 会 | <a name="iclr2026-10009641"></a>[ASEntmax](papers/README.md#iclr2026-10009641)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10009641) | 上下文变长时，大量低分位置加起来也可能分走相当大的概率。ASEntmax 为能产生零权重的 entmax 增加可学习温度，让模型按任务需要在集中匹配少量模式和广泛汇总之间调整。 |
| 2026-04 · 会 | <a name="iclr2026-10009893"></a>[FlexLA](papers/README.md#iclr2026-10009893)<br>[ICLR 2026](https://iclr.cc/virtual/2026/poster/10009893) | 把多种线性注意力的实现归纳为块内计算、块间传递状态和合并输出三个阶段。编译器从高层 PyTorch 描述生成融合内核，并处理跨设备通信，便于直接比较不同递推规则的执行成本。 |
| 2026-04 | <a name="ax2606-19348"></a>[DeepSeek-V4 / CSA 与 HCA](papers/README.md#ax2606-19348)<br>[arXiv 2606.19348](https://arxiv.org/abs/2606.19348) | 近处用滑窗保留原始 token，远处交替采用两种压缩。CSA 先轻度压缩再挑选相关条目，HCA 以更高压缩率合并历史后遍读摘要。远程读取的基本单位由单个位置变成了压缩记录。 |
| 2026-05 | [StreamIndex](papers/README.md#ax2605-02568)<br>[arXiv 2605.02568](https://arxiv.org/abs/2605.02568) | 索引打分也可能产生很大的中间矩阵。StreamIndex 将历史分批送入打分器，持续合并局部 top-k，只保留当前领先的候选，再检查所得集合与全量选择的一致性。主要节省的是临时工作内存。 |
| 2026-05 | [DASH](papers/README.md#ax2605-20936)<br>[arXiv 2605.20936](https://arxiv.org/abs/2605.20936) | 把每层应放全注意力还是线性算子的离散选择改写成可微搜索。先准备与教师模型对齐的候选算子，再冻结模型和算子权重，只优化结构选择参数，减少反复训练整套候选模型的成本。 |
| 2026-05 | <a name="ax2605-22791"></a>[Gated DeltaNet-2](papers/README.md#ax2605-22791)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/148191) | 将 KDA 中同时控制擦写幅度的标量拆成两个向量门，键侧控制旧关联擦除多少，值侧控制新内容写入多少。把两门约束成同一标量可还原 KDA，论文还给出相应的分块训练算法。 |
| 2026-06 · 会 | <a name="cvpr2026-cvpr"></a>[AdaCluster](papers/README.md#cvpr2026-cvpr)<br>[CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Tan_AdaCluster_Adaptive_Query-Key_Clustering_for_Sparse_Attention_in_Video_Generation_CVPR_2026_paper.html) | 视频相邻帧中有大量相似查询和键。AdaCluster 分别按角度相似性与欧氏距离聚类，并随层内分布调整聚类数量和保留范围，在推理时减少重复计算，无需重新训练视频模型。 |
| 2026-06 | <a name="ax2606-06467"></a>[You Only Index Once](papers/README.md#ax2606-06467)<br>[arXiv 2606.06467](https://arxiv.org/abs/2606.06467) | 在 YOCO 一类上层共享 KV 的模型中，进一步共享稀疏路由结果。一套索引器只挑一次 token，多个交叉解码层各自计算注意力，把搜索成本分摊到多层，代价是各层共用候选集合。 |
| 2026-06 | [MiniMax Sparse Attention](papers/README.md#ax2606-13392)<br>[arXiv 2606.13392](https://arxiv.org/abs/2606.13392) | 在 GQA 每组内独立挑选历史块，由轻量索引分支筛选，主分支精算入选块。训练时用辅助 KL 损失指导索引器，执行时对齐块布局，并把局部块计入总读取预算。 |

<a name="delta"></a>

#### 回到订单例子，五种写入规则怎样处理地址变更？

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

<a name="jul"></a>

#### 7 月 · 从整层混合到同一层内分配不同记忆

NHA 把长期槽位与短期原词放进同一次归一化，NAtS-L 则先决定哪些 token 值得单独留下。Preconditioned DeltaNet 和 Kalman Linear Attention 追问更细的一步，过去的观测如何决定今天这条新记录应该写得多重？

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-07 · 会 | <a name="acl2026-acl176"></a>[Native Hybrid Attention / NHA](papers/README.md#acl2026-acl176)<br>[ACL 2026](https://aclanthology.org/2026.acl-long.176/) | 用递推方式更新长期键值槽，把它们与短期滑窗内的逐词 KV 放在同一次 softmax 中竞争。每个查询头可以直接分配给旧摘要和新细节不同的权重，随输入调整两种记忆的用量。 |
| 2026-07 · 会 | <a name="acl2026-acl46"></a>[RoBSA](papers/README.md#acl2026-acl46)<br>[ACL 2026](https://aclanthology.org/2026.acl-long.46/) | 利用 MLA 已经把 RoPE 分量单独保存的特点，在解码时用这部分信息低成本估计候选块。再由完整注意力读取入选块，允许各层采用不同的稀疏选择，适用于已有 MLA 模型。 |
| 2026-07 · 会 | <a name="acl2026-acl51"></a>[Attention Attractors](papers/README.md#acl2026-acl51)<br>[ACL 2026](https://aclanthology.org/2026.acl-long.51/) | 追踪在不同查询下都反复获得高权重的词，考察它们如何汇聚前文并参与后续预测。受测模型中，许多汇聚位置来自语义较弱的常用词，其权重还与特定激活维度相关。 |
| 2026-07 · 会 | <a name="icml2026-61048"></a>[Sketch & Walk](papers/README.md#icml2026-61048)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/61048) | 用 Hadamard 随机投影粗估打分，再沿层间路径累计一个位置对后续表示的间接影响。按累计影响选择块，在提示预填充和逐步解码中复用同一套筛选逻辑，无需额外训练。 |
| 2026-07 · 会 | <a name="icml2026-61955"></a>[TileSparse](papers/README.md#icml2026-61955)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/61955) | 当多个查询头共享一份 KV 时，并非每个头都需要同一批键。TileSparse 把查询头与键联合纳入选择，按硬件真正执行的矩阵块分配预算，针对受计算吞吐限制的解码减少无效乘法。 |
| 2026-07 · 会 | <a name="icml2026-62207"></a>[NAtS-L](papers/README.md#icml2026-62207)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/62207) | 将混合架构的选择从整层推进到同层内的单个 token。通过学习路由，让部分位置保留逐词 KV 供 softmax 读取，其余位置由 Gated DeltaNet 汇总，使模型能按内容控制精确缓存的大小。 |
| 2026-07 · 会 | <a name="icml2026-62833"></a>[Softplus Attention](papers/README.md#icml2026-62833)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/62833) | 用 Softplus 将分数变为正数，经 L1 归一化和动态缩放控制分布形状，再用第二阶段重加权突出显著位置。论文研究推理序列变长时，这种处理能否减缓注意力逐渐分散的问题。 |
| 2026-07 · 会 | <a name="icml2026-63733"></a>[Preconditioned DeltaNet](papers/README.md#icml2026-63733)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/63733) | 把键值关联的写入视作在线最小二乘拟合。用对角预条件近似损失曲率，按方向修正更新步长，让 DeltaNet、GDN 和 KDA 在写入时利用不同键方向累积的统计信息。 |
| 2026-07 · 会 | <a name="icml2026-65832"></a>[Kalman Linear Attention](papers/README.md#icml2026-65832)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/65832) | 在记忆状态之外显式追踪估计的不确定性，由贝叶斯滤波决定新观测应对当前记忆产生多大影响。把卡尔曼滤波改写成信息形式，使沿时间的更新能通过满足结合律的扫描并行计算。 |
| 2026-07 · 会 | <a name="icml2026-66558"></a>[CapKV](papers/README.md#icml2026-66558)<br>[ICML 2026](https://icml.cc/virtual/2026/poster/66558) | 在注意力的线性高斯近似下，用保留子集能传递的互信息衡量缓存价值。借助统计杠杆分数近似选择最有信息量的 KV，把多种已有驱逐策略放到同一个优化目标下比较。 |
| 2026-07 | [Through the Bottleneck](papers/README.md#ax2607-23054)<br>[arXiv 2607.23054](https://arxiv.org/abs/2607.23054) | 在一个 114M 参数的 MLA 模型中，用奇异值分解、线性探针和干预检查内容潜向量与位置分量。研究显示该模型在压缩后仍能保留实体身份，并定位了参与模式续写的特定头。 |

<a name="late-summer"></a>

#### 8–9 月 · 记住答案和提出正确的查询，分别发生在哪里？

可以把两个问题的缓存对调，看模型最后回答哪一份材料。还可以让同一问题使用不同层的路由，观察哪些块从候选中消失。这两类实验分别检查信息存在哪里，以及之后能否找到它。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-08 | [LongCat Sparse Attention](papers/README.md#ax2608-01662)<br>[arXiv 2608.01662](https://arxiv.org/abs/2608.01662) | 研究 DSA 在部署时的两个瓶颈，索引反复打分和选中 KV 的地址过于分散。通过整理连续访存、跨层复用索引和分层筛选缩小搜索范围，分别考察各步骤对长序列延迟的影响。 |
| 2026-09 | [Recall and Control](papers/README.md#ax2609-04434)<br>[arXiv 2609.04434](https://arxiv.org/abs/2609.04434) | 在 Qwen3.5-4B 与 Falcon-H1-3B 中，提示处理完后拆开逐位置 KV 和递推状态。受测任务中，前者对事实与位置查找更重要，后者对持续遵守指定语言和角色更重要。 |
| 2026-09 | [RouteRelay](papers/README.md#ax2609-07306)<br>[arXiv 2609.07306](https://arxiv.org/abs/2609.07306) | 让少数层完整路由，中间层只重评上一层的入选块及少量接近入选或随机抽到的候选。只有候选超过原集合中的最低分时，才为该行重新搜索，让刷新频率随层间变化而变。 |
| 2026-09 | [Complex KDA](papers/README.md#ax2609-24797)<br>[arXiv 2609.24797](https://arxiv.org/abs/2609.24797) | 扩大 KDA 通道门和纠错系数的取值范围，让通道门提供一次反射，与单次 delta 变换组合实现二维旋转。在保持对角加秩一结构的同时，增强了模型对循环状态的跟踪能力。 |
| 2026-09 | [How Linear Attention Remembers](papers/README.md#ax2609-33093)<br>[arXiv 2609.33093](https://arxiv.org/abs/2609.33093) | 在两段含不同事实的提示之间交换指定状态，观察输出跟随哪一段变化。在受测混合 GDN 的查找任务里，交换 KV 对答案身份的影响远高于交换递推状态。纯递推模型另有读写路径。 |
| 2026-09 | [Cyclic Flow Attention / CyFA](papers/README.md#ax2609-36259)<br>[arXiv 2609.36259](https://arxiv.org/abs/2609.36259) | 用可学习时钟同步移动键槽和值槽，将每条新信息写到相对年龄为零的位置，查询再按内容选槽。换到绝对时钟坐标后，可以用两组标量衰减递推实现，并保留分块并行能力。 |

<a name="autumn"></a>

#### 10–11 月 · 跨层共享什么，最容易丢掉哪些线索？

如果后续层沿用同一组下标，它们也会漏掉首层筛掉的词。LatentIndex 让各层从共享索引表示重新打分，分层变体则在共同候选池内重排。RecSA 让未展开的分支留下摘要。NCA 则保留少量原始位置作锚点，把其余内容合并。三者给后续查询保留了不同的补救机会。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-10 | [Gated Slot Attention-2 / GSA2](papers/README.md#ax2610-02816)<br>[arXiv 2610.02816](https://arxiv.org/abs/2610.02816) | 将记忆拆成键到槽位和槽位到值两段，前段用门控 Oja 规则调整寻址，后段用门控 delta 规则改写内容。对照只修正一侧和同时修正两侧，检验地址与内容能否分别更新。 |
| 2026-10 | <a name="ax2610-04635"></a>[LatentIndex](papers/README.md#ax2610-04635)<br>[arXiv 2610.04635](https://arxiv.org/abs/2610.04635) | 多层共用一份低维索引缓存，各层仍能以自己的查询打分和选词。分层变体先由首层提出候选，后续层在其中重排，减少重复扫描，同时给不同层保留选择不同证据的自由。 |
| 2026-11 | <a name="ax2611-01909"></a>[Who Asks, Who Answers](papers/README.md#ax2611-01909)<br>[arXiv 2611.01909](https://arxiv.org/abs/2611.01909) | 在混合模型中分别干预下游读取头的查询和键。对 Qwen3.5-9B 的特定路径，去掉上游递推块的影响再重算查询，目标选择性下降更大，说明递推层也参与形成检索地址。 |
| 2026-11 | [Recursive Sparse Attention / RecSA](papers/README.md#ax2611-07232)<br>[arXiv 2611.07232](https://arxiv.org/abs/2611.07232) | 将历史 KV 组织成树，查询从根向下只展开少量分支。最终把精确 token 与未展开分支的摘要一起归一化。分支数和每级预算固定时，每次查询的搜索随长度对数增长，底层 KV 仍需保存。 |
| 2026-11 | [SPARE](papers/README.md#ax2611-07552)<br>[arXiv 2611.07552](https://arxiv.org/abs/2611.07552) | 用校准数据估计各层各头的键子空间，给不同状态分配不同秩，在压缩坐标中直接读写并补偿投影造成的偏差。论文比较同一字节预算下的子空间压缩与直接裁剪，测量两者损失的召回能力。 |
| 2026-11 | [ADIndex](papers/README.md#ax2611-12956)<br>[arXiv 2611.12956](https://arxiv.org/abs/2611.12956) | 利用多个查询常常找回同一批历史位置的现象，逐层校准哪些查询值得分组。以组级蒸馏训练索引器，为同组查询共享候选池，减少每个查询都重新扫描整个前缀的次数。 |
| 2026-11 | [Bilateral Log-Linear Attention](papers/README.md#ax2611-18974)<br>[arXiv 2611.18974](https://arxiv.org/abs/2611.18974) | 在偏重近邻的多级记忆之外，再维护一套锚定序列起点的层级，合并两次因果读取结果。远在开头的指令与刚出现的内容都能保留更细的分辨率，状态数量仍随长度对数增长。 |
| 2026-11 | <a name="ax2611-20403"></a>[Attention Sinks as Spectral Spikes](papers/README.md#ax2611-20403)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153587) | 从表示的协方差谱中找出与注意力汇聚对应的突出方向，分析输出门如何改变这些方向的强度。把前向激活和反向梯度的集中程度放在一起考察，解释门控影响训练稳定性的途径。 |
| 2026-11 | [Lost in a Few Heads](papers/README.md#ax2611-21917)<br>[arXiv 2611.21917](https://arxiv.org/abs/2611.21917) | 固定读块预算，用精确选择作参照，定位哪些头因块平均而遗漏关键 token。修复少量头能大幅提高多键检索，却可能降低常见词抽取成绩，说明选块误差对任务的影响有明显差异。 |
| 2026-11 | [DTS / Delta-Based Tile Scoring](papers/README.md#ax2611-25938)<br>[arXiv 2611.25938](https://arxiv.org/abs/2611.25938) | 比较局部相邻查询和键向量的变化，选出更能代表一个计算块的位置。先用代表点估计块的重要性，再对入选块使用原始查询、键和值计算注意力，降低稀疏预填充的打分成本。 |
| 2026-11 | [Eliciting Recall](papers/README.md#ax2611-32969)<br>[arXiv 2611.32969](https://arxiv.org/abs/2611.32969) | 先从真实语料分离出需要回想罕见关联的预测位置，再改变训练中的重复信号、提示方式和答案前缀。结果显示模型能存多少、是否学会写入、能否自行生成完整答案需要分别测量。 |
| 2026-11 | [Native Compressed Attention / NCA](papers/README.md#ax2612-00550)<br>[arXiv 2612.00550](https://arxiv.org/abs/2612.00550) | 在每个块内用学习到的分数保留重要 token 作为锚点，其余内容合并成摘要。再按不同头对压缩的敏感度分配锚点数量，通过短期微调让已有模型适应这种非均匀 KV 表示。 |

**答案由 KV 携带，递推层还做了什么？** 在 How Linear Attention Remembers 的受控混合 GDN 实验中，替换 KV 恢复了超过 99% 的供体效应，这个比例衡量替换状态引起的答案变化。Who Asks, Who Answers 干预 Qwen3.5-9B 的特定读取头，移除上游递推块影响后，重算 Q 使目标选择性从 5.45 降至 1.36，只重算 K 时为 4.80。两组实验分别定位了答案的载体和构造查询的路径。[状态替换图 6](https://arxiv.org/pdf/2609.33093v1#page=7) · [查询干预图 4](https://arxiv.org/pdf/2611.01909v1#page=7)

<a name="dec"></a>

#### 12 月 · 从稀疏率走向误差、召回与端到端成本

只知道留下了多少 KV，还无法判断答案会怎样变化。可以进一步测入选位置覆盖的概率、压缩后输出的失真、长距离证据恢复的预测收益，最后把筛选和补算的时间计入完整执行成本。

| 时间 | 论文与出处 | 研究问题、方法与主要发现 |
| --- | --- | --- |
| 2026-12 | [递推层与全局层的分工](papers/README.md#ax2612-01267)<br>[arXiv 2612.01267](https://arxiv.org/abs/2612.01267) | 用反事实干预拆开上下文传递与目标匹配两步。受测混合模型中，局部移位和递推状态帮助拼出目标键，全局注意力完成匹配和复制。作者还检查了训练捷径与中间状态压缩的影响。 |
| 2026-12 | [Linear Attention Has Superlinear Capacity](papers/README.md#ax2612-03155)<br>[arXiv 2612.03155](https://arxiv.org/abs/2612.03155) | 在键值外积累加、表示可设计的理论条件下，区分精确向量重建、近似重建和候选辨识。等维情形下精确重建容量受维数限制，后两种任务却可构造出超线性容量，结论依赖读出标准。 |
| 2026-12 | [MiniMax Sparse Attention 2 / MSA2](papers/README.md#ax2612-07395)<br>[arXiv 2612.07395](https://arxiv.org/abs/2612.07395) | 主分支通过共享 KV、扩大查询并行度来提高硬件利用率，索引分支以多头分数最大值筛块，并学习压缩索引键。提前两层启动部分索引与加载，让筛选、搬运和主计算重叠。 |
| 2026-12 | [Depth Hybrid Attention](papers/README.md#ax2612-09634)<br>[arXiv 2612.09634](https://arxiv.org/abs/2612.09634) | 在沿时间读取之前，先沿网络深度聚合早期层的表示。按注意力类型分开保存跨层信息，再为不同分支设计路由，让混合模型复用较浅层的特征，并控制新增的时间维缓存开销。 |
| 2026-12 | [What Exact Recall Costs](papers/README.md#ax2612-13325)<br>[arXiv 2612.13325](https://arxiv.org/abs/2612.13325) | 比较精确匹配重复文本与找回少数高分远端键能恢复多少预测收益。以 Gemma-3-1B 为例，精确重复匹配在散文和代码上分别恢复 12% 和 38% 的远程收益，专门的精确键值题则呈现不同规律。 |
| 2026-12 · 会 | <a name="neurips2026-149260"></a>[STILL](papers/README.md#neurips2026-149260)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149260) | 从滑窗内部的计算估计每个 token 的显著性，显著位置交给稀疏 softmax，其余内容由线性分支汇总。为转换已有模型设计层内路由，使远处的关键位置也能得到逐词读取的机会。 |
| 2026-12 · 会 | <a name="neurips2026-150772"></a>[Delta 规则的三角矩阵求逆](papers/README.md#neurips2026-150772)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/150772) | 研究 delta 规则分块并行时需要求逆的三角矩阵，比较直接法和迭代法如何累积舍入误差。结合低精度矩阵乘的执行特性，检验局部数值误差怎样影响完整模型的准确率和训练速度。 |
| 2026-12 · 会 | <a name="neurips2026-153808"></a>[KV 压缩与输出失真最小化](papers/README.md#neurips2026-153808)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153808) | 在统一的平均位宽预算下，用一阶扰动分析估计压缩每条 KV 对注意力输出的影响。把 0 bit 视作驱逐，让删除、低比特保存和高精度保留三种选择能够共同优化。 |
| 2026-12 · 会 | <a name="neurips2026-154073"></a>[Exact Flow Linear Attention](papers/README.md#neurips2026-154073)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154073) | 将通常的 delta 更新解释为连续动力系统的一步显式欧拉近似，利用秩一结构求出闭式演化。由此消除这一步的离散化误差，同时保留原有参数量、线性时间和分块并行形式。 |
| 2026-12 · 会 | <a name="neurips2026-154292"></a>[Bidirectional Sparse Attention / BSA](papers/README.md#neurips2026-154292)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154292) | 视频扩散训练中，同时跳过局部冗余查询、按每个查询的统计阈值选择键值块，再补齐缺失的输出位置。配套前向和反向内核，并分别测量注意力算子和包含优化器的完整训练步。 |
| 2026-12 · 会 | <a name="neurips2026-155083"></a>[Coverage-Verified Sparse Attention / CVSA](papers/README.md#neurips2026-155083)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155083) | 先做一次稀疏读取，再检查入选位置覆盖了多少 softmax 概率。覆盖充分的头直接接受结果，覆盖不足的头才补算，并用覆盖率合并修正结果，让选择错误有机会在同一解码步得到纠正。 |
| 2026-12 · 会 | <a name="neurips2026-155984"></a>[Tree RoPE](papers/README.md#neurips2026-155984)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155984) | 将绝对位置拆解成多个尺度的分量，组合它们产生旋转位置编码，再用位置偏移训练扩展模型见过的相位范围。论文从头训练模型，分别用长文困惑度和密钥查找检验远距离区分能力。 |

**少读了很多词，时间花到哪里去了？** MSA2 论文在大模型上固定新增 16K token，测量压缩索引键之前的预填充时间。已有历史从 64K 增至 1008K 时，索引器耗时从 27.5 ms 增至 268.3 ms，占比从 16.6% 升到 66.0%。如果索引耗时固定，即便省去全部其他计算，总耗时也最多减少约 34%。这解释了论文为何还要压缩索引键并提前启动筛选。[论文表 6](https://arxiv.org/pdf/2612.07395v1#page=18) · [分阶段计时](reviews/causal-attention/evidence.md)

[返回年表](#contents) · [按研究问题查 2026 年论文](reviews/attention-history/venues-2026.md)

<a name="models"></a>

#### 把几条路线放回完整模型

**DeepSeek 怎样缩小每次读取的历史？** 同一模型系列先后改动了三个量。V2 的 MLA 减少每个位置的缓存字节数，V3 沿用 MLA。V3.2 的 DSA 进一步限制主注意力精读的位置数。V4 保留近邻滑窗，远处先把多个位置合并成记录，CSA 从中筛选，HCA 遍读压缩率更高的摘要。[V2 的 MLA](#ax2405-04434) · [V3.2 的索引器](#ax2512-02556) · [V4 的两种压缩](#ax2606-19348)

**Kimi 和 Qwen 怎样分配全局层？** Kimi Linear 48B-A3B Instruct 用 20 层 KDA 和 7 层全局 MLA。Qwen3.5-0.8B 用 18 层 GDN 和 6 层全注意力。两者都安排少量层回看逐位置记录，因此这些层的缓存仍随长度增长。它们的递推层也可能帮助后来的全局层构造查询。[Kimi Linear](#ax2510-26692) · [逐层配置](reviews/causal-attention/models.md) · [查询干预](#ax2611-01909)

<a name="sharing"></a>

#### 第一层选了第 20 个词，第二层能否改选第 80 个词？

假设查询时第 20 个词和第 80 个词都可见，第一层的候选集合只包含第 20 个词。

| 共享对象 | 第二层可以怎样选择？ | 代表工作 |
| --- | --- | --- |
| 历史键值 KV | 可以。各层的查询不同，能给同一份历史打出不同分数。 | [YOCO](#ax2405-05254) ∥ [CLA](#ax2405-12981) |
| 首层选出的下标 | 如果第 80 个词未入选，直接复用集合的层就看不到它。刷新索引后才可能重新选中。 | [DSA](#ax2512-02556) → [IndexCache](#ax2603-12201) |
| KV 和入选下标 | 仍读第 20 个词。交叉解码层共用 KV 和候选集合，省去重复筛选。 | [YOCO](#ax2405-05254) → [You Only Index Once](#ax2606-06467) |
| 用于打分的潜在表示 | 可以重新打分。分层版本的选择范围限于首层提出的候选池。 | [LatentIndex](#ax2610-04635) |

同样每四层一组，LatentIndex 论文在 RULER 128K 上比较两种复用方式。IndexCache 换成 LatentIndex 后，DeepSeek-V3.2 从 93.59 升至 94.22，GLM-5 从 90.15 升至 96.81。逐层重选的收益随骨干而变。[原文表 1–2](https://arxiv.org/pdf/2610.04635v1#page=7) · [跨层共享实验](reviews/causal-attention/evidence.md)

<a name="frontiers"></a>

### 2026 年主会的八个热点从哪里来？

下表沿每个问题回看早期解法、留下的瓶颈和 2026 年的代表工作。点击方法名可跳到本页对应论文。五场主会共选入 29 篇，其中 MoM 与 Log-Linear Attention 于 2025 年首次提交，另外 27 篇列在 2026 年。[主会专题与原始出处](reviews/attention-history/venues-2026.md)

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

<a name="library"></a>

### 论文与专题

[全仓论文总表](papers/README.md)按 17 个研究方向索引。发展史专题收录 151 篇，因果注意力专题收录 76 篇，其中 37 篇重合，再加入 25 篇补充原作，共计 215 篇独立文献。

| 阅读目的 | 入口 |
| --- | --- |
| 沿一条架构路线追原作与公式 | [发展史专题](reviews/attention-history/README.md) · [原作时间索引](reviews/attention-history/papers.md) · [46 篇精读](reviews/attention-history/history.md) · [七条补充路线](reviews/attention-history/extensions.md) |
| 查自回归模型怎样存、查和改写历史 | [因果注意力综述](reviews/causal-attention/README.md) · [原文章节与表格定位](reviews/causal-attention/papers.md) · [文献检索方法](reviews/causal-attention/method.md) |
| 比较训练条件、消融与实现 | [关键对照实验](reviews/causal-attention/evidence.md) · [公开模型配置](reviews/causal-attention/models.md) · [待验证问题](reviews/causal-attention/questions.md) |

本页覆盖截至 **2026 年 12 月 14 日** 的仓库收录文献，发展路线于 **2026 年 12 月 15 日** 复核。实测数字取自原论文，在各自实验条件下比较。图形版发展树与时间线保留 2026 年 11 月的资料快照。

新增文献时可在总表登记题录，在本页相应年月补上贡献摘要。独立专题放在 `reviews/<topic>/`，并在上表添加入口。[贡献指南](CONTRIBUTING.md) · [返回年表](#contents)
