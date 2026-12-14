# Attention 论文总表

[返回首页](../README.md) · [筛选 CSV](catalog.csv) · [引用 BibTeX](attention.bib) · [按年查发展史](../reviews/attention-history/papers.md) · [按实验查因果注意力](../reviews/causal-attention/papers.md)

共 **215 篇**论文与技术报告，分为 **17 个方向**。每篇选一个主方向，相关路线和原文定位可交叉查阅。页内搜索支持方法简称、原题、首位作者与 arXiv 编号。

左列年份优先取 arXiv 首次提交年，其他条目采用所引报告或出版物的年份。题名链接优先指向已核对的出版页或会议页，下方另列会议届次和预印本。只列 arXiv 的条目可通过编号继续查找出版信息。

[怎样维护与去重](../CONTRIBUTING.md#catalog) · [七条补充路线](../reviews/attention-history/extensions.md) · [2026 主会选读](../reviews/attention-history/venues-2026.md)

<a name="topics"></a>

## 按问题检索

| 方向 | 篇数 | 研究问题 |
| --- | ---: | --- |
| [对齐、自注意力与基础模型](#origins) | 13 | 从生成时回看源句，到每一层都能读上下文，发生了什么？ |
| [打分、归一化与输出门控](#weights) | 10 | 改变分数、概率或读取后的输出，各有什么效果？ |
| [位置表示、长度外推与跨段访问](#positions) | 11 | 相隔多远的两个位置仍能正确匹配？ |
| [稀疏连接、内容路由与误差控制](#sparse) | 27 | 怎样挑出少量值得精读的位置，又怎样发现漏选？ |
| [低秩、潜在查询与序列压缩](#compression) | 9 | 压缩序列和压缩查询分别丢掉了哪些自由度？ |
| [KV 头共享、表示压缩与缓存管理](#cache) | 13 | 每个历史位置需要存几组键值、多少字节？ |
| [跨层共享与索引复用](#sharing) | 10 | 多层共用键值、候选位置或索引表示有什么差别？ |
| [核特征与线性注意力](#linear) | 7 | 什么相似度能让历史先汇总、再接受查询？ |
| [快权重、遗忘门与 Delta 更新](#delta) | 14 | 同一条事实被多次改写时，怎样遗忘与纠错？ |
| [多级状态、外部检索与在线学习](#memory) | 16 | 何时需要额外的槽位、检索库、时间层级或在线更新？ |
| [状态空间模型与时间混合](#ssm) | 7 | 哪类递推可以展开成结构化注意力？ |
| [混合架构、层位与分工](#hybrid) | 19 | 哪些层构造查询，哪些层需要逐位置读取？ |
| [内核、精度与分布式执行](#systems) | 16 | 怎样让减少的计算与访存变成实际加速？ |
| [可解释性、头剪枝与表达能力](#interpretation) | 10 | 高权重或有规律的头是否真的影响预测？ |
| [有效上下文、复制与记忆容量](#eval) | 11 | 从精确复制到多证据推理，有效长度怎样变化？ |
| [图像、视频、多模态与扩散模型](#vision) | 17 | 图像块、视频帧与文本在何处交换信息？ |
| [图结构与流式语音](#structured) | 5 | 图邻接关系和流式输入怎样限制可见范围？ |

<a name="origins"></a>

## 对齐、自注意力与基础模型（13）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1308-0850"></a>2013<br>**Graves** | [Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850)<br>Alex Graves · arXiv 1308.0850 | 沿字符序列移动可微窗口来生成笔迹<br>[路线 01](../reviews/attention-history/lineages.md#route-01) · [精读](../reviews/attention-history/history.md#note-01) |
| <a name="ax1409-0473"></a>2014<br>**Bahdanau** | [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)<br>Dzmitry Bahdanau 等 · arXiv 1409.0473 | 每个翻译步重新对源词做加性打分<br>[路线 01](../reviews/attention-history/lineages.md#route-01) · [精读](../reviews/attention-history/history.md#note-02) |
| <a name="ax1506-03340"></a>2015<br>**Attentive Reader** | [Teaching Machines to Read and Comprehend](https://proceedings.neurips.cc/paper_files/paper/2015/hash/afdec7005cc9f14302cd0474fd0f3c96-Abstract.html)<br>Karl Moritz Hermann 等 · NeurIPS 2015 · [1506.03340](https://arxiv.org/abs/1506.03340) | 根据问题加权读取文章中的线索<br>[专题](../reviews/attention-history/extensions.md#alignment) |
| <a name="ax1508-04025"></a>2015<br>**Luong** | [Effective Approaches to Attention-based Neural Machine Translation](https://aclanthology.org/D15-1166/)<br>Minh-Thang Luong 等 · EMNLP 2015 · [1508.04025](https://arxiv.org/abs/1508.04025) | 对比全局和局部翻译对齐及打分函数<br>[路线 01](../reviews/attention-history/lineages.md#route-01) · [精读](../reviews/attention-history/history.md#note-04) |
| <a name="ax1601-06733"></a>2016<br>**LSTMN** | [Long Short-Term Memory-Networks for Machine Reading](https://aclanthology.org/D16-1053/)<br>Jianpeng Cheng 等 · EMNLP 2016 · [1601.06733](https://arxiv.org/abs/1601.06733) | 从先前的隐状态中选择与当前词有关的信息<br>[路线 02](../reviews/attention-history/lineages.md#route-02) · [精读](../reviews/attention-history/history.md#note-05) |
| <a name="ax1606-01933"></a>2016<br>**Decomposable Attention** | [A Decomposable Attention Model for Natural Language Inference](https://aclanthology.org/D16-1244/)<br>Ankur P. Parikh 等 · EMNLP 2016 · [1606.01933](https://arxiv.org/abs/1606.01933) | 把句对推理拆为对齐、比较与汇总<br>[专题](../reviews/attention-history/extensions.md#alignment) |
| <a name="ax1611-01603"></a>2016<br>**BiDAF** | [Bidirectional Attention Flow for Machine Comprehension](https://arxiv.org/abs/1611.01603)<br>Minjoon Seo 等 · arXiv 1611.01603 | 在问题和段落之间双向传递信息<br>[专题](../reviews/attention-history/extensions.md#alignment) |
| <a name="ax1703-03130"></a>2017<br>**Self-Attentive Sentence Embedding** | [A Structured Self-attentive Sentence Embedding](https://arxiv.org/abs/1703.03130)<br>Zhouhan Lin 等 · arXiv 1703.03130 | 多组注意力权重汇聚句子不同侧面<br>[路线 02](../reviews/attention-history/lineages.md#route-02) |
| <a name="ax1706-03762"></a>2017<br>**Transformer** | [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)<br>Ashish Vaswani 等 · NeurIPS 2017 · [1706.03762](https://arxiv.org/abs/1706.03762) | 多头缩放点积统一自注意力与交叉注意力<br>[路线 01](../reviews/attention-history/lineages.md#route-01) · [路线 02](../reviews/attention-history/lineages.md#route-02) · [精读](../reviews/attention-history/history.md#note-06) · [阅读定位](../reviews/causal-attention/papers.md#ax1706-03762) |
| <a name="ax1810-04805"></a>2018<br>**BERT** | [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/)<br>Jacob Devlin 等 · NAACL 2019 · [1810.04805](https://arxiv.org/abs/1810.04805) | 通过遮盖词预测训练双向编码器<br>[路线 03](../reviews/attention-history/lineages.md#route-03) · [精读](../reviews/attention-history/history.md#note-07) |
| <a name="gpt2018"></a>2018<br>**GPT** | [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)<br>Alec Radford 等 · OpenAI 2018 | 用因果解码器进行生成式预训练<br>[路线 03](../reviews/attention-history/lineages.md#route-03) |
| <a name="ax1910-10683"></a>2019<br>**T5** | [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://www.jmlr.org/papers/v21/20-074.html)<br>Colin Raffel 等 · JMLR 2020 · [1910.10683](https://arxiv.org/abs/1910.10683) | 用编码器和解码器统一文本到文本任务<br>[路线 03](../reviews/attention-history/lineages.md#route-03) · [路线 22](../reviews/attention-history/lineages.md#route-22) |
| <a name="ax2005-14165"></a>2020<br>**GPT-3** | [Language Models are Few-Shot Learners](https://proceedings.neurips.cc/paper_files/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html)<br>Tom B. Brown 等 · NeurIPS 2020 · [2005.14165](https://arxiv.org/abs/2005.14165) | 用上下文示例评估大规模自回归模型<br>[路线 03](../reviews/attention-history/lineages.md#route-03) · [精读](../reviews/attention-history/history.md#note-08) |

[返回方向列表](#topics)

<a name="weights"></a>

## 打分、归一化与输出门控（10）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1602-02068"></a>2016<br>**Sparsemax** | [From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification](https://proceedings.mlr.press/v48/martins16.html)<br>André F. T. Martins 等 · ICML 2016 · [1602.02068](https://arxiv.org/abs/1602.02068) | 用单纯形投影得到含零权重的分布<br>[路线 10](../reviews/attention-history/lineages.md#route-10) |
| <a name="ax1905-05702"></a>2019<br>**entmax** | [Sparse Sequence-to-Sequence Models](https://aclanthology.org/P19-1146/)<br>Ben Peters 等 · ACL 2019 · [1905.05702](https://arxiv.org/abs/1905.05702) | 在序列生成中学习稀疏概率分布<br>[路线 10](../reviews/attention-history/lineages.md#route-10) |
| <a name="ax1909-00015"></a>2019<br>**Adaptive entmax** | [Adaptively Sparse Transformers](https://aclanthology.org/D19-1223/)<br>Gonçalo M. Correia 等 · EMNLP-IJCNLP 2019 · [1909.00015](https://arxiv.org/abs/1909.00015) | 让不同注意力头学习不同稀疏度<br>[路线 10](../reviews/attention-history/lineages.md#route-10) |
| <a name="ax2003-02436"></a>2020<br>**Talking-Heads** | [Talking-Heads Attention](https://arxiv.org/abs/2003.02436)<br>Noam Shazeer 等 · arXiv 2003.02436 | 在归一化前后跨头混合分数或权重<br>[路线 21](../reviews/attention-history/lineages.md#route-21) |
| <a name="ax2410-05258"></a>2024<br>**Differential Transformer** | [Differential Transformer](https://iclr.cc/virtual/2025/poster/29792)<br>Tianzhu Ye 等 · ICLR 2025 · [2410.05258](https://arxiv.org/abs/2410.05258) · [OpenReview](https://openreview.net/forum?id=OvoCm1gGhN) | 用两张注意力图的加权差读取值<br>[路线 21](../reviews/attention-history/lineages.md#route-21) · [阅读定位](../reviews/causal-attention/papers.md#ax2410-05258) |
| <a name="ax2503-02130"></a>2025<br>**FoX** | [Forgetting Transformer: Softmax Attention with a Forget Gate](https://iclr.cc/virtual/2025/poster/28268)<br>Zhixuan Lin 等 · ICLR 2025 · [2503.02130](https://arxiv.org/abs/2503.02130) · [OpenReview](https://openreview.net/forum?id=q2Lnyegkr8) | 让遗忘门沿时间调节注意力分数<br>[路线 21](../reviews/attention-history/lineages.md#route-21) |
| <a name="ax2504-00927"></a>2025<br>**Multi-Token Attention** | [Multi-Token Attention](https://arxiv.org/abs/2504.00927)<br>Olga Golovneva 等 · arXiv 2504.00927 | 让相邻位置共同影响当前匹配<br>[阅读定位](../reviews/causal-attention/papers.md#ax2504-00927) |
| <a name="ax2505-06708"></a>2025<br>**Gated Attention** | [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://neurips.cc/virtual/2025/poster/120216)<br>Zihan Qiu 等 · NeurIPS 2025 · [2505.06708](https://arxiv.org/abs/2505.06708) · [OpenReview](https://openreview.net/forum?id=1b7whO4SfY) | 比较输出门的位置、非线性与注意力汇聚<br>[路线 21](../reviews/attention-history/lineages.md#route-21) · [阅读定位](../reviews/causal-attention/papers.md#ax2505-06708) |
| <a name="ax2611-20403"></a>2026<br>**Attention Sinks as Spectral Spikes** | [Attention Sinks as Spectral Spikes: A Mechanism Analysis of Gated Attention](https://neurips.cc/virtual/2026/poster/153587)<br>Seojin Kim 等 · NeurIPS 2026 · [2611.20403](https://arxiv.org/abs/2611.20403) | 通过协方差谱和梯度分析输出门<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-153587) · [阅读定位](../reviews/causal-attention/papers.md#ax2611-20403) |
| <a name="acl2026-acl51"></a>2026<br>**Attention Attractors** | [Exploring Attention Attractors in Large Language Models](https://aclanthology.org/2026.acl-long.51/)<br>Ziheng Wang 等 · ACL 2026 | 研究持续吸收高权重的词元及其信息汇聚作用<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-acl51) |

[返回方向列表](#topics)

<a name="positions"></a>

## 位置表示、长度外推与跨段访问（11）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1803-02155"></a>2018<br>**相对位置表示** | [Self-Attention with Relative Position Representations](https://aclanthology.org/N18-2074/)<br>Peter Shaw 等 · NAACL 2018 · [1803.02155](https://arxiv.org/abs/1803.02155) | 将词间相对距离引入键和值<br>[路线 22](../reviews/attention-history/lineages.md#route-22) |
| <a name="ax1901-02860"></a>2019<br>**Transformer-XL** | [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://aclanthology.org/P19-1285/)<br>Zihang Dai 等 · ACL 2019 · [1901.02860](https://arxiv.org/abs/1901.02860) | 复用前一段隐状态并使用相对位置<br>[路线 24](../reviews/attention-history/lineages.md#route-24) · [精读](../reviews/attention-history/history.md#note-10) |
| <a name="ax1911-05507"></a>2019<br>**Compressive Transformer** | [Compressive Transformers for Long-Range Sequence Modelling](https://arxiv.org/abs/1911.05507)<br>Jack W. Rae 等 · ICLR 2020 · [1911.05507](https://arxiv.org/abs/1911.05507) | 为淘汰的旧状态再保留一层压缩记忆<br>[路线 24](../reviews/attention-history/lineages.md#route-24) |
| <a name="ax2104-09864"></a>2021<br>**RoFormer / RoPE** | [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)<br>Jianlin Su 等 · arXiv 2104.09864 | 旋转查询和键，将相对位移引入点积<br>[路线 22](../reviews/attention-history/lineages.md#route-22) · [精读](../reviews/attention-history/history.md#note-11) · [阅读定位](../reviews/causal-attention/papers.md#ax2104-09864) |
| <a name="ax2108-12409"></a>2021<br>**ALiBi** | [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://iclr.cc/virtual/2022/poster/6261)<br>Ofir Press 等 · ICLR 2022 · [2108.12409](https://arxiv.org/abs/2108.12409) · [OpenReview](https://openreview.net/forum?id=R8sQPpGCv0) | 按头给远距离打分施加线性偏置<br>[路线 22](../reviews/attention-history/lineages.md#route-22) |
| <a name="ax2306-15595"></a>2023<br>**Position Interpolation** | [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)<br>Shouyuan Chen 等 · arXiv 2306.15595 | 缩放位置坐标以复用训练时的范围<br>[路线 23](../reviews/attention-history/lineages.md#route-23) · [阅读定位](../reviews/causal-attention/papers.md#ax2306-15595) |
| <a name="ax2309-00071"></a>2023<br>**YaRN** | [YaRN: Efficient Context Window Extension of Large Language Models](https://iclr.cc/virtual/2024/poster/17499)<br>Bowen Peng 等 · ICLR 2024 · [2309.00071](https://arxiv.org/abs/2309.00071) · [OpenReview](https://openreview.net/forum?id=wHBfxhZu1u) | 分频段缩放旋转位置并调整注意力尺度<br>[路线 23](../reviews/attention-history/lineages.md#route-23) · [阅读定位](../reviews/causal-attention/papers.md#ax2309-00071) |
| <a name="ax2402-13753"></a>2024<br>**LongRoPE** | [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://proceedings.mlr.press/v235/ding24i.html)<br>Yiran Ding 等 · ICML 2024 · [2402.13753](https://arxiv.org/abs/2402.13753) · [OpenReview](https://openreview.net/forum?id=ONOtpXLqqw) | 搜索非均匀插值因子并逐步扩展长度<br>[路线 23](../reviews/attention-history/lineages.md#route-23) |
| <a name="iclr2026-10009641"></a>2026<br>**ASEntmax** | [Long-Context Generalization with Sparse Attention](https://iclr.cc/virtual/2026/poster/10009641)<br>Pavlo Vasylenko 等 · ICLR 2026 · [OpenReview](https://openreview.net/forum?id=PsB6Lynznk) | 学习稀疏归一化温度以缓解长序列权重分散<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-10009641) |
| <a name="icml2026-62833"></a>2026<br>**Softplus Attention** | [Softplus Attention with Re-weighting Boosts Length Extrapolation in Large Language Models](https://icml.cc/virtual/2026/poster/62833)<br>Bo Gao 等 · ICML 2026 · [OpenReview](https://openreview.net/forum?id=cmTjoiRyyr) | 结合重加权与动态缩放进行长度外推<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-62833) |
| <a name="neurips2026-155984"></a>2026<br>**Tree RoPE** | [Tree Rotary Positional Encoding for Extreme Length Extrapolation from Scratch](https://neurips.cc/virtual/2026/poster/155984)<br>qiu wu chen 等 · NeurIPS 2026 | 用多尺度位置分解和偏移训练研究外推<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-155984) |

[返回方向列表](#topics)

<a name="sparse"></a>

## 稀疏连接、内容路由与误差控制（27）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1904-10509"></a>2019<br>**Sparse Transformer** | [Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509)<br>Rewon Child 等 · arXiv 1904.10509 | 用跨步等稀疏连接传递长程信息<br>[路线 05](../reviews/attention-history/lineages.md#route-05) · [精读](../reviews/attention-history/history.md#note-13) |
| <a name="ax2001-04451"></a>2020<br>**Reformer** | [Reformer: The Efficient Transformer](https://arxiv.org/abs/2001.04451)<br>Nikita Kitaev 等 · ICLR 2020 · [2001.04451](https://arxiv.org/abs/2001.04451) | 按内容哈希分桶以缩小候选集合<br>[路线 06](../reviews/attention-history/lineages.md#route-06) · [精读](../reviews/attention-history/history.md#note-14) |
| <a name="ax2003-05997"></a>2020<br>**Routing Transformer** | [Efficient Content-Based Sparse Attention with Routing Transformers](https://arxiv.org/abs/2003.05997)<br>Aurko Roy 等 · arXiv 2003.05997 | 用在线聚类形成内容相关的连接<br>[路线 06](../reviews/attention-history/lineages.md#route-06) |
| <a name="ax2004-05150"></a>2020<br>**Longformer** | [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)<br>Iz Beltagy 等 · arXiv 2004.05150 | 用滑动窗口与少量全局节点连接长文<br>[路线 05](../reviews/attention-history/lineages.md#route-05) · [精读](../reviews/attention-history/history.md#note-15) · [阅读定位](../reviews/causal-attention/papers.md#ax2004-05150) |
| <a name="ax2007-14062"></a>2020<br>**BigBird** | [Big Bird: Transformers for Longer Sequences](https://proceedings.neurips.cc/paper_files/paper/2020/hash/c8512d142a2d849725f31a9a7a361ab9-Abstract.html)<br>Manzil Zaheer 等 · NeurIPS 2020 · [2007.14062](https://arxiv.org/abs/2007.14062) | 在局部和全局连接外添加随机边<br>[路线 05](../reviews/attention-history/lineages.md#route-05) · [精读](../reviews/attention-history/history.md#note-16) |
| <a name="ax2305-16300"></a>2023<br>**Landmark Attention** | [Landmark Attention: Random-Access Infinite Context Length for Transformers](https://arxiv.org/abs/2305.16300)<br>Amirkeivan Mohtashami 等 · arXiv 2305.16300 | 通过代表性位置找回历史块<br>[路线 07](../reviews/attention-history/lineages.md#route-07) |
| <a name="ax2307-02486"></a>2023<br>**LongNet** | [LongNet: Scaling Transformers to 1,000,000,000 Tokens](https://arxiv.org/abs/2307.02486)<br>Jiayu Ding 等 · arXiv 2307.02486 | 以膨胀采样覆盖不同距离的上下文<br>[路线 05](../reviews/attention-history/lineages.md#route-05) |
| <a name="ax2310-06825"></a>2023<br>**Mistral 7B** | [Mistral 7B](https://arxiv.org/abs/2310.06825)<br>Albert Q. Jiang 等 · arXiv 2310.06825 | 滑窗、滚动缓存与分块预填充<br>[路线 26](../reviews/attention-history/lineages.md#route-26) · [阅读定位](../reviews/causal-attention/papers.md#ax2310-06825) |
| <a name="ax2406-10774"></a>2024<br>**Quest** | [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference](https://proceedings.mlr.press/v235/tang24l.html)<br>Jiaming Tang 等 · ICML 2024 · [2406.10774](https://arxiv.org/abs/2406.10774) · [OpenReview](https://openreview.net/forum?id=KzACYw0MTV) | 依据当前查询和页内键的范围筛页<br>[阅读定位](../reviews/causal-attention/papers.md#ax2406-10774) |
| <a name="ax2406-14909"></a>2024<br>**MoA** | [Mixture of Attention Spans: Optimizing LLM Inference Efficiency with Heterogeneous Sliding-Window Lengths](https://arxiv.org/abs/2406.14909)<br>Tianyu Fu 等 · arXiv 2406.14909 | 为不同注意力头配置不同跨度的窗口<br>[专题](../reviews/attention-history/extensions.md#sharing) |
| <a name="ax2407-02490"></a>2024<br>**MInference** | [MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5dfbe6f5671e82c76841ba687a8a9ecb-Abstract-Conference.html)<br>Huiqiang Jiang 等 · NeurIPS 2024 · [2407.02490](https://arxiv.org/abs/2407.02490) | 按头选择长提示预填充的稀疏模式<br>[路线 30](../reviews/attention-history/lineages.md#route-30) |
| <a name="ax2502-11089"></a>2025<br>**NSA** | [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)<br>Jingyang Yuan 等 · arXiv 2502.11089 | 压缩、选块和局部窗口联合训练<br>[路线 07](../reviews/attention-history/lineages.md#route-07) · [路线 30](../reviews/attention-history/lineages.md#route-30) · [精读](../reviews/attention-history/history.md#note-35) · [阅读定位](../reviews/causal-attention/papers.md#ax2502-11089) |
| <a name="ax2502-13189"></a>2025<br>**MoBA** | [MoBA: Mixture of Block Attention for Long-Context LLMs](https://neurips.cc/virtual/2025/poster/117997)<br>Enzhe Lu 等 · NeurIPS 2025 · [2502.13189](https://arxiv.org/abs/2502.13189) · [OpenReview](https://openreview.net/forum?id=RlqYCpTu1P) | 用查询和块平均键路由到少数历史块<br>[路线 06](../reviews/attention-history/lineages.md#route-06) · [精读](../reviews/attention-history/history.md#note-36) · [阅读定位](../reviews/causal-attention/papers.md#ax2502-13189) |
| <a name="ax2502-20766"></a>2025<br>**FlexPrefill** | [FlexPrefill: A Context-Aware Sparse Attention Mechanism for Efficient Long-Sequence Inference](https://iclr.cc/virtual/2025/poster/29811)<br>Xunhao Lai 等 · ICLR 2025 · [2502.20766](https://arxiv.org/abs/2502.20766) · [OpenReview](https://openreview.net/forum?id=OfjIlbelrT) | 随输入和注意力头动态确定稀疏预算<br>[路线 30](../reviews/attention-history/lineages.md#route-30) |
| <a name="ax2503-16428"></a>2025<br>**XAttention** | [XAttention: Block Sparse Attention with Antidiagonal Scoring](https://proceedings.mlr.press/v267/xu25ag.html)<br>Ruyi Xu 等 · ICML 2025 · [2503.16428](https://arxiv.org/abs/2503.16428) · [OpenReview](https://openreview.net/forum?id=KG6aBfGi6e) | 采样反对角线估算块重要性<br>[阅读定位](../reviews/causal-attention/papers.md#ax2503-16428) |
| <a name="ax2512-02556"></a>2025<br>**DeepSeek-V3.2 / DSA** | [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)<br>DeepSeek-AI 等 · arXiv 2512.02556 | 训练轻量索引器为主注意力选择词元<br>[路线 07](../reviews/attention-history/lineages.md#route-07) · [路线 26](../reviews/attention-history/lineages.md#route-26) · [精读](../reviews/attention-history/history.md#note-40) · [阅读定位](../reviews/causal-attention/papers.md#ax2512-02556) |
| <a name="hu25v"></a>2025<br>**Causal Retrieval** | [Efficient Length-Generalizable Attention via Causal Retrieval for Long-Context Language Modeling](https://proceedings.mlr.press/v267/hu25v.html)<br>Xiang Hu 等 · ICML 2025 | 将因果检索用于长上下文与长度泛化<br>[阅读定位](../reviews/causal-attention/papers.md#hu25v) |
| <a name="ax2605-02568"></a>2026<br>**StreamIndex** | [StreamIndex: Memory-Bounded Compressed Sparse Attention via Streaming Top-k](https://arxiv.org/abs/2605.02568)<br>Jaber Jaber 等 · arXiv 2605.02568 | 用流式 top-k 限制中间工作内存<br>[阅读定位](../reviews/causal-attention/papers.md#ax2605-02568) |
| <a name="ax2606-13392"></a>2026<br>**MiniMax Sparse Attention** | [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392)<br>Xunhao Lai 等 · arXiv 2606.13392 | 按组选择历史块并联合训练索引器<br>[阅读定位](../reviews/causal-attention/papers.md#ax2606-13392) |
| <a name="ax2611-07232"></a>2026<br>**RecSA** | [Recursive Sparse Attention: Million-Token Length Extrapolation at Logarithmic Cost](https://arxiv.org/abs/2611.07232)<br>Ruitian Wang 等 · arXiv 2611.07232 | 沿树展开候选，并保留未展开分支的摘要<br>[路线 07](../reviews/attention-history/lineages.md#route-07) · [精读](../reviews/attention-history/history.md#note-45) |
| <a name="ax2611-21917"></a>2026<br>**Lost in a Few Heads** | [Lost in a Few Heads: Diagnosing and Repairing Block Selection in Sparse Attention](https://arxiv.org/abs/2611.21917)<br>Wenhe Zhang 等 · arXiv 2611.21917 | 比较修复少数头的块选择对不同任务的影响<br>[阅读定位](../reviews/causal-attention/papers.md#ax2611-21917) |
| <a name="ax2611-25938"></a>2026<br>**DTS** | [DTS: Delta-Based Tile Scoring for Efficient Long-Context Sparse Attention](https://arxiv.org/abs/2611.25938)<br>Emre Uğur 等 · arXiv 2611.25938 | 利用局部查询和键的变化挑选代表点<br>[路线 30](../reviews/attention-history/lineages.md#route-30) |
| <a name="ax2612-07395"></a>2026<br>**MSA2** | [MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale](https://arxiv.org/abs/2612.07395)<br>Xunhao Lai 等 · arXiv 2612.07395 | 将块选择与硬件利用率、压缩和适配结合<br>[阅读定位](../reviews/causal-attention/papers.md#ax2612-07395) |
| <a name="acl2026-acl46"></a>2026<br>**RoBSA** | [RoBSA: RoPE-based Blockwise Sparse Multi-head Latent Attention](https://aclanthology.org/2026.acl-long.46/)<br>Xinyu Shi 等 · ACL 2026 | 用解耦的旋转位置分量为 MLA 解码筛块<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-acl46) |
| <a name="iclr2026-10006397"></a>2026<br>**vAttention** | [vAttention: Verified Sparse Attention via Sampling](https://iclr.cc/virtual/2026/poster/10006397)<br>Aditya Desai 等 · ICLR 2026 · [OpenReview](https://openreview.net/forum?id=zzTDulLys0) | 结合高分项与随机采样控制近似误差<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-10006397) |
| <a name="icml2026-61048"></a>2026<br>**Sketch & Walk** | [Scout Before You Attend: Sketch-and-Walk Sparse Attention for Efficient LLM Inference](https://icml.cc/virtual/2026/poster/61048)<br>Hoang Anh Duy Le 等 · ICML 2026 · [OpenReview](https://openreview.net/forum?id=uCLVPafHqd) | 先做低成本投影，再沿层间路径汇总影响<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-61048) |
| <a name="neurips2026-155083"></a>2026<br>**CVSA** | [Coverage-Verified Sparse Attention: Closed-Loop Quality Control for Long-Context LLM Decoding](https://neurips.cc/virtual/2026/poster/155083)<br>Yan-Cheng Li 等 · NeurIPS 2026 | 检查入选概率质量并对覆盖不足的头补算<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-155083) |

[返回方向列表](#topics)

<a name="compression"></a>

## 低秩、潜在查询与序列压缩（9）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1810-00825"></a>2018<br>**Set Transformer** | [Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks](https://proceedings.mlr.press/v97/lee19d.html)<br>Juho Lee 等 · ICML 2019 · [1810.00825](https://arxiv.org/abs/1810.00825) | 用诱导点压缩集合中的成对交互<br>[路线 09](../reviews/attention-history/lineages.md#route-09) |
| <a name="ax2006-04768"></a>2020<br>**Linformer** | [Linformer: Self-Attention with Linear Complexity](https://arxiv.org/abs/2006.04768)<br>Sinong Wang 等 · arXiv 2006.04768 | 将键值沿序列轴投影到更少位置<br>[路线 08](../reviews/attention-history/lineages.md#route-08) · [精读](../reviews/attention-history/history.md#note-17) |
| <a name="ax2102-03902"></a>2021<br>**Nyströmformer** | [Nyströmformer: A Nyström-Based Algorithm for Approximating Self-Attention](https://arxiv.org/abs/2102.03902)<br>Yunyang Xiong 等 · arXiv 2102.03902 | 用代表点近似注意力矩阵<br>[路线 08](../reviews/attention-history/lineages.md#route-08) |
| <a name="ax2103-03206"></a>2021<br>**Perceiver** | [Perceiver: General Perception with Iterative Attention](https://proceedings.mlr.press/v139/jaegle21a.html)<br>Andrew Jaegle 等 · ICML 2021 · [2103.03206](https://arxiv.org/abs/2103.03206) | 让有限个潜在查询读取大规模输入<br>[路线 09](../reviews/attention-history/lineages.md#route-09) |
| <a name="ax2106-01540"></a>2021<br>**Luna** | [Luna: Linear Unified Nested Attention](https://proceedings.neurips.cc/paper_files/paper/2021/hash/14319d9cfc6123106878dc20b94fbaf3-Abstract.html)<br>Xuezhe Ma 等 · NeurIPS 2021 · [2106.01540](https://arxiv.org/abs/2106.01540) · [OpenReview](https://openreview.net/forum?id=GWRkOYr4jxQ) | 先打包长序列再解包到查询位置<br>[路线 09](../reviews/attention-history/lineages.md#route-09) |
| <a name="ax2107-14795"></a>2021<br>**Perceiver IO** | [Perceiver IO: A General Architecture for Structured Inputs & Outputs](https://iclr.cc/virtual/2022/poster/6269)<br>Andrew Jaegle 等 · ICLR 2022 · [2107.14795](https://arxiv.org/abs/2107.14795) · [OpenReview](https://openreview.net/forum?id=fILj7WpI-g) | 通过输出查询控制解码的对象与形状<br>[路线 09](../reviews/attention-history/lineages.md#route-09) |
| <a name="hawthorne22a"></a>2022<br>**Perceiver AR** | [General-purpose, long-context autoregressive modeling with Perceiver AR](https://proceedings.mlr.press/v162/hawthorne22a.html)<br>Curtis Hawthorne 等 · ICML 2022 | 在潜在查询读取长序列时保持因果约束<br>[阅读定位](../reviews/causal-attention/papers.md#hawthorne22a) |
| <a name="ax2606-19348"></a>2026<br>**DeepSeek-V4 / CSA、HCA** | [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)<br>DeepSeek-AI 等 · arXiv 2606.19348 | 结合近邻滑窗、压缩后稀疏选择与高压缩全读<br>[路线 26](../reviews/attention-history/lineages.md#route-26) · [精读](../reviews/attention-history/history.md#note-41) · [阅读定位](../reviews/causal-attention/papers.md#ax2606-19348) |
| <a name="ax2612-00550"></a>2026<br>**NCA** | [Native Compressed Attention: Trainable Attention with Non-Uniform KV Compression](https://arxiv.org/abs/2612.00550)<br>Yaosheng Fu · arXiv 2612.00550 | 让不同头和不同位置采用不同的历史分辨率<br>[阅读定位](../reviews/causal-attention/papers.md#ax2612-00550) |

[返回方向列表](#topics)

<a name="cache"></a>

## KV 头共享、表示压缩与缓存管理（13）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1911-02150"></a>2019<br>**MQA** | [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)<br>Noam Shazeer · arXiv 1911.02150 | 让全部查询头共用一套键和值<br>[路线 19](../reviews/attention-history/lineages.md#route-19) · [精读](../reviews/attention-history/history.md#note-22) · [阅读定位](../reviews/causal-attention/papers.md#ax1911-02150) |
| <a name="ax2305-13245"></a>2023<br>**GQA** | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/)<br>Joshua Ainslie 等 · EMNLP 2023 · [2305.13245](https://arxiv.org/abs/2305.13245) | 在查询头组内共享键值并转换既有检查点<br>[路线 19](../reviews/attention-history/lineages.md#route-19) · [精读](../reviews/attention-history/history.md#note-24) · [阅读定位](../reviews/causal-attention/papers.md#ax2305-13245) |
| <a name="ax2306-14048"></a>2023<br>**H₂O** | [H₂O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html)<br>Zhenyu Zhang 等 · NeurIPS 2023 · [2306.14048](https://arxiv.org/abs/2306.14048) | 保留历史高权重位置和近期位置<br>[路线 29](../reviews/attention-history/lineages.md#route-29) |
| <a name="ax2309-17453"></a>2023<br>**StreamingLLM** | [Efficient Streaming Language Models with Attention Sinks](https://iclr.cc/virtual/2024/poster/18794)<br>Guangxuan Xiao 等 · ICLR 2024 · [2309.17453](https://arxiv.org/abs/2309.17453) · [OpenReview](https://openreview.net/forum?id=NG7sS51zVF) | 在滚动窗口外保留起始汇聚位置<br>[路线 29](../reviews/attention-history/lineages.md#route-29) · [阅读定位](../reviews/causal-attention/papers.md#ax2309-17453) |
| <a name="ax2402-02750"></a>2024<br>**KIVI** | [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://proceedings.mlr.press/v235/liu24bz.html)<br>Zirui Liu 等 · ICML 2024 · [2402.02750](https://arxiv.org/abs/2402.02750) · [OpenReview](https://openreview.net/forum?id=L057s2Rq8O) | 对键按通道量化，对值按词元量化<br>[路线 29](../reviews/attention-history/lineages.md#route-29) · [阅读定位](../reviews/causal-attention/papers.md#ax2402-02750) |
| <a name="ax2404-14469"></a>2024<br>**SnapKV** | [SnapKV: LLM Knows What You are Looking for Before Generation](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract-Conference.html)<br>Yuhong Li 等 · NeurIPS 2024 · [2404.14469](https://arxiv.org/abs/2404.14469) | 根据提示末段的注意力估计应保留的位置<br>[路线 29](../reviews/attention-history/lineages.md#route-29) · [阅读定位](../reviews/causal-attention/papers.md#ax2404-14469) |
| <a name="ax2405-04434"></a>2024<br>**DeepSeek-V2 / MLA** | [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)<br>DeepSeek-AI 等 · arXiv 2405.04434 | 联合压缩内容键值并分离旋转位置分量<br>[路线 20](../reviews/attention-history/lineages.md#route-20) · [精读](../reviews/attention-history/history.md#note-26) · [阅读定位](../reviews/causal-attention/papers.md#ax2405-04434) |
| <a name="ax2412-19437"></a>2024<br>**DeepSeek-V3** | [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)<br>DeepSeek-AI 等 · arXiv 2412.19437 | 在大规模混合专家模型中采用 MLA<br>[路线 20](../reviews/attention-history/lineages.md#route-20) |
| <a name="ax2501-06425"></a>2025<br>**TPA** | [Tensor Product Attention Is All You Need](https://neurips.cc/virtual/2025/poster/119152)<br>Yifan Zhang 等 · NeurIPS 2025 · [2501.06425](https://arxiv.org/abs/2501.06425) · [OpenReview](https://openreview.net/forum?id=ECTxVRFhUa) | 将查询、键和值表示为随输入变化的低秩因子<br>[路线 20](../reviews/attention-history/lineages.md#route-20) |
| <a name="ax2607-23054"></a>2026<br>**Through the Bottleneck** | [Through the Bottleneck: How Multi-head Latent Attention Separates Content from Position in Language Models](https://arxiv.org/abs/2607.23054)<br>Dhruvil S 等 · arXiv 2607.23054 | 研究 MLA 内容与位置分量的有效秩<br>[阅读定位](../reviews/causal-attention/papers.md#ax2607-23054) |
| <a name="iclr2026-10008708"></a>2026<br>**KVTC** | [KV Cache Transform Coding for Compact Storage in LLM Inference](https://iclr.cc/virtual/2026/poster/10008708)<br>Konrad Staniszewski 等 · ICLR 2026 · [OpenReview](https://openreview.net/forum?id=aNVKROYpLB) | 对待复用缓存做变换、量化和熵编码<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-10008708) |
| <a name="icml2026-66558"></a>2026<br>**CapKV** | [Rethinking KV Cache Eviction via a Unified Information-Theoretic Objective](https://icml.cc/virtual/2026/poster/66558)<br>Jiaming Yang 等 · ICML 2026 · [OpenReview](https://openreview.net/forum?id=2fPbFUJ87k) | 依据近似信息容量目标选择保留子集<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-66558) |
| <a name="neurips2026-153808"></a>2026<br>**KV 输出失真最小化** | [KV Cache Compression via Attention Output Distortion Minimization](https://neurips.cc/virtual/2026/poster/153808)<br>Yi Wang 等 · NeurIPS 2026 | 统一分配每个词元的量化位宽与驱逐预算<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-153808) |

[返回方向列表](#topics)

<a name="sharing"></a>

## 跨层共享与索引复用（10）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax2405-05254"></a>2024<br>**YOCO** | [You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html)<br>Yutao Sun 等 · NeurIPS 2024 · [2405.05254](https://arxiv.org/abs/2405.05254) | 让上层交叉解码器共用一份全局键值<br>[专题](../reviews/attention-history/extensions.md#sharing) |
| <a name="ax2405-10637"></a>2024<br>**LCKV** | [Layer-Condensed KV Cache for Efficient Inference of Large Language Models](https://arxiv.org/abs/2405.10637)<br>Haoyi Wu 等 · arXiv 2405.10637 | 将键值计算集中在上层，处理跨层依赖<br>[专题](../reviews/attention-history/extensions.md#sharing) |
| <a name="ax2405-12981"></a>2024<br>**CLA** | [Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9e23d020c18e4c40d81c6a0fc7a46f68-Abstract-Conference.html)<br>William Brandon 等 · NeurIPS 2024 · [2405.12981](https://arxiv.org/abs/2405.12981) | 让相邻层的查询共享键值表示<br>[专题](../reviews/attention-history/extensions.md#sharing) |
| <a name="ax2410-14442"></a>2024<br>**跨层 KV 对照** | [A Systematic Study of Cross-Layer KV Sharing for Efficient LLM Inference](https://arxiv.org/abs/2410.14442)<br>You Wu 等 · arXiv 2410.14442 | 比较共享方向、训练成本和预填充延迟<br>[专题](../reviews/attention-history/extensions.md#sharing) |
| <a name="ax2603-12201"></a>2026<br>**IndexCache** | [IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](https://arxiv.org/abs/2603.12201)<br>Yushi Bai 等 · arXiv 2603.12201 | 跨层复用筛选的位置并评估何时刷新<br>[阅读定位](../reviews/causal-attention/papers.md#ax2603-12201) |
| <a name="ax2606-06467"></a>2026<br>**You Only Index Once** | [You Only Index Once: Cross-Layer Sparse Attention with Shared Routing](https://arxiv.org/abs/2606.06467)<br>Yutao Sun 等 · arXiv 2606.06467 | 在共享缓存架构上进一步共享稀疏路由<br>[阅读定位](../reviews/causal-attention/papers.md#ax2606-06467) |
| <a name="ax2608-01662"></a>2026<br>**LongCat Sparse Attention** | [LongCat Sparse Attention: Taming the Lightning via Streaming-aware Hierarchical Cross-Layer Indexing](https://arxiv.org/abs/2608.01662)<br>Wen Zan 等 · arXiv 2608.01662 | 组合流式访问、分层索引和跨层共享<br>[阅读定位](../reviews/causal-attention/papers.md#ax2608-01662) |
| <a name="ax2609-07306"></a>2026<br>**RouteRelay** | [RouteRelay: Event-Triggered Cross-Layer Route Reuse for Efficient Dynamic Sparse Attention](https://arxiv.org/abs/2609.07306)<br>Bin Li 等 · arXiv 2609.07306 | 用事件触发跨层路由刷新<br>[阅读定位](../reviews/causal-attention/papers.md#ax2609-07306) |
| <a name="ax2610-04635"></a>2026<br>**LatentIndex** | [LatentIndex: Cross-Layer Sharing with Layer-Specific Selection for Sparse Attention](https://arxiv.org/abs/2610.04635)<br>Zhaohui Wang 等 · arXiv 2610.04635 | 共享索引表示，同时让各层重新排序<br>[阅读定位](../reviews/causal-attention/papers.md#ax2610-04635) |
| <a name="ax2611-12956"></a>2026<br>**ADIndex** | [ADIndex: Layer-Adaptive Sparse Attention Indexing via Group-Level Distillation](https://arxiv.org/abs/2611.12956)<br>Jin-Fei Qi 等 · arXiv 2611.12956 | 用组级蒸馏和逐层校准分配索引预算<br>[阅读定位](../reviews/causal-attention/papers.md#ax2611-12956) |

[返回方向列表](#topics)

<a name="linear"></a>

## 核特征与线性注意力（7）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1812-01243"></a>2018<br>**Efficient Attention** | [Efficient Attention: Attention with Linear Complexities](https://arxiv.org/abs/1812.01243)<br>Zhuoran Shen 等 · arXiv 1812.01243 | 用矩阵乘结合律重排计算并比较归一化方式<br>[路线 11](../reviews/attention-history/lineages.md#route-11) · [精读](../reviews/attention-history/history.md#note-18) |
| <a name="ax2006-16236"></a>2020<br>**Linear Transformer** | [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html)<br>Angelos Katharopoulos 等 · ICML 2020 · [2006.16236](https://arxiv.org/abs/2006.16236) | 可分解核与前缀统计量支持递推解码<br>[路线 11](../reviews/attention-history/lineages.md#route-11) · [精读](../reviews/attention-history/history.md#note-19) · [阅读定位](../reviews/causal-attention/papers.md#ax2006-16236) |
| <a name="ax2009-14794"></a>2020<br>**Performer** | [Rethinking Attention with Performers](https://iclr.cc/virtual/2021/poster/2726)<br>Krzysztof Choromanski 等 · ICLR 2021 · [2009.14794](https://arxiv.org/abs/2009.14794) · [OpenReview](https://openreview.net/forum?id=Ua6zuk0WRH) | 用正随机特征近似指数点积核<br>[路线 11](../reviews/attention-history/lineages.md#route-11) · [精读](../reviews/attention-history/history.md#note-20) · [阅读定位](../reviews/causal-attention/papers.md#ax2009-14794) |
| <a name="ax2103-02143"></a>2021<br>**RFA** | [Random Feature Attention](https://iclr.cc/virtual/2021/poster/3213)<br>Hao Peng 等 · ICLR 2021 · [2103.02143](https://arxiv.org/abs/2103.02143) · [OpenReview](https://openreview.net/forum?id=QtTKTdVrFBB) | 用随机特征实现近似注意力<br>[路线 11](../reviews/attention-history/lineages.md#route-11) |
| <a name="ax2202-08791"></a>2022<br>**cosFormer** | [cosFormer: Rethinking Softmax in Attention](https://iclr.cc/virtual/2022/poster/6040)<br>Zhen Qin 等 · ICLR 2022 · [2202.08791](https://arxiv.org/abs/2202.08791) · [OpenReview](https://openreview.net/forum?id=Bl8CQrx2Up4) | 结合非负特征与余弦位置重加权<br>[路线 11](../reviews/attention-history/lineages.md#route-11) |
| <a name="ax2402-04347"></a>2024<br>**Hedgehog** | [The Hedgehog & the Porcupine: Expressive Linear Attentions with Softmax Mimicry](https://iclr.cc/virtual/2024/poster/19452)<br>Michael Zhang 等 · ICLR 2024 · [2402.04347](https://arxiv.org/abs/2402.04347) · [OpenReview](https://openreview.net/forum?id=4g02l2N2Nx) | 学习模仿 softmax 尖锐度与排序的特征映射<br>[路线 11](../reviews/attention-history/lineages.md#route-11) |
| <a name="liu24ak"></a>2024<br>**Short-Long Convolutions** | [Short-Long Convolutions Help Hardware-Efficient Linear Attention to Focus on Long Sequences](https://proceedings.mlr.press/v235/liu24ak.html)<br>Zicheng Liu 等 · ICML 2024 | 用不同尺度的卷积补充线性注意力<br>[阅读定位](../reviews/causal-attention/papers.md#liu24ak) |

[返回方向列表](#topics)

<a name="delta"></a>

## 快权重、遗忘门与 Delta 更新（14）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="schmidhuber1992"></a>1992<br>**快权重记忆** | [Learning to Control Fast-Weight Memories: An Alternative to Dynamic Recurrent Networks](https://doi.org/10.1162/neco.1992.4.1.131)<br>Jürgen Schmidhuber · Neural Computation 1992 | 让网络学习控制可快速改写的权重<br>[专题](../reviews/attention-history/extensions.md#fast) |
| <a name="ax1610-06258"></a>2016<br>**Fast Weights** | [Using Fast Weights to Attend to the Recent Past](https://proceedings.neurips.cc/paper_files/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html)<br>Jimmy Ba 等 · NeurIPS 2016 · [1610.06258](https://arxiv.org/abs/1610.06258) | 用快速变化的权重保存近期活动<br>[专题](../reviews/attention-history/extensions.md#fast) |
| <a name="ax2102-11174"></a>2021<br>**DeltaNet 写入规则** | [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html)<br>Imanol Schlag 等 · ICML 2021 · [2102.11174](https://arxiv.org/abs/2102.11174) | 从快权重对应关系引入按键纠错<br>[路线 12](../reviews/attention-history/lineages.md#route-12) · [精读](../reviews/attention-history/history.md#note-21) · [阅读定位](../reviews/causal-attention/papers.md#ax2102-11174) |
| <a name="ax2307-08621"></a>2023<br>**RetNet** | [Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)<br>Yutao Sun 等 · arXiv 2307.08621 | 以多尺度衰减连接并行、递推和分块计算<br>[路线 13](../reviews/attention-history/lineages.md#route-13) · [路线 18](../reviews/attention-history/lineages.md#route-18) · [精读](../reviews/attention-history/history.md#note-29) · [阅读定位](../reviews/causal-attention/papers.md#ax2307-08621) |
| <a name="ax2312-06635"></a>2023<br>**GLA** | [Gated Linear Attention Transformers with Hardware-Efficient Training](https://proceedings.mlr.press/v235/yang24ab.html)<br>Songlin Yang 等 · ICML 2024 · [2312.06635](https://arxiv.org/abs/2312.06635) · [OpenReview](https://openreview.net/forum?id=ia5XvxFUJT) | 学习输入相关的逐维遗忘并分块训练<br>[路线 13](../reviews/attention-history/lineages.md#route-13) · [路线 18](../reviews/attention-history/lineages.md#route-18) · [精读](../reviews/attention-history/history.md#note-30) · [阅读定位](../reviews/causal-attention/papers.md#ax2312-06635) |
| <a name="ax2406-06484"></a>2024<br>**DeltaNet 并行算法** | [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d13a3eae72366e61dfdc7eea82eeb685-Abstract-Conference.html)<br>Songlin Yang 等 · NeurIPS 2024 · [2406.06484](https://arxiv.org/abs/2406.06484) | 沿序列并行计算有序的低秩更新<br>[路线 12](../reviews/attention-history/lineages.md#route-12) · [路线 18](../reviews/attention-history/lineages.md#route-18) · [精读](../reviews/attention-history/history.md#note-33) · [阅读定位](../reviews/causal-attention/papers.md#ax2406-06484) |
| <a name="ax2412-06464"></a>2024<br>**Gated DeltaNet / GDN** | [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://iclr.cc/virtual/2025/poster/28219)<br>Songlin Yang 等 · ICLR 2025 · [2412.06464](https://arxiv.org/abs/2412.06464) · [OpenReview](https://openreview.net/forum?id=r8H7xhYPwz) | 将每头遗忘与定向纠错结合<br>[路线 12](../reviews/attention-history/lineages.md#route-12) · [路线 13](../reviews/attention-history/lineages.md#route-13) · [精读](../reviews/attention-history/history.md#note-34) · [阅读定位](../reviews/causal-attention/papers.md#ax2412-06464) |
| <a name="ax2502-10297"></a>2025<br>**DeltaProduct** | [DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products](https://neurips.cc/virtual/2025/poster/117900)<br>Julien Siems 等 · NeurIPS 2025 · [2502.10297](https://arxiv.org/abs/2502.10297) · [OpenReview](https://openreview.net/forum?id=SoRiaijTGr) | 在一个时间步组合多次低秩状态转移<br>[路线 14](../reviews/attention-history/lineages.md#route-14) |
| <a name="ax2510-26692"></a>2025<br>**Kimi Linear / KDA** | [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)<br>Kimi Team 等 · arXiv 2510.26692 | 用逐通道衰减更新记忆并与全局 MLA 混合<br>[路线 12](../reviews/attention-history/lineages.md#route-12) · [路线 17](../reviews/attention-history/lineages.md#route-17) · [精读](../reviews/attention-history/history.md#note-39) · [阅读定位](../reviews/causal-attention/papers.md#ax2510-26692) |
| <a name="ax2605-22791"></a>2026<br>**Gated DeltaNet-2** | [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://neurips.cc/virtual/2026/poster/148191)<br>Ali Hatamizadeh 等 · NeurIPS 2026 · [2605.22791](https://arxiv.org/abs/2605.22791) | 用独立向量门控制键侧擦除和值侧写入<br>[路线 12](../reviews/attention-history/lineages.md#route-12) · [路线 18](../reviews/attention-history/lineages.md#route-18) · [精读](../reviews/attention-history/history.md#note-42) · [主会解读](../reviews/attention-history/venues-2026.md#paper-148191) |
| <a name="ax2609-24797"></a>2026<br>**Complex KDA** | [Complex KDA: Understanding and Enhancing the Expressivity of Kimi Delta Attention](https://arxiv.org/abs/2609.24797)<br>Julien Siems 等 · arXiv 2609.24797 | 扩展门与纠错系数的取值范围，以单次 delta 更新实现二维旋转<br>[路线 14](../reviews/attention-history/lineages.md#route-14) · [阅读定位](../reviews/causal-attention/papers.md#ax2609-24797) |
| <a name="icml2026-63733"></a>2026<br>**Preconditioned DeltaNet** | [Preconditioned DeltaNet: Curvature-aware Sequence Modeling for Linear Recurrences](https://icml.cc/virtual/2026/poster/63733)<br>Neehal Tumma 等 · ICML 2026 · [OpenReview](https://openreview.net/forum?id=UC6YiTOeKb) | 用对角预条件信息调整更新<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-63733) |
| <a name="icml2026-65832"></a>2026<br>**Kalman Linear Attention** | [Kalman Linear Attention: Parallel Bayesian Filtering For Efficient Language Modeling and State Tracking](https://icml.cc/virtual/2026/poster/65832)<br>Vaisakh Shaj 等 · ICML 2026 · [OpenReview](https://openreview.net/forum?id=9h7sSJe4jN) | 并行传播贝叶斯滤波的状态与不确定性<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-65832) |
| <a name="neurips2026-154073"></a>2026<br>**Exact Flow Linear Attention** | [Exact Flow Linear Attention: Exact Solution from Continuous-Time Dynamics](https://neurips.cc/virtual/2026/poster/154073)<br>Jingdi Lei 等 · NeurIPS 2026 | 从连续时间动力学推导 delta 写入<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-154073) |

[返回方向列表](#topics)

<a name="memory"></a>

## 多级状态、外部检索与在线学习（16）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1410-5401"></a>2014<br>**Neural Turing Machine** | [Neural Turing Machines](https://arxiv.org/abs/1410.5401)<br>Alex Graves 等 · arXiv 1410.5401 | 学习按内容和位置读写外部记忆<br>[路线 04](../reviews/attention-history/lineages.md#route-04) |
| <a name="ax1503-08895"></a>2015<br>**Memory Networks** | [End-To-End Memory Networks](https://proceedings.neurips.cc/paper_files/paper/2015/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)<br>Sainbayar Sukhbaatar 等 · NeurIPS 2015 · [1503.08895](https://arxiv.org/abs/1503.08895) | 多跳读取事实并反复更新查询<br>[路线 04](../reviews/attention-history/lineages.md#route-04) |
| <a name="ax2008-02217"></a>2020<br>**Modern Hopfield** | [Hopfield Networks is All You Need](https://iclr.cc/virtual/2021/poster/2657)<br>Hubert Ramsauer 等 · ICLR 2021 · [2008.02217](https://arxiv.org/abs/2008.02217) · [OpenReview](https://openreview.net/forum?id=tL89RnzIiCd) | 从关联记忆的能量函数理解注意力读出<br>[路线 04](../reviews/attention-history/lineages.md#route-04) |
| <a name="ax2110-02488"></a>2021<br>**ABC** | [ABC: Attention with Bounded-memory Control](https://arxiv.org/abs/2110.02488)<br>Hao Peng 等 · arXiv 2110.02488 | 用有限记忆槽控制可访问的历史规模<br>[路线 14](../reviews/attention-history/lineages.md#route-14) |
| <a name="ax2112-04426"></a>2021<br>**RETRO** | [Improving language models by retrieving from trillions of tokens](https://arxiv.org/abs/2112.04426)<br>Sebastian Borgeaud 等 · arXiv 2112.04426 | 根据相邻文本块检索外部语料并交叉读取<br>[路线 25](../reviews/attention-history/lineages.md#route-25) |
| <a name="ax2203-08913"></a>2022<br>**Memorizing Transformers** | [Memorizing Transformers](https://iclr.cc/virtual/2022/poster/6064)<br>Yuhuai Wu 等 · ICLR 2022 · [2203.08913](https://arxiv.org/abs/2203.08913) · [OpenReview](https://openreview.net/forum?id=TrjbxzRcnf-) | 在近邻库中查找历史键值<br>[路线 25](../reviews/attention-history/lineages.md#route-25) · [阅读定位](../reviews/causal-attention/papers.md#ax2203-08913) |
| <a name="ax2404-07143"></a>2024<br>**Infini-attention** | [Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention](https://arxiv.org/abs/2404.07143)<br>Tsendsuren Munkhdalai 等 · arXiv 2404.07143 | 结合段内局部读取与跨段压缩记忆<br>[路线 24](../reviews/attention-history/lineages.md#route-24) · [阅读定位](../reviews/causal-attention/papers.md#ax2404-07143) |
| <a name="ax2407-04620"></a>2024<br>**TTT** | [Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://proceedings.mlr.press/v267/sun25h.html)<br>Yu Sun 等 · ICML 2025 · [2407.04620](https://arxiv.org/abs/2407.04620) · [OpenReview](https://openreview.net/forum?id=wXfuOj9C7L) | 把测试时在线学习的模型参数作为隐状态<br>[阅读定位](../reviews/causal-attention/papers.md#ax2407-04620) |
| <a name="ax2409-07146"></a>2024<br>**Gated Slot Attention / GSA** | [Gated Slot Attention for Efficient Linear-Time Sequence Modeling](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d3f39e51f5f634fb16cc3e658f8512b9-Abstract-Conference.html)<br>Yu Zhang 等 · NeurIPS 2024 · [2409.07146](https://arxiv.org/abs/2409.07146) | 用遗忘门管理有限槽位的内容<br>[路线 14](../reviews/attention-history/lineages.md#route-14) |
| <a name="ax2501-00663"></a>2024<br>**Titans** | [Titans: Learning to Memorize at Test Time](https://neurips.cc/virtual/2025/poster/119639)<br>Ali Behrouz 等 · NeurIPS 2025 · [2501.00663](https://arxiv.org/abs/2501.00663) · [OpenReview](https://openreview.net/forum?id=8GjSf9Rh7Z) | 将长期神经记忆作为上下文、门或独立层<br>[阅读定位](../reviews/causal-attention/papers.md#ax2501-00663) |
| <a name="dong24f"></a>2024<br>**LESS** | [Get More with LESS: Synthesizing Recurrence with KV Cache Compression for Efficient LLM Inference](https://proceedings.mlr.press/v235/dong24f.html)<br>Harry Dong 等 · ICML 2024 | 将被驱逐的历史信息补入递推状态<br>[阅读定位](../reviews/causal-attention/papers.md#dong24f) |
| <a name="ax2502-13685"></a>2025<br>**MoM** | [MoM: Linear Sequence Modeling with Mixture-of-Memories](https://iclr.cc/virtual/2026/poster/10011646)<br>Jusen Du 等 · ICLR 2026 · [2502.13685](https://arxiv.org/abs/2502.13685) · [OpenReview](https://openreview.net/forum?id=3PdOq8Rgue) | 按内容路由到多份独立记忆<br>[路线 14](../reviews/attention-history/lineages.md#route-14) · [精读](../reviews/attention-history/history.md#note-37) · [主会解读](../reviews/attention-history/venues-2026.md#paper-10011646) |
| <a name="ax2506-04761"></a>2025<br>**Log-Linear Attention** | [Log-Linear Attention](https://iclr.cc/virtual/2026/poster/10007581)<br>Han Guo 等 · ICLR 2026 · [2506.04761](https://arxiv.org/abs/2506.04761) · [OpenReview](https://openreview.net/forum?id=mOJgZWkXKW) | 用对数增长的多级状态分辨远近历史<br>[路线 15](../reviews/attention-history/lineages.md#route-15) · [主会解读](../reviews/attention-history/venues-2026.md#paper-10007581) |
| <a name="ax2609-36259"></a>2026<br>**CyFA** | [CyFA: Linear Sequence Modeling with Relative-Time-Partitioned Memory](https://arxiv.org/abs/2609.36259)<br>Yixiao Chen 等 · arXiv 2609.36259 | 按相对时间组织键值槽位<br>[路线 14](../reviews/attention-history/lineages.md#route-14) · [精读](../reviews/attention-history/history.md#note-43) |
| <a name="ax2610-02816"></a>2026<br>**GSA2** | [Gated Slot Attention-2: Two-Sided Associative Memory Correction in Linear Attention](https://arxiv.org/abs/2610.02816)<br>Ruijie Li 等 · arXiv 2610.02816 | 同时纠正键和值两侧的关联记忆<br>[路线 14](../reviews/attention-history/lineages.md#route-14) · [精读](../reviews/attention-history/history.md#note-44) |
| <a name="ax2611-18974"></a>2026<br>**Bilateral Log-Linear Attention** | [Bilateral Log-Linear Attention](https://arxiv.org/abs/2611.18974)<br>Kazi Ashik Islam 等 · arXiv 2611.18974 | 用两套分层摘要兼顾开头与近端信息<br>[路线 15](../reviews/attention-history/lineages.md#route-15) |

[返回方向列表](#topics)

<a name="ssm"></a>

## 状态空间模型与时间混合（7）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax2111-00396"></a>2021<br>**S4** | [Efficiently Modeling Long Sequences with Structured State Spaces](https://iclr.cc/virtual/2022/poster/6959)<br>Albert Gu 等 · ICLR 2022 · [2111.00396](https://arxiv.org/abs/2111.00396) · [OpenReview](https://openreview.net/forum?id=uYLFoz1vlAC) | 用结构化状态空间表示长序列<br>[路线 16](../reviews/attention-history/lineages.md#route-16) |
| <a name="ax2305-13048"></a>2023<br>**RWKV** | [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048)<br>Bo Peng 等 · arXiv 2305.13048 | 结合并行训练与时间递推<br>[路线 16](../reviews/attention-history/lineages.md#route-16) |
| <a name="ax2312-00752"></a>2023<br>**Mamba** | [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)<br>Albert Gu 等 · arXiv 2312.00752 | 使部分状态转移参数依赖当前输入<br>[路线 16](../reviews/attention-history/lineages.md#route-16) · [阅读定位](../reviews/causal-attention/papers.md#ax2312-00752) |
| <a name="ax2404-05892"></a>2024<br>**RWKV-5/6** | [Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence](https://arxiv.org/abs/2404.05892)<br>Bo Peng 等 · arXiv 2404.05892 | 引入矩阵状态与动态时间混合<br>[路线 16](../reviews/attention-history/lineages.md#route-16) |
| <a name="ax2405-21060"></a>2024<br>**Mamba-2 / SSD** | [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://proceedings.mlr.press/v235/dao24a.html)<br>Tri Dao 等 · ICML 2024 · [2405.21060](https://arxiv.org/abs/2405.21060) · [OpenReview](https://openreview.net/forum?id=ztn8FCR1td) | 通过半可分矩阵联系状态空间与注意力<br>[路线 16](../reviews/attention-history/lineages.md#route-16) · [精读](../reviews/attention-history/history.md#note-32) · [阅读定位](../reviews/causal-attention/papers.md#ax2405-21060) |
| <a name="ax2503-14456"></a>2025<br>**RWKV-7** | [RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456)<br>Bo Peng 等 · arXiv 2503.14456 | 用向量门与广义 delta 规则更新记忆<br>[路线 16](../reviews/attention-history/lineages.md#route-16) |
| <a name="ax2603-15569"></a>2026<br>**Mamba-3** | [Mamba-3: Improved Sequence Modeling using State Space Principles](https://iclr.cc/virtual/2026/poster/10010352)<br>Aakash Lahoti 等 · ICLR 2026 · [2603.15569](https://arxiv.org/abs/2603.15569) · [OpenReview](https://openreview.net/forum?id=HwCvaJOiCj) | 研究离散化、复数状态与多输入多输出递推<br>[路线 16](../reviews/attention-history/lineages.md#route-16) · [主会解读](../reviews/attention-history/venues-2026.md#paper-10010352) |

[返回方向列表](#topics)

<a name="hybrid"></a>

## 混合架构、层位与分工（19）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax2202-10447"></a>2022<br>**FLASH / GAU** | [Transformer Quality in Linear Time](https://arxiv.org/abs/2202.10447)<br>Weizhe Hua 等 · arXiv 2202.10447 | 块内二次注意力结合跨块线性汇总<br>[路线 17](../reviews/attention-history/lineages.md#route-17) |
| <a name="ax2402-18668"></a>2024<br>**Based** | [Simple linear attention language models balance the recall-throughput tradeoff](https://proceedings.mlr.press/v235/arora24a.html)<br>Simran Arora 等 · ICML 2024 · [2402.18668](https://arxiv.org/abs/2402.18668) · [OpenReview](https://openreview.net/forum?id=e93ffDcpH3) | 用滑动窗口补充全局线性记忆<br>[路线 17](../reviews/attention-history/lineages.md#route-17) · [精读](../reviews/attention-history/history.md#note-31) · [阅读定位](../reviews/causal-attention/papers.md#ax2402-18668) |
| <a name="ax2403-19887"></a>2024<br>**Jamba** | [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887)<br>Opher Lieber 等 · arXiv 2403.19887 | 在同一主干安排 Mamba、Transformer 与前馈专家<br>[路线 17](../reviews/attention-history/lineages.md#route-17) · [阅读定位](../reviews/causal-attention/papers.md#ax2403-19887) |
| <a name="ax2406-07522"></a>2024<br>**Samba** | [Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling](https://iclr.cc/virtual/2025/poster/29115)<br>Liliang Ren 等 · ICLR 2025 · [2406.07522](https://arxiv.org/abs/2406.07522) · [OpenReview](https://openreview.net/forum?id=bIlnpVM4bc) | 将滑窗注意力与选择性状态空间组合<br>[阅读定位](../reviews/causal-attention/papers.md#ax2406-07522) |
| <a name="ax2503-05447"></a>2025<br>**Linear-MoE** | [Linear-MoE: Linear Sequence Modeling Meets Mixture-of-Experts](https://arxiv.org/abs/2503.05447)<br>Weigao Sun 等 · arXiv 2503.05447 | 联合评估线性层、全局层与前馈专家<br>[路线 17](../reviews/attention-history/lineages.md#route-17) · [精读](../reviews/attention-history/history.md#note-38) |
| <a name="ax2507-06457"></a>2025<br>**Hybrid Linear Attention** | [A Systematic Analysis of Hybrid Linear Attention](https://arxiv.org/abs/2507.06457)<br>Dustin Wang 等 · arXiv 2507.06457 | 比较混合比例对语言建模和回忆任务的影响<br>[阅读定位](../reviews/causal-attention/papers.md#ax2507-06457) |
| <a name="ax2602-11761"></a>2026<br>**MiniCPM-SALA** | [MiniCPM-SALA: Hybridizing Sparse and Linear Attention for Efficient Long-Context Modeling](https://arxiv.org/abs/2602.11761)<br>MiniCPM Team 等 · arXiv 2602.11761 | 在转换既有检查点时组合稀疏和线性层<br>[阅读定位](../reviews/causal-attention/papers.md#ax2602-11761) |
| <a name="ax2602-15763"></a>2026<br>**GLM-5** | [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)<br>GLM-5-Team 等 · arXiv 2602.15763 | 对比稀疏适配、继续训练与层位搜索<br>[阅读定位](../reviews/causal-attention/papers.md#ax2602-15763) |
| <a name="ax2603-15031"></a>2026<br>**AttnRes** | [Attention Residuals](https://arxiv.org/abs/2603.15031)<br>Kimi Team 等 · arXiv 2603.15031 | 沿深度选择此前各层或层块的表示<br>[路线 39](../reviews/attention-history/lineages.md#route-39) |
| <a name="ax2605-20936"></a>2026<br>**DASH** | [DASH: Fast Differentiable Architecture Search for Hybrid Attention in Minutes on a Single GPU](https://arxiv.org/abs/2605.20936)<br>Weizhe Chen 等 · arXiv 2605.20936 | 搜索不同层使用哪类序列算子<br>[阅读定位](../reviews/causal-attention/papers.md#ax2605-20936) |
| <a name="ax2609-04434"></a>2026<br>**Recall and Control** | [What Attention Recalls and Recurrence Controls in Hybrid Language Models](https://arxiv.org/abs/2609.04434)<br>Kirill Afendulev 等 · arXiv 2609.04434 | 拆分递推缓存与逐位置缓存并比较行为变化<br>[阅读定位](../reviews/causal-attention/papers.md#ax2609-04434) |
| <a name="ax2609-33093"></a>2026<br>**How Linear Attention Remembers** | [How Linear Attention Remembers](https://arxiv.org/abs/2609.33093)<br>Kichang Lee 等 · arXiv 2609.33093 | 替换状态以定位事实身份的来源<br>[阅读定位](../reviews/causal-attention/papers.md#ax2609-33093) |
| <a name="ax2611-01909"></a>2026<br>**Who Asks, Who Answers** | [Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models](https://arxiv.org/abs/2611.01909)<br>Wenqi Zeng 等 · arXiv 2611.01909 | 干预查询与键以检验上游线性层的寻址作用<br>[阅读定位](../reviews/causal-attention/papers.md#ax2611-01909) |
| <a name="ax2612-01267"></a>2026<br>**混合层分工** | [How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?](https://arxiv.org/abs/2612.01267)<br>Ke Cheng 等 · arXiv 2612.01267 | 区分传递信息和匹配目标两种行为<br>[阅读定位](../reviews/causal-attention/papers.md#ax2612-01267) |
| <a name="ax2612-09634"></a>2026<br>**Depth Hybrid Attention** | [Depth Hybrid Attention](https://arxiv.org/abs/2612.09634)<br>Ziyao Xu 等 · arXiv 2612.09634 | 沿深度连接不同分支的历史表示<br>[阅读定位](../reviews/causal-attention/papers.md#ax2612-09634) |
| <a name="acl2026-acl176"></a>2026<br>**NHA** | [Native Hybrid Attention for Efficient Sequence Modeling](https://aclanthology.org/2026.acl-long.176/)<br>Jusen Du 等 · ACL 2026 | 让长期槽位和短期词元参与同一次归一化<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-acl176) |
| <a name="iclr2026-10009449"></a>2026<br>**KL-Guided Layer Selection** | [Distilling to Hybrid Attention Models via KL-Guided Layer Selection](https://iclr.cc/virtual/2026/poster/10009449)<br>Yanhong Li 等 · ICLR 2026 · [OpenReview](https://openreview.net/forum?id=RzbsHcFqIf) | 估计层的重要性以选择蒸馏成线性层的位置<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-10009449) |
| <a name="icml2026-62207"></a>2026<br>**NAtS-L** | [Neural Attention Search Linear: Towards Adaptive Token-Level Hybrid Attention Models](https://icml.cc/virtual/2026/poster/62207)<br>Difan Deng 等 · ICML 2026 · [OpenReview](https://openreview.net/forum?id=igB9562BZJ) | 在同一层学习哪些词元交给 Gated DeltaNet<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-62207) |
| <a name="neurips2026-149260"></a>2026<br>**STILL** | [STILL: Selecting Tokens for Intra-Layer Hybrid Attention to Linearize LLMs](https://neurips.cc/virtual/2026/poster/149260)<br>Weikang Meng 等 · NeurIPS 2026 | 利用显著性决定保留哪些逐位置读取<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-149260) |

[返回方向列表](#topics)

<a name="systems"></a>

## 内核、精度与分布式执行（16）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1805-02867"></a>2018<br>**Online Softmax** | [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)<br>Maxim Milakov 等 · arXiv 1805.02867 | 在线维护最大值与归一化因子以减少访存<br>[专题](../reviews/attention-history/extensions.md#kernels) |
| <a name="ax2112-05682"></a>2021<br>**分块自注意力** | [Self-attention Does Not Need O(n²) Memory](https://arxiv.org/abs/2112.05682)<br>Markus N. Rabe 等 · arXiv 2112.05682 | 在保留标准打分的同时降低中间存储<br>[路线 27](../reviews/attention-history/lineages.md#route-27) |
| <a name="ax2205-14135"></a>2022<br>**FlashAttention** | [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html)<br>Tri Dao 等 · NeurIPS 2022 · [2205.14135](https://arxiv.org/abs/2205.14135) | 分块读写并在线归一化，减少显存往返<br>[路线 27](../reviews/attention-history/lineages.md#route-27) · [精读](../reviews/attention-history/history.md#note-23) · [阅读定位](../reviews/causal-attention/papers.md#ax2205-14135) |
| <a name="ax2307-08691"></a>2023<br>**FlashAttention-2** | [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://iclr.cc/virtual/2024/poster/17889)<br>Tri Dao · ICLR 2024 · [2307.08691](https://arxiv.org/abs/2307.08691) · [OpenReview](https://openreview.net/forum?id=mZn2Xyh9Ec) | 改进并行度与线程块内的工作分配<br>[路线 27](../reviews/attention-history/lineages.md#route-27) · [精读](../reviews/attention-history/history.md#note-25) · [阅读定位](../reviews/causal-attention/papers.md#ax2307-08691) |
| <a name="ax2309-06180"></a>2023<br>**PagedAttention** | [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)<br>Woosuk Kwon 等 · arXiv 2309.06180 | 按页分配和共享多请求的键值缓存<br>[路线 28](../reviews/attention-history/lineages.md#route-28) |
| <a name="ax2310-01889"></a>2023<br>**Ring Attention** | [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://iclr.cc/virtual/2024/poster/18463)<br>Hao Liu 等 · ICLR 2024 · [2310.01889](https://arxiv.org/abs/2310.01889) · [OpenReview](https://openreview.net/forum?id=WsRHpHH4s0) | 沿设备环传递键值块并重叠通信与计算<br>[路线 28](../reviews/attention-history/lineages.md#route-28) |
| <a name="ax2401-04658"></a>2024<br>**Lightning Attention-2** | [Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models](https://arxiv.org/abs/2401.04658)<br>Zhen Qin 等 · arXiv 2401.04658 | 将块内交互和块间递推分开执行<br>[路线 18](../reviews/attention-history/lineages.md#route-18) |
| <a name="ax2407-08608"></a>2024<br>**FlashAttention-3** | [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html)<br>Jay Shah 等 · NeurIPS 2024 · [2407.08608](https://arxiv.org/abs/2407.08608) | 在 Hopper 上组织异步流水与低精度计算<br>[路线 27](../reviews/attention-history/lineages.md#route-27) · [精读](../reviews/attention-history/history.md#note-27) · [阅读定位](../reviews/causal-attention/papers.md#ax2407-08608) |
| <a name="ax2410-02367"></a>2024<br>**SageAttention** | [SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration](https://iclr.cc/virtual/2025/poster/29829)<br>Jintao Zhang 等 · ICLR 2025 · [2410.02367](https://arxiv.org/abs/2410.02367) · [OpenReview](https://openreview.net/forum?id=OL44KtasKc) | 通过低精度打分降低计算成本<br>[路线 31](../reviews/attention-history/lineages.md#route-31) |
| <a name="ax2412-05496"></a>2024<br>**FlexAttention** | [Flex Attention: A Programming Model for Generating Optimized Attention Kernels](https://arxiv.org/abs/2412.05496)<br>Juechu Dong 等 · arXiv 2412.05496 | 将可编程分数与掩码变换编译成内核<br>[专题](../reviews/attention-history/extensions.md#kernels) |
| <a name="ax2603-05451"></a>2026<br>**FlashAttention-4** | [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451)<br>Ted Zadouri 等 · arXiv 2603.05451 | 针对 Blackwell 平衡矩阵乘、指数运算和访存<br>[路线 27](../reviews/attention-history/lineages.md#route-27) · [精读](../reviews/attention-history/history.md#note-28) |
| <a name="ax2611-07552"></a>2026<br>**SPARE** | [SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models](https://arxiv.org/abs/2611.07552)<br>Ke Wan 等 · arXiv 2611.07552 | 在低维子空间中直接读写递推状态<br>[路线 31](../reviews/attention-history/lineages.md#route-31) · [精读](../reviews/attention-history/history.md#note-46) |
| <a name="iclr2026-10009074"></a>2026<br>**Long-Context Attention Benchmark** | [Long-Context Attention Benchmark: From Kernel Efficiency to Distributed Context Parallelism](https://iclr.cc/virtual/2026/poster/10009074)<br>Tao Bu 等 · ICLR 2026 · [OpenReview](https://openreview.net/forum?id=W7sVYFJAEp) | 从单个内核到多卡上下文并行比较运行成本<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-10009074) |
| <a name="iclr2026-10009893"></a>2026<br>**FlexLA** | [FlexLinearAttention: Compiling a Unified Abstraction into Scalable Kernels for Linear Attention](https://iclr.cc/virtual/2026/poster/10009893)<br>Haojie Duanmu 等 · ICLR 2026 · [OpenReview](https://openreview.net/forum?id=N4jJQvQSiN) | 用分块计算的共同结构生成融合内核<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-10009893) |
| <a name="icml2026-61955"></a>2026<br>**TileSparse** | [TileSparse: Arithmetic-Intensity-Aware Sparse Attention for Compute-Bound LLM Decoding](https://icml.cc/virtual/2026/poster/61955)<br>Chao Wang 等 · ICML 2026 · [OpenReview](https://openreview.net/forum?id=lK2AzLDJal) | 按实际计算块预算联合选择查询头与键<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-61955) |
| <a name="neurips2026-150772"></a>2026<br>**三角矩阵求逆** | [Fast and Stable Triangular Inversion for Delta-Rule Linear Transformers](https://neurips.cc/virtual/2026/poster/150772)<br>Aleksandros Sobczyk 等 · NeurIPS 2026 | 比较 delta 分块训练中不同求逆方法的数值稳定性<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-150772) |

[返回方向列表](#topics)

<a name="interpretation"></a>

## 可解释性、头剪枝与表达能力（10）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1902-10186"></a>2019<br>**Attention is not Explanation** | [Attention is not Explanation](https://aclanthology.org/N19-1357/)<br>Sarthak Jain 等 · NAACL 2019 · [1902.10186](https://arxiv.org/abs/1902.10186) | 用替代分布和梯度检验权重解释<br>[专题](../reviews/attention-history/extensions.md#explain) |
| <a name="ax1905-09418"></a>2019<br>**专门化注意力头** | [Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned](https://aclanthology.org/P19-1580/)<br>Elena Voita 等 · ACL 2019 · [1905.09418](https://arxiv.org/abs/1905.09418) | 用可训练门剪枝并跟踪不同功能的头<br>[专题](../reviews/attention-history/extensions.md#heads) |
| <a name="ax1905-10650"></a>2019<br>**多头冗余** | [Are Sixteen Heads Really Better than One?](https://proceedings.neurips.cc/paper_files/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html)<br>Paul Michel 等 · NeurIPS 2019 · [1905.10650](https://arxiv.org/abs/1905.10650) | 在推理时屏蔽整头以测量任务变化<br>[专题](../reviews/attention-history/extensions.md#heads) |
| <a name="ax1906-03731"></a>2019<br>**Is Attention Interpretable?** | [Is Attention Interpretable?](https://aclanthology.org/P19-1282/)<br>Sofia Serrano 等 · ACL 2019 · [1906.03731](https://arxiv.org/abs/1906.03731) | 扰动权重并比较按大小与按梯度排序的效果<br>[专题](../reviews/attention-history/extensions.md#explain) |
| <a name="ax1908-04211"></a>2019<br>**On Identifiability** | [On Identifiability in Transformers](https://arxiv.org/abs/1908.04211)<br>Gino Brunner 等 · ICLR 2020 · [1908.04211](https://arxiv.org/abs/1908.04211) | 从值矩阵的零空间研究权重可辨识性<br>[专题](../reviews/attention-history/extensions.md#explain) |
| <a name="ax1908-04626"></a>2019<br>**Attention is not not Explanation** | [Attention is not not Explanation](https://aclanthology.org/D19-1002/)<br>Sarah Wiegreffe 等 · EMNLP-IJCNLP 2019 · [1908.04626](https://arxiv.org/abs/1908.04626) | 引入均匀基线、随机种子与对抗训练对照<br>[专题](../reviews/attention-history/extensions.md#explain) |
| <a name="ax2005-00928"></a>2020<br>**Attention Rollout / Flow** | [Quantifying Attention Flow in Transformers](https://aclanthology.org/2020.acl-main.385/)<br>Samira Abnar 等 · ACL 2020 · [2005.00928](https://arxiv.org/abs/2005.00928) | 跨层追踪词元信息并与消融结果对照<br>[专题](../reviews/attention-history/extensions.md#explain) |
| <a name="ax2103-03404"></a>2021<br>**Pure Attention** | [Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth](https://proceedings.mlr.press/v139/dong21a.html)<br>Yihe Dong 等 · ICML 2021 · [2103.03404](https://arxiv.org/abs/2103.03404) | 分析缺少残差和前馈层时的秩退化<br>[专题](../reviews/attention-history/extensions.md#heads) |
| <a name="ax2209-11895"></a>2022<br>**Induction Heads** | [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)<br>Catherine Olsson 等 · arXiv 2209.11895 | 研究模式续写与上下文学习的联系<br>[专题](../reviews/attention-history/extensions.md#heads) |
| <a name="kuang25a"></a>2025<br>**结构化打分** | [Customizing the Inductive Biases of Softmax Attention using Structured Matrices](https://proceedings.mlr.press/v267/kuang25a.html)<br>Yilun Kuang 等 · ICML 2025 | 用结构化矩阵改变双线性打分的归纳偏置<br>[阅读定位](../reviews/causal-attention/papers.md#kuang25a) |

[返回方向列表](#topics)

<a name="eval"></a>

## 有效上下文、复制与记忆容量（11）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax2307-03172"></a>2023<br>**Lost in the Middle** | [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/)<br>Nelson F. Liu 等 · TACL 2024 · [2307.03172](https://arxiv.org/abs/2307.03172) | 改变证据位置以测试远距离读取<br>[路线 23](../reviews/attention-history/lineages.md#route-23) · [精读](../reviews/attention-history/history.md#note-12) · [阅读定位](../reviews/causal-attention/papers.md#ax2307-03172) |
| <a name="ax2308-14508"></a>2023<br>**LongBench** | [LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding](https://aclanthology.org/2024.acl-long.172/)<br>Yushi Bai 等 · ACL 2024 · [2308.14508](https://arxiv.org/abs/2308.14508) | 在中英文多任务中比较长上下文理解<br>[专题](../reviews/attention-history/extensions.md#eval) |
| <a name="ax2312-04927"></a>2023<br>**Zoology** | [Zoology: Measuring and Improving Recall in Efficient Language Models](https://iclr.cc/virtual/2024/poster/18860)<br>Simran Arora 等 · ICLR 2024 · [2312.04927](https://arxiv.org/abs/2312.04927) · [OpenReview](https://openreview.net/forum?id=LY3ukUANko) | 用多查询关联回忆诊断高效语言模型<br>[阅读定位](../reviews/causal-attention/papers.md#ax2312-04927) |
| <a name="ax2402-01032"></a>2024<br>**Repeat After Me** | [Repeat After Me: Transformers are Better than State Space Models at Copying](https://proceedings.mlr.press/v235/jelassi24a.html)<br>Samy Jelassi 等 · ICML 2024 · [2402.01032](https://arxiv.org/abs/2402.01032) · [OpenReview](https://openreview.net/forum?id=duRRoGeoQT) | 比较固定状态与逐位置读取的复制能力<br>[专题](../reviews/attention-history/extensions.md#eval) |
| <a name="ax2404-06654"></a>2024<br>**RULER** | [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)<br>Cheng-Ping Hsieh 等 · arXiv 2404.06654 | 改变查询数、线索数和任务类型测有效长度<br>[阅读定位](../reviews/causal-attention/papers.md#ax2404-06654) |
| <a name="ax2412-15204"></a>2024<br>**LongBench v2** | [LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks](https://arxiv.org/abs/2412.15204)<br>Yushi Bai 等 · arXiv 2412.15204 | 用长文多选题检验理解与推理<br>[专题](../reviews/attention-history/extensions.md#eval) |
| <a name="ax2502-05167"></a>2025<br>**NoLiMa** | [NoLiMa: Long-Context Evaluation Beyond Literal Matching](https://proceedings.mlr.press/v267/modarressi25a.html)<br>Ali Modarressi 等 · ICML 2025 · [2502.05167](https://arxiv.org/abs/2502.05167) · [OpenReview](https://openreview.net/forum?id=0OshX1hiSa) | 减少问题与证据之间的字面匹配捷径<br>[阅读定位](../reviews/causal-attention/papers.md#ax2502-05167) |
| <a name="ax2601-02872"></a>2026<br>**LongBench Pro** | [LongBench Pro: A More Realistic and Comprehensive Bilingual Long-Context Evaluation Benchmark](https://arxiv.org/abs/2601.02872)<br>Ziyang Chen 等 · arXiv 2601.02872 | 结合真实双语场景和更长输入评估有效长度<br>[专题](../reviews/attention-history/extensions.md#eval) |
| <a name="ax2611-32969"></a>2026<br>**Eliciting Recall** | [Eliciting the Recall Capacity of Linear Attention](https://arxiv.org/abs/2611.32969)<br>Johan Lindqvist 等 · arXiv 2611.32969 | 区分记忆上限、训练信号与读出难度<br>[阅读定位](../reviews/causal-attention/papers.md#ax2611-32969) |
| <a name="ax2612-03155"></a>2026<br>**Superlinear Capacity** | [Linear Attention Has Superlinear Capacity](https://arxiv.org/abs/2612.03155)<br>Hao Guo 等 · arXiv 2612.03155 | 在可设计的表示下区分辨识与精确重建<br>[阅读定位](../reviews/causal-attention/papers.md#ax2612-03155) |
| <a name="ax2612-13325"></a>2026<br>**What Exact Recall Costs** | [What exact recall costs, and what it misses](https://arxiv.org/abs/2612.13325)<br>Jinhua Wang 等 · arXiv 2612.13325 | 比较精确重复和高分远端键能恢复的损失<br>[阅读定位](../reviews/causal-attention/papers.md#ax2612-13325) |

[返回方向列表](#topics)

<a name="vision"></a>

## 图像、视频、多模态与扩散模型（17）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1406-6247"></a>2014<br>**RAM** | [Recurrent Models of Visual Attention](https://proceedings.neurips.cc/paper_files/paper/2014/hash/3e456b31302cf8210edd4029292a40ad-Abstract.html)<br>Volodymyr Mnih 等 · NeurIPS 2014 · [1406.6247](https://arxiv.org/abs/1406.6247) | 学习依次注视图像局部区域<br>[路线 32](../reviews/attention-history/lineages.md#route-32) |
| <a name="ax1502-03044"></a>2015<br>**Show, Attend and Tell** | [Show, Attend and Tell: Neural Image Caption Generation with Visual Attention](https://proceedings.mlr.press/v37/xuc15.html)<br>Kelvin Xu 等 · ICML 2015 · [1502.03044](https://arxiv.org/abs/1502.03044) | 让生成的词对齐图像区域，比较软硬选择<br>[路线 32](../reviews/attention-history/lineages.md#route-32) · [精读](../reviews/attention-history/history.md#note-03) |
| <a name="ax1709-01507"></a>2017<br>**SE** | [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507)<br>Jie Hu 等 · arXiv 1709.01507 | 通过空间汇聚预测通道权重<br>[路线 33](../reviews/attention-history/lineages.md#route-33) |
| <a name="ax1711-07971"></a>2017<br>**Non-local Networks** | [Non-local Neural Networks](https://arxiv.org/abs/1711.07971)<br>Xiaolong Wang 等 · arXiv 1711.07971 | 让远距离空间或时空位置直接交互<br>[路线 32](../reviews/attention-history/lineages.md#route-32) |
| <a name="ax1807-06521"></a>2018<br>**CBAM** | [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521)<br>Sanghyun Woo 等 · arXiv 1807.06521 | 依次应用通道与空间门控<br>[路线 33](../reviews/attention-history/lineages.md#route-33) |
| <a name="ax2005-12872"></a>2020<br>**DETR** | [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872)<br>Nicolas Carion 等 · arXiv 2005.12872 | 用对象查询读取图像并预测目标集合<br>[路线 34](../reviews/attention-history/lineages.md#route-34) |
| <a name="ax2010-04159"></a>2020<br>**Deformable DETR** | [Deformable DETR: Deformable Transformers for End-to-End Object Detection](https://iclr.cc/virtual/2021/poster/3105)<br>Xizhou Zhu 等 · ICLR 2021 · [2010.04159](https://arxiv.org/abs/2010.04159) · [OpenReview](https://openreview.net/forum?id=gZ9hCDWe6ke) | 围绕参考点预测多尺度采样偏移<br>[路线 34](../reviews/attention-history/lineages.md#route-34) |
| <a name="ax2010-11929"></a>2020<br>**ViT** | [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://iclr.cc/virtual/2021/poster/3013)<br>Alexey Dosovitskiy 等 · ICLR 2021 · [2010.11929](https://arxiv.org/abs/2010.11929) · [OpenReview](https://openreview.net/forum?id=YicbFdNTTy) | 将图像块作为词元做全局交互<br>[路线 32](../reviews/attention-history/lineages.md#route-32) · [精读](../reviews/attention-history/history.md#note-09) |
| <a name="ax2102-05095"></a>2021<br>**TimeSformer** | [Is Space-Time Attention All You Need for Video Understanding?](https://proceedings.mlr.press/v139/bertasius21a.html)<br>Gedas Bertasius 等 · ICML 2021 · [2102.05095](https://arxiv.org/abs/2102.05095) | 分解视频中的空间与时间注意力<br>[路线 33](../reviews/attention-history/lineages.md#route-33) |
| <a name="ax2103-14030"></a>2021<br>**Swin Transformer** | [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)<br>Ze Liu 等 · arXiv 2103.14030 | 用移位窗口传递跨窗口信息<br>[路线 32](../reviews/attention-history/lineages.md#route-32) |
| <a name="ax2112-10752"></a>2021<br>**Latent Diffusion** | [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)<br>Robin Rombach 等 · arXiv 2112.10752 | 通过交叉注意力向潜空间去噪器注入条件<br>[路线 36](../reviews/attention-history/lineages.md#route-36) |
| <a name="ax2204-14198"></a>2022<br>**Flamingo** | [Flamingo: a Visual Language Model for Few-Shot Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html)<br>Jean-Baptiste Alayrac 等 · NeurIPS 2022 · [2204.14198](https://arxiv.org/abs/2204.14198) | 通过重采样和门控交叉注意力接入视觉信息<br>[路线 35](../reviews/attention-history/lineages.md#route-35) |
| <a name="ax2212-09748"></a>2022<br>**DiT** | [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)<br>William Peebles 等 · arXiv 2212.09748 | 将 Transformer 用作扩散去噪骨干<br>[路线 36](../reviews/attention-history/lineages.md#route-36) |
| <a name="ax2301-12597"></a>2023<br>**BLIP-2** | [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://proceedings.mlr.press/v202/li23q.html)<br>Junnan Li 等 · ICML 2023 · [2301.12597](https://arxiv.org/abs/2301.12597) · [OpenReview](https://openreview.net/forum?id=KU9UojoX7U) | 用可学习查询连接图像编码器与语言模型<br>[路线 35](../reviews/attention-history/lineages.md#route-35) |
| <a name="ax2403-03206"></a>2024<br>**MMDiT** | [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://proceedings.mlr.press/v235/esser24a.html)<br>Patrick Esser 等 · ICML 2024 · [2403.03206](https://arxiv.org/abs/2403.03206) · [OpenReview](https://openreview.net/forum?id=FPnUhsQJ5B) | 分别投影两种模态，再做图文联合注意力<br>[路线 36](../reviews/attention-history/lineages.md#route-36) |
| <a name="cvpr2026-cvpr"></a>2026<br>**AdaCluster** | [AdaCluster: Adaptive Query-Key Clustering for Sparse Attention in Video Generation](https://openaccess.thecvf.com/content/CVPR2026/html/Tan_AdaCluster_Adaptive_Query-Key_Clustering_for_Sparse_Attention_in_Video_Generation_CVPR_2026_paper.html)<br>Haoyue Tan 等 · CVPR 2026 · [OpenReview](https://arxiv.org/abs/2604.18348) | 聚类视频查询和键以降低生成时的重复计算<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-cvpr) |
| <a name="neurips2026-154292"></a>2026<br>**BSA** | [Bidirectional Sparse Attention for Faster Video Diffusion Training](https://neurips.cc/virtual/2026/poster/154292)<br>Chenlu Zhan 等 · NeurIPS 2026 | 训练视频扩散模型时跳过冗余查询并筛选键值块<br>[主会解读](../reviews/attention-history/venues-2026.md#paper-154292) |

[返回方向列表](#topics)

<a name="structured"></a>

## 图结构与流式语音（5）

| 年份与方法 | 题名、作者与来源 | 研究内容与笔记 |
| --- | --- | --- |
| <a name="ax1704-00784"></a>2017<br>**Monotonic Attention** | [Online and Linear-Time Attention by Enforcing Monotonic Alignments](https://proceedings.mlr.press/v70/raffel17a.html)<br>Colin Raffel 等 · ICML 2017 · [1704.00784](https://arxiv.org/abs/1704.00784) | 在在线处理时学习单调推进读取边界<br>[路线 38](../reviews/attention-history/lineages.md#route-38) |
| <a name="ax1710-10903"></a>2017<br>**GAT** | [Graph Attention Networks](https://arxiv.org/abs/1710.10903)<br>Petar Veličković 等 · arXiv 1710.10903 | 只在图邻居间归一化打分<br>[路线 37](../reviews/attention-history/lineages.md#route-37) |
| <a name="ax1712-05382"></a>2017<br>**MoChA** | [Monotonic Chunkwise Attention](https://arxiv.org/abs/1712.05382)<br>Chung-Cheng Chiu 等 · arXiv 1712.05382 | 沿单调边界选择局部块做软注意力<br>[路线 38](../reviews/attention-history/lineages.md#route-38) |
| <a name="ax2005-08100"></a>2020<br>**Conformer** | [Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100)<br>Anmol Gulati 等 · arXiv 2005.08100 | 结合局部声学卷积和长距离自注意力<br>[路线 38](../reviews/attention-history/lineages.md#route-38) |
| <a name="ax2105-14491"></a>2021<br>**GATv2** | [How Attentive are Graph Attention Networks?](https://iclr.cc/virtual/2022/poster/6366)<br>Shaked Brody 等 · ICLR 2022 · [2105.14491](https://arxiv.org/abs/2105.14491) · [OpenReview](https://openreview.net/forum?id=F72ximsx7C1) | 让邻居排序随查询节点改变<br>[路线 37](../reviews/attention-history/lineages.md#route-37) |

[返回方向列表](#topics)
