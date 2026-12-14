# Attention 架构与算法发展谱系

[专题首页](README.md) · [发展史](history.md) · **架构谱系** · [2026 年主会](venues-2026.md) · [论文索引](papers.md)

**资料截至 2026 年 11 月 22 日，2026 年 12 月 15 日复核记忆更新路线。** 以序列建模和大语言模型为主，追溯可微对齐、快权重记忆，并纳入视觉、语音、图、多模态中改变了注意力计算方式的代表作。年份优先取可核对的公开稿，可能早于会议年份。近期预印本单列其机制，实验结论只归于原文测试条件。

**箭头怎么读**　**A → B** 表示 B 明确扩展、采用或具体实现了 A 所指的机制，文字会指明关系。**A ⇢ B** 表示沿同一问题对照两种设计，年代或思想相邻即可。**A ∥ B** 表示并列分支。**A + B → C** 表示 C 组合了二者。箭头上的前后顺序不表示性能排名。

## 一页总览

![Attention 研究树，按历史读取、压缩记忆、模型组合和计算系统划分](figures/tree.svg)

| 想追的问题 | 代表路线 |
|---|---|
| 一个输出怎样找到相关输入？ | Graves 可微窗口 ⇢ Bahdanau 加性对齐 → Luong 全局 / 局部注意力 ⇢ Transformer 交叉注意力 |
| 同一序列中的位置怎样交互？ | LSTMN 自注意力 ⇢ Transformer 多头缩放点积 → 双向编码器 ∥ 因果解码器 ∥ 编码器–解码器 |
| 哪些位置参加打分？ | 全连接 → 固定局部 / 跨步 / 全局节点 ∥ 内容分桶 / 聚类 ∥ 先选块或 token 再精读 |
| 可以先压缩什么？ | 序列轴 → Linformer　∥　代表点 → Nyströmformer　∥　潜在查询 → Perceiver　∥　每个位置的 KV 通道 → MLA |
| 怎样把历史折叠成可改写的状态？ | Linear Attention → DeltaNet → Gated DeltaNet → KDA → Gated DeltaNet-2 |
| 怎样保留不同时间尺度的历史？ | 线性累加 ⇢ RetNet ∥ GLA　｜　固定大小记忆 ⇢ Log-Linear Attention → Bilateral Log-Linear Attention |
| 怎样减少逐 token 解码的 KV 字节？ | MHA → MQA → GQA　｜　MHA → MLA　｜　已生成的 KV → 保留 / 驱逐 / 量化 |
| 怎样让精确全注意力跑得快？ | 分块与在线归一化 ⇢ FlashAttention → FlashAttention-2 → FlashAttention-3 → FlashAttention-4 |
| 怎样同时保留局部、全局和压缩记忆？ | 线性状态 + 滑窗 → Based　｜　KDA + 全局 MLA → Kimi Linear　｜　压缩 + 选择 + 滑窗 → DeepSeek-V4 |
| 图像、图、语音里“位置”是什么？ | 图像区域 → 图文对齐　｜　patch → ViT / Swin　｜　对象查询 → DETR　｜　邻居节点 → GAT　｜　音频帧 → 单调对齐 |

**导航**　[对齐与骨干](#origins) · [稀疏、低秩与潜在瓶颈](#sparse) · [线性注意力与可写记忆](#linear) · [多头、位置与上下文](#heads) · [推理与系统](#systems) · [领域架构](#domains) · [复杂度对照](#cost)

<a name="origins"></a>

## 一、从输入对齐到 Transformer 骨干

全篇用标准缩放点积作为参照。Q 是查询，K 是参与匹配的键，V 是要取回的值。单头输出为 $\mathrm{softmax}_{j}(QK^\top/\sqrt{d_k}+M)V$，softmax 对每个查询在可见的键位置 $j$ 上归一化。因果遮罩 $M$ 给未来位置加负无穷。多头分别投影和计算，再拼接输出。在此基础上可以独立改变候选位置、相似度、归一化、头之间的共享，以及底层执行算法。[Transformer §3.2](https://arxiv.org/abs/1706.03762)

<a name="route-01"></a>

### 01　对齐从位置窗口走到内容匹配

**Graves 可微高斯窗口（2013）⇢ Bahdanau 加性注意力（2014）→ Luong 全局 / 局部注意力（2015）⇢ Transformer 交叉注意力（2017）**

Graves 让手写解码器沿输入字符串向前移动一个软窗口。Bahdanau 在生成每个译词时，用解码器状态与各源词表示计算加性分数，允许跨越和重排。Luong 系统比较 dot、general、concat 等打分和全局、局部两种读取范围。Transformer 将目标侧查询 Q 与源侧键值 K、V 接入多头缩放点积层。两条序列可以有不同长度。[Graves](https://arxiv.org/abs/1308.0850) · [Bahdanau](https://arxiv.org/abs/1409.0473) · [Luong](https://arxiv.org/abs/1508.04025) · [Transformer §3.2](https://arxiv.org/abs/1706.03762)

<a name="route-02"></a>

### 02　自注意力从循环模型的读操作变成骨干

**LSTMN（2016）∥ Structured Self-Attentive Sentence Embedding（2017）⇢ Transformer 多头自注意力（2017）**

LSTMN 在更新下一个循环状态前，从同一句话已有的状态中选取信息。Lin 等用多个可学习权重分布将一句话汇聚成多个向量。Transformer 为每个输入位置分别生成查询，每个头都输出一条位置序列，残差层再逐层细化表示。这三种“self”分别对应读历史、汇聚句子、更新每个位置。[LSTMN](https://arxiv.org/abs/1601.06733) · [结构化自注意力句向量](https://arxiv.org/abs/1703.03130) · [Transformer](https://arxiv.org/abs/1706.03762)

<a name="route-03"></a>

### 03　同一多头算子衍生出三类语言模型

**Transformer（2017）→ 三种骨干〔双向 encoder / BERT（2018）∥ 因果 decoder / GPT（2018）→ GPT-3（2020）∥ encoder–decoder / T5（2019）〕**

BERT 允许一个位置同时读取左右文，预训练时遮盖部分输入。GPT 用三角因果遮罩预测下一 token。T5 让编码器双向读输入，解码器因果读已生成前缀，再用交叉注意力访问编码器输出。因此，“因果”“自注意力”“交叉注意力”可以同时出现在一个模型说明里，它们分别描述可见范围或 Q、K、V 的来源。[BERT](https://arxiv.org/abs/1810.04805) · [GPT 原论文](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) · [GPT-3](https://arxiv.org/abs/2005.14165) · [T5](https://arxiv.org/abs/1910.10683)

<a name="route-04"></a>

### 04　读一次、多跳读取与可寻址记忆

**Neural Turing Machine（2014）∥ End-to-End Memory Networks（2015）⇢ 现代 Hopfield 网络与注意力的对应（2020）**

NTM 对可写的外部记忆做内容和位置寻址。端到端 Memory Networks 对输入事实做软检索，用读出的内容更新查询，再进行下一跳。现代 Hopfield 工作则从能量函数推导关联记忆更新，给出与点积 softmax 注意力的形式对应。一条研究线设计可读写的存储，另一条解释按内容取回模式的数学行为。[NTM](https://arxiv.org/abs/1410.5401) · [Memory Networks](https://arxiv.org/abs/1503.08895) · [现代 Hopfield 网络](https://arxiv.org/abs/2008.02217)

<a name="sparse"></a>

## 二、长上下文怎样选位置、压序列、降秩

<a name="route-05"></a>

### 05　按位置预先规定稀疏连接

**全注意力 → Sparse Transformer（2019，跨步 / 固定分解）∥ Longformer（2020，滑窗 + 全局）∥ BigBird（2020，局部 + 随机 + 全局）∥ LongNet（2023，膨胀注意力）**

Sparse Transformer 将全连接拆成几种稀疏模式，位置间可经多层传递。Longformer 允许选定的全局位置与整段交互。BigBird 增加随机边以缩短信息传播路径。LongNet 以不同片段长度和采样间隔覆盖多尺度范围。同为稀疏设计，选边数、跨层传播距离、哪些 token 保证互通各不相同。[Sparse Transformer](https://arxiv.org/abs/1904.10509) · [Longformer](https://arxiv.org/abs/2004.05150) · [BigBird](https://arxiv.org/abs/2007.14062) · [LongNet](https://arxiv.org/abs/2307.02486)

<a name="route-06"></a>

### 06　由内容决定候选集合

**稠密内容匹配 → Reformer（2020，LSH 分桶）∥ Routing Transformer（2020，在线聚类）⇢ MoBA（2025，查询选历史块）**

Reformer 用局部敏感哈希让可能相似的位置相遇。Routing Transformer 用在线 k-means 为内容分组。MoBA 保留连续的原始 KV 块，用每块平均 key 与查询打分，取 top-k 历史块并读当前块的可见前缀。分桶、聚类和按块路由会漏掉不同类型的匹配，给候选打分的成本也应计入总算量。[Reformer](https://arxiv.org/abs/2001.04451) · [Routing Transformer](https://arxiv.org/abs/2003.05997) · [MoBA](https://arxiv.org/abs/2502.13189)

<a name="route-07"></a>

### 07　从压缩摘要定位，再精读少量历史

**Landmark Attention（2023）⇢ NSA（2025）∥ DeepSeek Sparse Attention / DSA（2025）∥ RecSA（2026，预印本）**

Landmark 用代表块的特殊 token 找回相关块。NSA 同时读取压缩块、入选块中的原始 token 和局部窗口，用压缩分数辅助选块。DSA 的 lightning indexer 为历史位置打分，主注意力读取入选 token。RecSA 把 KV 建成树，每层只展开少量候选，并联合归一化精确 token 与剩余分支摘要。固定树的分支与选择预算时，RecSA 给出每查询对数级选取与读取，底层 KV 仍随历史增长。[Landmark](https://arxiv.org/abs/2305.16300) · [NSA](https://arxiv.org/abs/2502.11089) · [DSA / DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) · [RecSA](https://arxiv.org/abs/2611.07232)

<a name="route-08"></a>

### 08　低秩近似有不同的作用对象

**全局 token–token 注意力 → Linformer（2020，投影 K/V 的序列轴）∥ Nyströmformer（2021，用 landmarks 近似注意力矩阵）**

Linformer 把长度为 n 的 K、V 投影到 r 个位置，再让原查询读取这 r 项。Nyströmformer 根据代表点构造小矩阵，用 Nyström 分解及伪逆近似完整的注意力映射。两者在固定投影长度或代表点数时可随序列线性扩展，精度取决于秩或代表点预算。沿整段序列混合位置时，因果版本还需保证投影中不会提前混入未来信息。[Linformer](https://arxiv.org/abs/2006.04768) · [Nyströmformer](https://arxiv.org/abs/2102.03902)

<a name="route-09"></a>

### 09　让潜在查询先读长输入

**Set Transformer / ISAB（2018）⇢ Perceiver（2021）→ Perceiver IO（2021）∥ Luna（2021）**

ISAB 用诱导点先读取集合，再让集合元素读取诱导表示。Perceiver 用固定数量的 latent 查询读大输入，主要的深层自注意力发生在 latent 阵列上。Perceiver IO 再加入输出查询，可按任务要求解码任意形状的输出。Luna 用两次嵌套注意力打包和解包输入。它们都引入较短的中间表示，但瓶颈的位置、输出数量和是否需要保留全部输入各有差异。[Set Transformer](https://arxiv.org/abs/1810.00825) · [Perceiver](https://arxiv.org/abs/2103.03206) · [Perceiver IO](https://arxiv.org/abs/2107.14795) · [Luna](https://arxiv.org/abs/2106.01540)

<a name="route-10"></a>

### 10　权重归一化也能产生零值

**softmax ⇢ sparsemax（2016）→ α-entmax（2019）→ Adaptively Sparse Transformers（2019）**

sparsemax 将分数投影到概率单纯形，使部分位置获得精确的零权重。α-entmax 用参数 α 连接 softmax 与 sparsemax，两端之间也能产生稀疏分布。后续工作让不同注意力头学习各自的 α。如果先为所有位置计算 QK 分数，再将部分权重归零，打分阶段仍需访问所有候选。实际加速还取决于能否提前跳过打分或跳过后续运算。[sparsemax](https://arxiv.org/abs/1602.02068) · [α-entmax](https://arxiv.org/abs/1905.05702) · [自适应稀疏 Transformer](https://arxiv.org/abs/1909.00015)

<a name="linear"></a>

## 三、从线性注意力到可改写的记忆

<a name="route-11"></a>

### 11　线性计算来自可分解的相似度

**Efficient Attention（2018，结合律重排）⇢ Linear Transformer（2020，核特征与因果前缀和）∥ Performer（2020，随机特征近似 softmax 核）**

未逐行做 softmax 的点积可精确重排为 $Q(K^\top V)$。Efficient Attention 的缩放归一化情形利用了这一等价性，单独对 Q、K 做 softmax 的版本给出另一种近似。Linear Transformer 直接选择可分解核 $\phi(q)^\top\phi(k)$。Performer 的 FAVOR+ 则用正随机特征去逼近指数点积核，由此保留与标准 softmax 的近似目标。相同的矩阵乘顺序可以服务于不同的相似度。[Efficient Attention](https://arxiv.org/abs/1812.01243) · [Linear Transformer](https://arxiv.org/abs/2006.16236) · [Performer](https://arxiv.org/abs/2009.14794)

设所有向量为列向量，$\phi(k)\in\mathbb R^r$、$v\in\mathbb R^{d_v}$。选用正特征、分母非零时，含当前 token 的归一化因果读出为

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top,\qquad z_t=z_{t-1}+\phi(k_t),\qquad
o_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)}.
$$

分子、分母都可逐步更新，每头只需保存 $r d_v+r$ 个历史统计量。后面的 delta 家族沿用矩阵记忆，采用各自的特征、门控和归一化约定。[Linear Transformer §3](https://arxiv.org/abs/2006.16236)

**特征映射本身也有一条支线。** 随机特征近似 → RFA（2021）。显式构造核 → cosFormer（2022），用非负特征和余弦距离因子调整权重。学习特征映射 → Hedgehog（2024），训练小型映射模仿 softmax 注意力的尖锐度和相对排序，也研究将已有 Transformer 转换为线性层。它们改变的是一次匹配应得到多少权重。[RFA](https://arxiv.org/abs/2103.02143) · [cosFormer](https://arxiv.org/abs/2202.08791) · [Hedgehog](https://arxiv.org/abs/2402.04347)

<a name="route-12"></a>

### 12　从外积累加到擦写解耦的五步演进

延伸阅读见 [NeurIPS 2026 的 Gated DeltaNet-2 和 ICML 2026 的预条件更新](venues-2026.md#memory)。

**Linear Attention（2020）→ DeltaNet（2021）→ Gated DeltaNet（2024）→ Kimi Delta Attention / KDA（2025）→ Gated DeltaNet-2（2026）**

| 节点 | 当前 token 怎样改写状态 | 能解决什么问题 |
|---|---|---|
| Linear Attention | 将当前 key–value 外积累加进状态 | 用固定大小矩阵汇总前缀。同一 key 被反复写入时，多个 value 会叠加 |
| DeltaNet | 先读出该 key 当前对应的值，写入目标与旧读数之间的差 | 可以修订指定 key 上的关联，更新强度由学习到的步长控制 |
| Gated DeltaNet / GDN | 先用输入相关的每头标量衰减旧状态，再执行 delta 修订 | 可同时快速清除过时上下文和定向修改当前关联 |
| KDA | 把整头共用的遗忘系数展开到 key 的各个通道 | 同一头内不同状态分量可以有不同的保留时间，delta 修订仍由一个标量控制 |
| Gated DeltaNet-2 / GDN-2 | 保留逐通道衰减，并分别预测 key 侧擦除门和 value 侧写入门 | 擦除旧预测与提交新内容分别获得逐通道控制 |

**这里有两条并入主线的历史。** 1990 年代初的 fast weight programmers 已有外积写入。Schlag 等在 2021 年证明它与一类线性自注意力的对应，并将有误差反馈的 delta 写入用于该框架。Yang 等在 **2024 年 6 月**用紧凑 WY 表示并行计算连续的状态转移，使 DeltaNet 能沿序列高效训练。**2024 年 12 月**的 Gated DeltaNet 再把遗忘与定向纠错合到同一更新里。[快权重与 delta 写入](https://arxiv.org/abs/2102.11174) · [DeltaNet 并行算法](https://arxiv.org/abs/2406.06484) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [KDA](https://arxiv.org/abs/2510.26692) · [GDN-2](https://arxiv.org/abs/2605.22791)

**为什么最后两个箭头可以严格成立？** 沿用 GDN-2 原文的矩阵方向，令 $S$ 的行对应 key 通道，列对应 value 通道，$\bar S_t=D_t S_{t-1}$ 为衰减后的状态。忽略外围投影，GDN-2 核心写入为

$$
S_t=\bar S_t+k_t\!\left[w_t\odot v_t-\bar S_t^\top(b_t\odot k_t)\right]^\top .
$$

$b_t$ 控制从哪些 key 通道估计要擦除的旧读数，$w_t$ 控制各 value 通道提交多少新内容。令两门的每个分量都等于同一标量 $\beta_t$，括号变成 $\beta_t(v_t-\bar S_t^\top k_t)$，恢复 **KDA** 的核心更新。再令 $D_t=\alpha_t I$，恢复 **Gated DeltaNet**。再取 $\alpha_t=1$，得到无遗忘门的 **DeltaNet**。这是更新式上的包含关系。2026 年 5 月是 GDN-2 的初稿时间，此处公式据 11 月修订版。[GDN-2 原文及更新公式](https://arxiv.org/html/2605.22791v2)

<a name="route-13"></a>

### 13　决定旧状态应保留多久

**加法记忆 ⇢ RetNet（2023，多尺度固定衰减）∥ GLA（2023，输入相关逐维衰减）**

**Mamba-2 式整头衰减（2024）+ DeltaNet 按键纠错（2021）→ Gated DeltaNet（2024）→ KDA（2025）**

RetNet 以不同头的固定衰减率建立多个时间尺度，并给出并行、递推、分块递推三种形式。GLA 让输入决定旧矩阵各分量保留多少，新信息仍按外积累加。GDN 的主设计把类似 Mamba-2 的标量遗忘门与 DeltaNet 的定向擦写相结合。这里的 GLA、GDN、KDA 需要看两项正交选择，即衰减门的粒度及写入时是否扣除旧预测。[RetNet](https://arxiv.org/abs/2307.08621) · [GLA](https://arxiv.org/abs/2312.06635) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464)

<a name="route-14"></a>

### 14　多次改写、多份记忆、两侧纠错

**DeltaNet → DeltaProduct（2025）　｜　GLA / Gated DeltaNet → Mixture-of-Memories（2025）　｜　Gated Slot Attention（2024）+ Gated Delta Rule-2 → Gated Slot Attention-2（2026，预印本）**

DeltaProduct 允许同一个 token 连续执行多次广义 Householder 更新，提高单步状态转移的表达能力。MoM 把不同 token 路由到不同矩阵，改变状态数量与干扰范围。GSA 将 key 到槽位、槽位到 value 的两段记忆以 softmax 连接。GSA2 在 key 侧用 Gated Oja Rule-2 修正槽位寻址，在 value 侧用 Gated Delta Rule-2 修改关联的内容。这里的 slot 指序列记忆的潜在槽。[DeltaProduct](https://arxiv.org/abs/2502.10297) · [MoM](https://arxiv.org/abs/2502.13685) · [GSA](https://arxiv.org/abs/2409.07146) · [GSA2](https://arxiv.org/abs/2610.02816)

**KDA 的两条后续路线各自改了什么？** Gated DeltaNet-2 把擦除与写入分别交给两个向量门。Complex KDA 则将通道门的范围扩展到 $[-1,1]$，将纠错系数的范围扩展到 $[0,2]$。通道门提供一次反射，与一次 delta 变换组合即可表示二维旋转。前者研究如何独立控制旧值与新值，后者研究一个时间步能表示哪些变换。[GDN-2](https://arxiv.org/abs/2605.22791) · [Complex KDA](https://arxiv.org/abs/2609.24797)

**槽位与相对时间也可用作地址。** 有限记忆控制 ABC（2021）→ GSA（2024），后者引入输入相关的遗忘。另一支 CyFA（2026 年 9 月，预印本）用学习到的时钟同步移动 key 和 value 的相对时间槽，再把新关联写到年龄为零的槽。MoM 按内容分散写入，CyFA 给同一关联增加了相对年龄的组织方式。[ABC](https://arxiv.org/abs/2110.02488) · [GSA](https://arxiv.org/abs/2409.07146) · [CyFA](https://arxiv.org/abs/2609.36259)

<a name="route-15"></a>

### 15　在固定状态与完整历史之间保留多级摘要

**固定大小矩阵记忆 ⇢ Log-Linear Attention（2025）→ Bilateral Log-Linear Attention（2026 年 11 月，预印本）**

Log-Linear Attention 维护随长度对数增长的多尺度状态，近处历史分得细，较远历史合得粗。Bilateral 增加一套锚定序列起点的层级，合并两次因果读出，让开头和近端都能被较精细地访问。固定特征维度与块长时，其训练 / prefill 随 n 按 $O(n\log n)$ 增长，逐步读取及持久状态均为 $O(\log n)$。这是固定矩阵和逐 token KV 之间可明确定量的折中。[Log-Linear Attention](https://arxiv.org/abs/2506.04761) · [Bilateral Log-Linear Attention](https://arxiv.org/abs/2611.18974)

<a name="route-16"></a>

### 16　状态空间模型与线性注意力在哪里相遇

**S4（2021）⇢ Mamba（2023，选择性 SSM）→ Mamba-2（2024，SSD）　｜　RWKV（2023 论文）→ RWKV-5/6（2024 论文）→ RWKV-7（2025）**

S4 从结构化线性状态空间出发，Mamba 让部分状态空间参数依赖当前输入。Mamba-2 的结构化状态空间对偶（SSD）把特定形式的递推展开成可分块计算的半可分矩阵，与结构化的因果点积注意力建立对应。RWKV 是另一条时间混合路线，5/6 发展矩阵状态与动态递推，7 引入带向量门的广义 delta 规则。此处等价要看状态转移所满足的结构条件。[S4](https://arxiv.org/abs/2111.00396) · [Mamba](https://arxiv.org/abs/2312.00752) · [Mamba-2 / SSD](https://arxiv.org/abs/2405.21060) · [RWKV](https://arxiv.org/abs/2305.13048) · [RWKV-5/6](https://arxiv.org/abs/2404.05892) · [RWKV-7](https://arxiv.org/abs/2503.14456)

**Mamba-2 → Mamba-3（arXiv 版 2026）** 沿 SSM 路线进一步改进离散化，引入复数状态更新和多输入多输出形式。这条后续路线研究状态跟踪与解码效率，可与 delta 记忆的实验对照。[Mamba-3](https://arxiv.org/abs/2603.15569)

<a name="route-17"></a>

### 17　混合层让压缩状态和原始位置各有读取机会

**线性注意力 + 滑窗 → Based（2024）　｜　Mamba + Transformer → Jamba（2024）　｜　KDA + 全局 MLA → Kimi Linear（2025）**

Based 用二阶 Taylor 特征做全局线性汇总，用局部窗口保留邻近 token 的精确交互。Jamba 在层间交替安排 Mamba 与 Transformer，还在部分前馈层使用参数专家。Kimi Linear 按 **3 层 KDA + 1 层全局 MLA** 重复，KDA 是其中的算子。即使只有四分之一的层读全局历史，整模型的 prefill 仍含二次项，解码缓存仍含随长度增长的一项。[Based](https://arxiv.org/abs/2402.18668) · [Jamba](https://arxiv.org/abs/2403.19887) · [Kimi Linear §4、§5.2](https://arxiv.org/html/2510.26692v2)

Linear-MoE 在同一框架中组合线性序列层、全注意力层与前馈专家。序列层控制怎样访问历史，前馈专家决定每个 token 使用哪些参数。[技术报告](https://arxiv.org/abs/2503.05447) · [并行与实验笔记](history.md#note-38)

更早的 **GAU + 分块混合注意力 → FLASH（2022）** 将块内二次注意力与跨块线性汇总结合。名称相近的 FlashAttention 见第 27 条，后者的研究对象是精确注意力的内存访问。[GAU / FLASH](https://arxiv.org/abs/2202.10447)

<a name="route-18"></a>

### 18　分块并行让递推层可以训练到更大规模

**因果前缀和 ⇢ RetNet 分块递推（2023）∥ GLA 分块算法（2023）∥ Lightning Attention-2（2024）　｜　DeltaNet 的 WY 算法（2024）→ KDA / GDN-2 的分块算法（2025–2026）**

块内用并行矩阵乘处理许多 token，块间传递摘要状态。加法更新可做前缀累加，带逐通道门要处理乘积的数值范围，delta 更新还要保留连续定向修订的先后次序。WY 表示把块内有序的低秩变换组织成 GPU 适合的矩阵运算。分块、递推、逐位置计算有时是同一层的不同执行形式，判断依据是它们是否实现同一更新式。[RetNet](https://arxiv.org/abs/2307.08621) · [GLA](https://arxiv.org/abs/2312.06635) · [Lightning Attention-2](https://arxiv.org/abs/2401.04658) · [DeltaNet 并行化](https://arxiv.org/abs/2406.06484) · [KDA](https://arxiv.org/abs/2510.26692) · [GDN-2](https://arxiv.org/abs/2605.22791)

<a name="heads"></a>

## 四、多头怎样共享缓存，位置和时间怎样进入分数

<a name="route-19"></a>

### 19　多查询头可以共用键值

**Multi-Head Attention / MHA（2017）→ Multi-Query Attention / MQA（2019）→ Grouped-Query Attention / GQA（2023）**

令查询头数为 $H_q$。MHA 为每个查询头配一套 K/V，MQA 让全部查询头共享一套 K/V，GQA 把查询头分成 $H_{kv}$ 组，每组共用一套。GQA 的两个端点分别恢复 MQA 与 MHA。固定 KV 头维和精度时，KV 缓存字节数与 $H_{kv}$ 成正比。每个查询头仍有独立的查询，并可对全部可见位置打分。GQA 原论文还给出了把已有多头检查点转换并继续训练的方法。[MHA](https://arxiv.org/abs/1706.03762) · [MQA](https://arxiv.org/abs/1911.02150) · [GQA](https://arxiv.org/abs/2305.13245)

<a name="route-20"></a>

### 20　把每个位置的 KV 表示压窄

**MHA → Multi-head Latent Attention / MLA（DeepSeek-V2，2024）→ DeepSeek-V3（2024，采用 MLA）　｜　张量因子化 → Tensor Product Attention / TPA（2025）**

MLA 对每个 token 的内容 K/V 做联合低秩压缩，解码时缓存潜向量与较小的位置键分量。通过吸收投影可在潜空间执行主要读出。它和 GQA 都减少每位置字节数，前者利用表示低秩，后者利用 KV 头共享。TPA 采用另一种分解，让 Q/K/V 由随上下文变化的低秩张量因子表示。上述全局版本仍可对每个历史位置独立赋权。[DeepSeek-V2 §2.1](https://arxiv.org/abs/2405.04434) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [TPA](https://arxiv.org/abs/2501.06425)

<a name="route-21"></a>

### 21　分数、注意力图、输出可以分别被调节

**MHA → Talking-Heads（2020）∥ Differential Transformer（2024）∥ Forgetting Transformer / FoX（2025）∥ Gated Softmax Attention（2025）**

Talking-Heads 在线性投影中混合不同头的 logits 或归一化后的权重。Differential Attention 用两张 softmax 图的带系数差来读 V，允许某些贡献相消。FoX 用输入相关的遗忘门沿时间衰减未归一化的注意力权重。Qiu 等系统比较门的位置，其中一个有效配置是在每头缩放点积输出后施加依赖查询的 sigmoid 门。这与 GDN 对**历史状态**施门处在不同的计算位置。[Talking-Heads](https://arxiv.org/abs/2003.02436) · [Differential Transformer](https://arxiv.org/abs/2410.05258) · [FoX](https://arxiv.org/abs/2503.02130) · [Gated Attention](https://arxiv.org/abs/2505.06708)

<a name="route-22"></a>

### 22　位置可以进入输入、相对项、旋转或偏置

**绝对位置 / 正弦编码（Transformer，2017）⇢ 相对位置表示（Shaw，2018）∥ 分桶相对偏置（T5，2019）∥ RoPE（2021）∥ ALiBi（2021）**

绝对表示加到 token 输入。Shaw 等给键、值引入相对距离表示。T5 在打分时给相对距离桶分配标量偏置。RoPE 按位置旋转 Q、K，点积中的位置作用取决于两者位移。ALiBi 按头使用不同斜率给远距离打分加线性惩罚。它们规定“距离怎样影响匹配”，可搭配多种可见范围与头共享方案。[Transformer](https://arxiv.org/abs/1706.03762) · [Shaw](https://arxiv.org/abs/1803.02155) · [T5](https://arxiv.org/abs/1910.10683) · [RoPE](https://arxiv.org/abs/2104.09864) · [ALiBi](https://arxiv.org/abs/2108.12409)

<a name="route-23"></a>

### 23　已有 RoPE 模型怎样扩展上下文

**RoPE → Position Interpolation / PI（2023）⇢ YaRN（2023）∥ LongRoPE（2024）**

PI 将较长序列的位置坐标缩回训练所见范围。YaRN 对不同频率采用不同的缩放策略并调节注意力尺度。LongRoPE 搜索非均匀插值因子，结合逐步扩长等措施。扩展可用的位置范围与减少要计算的位置对是两个独立问题。评测扩窗时还要实际改变证据所在位置、独立线索数量与干扰项，观测能否取回并使用远处信息。[PI](https://arxiv.org/abs/2306.15595) · [YaRN](https://arxiv.org/abs/2309.00071) · [LongRoPE](https://arxiv.org/abs/2402.13753) · [Lost in the Middle](https://arxiv.org/abs/2307.03172)

<a name="route-24"></a>

### 24　当前段以外的记忆从哪里来

**Transformer-XL（2019，复用前段隐状态）→ Compressive Transformer（2019，压缩较旧状态）　｜　局部 attention + 跨段线性记忆 → Infini-attention（2024）**

Transformer-XL 使当前段能读缓存的前段隐状态，配套相对位置机制，并对来自前段的梯度做截断。Compressive Transformer 在短期记忆之外，再为被淘汰的较旧状态保留压缩版本。Infini-attention 在当前段做精确的局部因果注意力，同时从累积的压缩记忆读取较远的内容。三个方案保留过去信息的精度和粒度逐步变化。[Transformer-XL](https://arxiv.org/abs/1901.02860) · [Compressive Transformer](https://arxiv.org/abs/1911.05507) · [Infini-attention](https://arxiv.org/abs/2404.07143)

<a name="route-25"></a>

### 25　外部检索的索引存什么

**跨注意力 + 外部语料块 → RETRO（2021）　｜　注意力 + 近期历史的外部 KV → Memorizing Transformers（2022）**

RETRO 以文本块为单位查外部语料库，再通过分块交叉注意力条件化生成。Memorizing Transformers 以近似最近邻检索扩充注意力可读的历史 K/V。前者可访问当前提示以外的语料，后者让先前见过的表示在局部窗口之外仍可被检索。两者都涉及建索引、候选读取和主模型计算三项开销。[RETRO](https://arxiv.org/abs/2112.04426) · [Memorizing Transformers](https://arxiv.org/abs/2203.08913)

<a name="route-26"></a>

### 26　模型采用关系能把多条研究线接起来

| 已发布的模型 | 采用关系 | 一步解码时保留什么 |
|---|---|---|
| Mistral 7B（2023） | GQA + 滑窗 → 因果解码器 | 分组后的近期 KV。滑窗跨层叠加后可间接传递更远信息。[技术报告](https://arxiv.org/abs/2310.06825) |
| Qwen3-Next-80B-A3B（2025） | 3 层 Gated DeltaNet + 1 层 Gated Attention → 重复的混合层组 | 递推层保留矩阵状态，全注意力层保留按位置的 KV。前馈中的 MoE 路由选择参数专家。[作者模型卡](https://modelscope.cn/models/Qwen/Qwen3-Next-80B-A3B-Instruct) |
| Kimi Linear（2025） | 3 层 KDA + 1 层全局 MLA → 混合层组 | KDA 保存逐通道衰减的矩阵状态，MLA 保存每位置的潜表示。它和 Qwen3-Next 的层比例相似，但两种层的具体机制均有区别。[技术报告](https://arxiv.org/abs/2510.26692) |
| DeepSeek-V3.2-Exp / V3.2（2025） | MLA + lightning indexer → DSA | 索引器检索历史，主注意力读取入选位置。DSA 于 9 月随 Exp 公开，12 月的 V3.2 报告给出更完整说明。[Exp 发布](https://api-docs.deepseek.com/news/news250929) · [V3.2 技术报告](https://arxiv.org/abs/2512.02556) |
| Qwen3.5-27B（2026） | 3 层 Gated DeltaNet + 1 层 Gated Attention → 16 个层组 | 这款 64 层模型在注意力侧混合两种历史表示，模型卡列出 24 个全注意力查询头、4 个 KV 头。[该型号模型卡](https://modelscope.cn/models/Qwen/Qwen3.5-27B) |
| DeepSeek-V4（2026，预览技术报告） | 滑窗 + 压缩稀疏注意力 CSA / 高压缩注意力 HCA → 层间混合 | CSA 压缩后再选条目，HCA 用更高压缩率读压缩历史，近期保留细粒度滑窗。固定压缩率下，压缩历史仍随序列增长。[V4 技术报告](https://arxiv.org/abs/2606.19348) |

<a name="systems"></a>

## 五、精确计算、近似计算与解码服务

<a name="route-27"></a>

### 27　精确全注意力怎样减少显存往返

**分块计算 softmax attention（2021）⇢ FlashAttention（2022）→ FlashAttention-2（2023）→ FlashAttention-3（2024）→ FlashAttention-4（2026）**

给一个查询分块读取 K/V，只需维护运行中的最大分数、指数和、加权值和。合并新块时按新最大值重缩放，最终得到全行 softmax 的结果。FlashAttention 据此把读写安排到 GPU 快速片上存储中，避免将整张注意力矩阵写回显存。FA2 改善并行度与线程间工作分配，FA3 面向 Hopper 做异步流水和低精度运算，FA4 面向 Blackwell 协调矩阵乘、指数计算和访存。全精度算法意义上的“精确”指目标仍是标准注意力，具体精度路径有浮点舍入或量化误差。标准全连接时四代仍计算二次数量的位置对。[分块自注意力](https://arxiv.org/abs/2112.05682) · [FA1](https://arxiv.org/abs/2205.14135) · [FA2](https://arxiv.org/abs/2307.08691) · [FA3](https://arxiv.org/abs/2407.08608) · [FA4](https://arxiv.org/abs/2603.05451)

<a name="route-28"></a>

### 28　跨设备计算与多请求缓存分配

**分块 attention → Ring Attention（2023，跨设备传块）　｜　分页虚拟内存思想 → PagedAttention / vLLM（2023，管理 KV 页）**

Ring Attention 将长序列分给多个设备，沿环传 K/V 块，使每个查询块最终遇到全部可见键，并尽量重叠通信与计算。PagedAttention 为每条请求把逻辑连续的 KV 映射到可不连续的物理块，减少预留和碎片，支持共享块。前者解决单条长序列如何跨设备计算，后者解决多请求服务时如何分配缓存。一个系统可同时采用分页、GQA 和优化的注意力内核。[Ring Attention](https://arxiv.org/abs/2310.01889) · [PagedAttention](https://arxiv.org/abs/2309.06180)

<a name="route-29"></a>

### 29　已经得到的 KV 如何少存一些

**完整 KV 缓存 → H₂O（2023，历史高权重位置 + 近邻）∥ StreamingLLM（2023，起始 sink + 滑窗）∥ SnapKV（2024，按头选提示位置）∥ KIVI（2024，量化）**

H₂O 利用历史注意力统计保留重要 token 与近期 token。StreamingLLM 发现某些开头位置持续吸收注意力，将它们和最近窗口一起保留，适于持续生成。SnapKV 从提示末端的观测窗口估计每头偏好的历史位置，再压缩提示 KV。KIVI 让键按通道量化、值按 token 量化。前三者改变保留的历史集合，量化则改变每个数的表示精度。分页另行改变物理存放方式。[H₂O](https://arxiv.org/abs/2306.14048) · [StreamingLLM](https://arxiv.org/abs/2309.17453) · [SnapKV](https://arxiv.org/abs/2404.14469) · [KIVI](https://arxiv.org/abs/2402.02750)

<a name="route-30"></a>

### 30　已有稠密模型的长提示可以在推理时稀疏化

**稠密预训练模型 → MInference（2024）∥ FlexPrefill（2025）∥ DTS（2026 年 11 月，预印本）**

MInference 识别各头适合的稀疏模式，在 prefill 中动态确定具体索引。FlexPrefill 随输入和注意力头调整模式或预算。DTS 利用局部 Q/K 向量变化挑代表点，先判断哪些矩阵块值得计算，再在入选块上使用原始 Q/K/V。这些推理方法对原稠密模型引入近似。NSA、MoBA 则可在训练阶段就按目标选边规则学习，比较时应注明模型在哪个阶段见过这种稀疏性。[MInference](https://arxiv.org/abs/2407.02490) · [FlexPrefill](https://arxiv.org/abs/2502.20766) · [DTS](https://arxiv.org/abs/2611.25938) · [NSA](https://arxiv.org/abs/2502.11089)

<a name="route-31"></a>

### 31　低精度内核与递推状态压缩

**稠密 attention 内核 ⇢ SageAttention（2024，低精度打分）　｜　Gated DeltaNet 状态 → SPARE（2026 年 11 月，预印本）**

SageAttention 对 Q/K 等乘法进行针对性的低精度处理，改变内核运算精度。SPARE 从校准键估计低维子空间，在子空间中直接读写递推状态，按层和头选择秩并修正写入。后者解决的是即使状态对序列长度固定，矩阵本身仍可能很大、每步仍要搬运许多字节的问题。两类收益要分别记录数值精度、设备、实际状态字节与任务误差。[SageAttention](https://arxiv.org/abs/2410.02367) · [SPARE](https://arxiv.org/abs/2611.07552)

<a name="domains"></a>

## 六、视觉、语音、图和多模态怎样改变 attention

<a name="route-32"></a>

### 32　从观察少数区域到图像位置之间的交互

**RAM 硬注视（2014）⇢ Show, Attend and Tell（2015，软 / 硬视觉对齐）　｜　Non-local Networks（2017）⇢ ViT（2020）→ Swin Transformer（2021）**

RAM 以连续决策选取局部图像观测，图像描述工作让当前要生成的词查询 CNN 区域。Non-local block 直接汇聚不同空间或时空位置的内容。ViT 把图像切成 patch，让 patch token 全局交互。Swin 在层级骨干中交替使用普通窗口和移位窗口，让信息跨窗口传递。当每窗 patch 数固定时，注意力工作量随 patch 总数线性增长。[RAM](https://arxiv.org/abs/1406.6247) · [Show, Attend and Tell](https://arxiv.org/abs/1502.03044) · [Non-local](https://arxiv.org/abs/1711.07971) · [ViT](https://arxiv.org/abs/2010.11929) · [Swin](https://arxiv.org/abs/2103.14030)

<a name="route-33"></a>

### 33　视觉里的通道注意力与空间注意力

**Squeeze-and-Excitation / SE（2017）⇢ CBAM（2018，通道门控 + 空间门控）　｜　ViT → TimeSformer（2021，空间 / 时间分解）**

SE 汇聚空间信息，为每个通道预测乘法权重。CBAM 再根据通道汇聚结果预测空间掩码。TimeSformer 研究视频 patch 之间的成对交互，在 divided space-time 设计中把时间注意力与空间注意力分步执行。通道门控、空间掩码、token 两两赋权都可被称为 attention，判断公式时应先看在哪条轴上生成多少个权重。[SE](https://arxiv.org/abs/1709.01507) · [CBAM](https://arxiv.org/abs/1807.06521) · [TimeSformer](https://arxiv.org/abs/2102.05095)

<a name="route-34"></a>

### 34　检测查询从全图读取走向可变形采样

**Transformer 交叉注意力 → DETR（2020，对象查询）→ Deformable DETR（2020，多尺度稀疏采样）**

DETR 的学习型对象查询从图像特征中读取信息，配合集合预测和二分匹配输出检测结果。Deformable DETR 让查询围绕参考点预测少量采样偏移与权重，并从多尺度特征取值，坐标可通过插值落在网格点之间。这种稀疏性由空间几何和查询共同决定。[DETR](https://arxiv.org/abs/2005.12872) · [Deformable DETR](https://arxiv.org/abs/2010.04159)

<a name="route-35"></a>

### 35　多模态接口怎样安排视觉查询与文本查询

**图文交叉注意力 ⇢ Flamingo（2022，视觉重采样 + 门控交叉注意力）∥ BLIP-2（2023，Q-Former）**

Flamingo 用 Perceiver Resampler 将视觉特征转成定长视觉 token，在语言模型层间插入门控交叉注意力。BLIP-2 的 Q-Former 用一组学习型查询从冻结的图像编码器取信息，并将输出接到冻结语言模型。前者强调语言模型对视觉 token 的重复访问，后者用查询瓶颈学习视觉与语言之间的接口。[Flamingo](https://arxiv.org/abs/2204.14198) · [BLIP-2](https://arxiv.org/abs/2301.12597)

<a name="route-36"></a>

### 36　扩散模型的条件注入与去噪骨干

**文本交叉注意力 → Latent Diffusion（2021，潜空间 U-Net）　｜　ViT → DiT（2022，Transformer 去噪骨干）⇢ MMDiT（2024，图文联合注意力）**

Latent Diffusion 把文本条件作为 K/V 注入潜空间去噪 U-Net。原始 DiT 讨论交叉注意力和多种条件注入方式，其主力类别条件模型使用 adaLN-Zero。MMDiT 给图像与文本分别设置参数投影，再让两种模态在联合注意力中交互。因此“用 Transformer 去噪”“用 cross-attention 注入文本”“用联合注意力更新图文”分别指骨干、接口和信息流。[Latent Diffusion](https://arxiv.org/abs/2112.10752) · [DiT](https://arxiv.org/abs/2212.09748) · [MMDiT](https://arxiv.org/abs/2403.03206)

<a name="route-37"></a>

### 37　图上打分受邻接关系和查询节点约束

**Graph Attention Networks / GAT（2017）→ GATv2（2021）**

GAT 只在给定图的邻居集合中计算权重。原始加性参数化存在“静态注意力”的限制，对给定候选邻居的相对排序受查询节点的调节能力有限。GATv2 改变线性变换与非线性的顺序，使邻居排序可以真正依赖查询节点。若每条图边只打一次分，固定头维的打分成本随边数增长。[GAT](https://arxiv.org/abs/1710.10903) · [GATv2](https://arxiv.org/abs/2105.14491)

<a name="route-38"></a>

### 38　语音的在线对齐与长短程建模

**软对齐 ⇢ Monotonic Attention（2017）→ MoChA（2017）　｜　多头自注意力 + 局部卷积 → Conformer（2020）**

在线语音识别需要边接收音频边输出。单调注意力按次序推进可读边界，MoChA 在选定边界附近对小块做软注意力，兼顾流式读取与局部对齐弹性。Conformer 的问题不同，它用自注意力建模长距离关系，用卷积提取局部声学模式。具体部署的前瞻量取决于遮罩和分块设置。[单调注意力](https://arxiv.org/abs/1704.00784) · [MoChA](https://arxiv.org/abs/1712.05382) · [Conformer](https://arxiv.org/abs/2005.08100)

<a name="route-39"></a>

### 39　注意力也可以沿模型深度读取

**残差累加 ⇢ Attention Residuals / AttnRes（2026）→ Block AttnRes（2026）**

AttnRes 让一个 token 在当前层对先前各层的表示做 softmax 加权，选择应当保留哪些深度的特征。Block AttnRes 先按层分块，再对块级表示做注意力以控制存储与通信。该论文将它接入 Kimi Linear，所以同一模型可以同时沿序列位置、递推记忆和网络深度三种维度读取信息。[Attention Residuals](https://arxiv.org/abs/2603.15031)

<a name="cost"></a>

## 七、把相同的“高效”换成可以核对的量

设 n 为可见序列长度，w 为固定窗口宽度，k 为选中位置数，r 为核特征数，$d_v$ 为 value 维度。表中比较**单层的序列混合**，省略固定的头数、模型宽度和投影等项。prefill 指一次处理整段提示，decode 指缓存已有前缀后生成一个新 token。前后向激活、推理持久缓存、每步读取字节量是三种不同的量。

| 机制 | 整段训练前向 / prefill | 单步 decode 的历史读取或更新 | 每层必须保留的历史 |
|---|---|---|---|
| 稠密全注意力，包括标准 FlashAttention | $O(n^2)$ 个位置对。FlashAttention 避免将整张分数矩阵写回显存 | $O(n)$ | $O(n)$ 项 KV。[FA1](https://arxiv.org/abs/2205.14135) |
| 全局 MQA / GQA / MLA | 固定头数时仍为 $O(n^2)$ | $O(n)$，可显著降低读取字节的常数 | $O(n)$，每项更窄或共享程度更高。[GQA](https://arxiv.org/abs/2305.13245) · [MLA](https://arxiv.org/abs/2405.04434) |
| 纯因果滑窗 | $O(nw)$ | $O(w)$ | $O(w)$。若另设可回查的全局历史，需要另计。[Mistral 7B](https://arxiv.org/abs/2310.06825) |
| 索引选取 top-k 的稀疏注意力 | 主读出 $O(nk)$，另加构建与查询索引、打分、选择的成本 | 主读出 $O(k)$，另加选候选的成本 | 要回查任意位置时，一般仍需 $O(n)$ KV 或等价的外部存储。[DSA](https://arxiv.org/abs/2512.02556) |
| 因果核化线性注意力 | 给定特征后 $O(nr d_v)$ | $O(r d_v)$ | 每头 $O(r d_v+r)$。固定特征维度时与 n 无关。[Linear Transformer](https://arxiv.org/abs/2006.16236) |
| DeltaNet / GDN / KDA 的纯递推层 | 固定宽度与分块参数时随 n 线性 | 每步更新固定维矩阵 | 每头约 $d_k d_v$ 个状态数，加具体实现的短卷积缓存等。[DeltaNet](https://arxiv.org/abs/2406.06484) · [KDA](https://arxiv.org/abs/2510.26692) |
| 双侧对数线性注意力 | 固定宽度和块长时 $O(n\log n)$ | $O(\log n)$ | $O(\log n)$ 份状态。[Bilateral Log-Linear](https://arxiv.org/abs/2611.18974) |
| 固定比例的全局层 + 递推层 | 全局部分贡献二次项 | 全局层仍按位置读，递推层更新固定状态 | 随 n 增长的 KV + 每个递推层的固定状态。[Kimi Linear](https://arxiv.org/abs/2510.26692) |

**用一个数字检验“压缓存”的含义。** 若一层有 32 个查询头，MHA 也有 32 个 KV 头，把该层改成 8 个 KV 头的 GQA，在相同头维、序列长度、精度下，K/V 元素数变成原来的 **1/4**。若改用窗口 4096，当 n 从 8192 增至 16384，纯滑窗层长期保留的位置数仍至多为 4096。若改成纯 DeltaNet，保留的是一张可修改的关联矩阵。三种情况下要找第一个 token 的 value，分别可以直接对该位置打分、只能通过跨层已传播的信息间接获得、或依赖该关联能否从压缩状态成功读出。[GQA](https://arxiv.org/abs/2305.13245) · [Mistral](https://arxiv.org/abs/2310.06825) · [快权重关联记忆](https://arxiv.org/abs/2102.11174)
