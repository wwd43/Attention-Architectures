# Attention 发展史 · 从可学习对齐到长上下文记忆

[专题首页](README.md) · **发展史** · [架构谱系](lineages.md) · [2026 年主会](venues-2026.md) · [论文索引](papers.md)

**2013—2026 年 11 月 20 日 · 46 篇原始论文与技术报告 · 中文研究综述**

这段历史有一个往返。2014 年的机器翻译摆脱了“整句只能存进一个向量”的限制，让解码器在每一步重新访问源句。十多年后，长上下文模型又开始压缩历史，因为逐个保存、反复读取数十万乃至上百万个位置越来越贵。两代工作的共同目标是让模型在需要某条信息的时刻还能取到它。后来的方案多了三个工具：可以学习怎样写记忆，可以只取回少量原始条目，也可以在部分层保留全局访问。[Bahdanau 等，图 2](https://arxiv.org/pdf/1409.0473#page=5) · [Based](https://arxiv.org/abs/2402.18668) · [Kimi Linear](https://arxiv.org/abs/2510.26692)

选篇以现代神经网络中的序列 attention 为中心，覆盖提出新机制的原始论文、能区分机制的诊断实验，以及展示规模化代价的系统工作。视觉部分选择图像描述与 ViT 两个改变研究方向的节点。最新条目采用截至上述日期可获得的预印本。下文年份按首次公开年份，逐篇链接锁定实际核读版本。实测数字均为原作者结果。

## 研究路线怎样分化，又在哪里汇合

![2017 至 2026 年的代表性方法，按首次公开年份排列](figures/timeline.svg)

| 阶段 | 当时的具体瓶颈 | 改变研究方向的做法 |
|---|---|---|
| 2013–2016，可学习对齐 | 笔画和字符、译词和源词长度不一致，训练数据通常没有逐步对应标注 | 对位置加权、端到端学习对齐，再将查询从跨序列扩展到同一序列内部。代表为 Graves、Bahdanau、Luong、Cheng |
| 2017–2020，成为通用架构 | 循环状态串行传递，远处两个词交互要经过许多步 | Transformer 让每个允许的位置对直接交互。BERT、GPT-3、ViT 分别改变可见性、任务接口和输入 token 的定义 |
| 2018–2021，降低位置对成本 | 稠密全局访问产生二次数量的位置对 | Sparse Transformer、Longformer、Big Bird 改连接图，Reformer 按内容找候选，Linformer 先压缩位置，Efficient Attention、Linear Transformer、Performer 重写相似度或它的计算 |
| 2019–2026，降低真实设备成本 | 训练要存中间量，解码要反复搬 KV，矩阵乘、指数函数和带宽的增长不同步 | MQA/GQA 共享 KV，MLA 压缩每位置表示，FlashAttention 1–4 优化内核。三者可与稠密全局访问兼容 |
| 2021–2026，让压缩记忆可控 | 历史进入一个固定大小的状态后，不同关联会干扰，重复写同一 key 也会叠加 | 快权重和 DeltaNet 定向纠错，RetNet/GLA 管理遗忘，Gated DeltaNet/KDA 组合两者，MoM、CyFA、GSA2 则改变记忆的组织方式 |
| 2025–2026，组合与实测 | 语言建模、精确检索、长生成和部署吞吐要求不同 | NSA/MoBA/DSA 选块或选位置，Kimi Linear/Linear-MoE 在层间混合，DeepSeek-V4 混合不同压缩率，RecSA 把候选检索组织成树，SPARE 再压缩递推状态 |

### 1. 对齐、交叉注意力、自注意力的联系

把 query 想成“此刻需要什么”，key 是每个可读位置用来匹配的表示，value 是匹配后取回的内容。翻译目标词用解码器状态提出查询，源句提供 key 和 value。Cheng 等把问题转回到句子内部，让当前词读取同一句话较早的词。Transformer 进一步把这项操作放在每一层，训练时各位置可同时形成 query。因果掩码决定能否看到未来，位置表示决定模型怎样辨别顺序，多头决定能否在不同子空间建立多种关系。这三项设计各有作用。[Bahdanau 等](https://arxiv.org/abs/1409.0473) · [Cheng 等](https://arxiv.org/abs/1601.06733) · [Transformer 第 3 节](https://arxiv.org/pdf/1706.03762#page=3)

### 2. 高效 attention 究竟省掉哪种成本

令 $n$ 为上下文长度，$w$ 为窗口宽度，$r$ 为特征数或投影后的位置数，$d_v$ 为 value 维度。下表只讨论序列混合部分，固定头数与通道宽度。训练和 prefill 一次处理许多位置，decode 在已有前缀上新增一个位置。

| 方法 | 一次查询实际读取什么 | 整段工作量对长度的关系 | 解码时历史怎样保存 |
|---|---|---|---|
| 稠密 softmax + FlashAttention | 所有可见位置，分块做精确归一化 | 二次，避免显式写回整张分数矩阵 | 每位置 KV，随 $n$ 增长 |
| MQA / GQA / 全局 MLA | 仍可读每个位置，多个头共享或以 latent 表示 KV | 全局成对打分仍为二次 | 每位置更少字节，总量仍随 $n$ 增长 |
| 纯滑窗、分块检索 | 窗口内 token，或被检索到的历史块 | 纯窗口约 $O(nw)$。分块检索还要加路由成本 | 纯窗口仅需最近 $w$ 项。允许回查任意历史块通常还需保留外部或设备内历史 |
| Linformer | 沿序列投影后的 $r$ 个混合位置 | 固定 $r$ 时约 $O(nr)$ | 原始方案主要面向整段编码，因果化涉及未来信息隔离 |
| 核化的因果线性 attention | 一个矩阵状态与归一化统计量 | 特征已给定时约 $O(nr d_v)$ | 每头约 $r d_v+r$ 个数，对 $n$ 固定 |
| 固定比例混合全局与递推层 | 在各自的层读取逐位置 KV 或递推状态 | 只要全局层比例为正且固定，长序列全模型仍含二次项 | 全局层继续按位置增长，递推层保持固定大小 |

稀疏比例本身也不能给出复杂度。如果始终读取历史的 10%，读取量仍随 $n$ 增长。如果固定读 16 块，却要给全部历史块打分，主 attention 的预算固定，筛选候选的成本仍在增加。RecSA 把候选组成树正是为了降低后一项成本。[MoBA](https://arxiv.org/abs/2502.13189) · [NSA](https://arxiv.org/abs/2502.11089) · [RecSA 第 3 节](https://arxiv.org/pdf/2611.07232v1#page=3)

### 3. 从“过去看得见”到“旧事实能修改”

稠密 attention 按照 $e^{q_t^\top k_j/\sqrt d}$ 在历史位置之间分配权重。每个 query 都可以重新决定应该读哪一个旧位置。若选用可分解的非负相似度 $\phi(q)^\top\phi(k)$，则标准化的因果读出可写为

$$
S_t=S_{t-1}+v_t\phi(k_t)^\top,\quad z_t=z_{t-1}+\phi(k_t),\qquad
o_t=\frac{S_t\phi(q_t)}{z_t^\top\phi(q_t)}.
$$

这里用列向量，假设分母非零。公式给出了选定核下的精确重排。ELU+1 直接定义一个不同的核，Performer 以随机特征近似 softmax 的指数核。后来的 RetNet、GLA、DeltaNet 有各自的输出归一化与门控，不能把这个分母套用于所有递推模型。[Linear Transformer](https://arxiv.org/abs/2006.16236) · [Performer](https://arxiv.org/abs/2009.14794)

为什么单靠相加不够？暂时省略归一化，写入两条单位 key 的关联，得到 $S=v_a k_a^\top+v_b k_b^\top$。查询 $k_a$ 得 $S k_a=v_a+(k_b^\top k_a)v_b$。第二项准确指出干扰从哪里来。若订单 A 原来寄杭州，现在改寄苏州，重复使用同一个 key 会把两次写入叠在一起。delta 更新将旧读数纳入修正：

$$
S'=S+\beta(v-Sk)k^\top.
$$

当 $\|k\|=1$ 时，新读数为 $S'k=(1-\beta)Sk+\beta v$。$\beta=1$ 可在该方向完全改写。对另一个地址 $u$，新写入带来的变化为 $\beta(v-Sk)(k^\top u)$，所以相关地址仍可能受到波及。GLA 学习哪些分量应衰减，Gated DeltaNet 在衰减之外修正指定方向，MoM 分开保存不同内容，局部或全局 attention 层则提供读取原始位置的机会。这些机制响应的是不同的误差来源。[Fast Weight Programmers](https://arxiv.org/abs/2102.11174) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [MoM](https://arxiv.org/abs/2502.13685)

### 4. 哪些实验能判断一种新方案解决了什么

- **对齐与语言建模。** 按句长看翻译质量，按位置看 LM loss。对长文本报平均困惑度时，大量可以用近邻预测的 token 会稀释少量远距离错误。[RNNsearch 图 2](https://arxiv.org/pdf/1409.0473#page=5) · [MoBA 第 3 节](https://arxiv.org/pdf/2502.13189#page=7)
- **使用上下文。** 保持问题和答案不动，只移动证据位置，或增加干扰文档。再改变独立 key 的数量、是否重复覆盖同一 key、是否需要顺序推理。单针查找、多关联召回、真实问答所要求的记忆不同。[Lost in the Middle](https://arxiv.org/abs/2307.03172) · [Based](https://arxiv.org/abs/2402.18668) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464)
- **设备成本。** 区分训练前反向、长提示 prefill、已有前缀上的 decode。固定芯片、精度、batch、输入长度和输出长度，再比较内核或端到端。权重、激活、KV 缓存和递推状态属于不同的显存项。[FlashAttention 图 2](https://arxiv.org/pdf/2205.14135#page=6) · [SPARE 表 1](https://arxiv.org/pdf/2611.07552v1#page=6)
- **归因。** 混合模型保留哪些全局层、是否增大状态、每 token 激活多少专家、总训练 tokens 和数据是否相同，都可能影响结论。Kimi Linear 给出层比例消融，Linear-MoE 同时训练纯线性和混合配置，SPARE 则在相同状态字节下比较不同压缩方法。[Kimi Linear 表 1](https://arxiv.org/pdf/2510.26692#page=8) · [Linear-MoE](https://arxiv.org/abs/2503.05447) · [SPARE](https://arxiv.org/abs/2611.07552v1)

### 5. 三组容易被平均分掩盖的实验结果

| 同一篇论文里的对照 | 结果 | 可以作出的判断 |
|---|---|---|
| Based，约 1.3B 参数、同一批 50B 训练 tokens，比较 Transformer++、Based、Mamba | 三者在 Pile 的整体困惑度分别为 6.28、6.30、6.28，同表的 FDA 信息抽取准确率分别为 80.47、30.40、18.51 | 总体损失几乎相同时，精确找回文内字段的能力仍可相差数十个百分点。Based 相对 Mamba 改善了召回，与稠密基线之间仍有距离。[表 1](https://arxiv.org/pdf/2402.18668v2#page=8) |
| Kimi Linear，MLA、混合 GDN 和混合 KDA 使用相同的 1.4T-token 预训练配方 | 短上下文 MMLU-Pro 依次为 47.2、47.9、51.0，EvalPlus 则为 59.5、63.1、60.2 | 三个模型的排序随任务改变。把“整体更强”拆到同一训练预算和单项指标，才能判断更细的门控具体带来什么。[表 3](https://arxiv.org/pdf/2510.26692v2#page=11) |
| RecSA，在 1M 上下文和同一套 RULER 评测里比较不同子任务 | 该模型多 query 检索 MQ 为 90.6，变量跟踪 VT 为 95.0，多 key 的 MK3 为 6.2。同一长度每项评测 16 个样本 | 平均分 60.5 包含很强也很弱的能力。单个小样本子任务的分数粒度很粗，百万长度结果要同时看题型、对照和样本数。[表 1 与实验设置](https://arxiv.org/pdf/2611.07232v1#page=7) · [表 2](https://arxiv.org/pdf/2611.07232v1#page=8) |

### 6. 从理论到实现的四份延伸材料

| 材料 | 最值得对照的内容 |
|---|---|
| 苏剑林 2020 年博客 | 将线性化写成可分解的归一化加权和，比较 ELU+1、分开 softmax、作者提出的 $1+\cos(q,k)$，也讨论因果前缀和及训练显存。[原文](https://spaces.ac.cn/archives/7546) |
| lucidrains 的 Linear Attention Transformer | 同一层按头划分局部逐位置访问与全局线性汇总。非因果版本在特征轴归一化 Q、在序列轴归一化 K。因果版本的分桶会让全局头看不到当前桶内的近邻，配合局部头有明确理由。[实现](https://github.com/lucidrains/linear-attention-transformer/blob/master/linear_attention_transformer/linear_attention_transformer.py) |
| Flash Linear Attention（FLA） | 同一记忆规则可有训练用的 chunk 内核与生成用的 recurrent 内核。这里能追踪 GLA、DeltaNet、GDN、KDA 等的数学改动如何变成设备上的可用组件。[项目](https://github.com/fla-org/flash-linear-attention) |
| Linear-MoE | 仓库接入 FLA 算子与 Megatron-Core，把序列层、前馈专家、混合比例和分布式训练一起比较。前馈 MoE 选择参数专家，MoM 选择记忆状态，MoBA 选择历史块，三种路由有不同对象。[项目](https://github.com/OpenSparseLLMs/Linear-MoE) |

## 逐篇阅读笔记

同一研究线内部按机制或首发时间排列。Schlag 等在第 2 节追溯了 1991–1993 年的快速权重程序。用外积写、用向量读的关联记忆早于本综述从 2013 年讲起的可微对齐路线，二者后来在线性自注意力中相遇。[历史出处与形式对应](https://arxiv.org/pdf/2102.11174v3#page=2)

每篇保留设计动机、核心机制、实验或定理的证据，以及解读结果时应保留的条件。链接中的页码是该版本 PDF 从首页起算的页序。

### 一　从可学习对齐到自注意力（2013–2017）

<a name="note-01"></a>

#### 01　2013 · Generating Sequences With Recurrent Neural Networks

Graves。手写合成给出的早期问题是一串字符怎样对应到长得多的笔尖轨迹。LSTM 每步预测几个高斯窗口的中心、宽度和幅度，对输入字符加权，再预测下一笔的位置和是否抬笔。窗口中心按正增量向前移动，网络可以在一个字符上多写几笔，字符与笔画之间无需人工标注边界。

第 5 节把给定文本的合成和无条件笔迹预测分开，给出了 IAM 在线笔迹上的生成样例、对齐窗口与验证损失。它展示了可微的位置选择，也说明早期机制依赖任务结构。向前移动适合书写，语言翻译里的重排则要求更自由的访问。 [论文及版本](https://arxiv.org/abs/1308.0850v5) · [原文第 26 页](https://arxiv.org/pdf/1308.0850v5#page=26)

<a name="note-02"></a>

#### 02　2014 · Neural Machine Translation by Jointly Learning to Align and Translate

Bahdanau、Cho、Bengio。传统编码器把整句压成最后一个向量。RNNsearch 保留双向 RNN 的每个源词表示，用上一步解码状态和各源位置计算加性分数，归一化后得到这一步独有的上下文。翻译损失同时训练编码、对齐和生成，训练数据只需平行句对。

图 2 按源句长度画 BLEU，比一张平均分表更能验证瓶颈假说。表 1 全测试集上，训练长度上限同为 50 时，RNNenc-50 为 17.82，RNNsearch-50 为 26.75。论文与 Moses 接近的说法尤其依赖是否只看无未知词子集。对齐热图还能看见语序重排，解码过程依然逐词进行。 [论文及版本](https://arxiv.org/abs/1409.0473v7) · [原文第 5 页](https://arxiv.org/pdf/1409.0473v7#page=5)

<a name="note-03"></a>

#### 03　2015 · Show, Attend and Tell

Xu 等。用 CNN 的二维特征网格作为可读位置，由生成图注的 LSTM 决定此刻该看哪里。软注意力求加权期望，可直接反向传播。硬注意力从位置分布采样，以变分下界和带基线的随机梯度估计训练。两种训练方法对应不同的读操作。

作者在 Flickr8k、Flickr30k、MS COCO 上比较 BLEU、METEOR，并检查生成名词时关注的区域。软版本还有鼓励整句覆盖图像不同位置的正则项。图像区域与单词间的对应可以只用图文配对学出，但热图和图注指标均受 CNN 空间分辨率及语言解码器影响。 [论文及版本](https://arxiv.org/abs/1502.03044v3) · [原文第 4 页](https://arxiv.org/pdf/1502.03044v3#page=4)

<a name="note-04"></a>

#### 04　2015 · Effective Approaches to Attention-based Neural Machine Translation

Luong、Pham、Manning。把可分开选择的部件分别做了对照。全局模型为所有源词打分，local-m 设单调中心，local-p 用解码状态预测中心，在窗口内结合内容分数与高斯距离。input-feeding 把上一步融合上下文的表示传给下一步，使后续对齐能利用过去的选择。

英德和德英翻译实验比较 dot、general 和 concat，以及注意力范围和 input-feeding。在其英德配置中，加入局部注意力等设计相对已有 dropout 的无注意力系统累计提高约 5 BLEU。论文同时报告对齐误差和翻译质量，两种排名并不总是一致。 [论文及版本](https://arxiv.org/abs/1508.04025v5) · [原文第 4 页](https://arxiv.org/pdf/1508.04025v5#page=4)

<a name="note-05"></a>

#### 05　2016 · Long Short-Term Memory-Networks for Machine Reading

Cheng、Dong、Lapata。LSTMN 保留此前各步的 hidden tape 和 memory tape。当前输入与历史隐藏状态产生分布，据此重组此前隐藏状态和记忆单元，再执行门控更新。由此，同一句话中的词可以直接建立内容关系，查询不再必须来自另一条序列。

论文分别评估语言建模、情感和自然语言推断，还比较跨句信息的浅融合与深融合。表 1 单层 Penn Treebank 实验，LSTM 困惑度 115，LSTMN 为 108。模型仍按时间步推进。这项工作提供了 Transformer 以前序列内注意力的明确例子。 [论文及版本](https://arxiv.org/abs/1601.06733v7) · [原文第 4 页](https://arxiv.org/pdf/1601.06733v7#page=4)

<a name="note-06"></a>

#### 06　2017 · Attention Is All You Need

Vaswani 等。多头缩放点积把同一 token 投影为不同的 query、key、value。缩放抑制维度增大引起的 logit 方差，多个头可在不同子空间建立关系。编码器双向自注意力、解码器因果自注意力和编码器到解码器的交叉注意力共同构成原模型，并与位置编码、残差和逐位置前馈网络配合。

表 1 将每层算量、顺序操作数、最远位置间路径长度分开。全注意力允许一层连通两个位置，也付出二次位置对开销。表 2 的 big 模型在 WMT14 英德为 28.4 BLEU、英法为 41.8。表 3 还显示头数增多有收益上限。训练位置可以并行，因果生成的新 token 仍逐步产生。 [论文及版本](https://arxiv.org/abs/1706.03762v7) · [原文第 6 页](https://arxiv.org/pdf/1706.03762v7#page=6)

### 二　同一算子怎样适应语言理解、生成、视觉与位置（2018–2023）

<a name="note-07"></a>

#### 07　2018 · BERT

Devlin 等。双向编码器让同一层表示同时利用左右上下文。MLM 从约 15% 的位置选训练目标，再按 80/10/10 替换为遮罩、随机词或原词。原版还训练下一句预测。句对拼接后可在编码器内双向交互，各任务通过少量输出层微调。

作者用相同预训练数据和微调流程比较双向、从左到右、去掉 NSP 等条件。表 5 中左到右版本在 SQuAD 尤其吃亏，顶层再加双向 LSTM 也只补回一部分。该实验支持逐层双向上下文对理解任务的价值，预训练任务、数据和规模共同影响最终成绩。 [论文及版本](https://arxiv.org/abs/1810.04805v2) · [原文第 8 页](https://arxiv.org/pdf/1810.04805v2#page=8)

<a name="note-08"></a>

#### 08　2020 · Language Models are Few-Shot Learners（GPT-3）

Brown 等。因果语言模型把示例、问题和待续写答案拼成一个前缀，在测试时只做前向计算，参数固定。论文沿模型规模和提示示例数两轴比较，最大模型 175B，窗口 2,048。架构细节值得保留，正文说明在层间交替使用稠密与局部带状稀疏注意力。

零样本、单样本、少样本曲线表明，许多任务上大模型能从当前上下文提取临时规律，也存在明显弱项。第 4 节及附录专门排查预训练与测试集重叠。这里确立的是上下文作为任务接口的价值，训练语料、模型规模和提示格式都随之成为解释实验的条件。 [论文及版本](https://arxiv.org/abs/2005.14165v4) · [原文第 8 页](https://arxiv.org/pdf/2005.14165v4#page=8)

<a name="note-09"></a>

#### 09　2020 · An Image is Worth 16x16 Words（ViT）

Dosovitskiy 等。图像切为固定大小的 patch，各 patch 展平后线性投影，加位置表示和分类 token，送进 Transformer encoder。如此定义 token 后，底层就可以连接相距很远的图像区域。缩小 patch 会增加 token 数，直接增加注意力成本。

图 3、4 在 ImageNet、ImageNet-21k 与更大数据条件下比较 CNN 和 ViT。较少数据时卷积的局部归纳偏置占优，大规模预训练后 ViT 的迁移表现显著改善。附录的 attention distance 还显示不同头的作用范围不同。结论依赖数据规模和预训练设置。 [论文及版本](https://arxiv.org/abs/2010.11929v2) · [原文第 7 页](https://arxiv.org/pdf/2010.11929v2#page=7)

<a name="note-10"></a>

#### 10　2019 · Transformer-XL

Dai 等。训练时缓存前一段各层的隐藏表示，当前段可注意到它们。对跨段缓存停止梯度，让前向依赖跨越训练片段，又能限制反向传播长度。若每段从同一套绝对位置重新编号，缓存会产生位置歧义，论文由此推导兼容状态复用的相对位置打分。

WikiText-103 的表 6 等消融联合考察跨段机制与位置项，附录还用相对有效上下文长度比较哪些预测真正受益。评测加速很大一部分来自复用历史、少重复计算。缓存中仍保存多个可单独访问的历史位置，保留多少位置仍有存储代价。 [论文及版本](https://arxiv.org/abs/1901.02860v3) · [原文第 4 页](https://arxiv.org/pdf/1901.02860v3#page=4)

<a name="note-11"></a>

#### 11　2021 · RoFormer / Rotary Position Embedding

Su 等。把 query 和 key 的相邻维度成对旋转。位于 m、n 的两向量内积中，旋转项合成相对角度 n−m。由此内容打分可以利用相对距离，同一绝对位置编码也能在逐 token 解码时独立计算。旋转保持向量范数。

论文给出旋转矩阵推导、距离衰减分析，以及语言模型、文本分类与在线性 attention 中使用 RoPE 的实验。不同频率分量叠加产生的距离趋势并不要求每一对 token 的注意力权重单调下降。测试长度远超训练长度时的检索表现仍须实测。 [论文及版本](https://arxiv.org/abs/2104.09864v5) · [原文第 5 页](https://arxiv.org/pdf/2104.09864v5#page=5)

<a name="note-12"></a>

#### 12　2023 · Lost in the Middle

Liu 等。固定问题和相关文档，只改变证据在多文档上下文的位置，另用合成 key–value 查找排除部分语言理解因素。改变文档数和移动证据是两项独立操作，因而能区分上下文变长与证据位置造成的变化。

多个模型在首尾证据上的得分明显高于中间位置。第 4 节还比较编码器–解码器、训练内外长度和提前给出问题。Flan-UL2 在训练窗口内更平坦，超出后也出现中部退化。有些模型能做满合成查找，因此 U 形曲线不能概括所有模型和任务。 [论文及版本](https://arxiv.org/abs/2307.03172v3) · [原文第 4 页](https://arxiv.org/pdf/2307.03172v3#page=4)

### 三　长上下文的第一组选择：哪些位置需要相遇（2019–2020）

<a name="note-13"></a>

#### 13　2019 · Generating Long Sequences with Sparse Transformers

Child 等。把每个位置可见的索引集按结构分解。典型二维模式用局部边连接近邻，用跨步边或固定块内的代表位置连接远端。步幅取约 √n 时，每个位置只读约 √n 个位置，多层传播仍可连通长距离，注意力算量约为 O(n√n)。

论文在图像、字节文本和音频上试验，固定模式和跨步模式的优劣随数据几何而变。作者还用块稀疏内核和反向重算使方案能实际运行。这里获得的是多步可达性，远处某个词能否在需要时被直接读到取决于选边方式。 [论文及版本](https://arxiv.org/abs/1904.10509v1) · [原文第 4 页](https://arxiv.org/pdf/1904.10509v1#page=4)

<a name="note-14"></a>

#### 14　2020 · Reformer

Kitaev、Kaiser、Levskaya。把相似的 query/key 哈希到同一桶，排序分块后只在候选内打分。多轮哈希增加碰到真近邻的概率，同时增加计算。另一项独立设计用可逆残差在反向时恢复激活，并将前馈层分块以控制峰值显存。

论文通过复制序列改变哈希轮数，又分别消融可逆层及共享 Q/K。常引的 O(n log n) 反映固定轮数、桶规模等设定下的排序和局部计算。哈希漏掉的配对无法参与这一轮注意力，训练省激活与检索近似应分别评价。 [论文及版本](https://arxiv.org/abs/2001.04451v2) · [原文第 4 页](https://arxiv.org/pdf/2001.04451v2#page=4)

<a name="note-15"></a>

#### 15　2020 · Longformer

Beltagy、Peters、Cohan。绝大多数 token 看固定滑窗，少量任务指定的全局 token 可读、也可被整段读取。只要窗口宽度及全局 token 数固定，边数对序列长度线性。文档分类给分类 token 全局权限，问答可以把问题词设为全局，从而为远处证据提供短路。

论文分别研究字符级语言建模、长文编码器和编码器–解码器 LED。WikiHop 等任务的消融表明，全局访问位置和局部预训练都有影响。局部边负责组装语境，全局节点承担信息汇集，给哪些位置这种权限构成显式任务假设。 [论文及版本](https://arxiv.org/abs/2004.05150v2) · [原文第 4 页](https://arxiv.org/pdf/2004.05150v2#page=4)

<a name="note-16"></a>

#### 16　2020 · Big Bird

Zaheer 等。把局部窗口、随机长程边和少量全局节点合并，块化后可以在加速器上执行。理论部分证明，包含特定全局连接的稀疏图在相应条件下具有通用逼近能力，并给出图灵完备性结果。随机边提供跨区连通，全局节点缩短传播距离。

论文同时给出条件性反例，一类全注意力容易实现的远向量任务可能要求近线性边数的稀疏网络使用更多层。问答、摘要和基因组建模实验说明长输入有实际价值。通用性属于函数类和存在性结论，不能单独推出有限深度下的同等性能。 [论文及版本](https://arxiv.org/abs/2007.14062v2) · [原文第 5 页](https://arxiv.org/pdf/2007.14062v2#page=5)

<a name="note-17"></a>

#### 17　2020 · Linformer

Wang 等。沿序列轴用学习投影 E、F 将 n 个 K/V 压成 r 个位置，每个 query 在这些表示上计算 softmax。池化后读的是少量混合位置，计算约 O(nr)。论文以已训练模型注意力谱的集中和对给定 value 方向的近似界提供动机。

作者比较投影维度，以及跨头、跨层共享投影的设置。固定 r 时成本随 n 线性，近似质量仍依赖任务和输入。原始整段投影若直接用于因果生成，会混入当前时刻之后的信息，必须额外处理因果结构。 [论文及版本](https://arxiv.org/abs/2006.04768v3) · [原文第 4 页](https://arxiv.org/pdf/2006.04768v3#page=4)

### 四　从核分解到可写的关联记忆（2018–2021）

<a name="note-18"></a>

#### 18　2018 · Efficient Attention

Shen 等。对于仅做常数缩放的点积注意力，矩阵结合律允许先算 KᵀV，再左乘 Q，能精确重排。另一版本对 Q 的特征维、K 的位置维分别做 softmax，每个 key 通道聚成一个全局模板，再由每个 query 混合这些模板。后一归一化改变了权重函数。

论文用 MS-COCO 的目标检测、实例分割等实验，对照 non-local 模块及归一化方法。空间分辨率升高时，显式像素对尤其昂贵，通道模板可复用。实验效果相近与算子严格等价是两个可独立检验的命题。 [论文及版本](https://arxiv.org/abs/1812.01243v10) · [原文第 4 页](https://arxiv.org/pdf/1812.01243v10#page=4)

<a name="note-19"></a>

#### 19　2020 · Transformers are RNNs

Katharopoulos 等。用非负特征内积定义相似度，论文采用 ELU(x)+1。归一化加权和可写成一个分子矩阵和一个分母向量的读出，因果掩码只需把全局和改成前缀和。因此单层拥有并行计算形式和只携带固定状态的递推解码形式。

作者也推导了因果反向传播的累积算法，并在复制、逐像素生成和语音识别上验证。早期的数百倍乃至更高生成加速来自特定图像任务、实现和批量。这里最可迁移的结论是对长度的复杂度及充分统计量，替换核后的语言建模质量仍须验证。 [论文及版本](https://arxiv.org/abs/2006.16236v3) · [原文第 4 页](https://arxiv.org/pdf/2006.16236v3#page=4)

<a name="note-20"></a>

#### 20　2020 · Rethinking Attention with Performers

Choromanski 等。FAVOR+ 用正的正交随机特征估计指数点积核。正性帮助稳定分母，正交化降低估计方差。随机特征数控制每个头存多少统计量及近似精度。与直接选用 ELU 核相比，目标明确为逼近 softmax 所用的核。

论文推导无偏或近无偏核估计和集中结果，图 4 直接比较正交、独立和三角特征的误差，再给出序列任务结果。分子和分母都含估计误差，核估计的无偏性不能直接传给归一化后的比值。以固定特征数处理更苛刻的检索任务仍有误差预算。 [论文及版本](https://arxiv.org/abs/2009.14794v4) · [原文第 7 页](https://arxiv.org/pdf/2009.14794v4#page=7)

<a name="note-21"></a>

#### 21　2021 · Linear Transformers Are Secretly Fast Weight Programmers

Schlag、Irie、Schmidhuber。把线性 attention 的状态解释为快权重矩阵。单纯累加 vkᵀ 时，用某个 key 查询会同时激活与它不正交的其他 key。delta rule 先读出旧值，再按可学习步长写入目标值与旧值的差，使模型可以修订同一条关联。

作者设计合成关联检索，对照容量充足与过载状态，并做机器翻译和语言建模。论文讨论特征维数、不同 key 的几何和更新法则三者的关系。这个结果将早期快速权重思想与现代线性 Transformer 连起来，也解释为何增加序列长度后误差会出现结构性变化。 [论文及版本](https://arxiv.org/abs/2102.11174v3) · [原文第 4 页](https://arxiv.org/pdf/2102.11174v3#page=4)

### 五　精确全注意力的系统演进与 KV 缓存（2019–2026）

<a name="note-22"></a>

#### 22　2019 · Fast Transformer Decoding / Multi-Query Attention

Shazeer。MQA 保留多个 query 头，让它们共享一组 K/V。增量解码时，每生成一个 token 都需要重新读取历史 K/V，重复为许多头搬运缓存会卡在显存带宽。通过共享头，单步读取的字节数明显下降，历史位置仍各有一条记录。

原文用张量形状分别推导训练和逐步解码的计算、访存比，并在 WMT 英德翻译对照质量和摊销成本。速度与质量之间存在折中，收益在自回归解码尤其直接。整段全注意力的成对打分和 KV 随长度增长仍然存在。 [论文及版本](https://arxiv.org/abs/1911.02150v1) · [原文第 7 页](https://arxiv.org/pdf/1911.02150v1#page=7)

<a name="note-23"></a>

#### 23　2022 · FlashAttention

Dao 等。将 Q、K、V 分块搬入片上存储，逐块维护每行的最大值、指数和与加权输出，以正确合并不同块的 softmax。反向传播利用保存的归一化统计量重算局部分数，以额外算术换取更少高带宽显存读写。

图 2 同时展示 FLOPs、HBM 读写和运行时间，额外重算也能缩短时间。论文分别报告注意力内核与整模型训练结果。稠密版本保留全 softmax 的数学语义，浮点舍入依实现而变。它消除了中间 n×n 分数表的显式存储，仍要计算二次数量的点积。 [论文及版本](https://arxiv.org/abs/2205.14135v2) · [原文第 5 页](https://arxiv.org/pdf/2205.14135v2#page=5)

<a name="note-24"></a>

#### 24　2023 · GQA / Grouped-Query Attention

Ainslie 等。把多个 query 头分组，每组共享一组 K/V。组数从 1 到 query 头数连接了 MQA 与 MHA。作者还展示怎样把已有 MHA 检查点转换为 GQA，先对组内 K/V 投影做均值池化，再用一小段训练恢复质量。

T5-XXL 的实验用原预训练算力的 5% 做追加训练，比较摘要、翻译、问答以及推理耗时。GQA-8 在该配置中接近 MHA 质量和 MQA 速度。论文披露主实验集中于编码器–解码器，也没有同规模从零训练 GQA 的完整对照。 [论文及版本](https://arxiv.org/abs/2305.13245v3) · [原文第 3 页](https://arxiv.org/pdf/2305.13245v3#page=3)

<a name="note-25"></a>

#### 25　2023 · FlashAttention-2

Dao。在已有在线 softmax 上减少非矩阵乘操作，将同一头的不同 query 行分给多个线程块。在线程块内部采用更合适的 warp 分工，减少共享内存通信。长序列配小 batch 时，额外并行度尤其能改善 GPU 占用。

论文既报告内核基准，也报告 A100 上训练 GPT 风格模型最高 225 TFLOP/s、72% 模型 FLOPs 利用率。后者是特定整模型训练配置。该工作改变任务调度和工作分配，位置依赖关系及渐近算量沿用稠密 attention。 [论文及版本](https://arxiv.org/abs/2307.08691v1) · [原文第 9 页](https://arxiv.org/pdf/2307.08691v1#page=9)

<a name="note-26"></a>

#### 26　2024 · DeepSeek-V2 / Multi-head Latent Attention

DeepSeek-AI。MLA 将同一 token 的多个头的 K/V 联合压进低维 latent。解码时可把升维投影吸收到查询和输出权重中。完整 RoPE 会妨碍矩阵吸收，所以论文另设携带位置信息的 key 分量。每个历史位置仍有自己的 latent，可被后来的 query 单独打分。

正文表格比较每 token 每层缓存，附录 D 对照 MHA、MQA、GQA 和 MLA。相对 DeepSeek 67B 的 93.3% 缓存缩减与 5.76 倍峰值吞吐来自两个整模型及其部署比较，其中还改变了 MoE、参数和服务实现。MLA 的直接贡献是降低每个位置的缓存字节。 [论文及版本](https://arxiv.org/abs/2405.04434v5) · [原文第 8 页](https://arxiv.org/pdf/2405.04434v5#page=8)

<a name="note-27"></a>

#### 27　2024 · FlashAttention-3

Shah 等。Hopper 的异步张量核与数据搬运引擎允许生产者和消费者 warp 分工，使读写、矩阵乘、softmax 的一部分重叠。低精度路径用块量化和共同的正交变换缓和 Q/K 离群值带来的 FP8 误差。

作者分别测 H100 的前向、反向速度和相对高精度参考的误差，并考察头维及掩码。BF16/FP16 与 FP8 的硬件吞吐、误差口径不同。通信与计算的重叠可加速同一稠密模式，发布时低精度训练的整模型效果仍是独立问题。 [论文及版本](https://arxiv.org/abs/2407.08608v2) · [原文第 9 页](https://arxiv.org/pdf/2407.08608v2#page=9)

<a name="note-28"></a>

#### 28　2026 · FlashAttention-4

Zadouri、Hoehnerbach、Shah 等。Blackwell 上矩阵乘性能增长快于指数计算和其他单元，softmax 逐渐显露为瓶颈。团队重新编排异步矩阵乘流水线，用软件计算部分指数、按条件执行归一化缩放，并利用 tensor memory 和双 CTA 的矩阵乘减少反向的通信。

正文用 roofline 分析逐项定位瓶颈，再对不同长度、头维和因果掩码做基准。在 B200、BF16 下作者报告最高 1,613 TFLOP/s。它表明即使全注意力的公式固定，不同代际的硬件也会改变应优化的步骤。 [论文及版本](https://arxiv.org/abs/2603.05451v1) · [原文第 6 页](https://arxiv.org/pdf/2603.05451v1#page=6)

### 六　更有选择性的递推记忆（2023–2024）

<a name="note-29"></a>

#### 29　2023 · Retentive Network（RetNet）

Sun 等。retention 给位置对的相互作用加上随距离指数衰减的权重，不同头使用不同时间尺度。衰减可分解，因而同一层能写成整段并行、逐步递推和分块递推三种形式。各头尺度不同，原模型还通过 GroupNorm 等处理方差。

论文分别测语言建模困惑度、长序列训练以及解码延迟和显存，表 5 消融多尺度衰减。固定衰减为远处信息分配了不同寿命，但每个头的遗忘率预先给定。后来 GLA 的自然问题正是能否让输入内容控制这个寿命。 [论文及版本](https://arxiv.org/abs/2307.08621v4) · [原文第 4 页](https://arxiv.org/pdf/2307.08621v4#page=4)

<a name="note-30"></a>

#### 30　2023 · Gated Linear Attention Transformers with Hardware-Efficient Training

Yang 等。GLA 把依赖输入的逐维衰减施加到矩阵记忆，再写入当前 key–value 外积。作者同时解决并行训练的数值问题，将序列分块，在子块内使用更稳定的精度与对数域计算，把多数工作留给半精度矩阵乘。

在 340M/15B tokens、1.3B/100B tokens 等配置中比较语言建模和下游任务，并单测内核。论文的 2K 训练到超过 20K 的外推结果衡量困惑度，精确查找另有 MQAR 实验。该文同时解释 FLA 为什么会从单层算法发展为现代递推算子库。 [论文及版本](https://arxiv.org/abs/2312.06635v6) · [原文第 6 页](https://arxiv.org/pdf/2312.06635v6#page=6)

<a name="note-31"></a>

#### 31　2024 · Based / Simple linear attention language models balance the recall-throughput tradeoff

Arora 等。Based 用二阶 Taylor 特征实现全局线性通路，叠加小滑窗的逐位置通路。窗口支持精确的局部移位和比较，特征维度决定全局状态可容纳多少关联。改变这两项，可沿内存与召回曲线移动。

作者把合成的多查询关联回忆与真实信息抽取、问答分开，并比较相同状态预算下不同模型。文中的 24 倍生成吞吐绑定 1.3B 模型、生成 1,024 token 等具体设置。扩大特征维度可扩展状态而不同比例增加参数，固定参数预算与固定记忆预算会回答不同的问题。 [论文及版本](https://arxiv.org/abs/2402.18668v2) · [原文第 5 页](https://arxiv.org/pdf/2402.18668v2#page=5)

<a name="note-32"></a>

#### 32　2024 · Transformers are SSMs / Mamba-2

Dao、Gu。结构化状态空间对偶（SSD）把一种选择性状态空间递推展开成带结构化因果掩码的点积形式。Mamba-2 的核心简化是每头状态转移采用标量乘单位阵，跨区块影响受低秩结构约束。块内可做稠密矩阵乘，块间只传状态。

论文同时给出半可分矩阵理论、四步块算法、语言建模和多查询关联回忆。核心层对先前 Mamba selective scan 的 2–8 倍加速有明确基线。这一对应适用于具有特定结构的状态转移与 attention，不能据此把任意 softmax 层压成同样大的精确状态。 [论文及版本](https://arxiv.org/abs/2405.21060v1) · [原文第 6 页](https://arxiv.org/pdf/2405.21060v1#page=6)

<a name="note-33"></a>

#### 33　2024 · Parallelizing Linear Transformers with the Delta Rule over Sequence Length

Yang 等。按 key 定向擦写使连续多个 token 的更新形成有序矩阵乘积。作者利用广义 Householder 型变换的紧凑 WY 表示，将块内更新归约成 GPU 友好的运算，避免逐 token 存储整张状态矩阵。由此，早在 2021 年提出的 delta 记忆才更容易大规模训练。

论文训练 1.3B 模型、100B tokens，比较 PPL、零样本任务和检索，并在单 H100 上固定每批 token 数、改变长度测吞吐。图 6 显示长序列下的训练收益。新意主要在可并行的计算形式及规模验证，delta 更新法则的提出应追溯到更早工作。 [论文及版本](https://arxiv.org/abs/2406.06484v6) · [原文第 4 页](https://arxiv.org/pdf/2406.06484v6#page=4)

<a name="note-34"></a>

#### 34　2024 · Gated Delta Networks

Yang、Kautz、Hatamizadeh。外层遗忘门可以快速衰减整头旧状态，内层 delta rule 可以在当前 key 方向减去旧预测并写入目标。作者用消除干扰与记住指定关联的不同任务说明，这两类控制互补。原文式 10 还定义了先衰减再修订的次序。

论文比较纯递推、加滑窗和搭配其他递推层的模型，分别分析合成查找、真实检索和语言建模。表 2 等结果显示不同干扰构造能够改变模型排序。在很多检索任务上，保留 attention 的混合模型继续获益，纯递推与混合结果须按架构分别解读。 [论文及版本](https://arxiv.org/abs/2412.06464v3) · [原文第 4 页](https://arxiv.org/pdf/2412.06464v3#page=4)

### 七　稀疏检索、记忆路由与大模型混合（2025–2026）

<a name="note-35"></a>

#### 35　2025 · Native Sparse Attention（NSA）

Yuan 等。三条并行支路分别读取压缩块、取回选中块的细粒度 token、读取局部窗口。压缩支路的分数为选块提供信号，组内共享选择降低 GQA 头的访存并集。掩码、块大小和访存布局共同决定原生稀疏训练能否兑现速度收益。

作者在 27B 参数骨干、260B tokens 上比较通用、长上下文与推理评测。一个设置采用 64-token 选择块、选 16 块和 512 的局部窗口，另报告 64K 的前后向内核时间。粗粒度路径仍需扫描压缩历史，内核倍数也不能直接套给整模型。 [论文及版本](https://arxiv.org/abs/2502.11089v2) · [原文第 7 页](https://arxiv.org/pdf/2502.11089v2#page=7)

<a name="note-36"></a>

#### 36　2025 · Mixture of Block Attention（MoBA）

Lu 等。对历史分块，用当前 query 与每块平均 key 的内积选 top-k，然后在被选块的原始 token 和当前块的可见前缀上做注意力。路由公式无需新增一套专家网络。块均值越粗，越容易把某个罕见但重要的 token 稀释。

论文固定 75% 稀疏度研究块粒度，又用 1.5B、30B tokens 比较全程 MoBA、全程稠密、前 90% 稀疏后 10% 稠密的训练。沿序列位置画 LM loss 能发现平均损失掩盖的尾部退化。固定稀疏比例、固定读取块数是不同的复杂度假设。 [论文及版本](https://arxiv.org/abs/2502.13189v1) · [原文第 7 页](https://arxiv.org/pdf/2502.13189v1#page=7)

<a name="note-37"></a>

#### 37　2025 · Mixture-of-Memories（MoM）

Du 等。路由器将 token 分配到若干独立的递推记忆，选中的状态才更新，另设共享状态接收整条序列。不同内容可以写进不同矩阵，降低后续写入覆盖既有关联的机会。基础更新规则可选用 GLA 或 Gated DeltaNet。

实验默认四份可路由状态、每步激活两份，另有共享状态。作者比较真实检索、常识、记忆数、共享状态和负载情况。每步只更新部分状态，所有状态仍占用存储。公平对照既可固定活跃计算，也可固定总状态字节，两种口径需写明。 [论文及版本](https://arxiv.org/abs/2502.13685v4) · [原文第 6 页](https://arxiv.org/pdf/2502.13685v4#page=6)

<a name="note-38"></a>

#### 38　2025 · Linear-MoE

Sun 等。序列层决定如何读取历史，稀疏前馈专家决定为当前 token 调用哪些参数。系统在 Megatron-Core 上把这两个维度组合，接入 FLA 等算子，并为线性层、标准 attention 层及混合架构设计相应的序列并行。

两组模型分别以 15B、100B tokens 训练，混合设置每四层有一层标准 Transformer-MoE。作者观察到混合通常优于纯线性。A0.3B-2B、单张 A800 80GB、batch 16 的 Basic LA 对 FlashAttention-2 解码对照在超过 16K 后显示明显优势，这个交叉点依硬件、批量和模型而定。 [论文及版本](https://arxiv.org/abs/2503.05447v2) · [原文第 9 页](https://arxiv.org/pdf/2503.05447v2#page=9)

<a name="note-39"></a>

#### 39　2025 · Kimi Linear / Kimi Delta Attention（KDA）

Kimi Team。KDA 将 Gated DeltaNet 的衰减细化至通道，再用适配其对角加低秩转移的分块算法训练。整模型用三层 KDA 配一层全局 MLA，前者压缩历史，后者定期恢复逐位置读取。MoE 位于前馈部分，是另一项设计。

表 1 对照 KDA 与 MLA 比例。大模型为 48B 总参数、3B 激活参数，报告含普通语言、长上下文与强化学习任务。作者报告 1M 上下文解码吞吐最高约 6 倍、KV 缓存最多削减 75%。保留的 MLA 层仍有随长度增长的缓存，成绩应归于所测混合模型。 [论文及版本](https://arxiv.org/abs/2510.26692v2) · [原文第 8 页](https://arxiv.org/pdf/2510.26692v2#page=8)

<a name="note-40"></a>

#### 40　2025 · DeepSeek-V3.2 / DeepSeek Sparse Attention（DSA）

DeepSeek-AI。低成本 lightning indexer 先对历史位置打分，再把少量位置的 KV 交给主注意力。先冻结主模型、在稠密模式下让索引器拟合主注意力分布，再切稀疏继续训练。这样可在既有大模型上学习筛选规则。

文中的稀疏继续预训练设置每个 query 选 2,048 个 KV。作者报告基础模型长上下文开销下降且整体能力接近前版。索引器仍要搜索候选历史，固定 top-k 只保证主注意力读取预算有界。报告的推理及 agent 成绩另有后训练和数据贡献。 [论文及版本](https://arxiv.org/abs/2512.02556v1) · [原文第 4 页](https://arxiv.org/pdf/2512.02556v1#page=4)

<a name="note-41"></a>

#### 41　2026 · DeepSeek-V4 / CSA 与 HCA

DeepSeek-AI。在层间交替使用两种有损历史表示。CSA 先沿序列压缩 KV，再用索引器选取压缩块。HCA 更强地压缩，读遍剩余的粗粒度条目。近处 token 另走滑窗，处理未满块的尾部和因果边界。两条长程路径都保留随序列增长的条目。

技术报告给出缓存组成、精度和不同长度的算量。1M 上下文时，V4-Pro 的每新增 token 等价 FP8 FLOPs 和 KV 字节分别为 V3.2 的 27% 与 10%。这是整系统口径，含压缩、选块、低精度及模型规模等变化。它说明缩短、筛选和局部精读可以同时出现在部署架构中。 [论文及版本](https://arxiv.org/abs/2606.19348v1) · [原文第 11 页](https://arxiv.org/pdf/2606.19348v1#page=11)

### 八　截至 2026 年 11 月的开放问题（2026）

<a name="note-42"></a>

#### 42　2026 · Gated DeltaNet-2

Hatamizadeh、Choi、Kautz。GDN 与 KDA 用同一标量控制一次 delta 修订中的擦除与写入。GDN-2 在 key 侧设逐通道擦除门，在 value 侧设独立的逐通道写入门，同时保留通道衰减。作者给出退化回旧更新式的条件和适配的分块 WY 前后向。

11 月 6 日版本报告 1.3B、100B FineWeb-Edu tokens 及门控结构消融，多 key 查找尤其受益。控制的粒度更细仍会增加投影与算子负担。论文主要回答同类固定状态模型如何改善擦写，不足以外推出所有任务及模型尺度的最优方案。 [论文及版本](https://arxiv.org/abs/2605.22791v2) · [原文第 8 页](https://arxiv.org/pdf/2605.22791v2#page=8)

<a name="note-43"></a>

#### 43　2026 · Cyclic Flow Attention（CyFA）

Chen、Yang、Hu。让学习到的时钟同步搬移 key 和 value 的相对时间槽，每次都在年龄零的槽写入。查询时在这些槽上按内容读出。改用绝对时钟坐标后可精确改写为两组标量衰减递推，既保留相对时间结构，也能分块训练。

作者在 400M–1.4B、匹配递推状态大小的模型中比较召回。表 4 的 400M 消融中，槽数 63、127、255 对应召回均值 26.68、33.25、34.83，固定时钟同样会降低性能。真实召回实验有输入截断条件，循环槽长期仍会复用。 [论文及版本](https://arxiv.org/abs/2609.36259v1) · [原文第 10 页](https://arxiv.org/pdf/2609.36259v1#page=10)

<a name="note-44"></a>

#### 44　2026 · Gated Slot Attention-2（GSA2）

Li 等。把读写分成 key 到潜在槽位、槽位到 value 两段。前段用 Gated Oja Rule-2 修正 key 侧映射，后段用 Gated Delta Rule-2 修正 value 侧映射，两段共享槽位表示。模型由此既能更改一条地址如何被匹配，也能更新该地址所返回的内容。

作者在约 1.3B 参数、100B FineWeb-Edu tokens 设置下比较单侧校正、两侧使用相同或互补规则，以及不同槽数。默认 128 槽的综合结果较好。在单张 H20 的混合模型吞吐评测中，相比 GDN-2 约慢 12.6%，更强的读写控制有可测的常数成本。 [论文及版本](https://arxiv.org/abs/2610.02816v1) · [原文第 8 页](https://arxiv.org/pdf/2610.02816v1#page=8)

<a name="note-45"></a>

#### 45　2026 · Recursive Sparse Attention（RecSA）

Wang 等。为历史 KV 建树，各层用共享于树层级的池化器做节点摘要。query 自顶向下选择候选，在保留下来的精确 token 与未展开分支的摘要上统一归一化。RoPE 在每层候选内部编号，使测试长度增大时仍复用训练见过的相对距离。

11 月 4 日预印本从 Qwen3-4B 初始化，在 32K 长度追加训练 0.62B tokens。表 1 的 1M RULER 均分为 60.5，最强对照 Dense+DCA 为 40.0，2M 时该模型降至 49.3。固定分支数和选择数下是每个 query 的 O(log n) 搜索与读取，原始 KV 总量仍增长，超长推理还涉及主机卸载。 [论文及版本](https://arxiv.org/abs/2611.07232v1) · [原文第 7 页](https://arxiv.org/pdf/2611.07232v1#page=7)

<a name="note-46"></a>

#### 46　2026 · SPARE

本文记录 [首版](https://arxiv.org/abs/2611.07552v1) 的纯 Gated DeltaNet 实验，索引按 [修订稿](https://arxiv.org/abs/2611.07552) 的新标题收录。

Wan、Zheng。已有线性模型的递推状态对序列长度固定，但矩阵仍可能很大。SPARE 从校准 key 估计子空间，按层和头分配不同秩，在压缩坐标里直接读写，并补偿投影改变 key 几何后造成的写入偏差。全程无需重新训练模型或每步在线分解。

11 月 5 日预印本测试 1.3B 纯 Gated DeltaNet。表 1 的 512 道四选一合成查找题，原始 48 MiB 状态正确率 70.51%，压至 6 MiB 后 SPARE 为 56.84%，同预算坐标裁剪为 23.44%。显存变小、胜过裁剪、保留原始精度是三个不同指标。此处前两项成立，第三项有明显差距。 [论文及版本](https://arxiv.org/abs/2611.07552v1) · [原文第 6 页](https://arxiv.org/pdf/2611.07552v1#page=6)
