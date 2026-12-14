# 按路线查论文

[全仓题录、完整题名与出版信息](../../papers/README.md) · [CSV](../../papers/catalog.csv) · [BibTeX](../../papers/attention.bib)

[综述](README.md) · [证据详表](evidence.md) · [检索方法](method.md)

共 76 篇。标题使用便于识别的简称，链接指向版本页或正式出版页。arXiv 日期来自所核对 PDF 的版本戳，不表示首次提出或正式发表的时间。表中标出本次重点查阅的段落、表格或图，阅读深度随条目不同。最后一栏包含编者对适用范围的判断。

## 1 计算路径与缓存表示

| 原文与版本 | 建议先看 | 核对要点与局限 |
| --- | --- | --- |
| [Transformer](https://arxiv.org/abs/1706.03762v7)<br>1706.03762v7 · 2023-08-02 <a name="ax1706-03762"></a>· [总表](../../papers/README.md#ax1706-03762) | §3.2 图 2 | 缩放点积与多头提供逐位置读取。原始任务是翻译。 |
| [Multi-Query Attention](https://arxiv.org/abs/1911.02150v1)<br>1911.02150v1 · 2019-11-06 <a name="ax1911-02150"></a>· [总表](../../papers/README.md#ax1911-02150) | pp.7–8 表 1–2 | 共享 KV 头以减少增量解码带宽。测量包含特定硬件与批量。 |
| [FlashAttention](https://arxiv.org/abs/2205.14135v2)<br>2205.14135v2 · 2022-06-23 <a name="ax2205-14135"></a>· [总表](../../papers/README.md#ax2205-14135) | §3、表 2 | 分块与在线归一化避免保存完整分数矩阵，精确注意力仍有二次算术量。 |
| [Grouped-Query Attention](https://arxiv.org/abs/2305.13245v3)<br>2305.13245v3 · 2023-12-23 <a name="ax2305-13245"></a>· [总表](../../papers/README.md#ax2305-13245) | 表 1、图 4 | 按组共享 KV，比较从多头检查点转换的策略。T5 的结果需在因果模型上复核。 |
| [FlashAttention-2](https://arxiv.org/abs/2307.08691v1)<br>2307.08691v1 · 2023-07-17 <a name="ax2307-08691"></a>· [总表](../../papers/README.md#ax2307-08691) | 图 2–4 | 沿序列并行与 warp 分工改变吞吐。看 A100 上不同头维度和掩码。 |
| [KIVI](https://arxiv.org/abs/2402.02750v2)<br>2402.02750v2 · 2024-07-25 <a name="ax2402-02750"></a>· [总表](../../papers/README.md#ax2402-02750) | 表 1、§3 | 键按通道、值按 token 量化，近期残差窗口也占内存。 |
| [DeepSeek-V2 / MLA](https://arxiv.org/abs/2405.04434v5)<br>2405.04434v5 · 2024-06-19 <a name="ax2405-04434"></a>· [总表](../../papers/README.md#ax2405-04434) | §2.1、附录 D 表 8–9 | 联合压缩内容 KV，解耦旋转位置路径。不同表的骨干不同。 |
| [FlashAttention-3](https://arxiv.org/abs/2407.08608v2)<br>2407.08608v2 · 2024-07-12 <a name="ax2407-08608"></a>· [总表](../../papers/README.md#ax2407-08608) | 图 5–7、表 2 | Hopper 异步流水线与低精度计算。区分 BF16 与 FP8 的误差和速度。 |
| [Through the Bottleneck](https://arxiv.org/abs/2607.23054v1)<br>2607.23054v1 · 2026-07-25 <a name="ax2607-23054"></a>· [总表](../../papers/README.md#ax2607-23054) | 表 1–3 | 分析 24 层 MLA 模型的表示有效秩和特定头。有效秩本身不等于可安全删除的维度数。 |

## 2 位置、窗口和有效上下文

| 原文与版本 | 建议先看 | 核对要点与局限 |
| --- | --- | --- |
| [Longformer](https://arxiv.org/abs/2004.05150v2)<br>2004.05150v2 · 2020-12-02 <a name="ax2004-05150"></a>· [总表](../../papers/README.md#ax2004-05150) | 图 2、表 2 | 局部连接与少数全局位置。用于理解模式来源，双向任务不能直接代替因果实验。 |
| [RoFormer / RoPE](https://arxiv.org/abs/2104.09864v5)<br>2104.09864v5 · 2023-11-08 <a name="ax2104-09864"></a>· [总表](../../papers/README.md#ax2104-09864) | pp.5–6 | 利用旋转矩阵的相对相位表达距离，仍需单独验证长度外推。 |
| [Position Interpolation](https://arxiv.org/abs/2306.15595v2)<br>2306.15595v2 · 2023-06-28 <a name="ax2306-15595"></a>· [总表](../../papers/README.md#ax2306-15595) | 表 1–2 | 缩放位置坐标做上下文扩展。长文 PPL 只反映平均预测损失。 |
| [Lost in the Middle](https://arxiv.org/abs/2307.03172v3)<br>2307.03172v3 · 2023-11-20 <a name="ax2307-03172"></a>· [总表](../../papers/README.md#ax2307-03172) | 图 3–4、表 1 | 固定内容改变证据位置，检查多文档问答对位置的敏感性。 |
| [YaRN](https://arxiv.org/abs/2309.00071v3)<br>2309.00071v3 · 2026-02-06 <a name="ax2309-00071"></a>· [总表](../../papers/README.md#ax2309-00071) | 表 1 | 分频段处理旋转位置扩展。滑窗 PPL 与全局检索分别验证。 |
| [StreamingLLM](https://arxiv.org/abs/2309.17453v4)<br>2309.17453v4 · 2024-04-07 <a name="ax2309-17453"></a>· [总表](../../papers/README.md#ax2309-17453) | 图 3、表 1–2 | 把少数起始位置放回窗口可以改善流式 PPL，被移除的历史内容仍然不可直接读。 |
| [Mistral 7B](https://arxiv.org/abs/2310.06825v1)<br>2310.06825v1 · 2023-10-10 <a name="ax2310-06825"></a>· [总表](../../papers/README.md#ax2310-06825) | 图 2–3 | 滚动缓存与分块预填充。多层传播范围和单层直接读取范围不同。 |
| [RULER](https://arxiv.org/abs/2404.06654v3)<br>2404.06654v3 · 2024-08-06 <a name="ax2404-06654"></a>· [总表](../../papers/README.md#ax2404-06654) | 表 2–3 | 13 项任务及基于基准模型的有效长度。阈值随评价规范变化。 |
| [NoLiMa](https://arxiv.org/abs/2502.05167v3)<br>2502.05167v3 · 2025-07-09 <a name="ax2502-05167"></a>· [总表](../../papers/README.md#ax2502-05167) | 表 1–3 | 减少问题和证据的字面重叠。任务同时需要关联知识，适合配短上下文对照。 |

## 3 稀疏访问、索引和序列压缩

| 原文与版本 | 建议先看 | 核对要点与局限 |
| --- | --- | --- |
| [Perceiver AR](https://proceedings.mlr.press/v162/hawthorne22a.html)<br>PMLR 162 · hawthorne22a <a name="hawthorne22a"></a>· [总表](../../papers/README.md#hawthorne22a) | 表 1–2、图 3 | 少量潜在查询读取长输入，再在潜变量上计算。预测目标的数量也发生变化。 |
| [SnapKV](https://arxiv.org/abs/2404.14469v2)<br>2404.14469v2 · 2024-06-17 <a name="ax2404-14469"></a>· [总表](../../papers/README.md#ax2404-14469) | 图 3–4 | 利用提示末段注意力估计未来需保留的位置。后续查询变化是重要对照。 |
| [Quest](https://arxiv.org/abs/2406.10774v2)<br>2406.10774v2 · 2024-08-26 <a name="ax2406-10774"></a>· [总表](../../papers/README.md#ax2406-10774) | 图 5 | 用当前查询和页内键的范围筛页。页越粗，界限可能越松。 |
| [Native Sparse Attention](https://arxiv.org/abs/2502.11089v2)<br>2502.11089v2 · 2025-02-27 <a name="ax2502-11089"></a>· [总表](../../papers/README.md#ax2502-11089) | §3、图 6、表 4 | 组合压缩、选块和滑窗。核函数实测与按读取量估算的解码加速应分列。 |
| [MoBA](https://arxiv.org/abs/2502.13189v1)<br>2502.13189v1 · 2025-02-18 <a name="ax2502-13189"></a>· [总表](../../papers/README.md#ax2502-13189) | 图 4–6、表 2 | 按块路由，比较粒度与稀疏层向全局层的混合。需检查尾部 token 损失。 |
| [XAttention](https://arxiv.org/abs/2503.16428v1)<br>2503.16428v1 · 2025-03-20 <a name="ax2503-16428"></a>· [总表](../../papers/README.md#ax2503-16428) | 表 1–2 | 利用反对角线采样估计块重要性。关注预填充阶段与 Llama-3.1-8B 的 LongBench 对照。 |
| [Efficient Length-Generalizable Attention via Causal Retrieval](https://proceedings.mlr.press/v267/hu25v.html)<br>PMLR 267 · hu25v <a name="hu25v"></a>· [总表](../../papers/README.md#hu25v) | 表 1–2、图 3 | 把因果检索纳入注意力，分开测长度外推 PPL、摘要和检索。 |
| [DeepSeek-V3.2 / DSA](https://arxiv.org/abs/2512.02556v1)<br>2512.02556v1 · 2025-12-02 <a name="ax2512-02556"></a>· [总表](../../papers/README.md#ax2512-02556) | §2.1–2.3 | 轻量索引器选 token，稠密预热后稀疏适配。索引打分的二次项仍在。 |
| [IndexCache](https://arxiv.org/abs/2603.12201v1)<br>2603.12201v1 · 2026-03-12 <a name="ax2603-12201"></a>· [总表](../../papers/README.md#ax2603-12201) | 算法 1、表 1–3 | 跨层复用 top-k，免训练选层和多层蒸馏的最佳配置可能不同。 |
| [StreamIndex](https://arxiv.org/abs/2605.02568v1)<br>2605.02568v1 · 2026-05-04 <a name="ax2605-02568"></a>· [总表](../../papers/README.md#ax2605-02568) | 表 2–3 | 流式维护 top-k，测集合一致性和 H200 上工作内存。与改变所选内容的方案分开评估。 |
| [You Only Index Once](https://arxiv.org/abs/2606.06467v1)<br>2606.06467v1 · 2026-06-04 <a name="ax2606-06467"></a>· [总表](../../papers/README.md#ax2606-06467) | 表 1–2 | 在 YOCO 结构上复用路由，区分共享 KV 与共享稀疏选择的贡献。 |
| [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392v2)<br>2606.13392v2 · 2026-06-12 <a name="ax2606-13392"></a>· [总表](../../papers/README.md#ax2606-13392) | 算法 1 | 按组选择块，局部块计入预算，以辅助 KL 训练索引分支。 |
| [DeepSeek-V4 / CSA、HCA](https://arxiv.org/abs/2606.19348v1)<br>2606.19348v1 · 2026-04-26 <a name="ax2606-19348"></a>· [总表](../../papers/README.md#ax2606-19348) | §2.3、pp.24–25 | 较轻压缩后稀疏取用与重压缩后全读交替使用。总模型成本还受其他组件影响。 |
| [LongCat Sparse Attention](https://arxiv.org/abs/2608.01662v2)<br>2608.01662v2 · 2026-08-04 <a name="ax2608-01662"></a>· [总表](../../papers/README.md#ax2608-01662) | 表 1、§3 | 区分流式、跨层、层次化索引，按上下文长度拆解延迟。 |
| [RouteRelay](https://arxiv.org/abs/2609.07306v1)<br>2609.07306v1 · 2026-09-07 <a name="ax2609-07306"></a>· [总表](../../papers/README.md#ax2609-07306) | 表 2–3、图 3 | 分块路由按事件刷新。模拟中的打分数下降可能伴随未融合 CPU 实现变慢。 |
| [LatentIndex](https://arxiv.org/abs/2610.04635v1)<br>2610.04635v1 · 2026-10-03 <a name="ax2610-04635"></a>· [总表](../../papers/README.md#ax2610-04635) | p.5、表 1–3 | 层间共享表示，允许各层重排候选。与直接共享 top-k 的差异随骨干变化。 |
| [ADIndex](https://arxiv.org/abs/2611.12956v1)<br>2611.12956v1 · 2026-11-07 <a name="ax2611-12956"></a>· [总表](../../papers/README.md#ax2611-12956) | §5、表 1 | 用组级蒸馏和逐层校准分配查询组与共享候选量，涉及跨查询复用。 |
| [Lost in a Few Heads](https://arxiv.org/abs/2611.21917v2)<br>2611.21917v2 · 2026-11-28 <a name="ax2611-21917"></a>· [总表](../../papers/README.md#ax2611-21917) | 图 3–5、表 2–4 | 少量头的选块修复能显著影响检索，存在跨任务退化。 |
| [Native Compressed Attention](https://arxiv.org/abs/2612.00550v1)<br>2612.00550v1 · 2026-11-30 <a name="ax2612-00550"></a>· [总表](../../papers/README.md#ax2612-00550) | 图 4、表 2–3 | 分头非均匀压缩与锚点保留，文中简化的 CSA 对照不含稀疏索引。 |
| [MiniMax Sparse Attention 2](https://arxiv.org/abs/2612.07395v1)<br>2612.07395v1 · 2026-12-04 <a name="ax2612-07395"></a>· [总表](../../papers/README.md#ax2612-07395) | 表 4、6–7、图 10 | 比较评分近似、索引成本及压缩切换后的适配。测量阶段必须一致。 |

## 4 线性注意力、状态空间和容量

| 原文与版本 | 建议先看 | 核对要点与局限 |
| --- | --- | --- |
| [Transformers are RNNs](https://arxiv.org/abs/2006.16236v3)<br>2006.16236v3 · 2020-08-31 <a name="ax2006-16236"></a>· [总表](../../papers/README.md#ax2006-16236) | §3.4、算法 1 | 利用结合律将核特征的外积累积为状态。核选择会改变注意力函数。 |
| [Performer](https://arxiv.org/abs/2009.14794v4)<br>2009.14794v4 · 2022-11-19 <a name="ax2009-14794"></a>· [总表](../../papers/README.md#ax2009-14794) | 图 2–3 | 用随机特征逼近 softmax 核。近似误差和特征维度需要一起比较。 |
| [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174v3)<br>2102.11174v3 · 2021-06-09 <a name="ax2102-11174"></a>· [总表](../../papers/README.md#ax2102-11174) | 图 3、表 2–3 | 把状态解释为快权重，比较按预测误差纠正和纯累加写入。 |
| [RetNet](https://arxiv.org/abs/2307.08621v4)<br>2307.08621v4 · 2023-08-09 <a name="ax2307-08621"></a>· [总表](../../papers/README.md#ax2307-08621) | 图 3–4 | 并行、递归和分块递归计算同一保留机制，衰减由多尺度设置决定。 |
| [Mamba](https://arxiv.org/abs/2312.00752v2)<br>2312.00752v2 · 2024-05-31 <a name="ax2312-00752"></a>· [总表](../../papers/README.md#ax2312-00752) | 算法 2、表 1–2 | 输入依赖的状态空间选择机制，选择性复制是诊断之一。 |
| [Zoology](https://arxiv.org/abs/2312.04927v1)<br>2312.04927v1 · 2023-12-08 <a name="ax2312-04927"></a>· [总表](../../papers/README.md#ax2312-04927) | 表 1–2、§3 | 分离自然语言重复关联位置与总体损失，引入多查询关联回忆诊断。 |
| [Gated Linear Attention](https://arxiv.org/abs/2312.06635v6)<br>2312.06635v6 · 2024-08-27 <a name="ax2312-06635"></a>· [总表](../../papers/README.md#ax2312-06635) | 算法 1、表 1–2 | 可学习遗忘与硬件友好分块。门的粒度影响状态更新及其实现。 |
| [Based](https://arxiv.org/abs/2402.18668v2)<br>2402.18668v2 · 2025-03-07 <a name="ax2402-18668"></a>· [总表](../../papers/README.md#ax2402-18668) | 图 3–4、表 1 | 比较特征映射、状态字节数和召回，局部混合器也影响最终效果。 |
| [Mamba-2 / SSD](https://arxiv.org/abs/2405.21060v1)<br>2405.21060v1 · 2024-05-31 <a name="ax2405-21060"></a>· [总表](../../papers/README.md#ax2405-21060) | 图 3–5 | 从结构化半可分矩阵联系选择性状态空间和掩码注意力，等价性有结构条件。 |
| [DeltaNet](https://arxiv.org/abs/2406.06484v6)<br>2406.06484v6 · 2025-01-15 <a name="ax2406-06484"></a>· [总表](../../papers/README.md#ax2406-06484) | 图 3–4、表 3 | 将 delta 更新沿序列并行化。MQAR 对照中的短卷积配置要单列。 |
| [Short-Long Convolutions](https://proceedings.mlr.press/v235/liu24ak.html)<br>PMLR 235 · liu24ak <a name="liu24ak"></a>· [总表](../../papers/README.md#liu24ak) | 图 3、§4 | 短卷积与长卷积作为线性注意力的补充。不同模态结果分开解释。 |
| [Gated DeltaNet](https://arxiv.org/abs/2412.06464v3)<br>2412.06464v3 · 2025-03-06 <a name="ax2412-06464"></a>· [总表](../../papers/README.md#ax2412-06464) | 表 1–3 | 把遗忘与按键纠正结合。干扰类型不同时，相对优势会变化。 |
| [Complex KDA](https://arxiv.org/abs/2609.24797v1)<br>2609.24797v1 · 2026-09-21 <a name="ax2609-24797"></a>· [总表](../../papers/README.md#ax2609-24797) | 表 1–2 | 分析扩展通道门与纠错系数范围后如何表示二维旋转，另测 1.3B 语言建模。部分基线数值取自其他研究。 |
| [Eliciting the Recall Capacity of Linear Attention](https://arxiv.org/abs/2611.32969v1)<br>2611.32969v1 · 2026-11-24 <a name="ax2611-32969"></a>· [总表](../../papers/README.md#ax2611-32969) | 表 1、图 9–10 | 控制训练信号、提示和教师强制，区分可学习性、记忆和读出难度。 |
| [Linear Attention Has Superlinear Capacity](https://arxiv.org/abs/2612.03155v1)<br>2612.03155v1 · 2026-12-02 <a name="ax2612-03155"></a>· [总表](../../papers/README.md#ax2612-03155) | §2、表 2 | 在可设计的表示下区分重建与辨识容量，属于理论构造。 |

## 5 混合、层位与分工

| 原文与版本 | 建议先看 | 核对要点与局限 |
| --- | --- | --- |
| [Jamba](https://arxiv.org/abs/2403.19887v2)<br>2403.19887v2 · 2024-07-03 <a name="ax2403-19887"></a>· [总表](../../papers/README.md#ax2403-19887) | 表 1、图 3 | 组合 Mamba、注意力和 MoE。跨模型吞吐对比包含多处结构差异。 |
| [Samba](https://arxiv.org/abs/2406.07522v3)<br>2406.07522v3 · 2025-02-28 <a name="ax2406-07522"></a>· [总表](../../papers/README.md#ax2406-07522) | 表 2–3 | 混合滑窗与状态空间，在 4K 训练和 2K 窗口等条件下比较验证困惑度。 |
| [A Systematic Analysis of Hybrid Linear Attention](https://arxiv.org/abs/2507.06457v2)<br>2507.06457v2 · 2026-06-24 <a name="ax2507-06457"></a>· [总表](../../papers/README.md#ax2507-06457) | 表 2、p.7 | 340M 级多种线性混合比例。平均语言模型表现与回忆任务对比例的敏感度不同。 |
| [Kimi Linear](https://arxiv.org/abs/2510.26692v2)<br>2510.26692v2 · 2025-11-01 <a name="ax2510-26692"></a>· [总表](../../papers/README.md#ax2510-26692) | 图 4、表 1 | KDA 采用细粒度遗忘并与 MLA 混合。注意区分合成题与等 FLOPs 语言建模实验。 |
| [MiniCPM-SALA](https://arxiv.org/abs/2602.11761v2)<br>2602.11761v2 · 2026-02-28 <a name="ax2602-11761"></a>· [总表](../../papers/README.md#ax2602-11761) | §2、表 1–3 | 稀疏与线性层按 1∶3 混合，使用多阶段检查点转换，不能把结果全部归于比例。 |
| [GLM-5](https://arxiv.org/abs/2602.15763v2)<br>2602.15763v2 · 2026-02-24 <a name="ax2602-15763"></a>· [总表](../../papers/README.md#ax2602-15763) | §2.1.2、表 4–5 | 比较直接转换和继续训练、固定与搜索层位，保留同一骨干上的任务差异。 |
| [DASH](https://arxiv.org/abs/2605.20936v1)<br>2605.20936v1 · 2026-05-20 <a name="ax2605-20936"></a>· [总表](../../papers/README.md#ax2605-20936) | 表 1–3 | 可微搜索全局与线性等候选层。需要计入蒸馏和校准预算。 |
| [What Attention Recalls and Recurrence Controls](https://arxiv.org/abs/2609.04434v1)<br>2609.04434v1 · 2026-09-03 <a name="ax2609-04434"></a>· [总表](../../papers/README.md#ax2609-04434) | 图 2、表 1 | 拆分预填充后的 KV 与递归缓存，比较事实读取与行为控制。 |
| [How Linear Attention Remembers](https://arxiv.org/abs/2609.33093v1)<br>2609.33093v1 · 2026-09-27 <a name="ax2609-33093"></a>· [总表](../../papers/README.md#ax2609-33093) | 图 3–6 | 替换读写状态判断事实身份的来源。混合和纯递归模型的结论有区别。 |
| [Who Asks, Who Answers](https://arxiv.org/abs/2611.01909v1)<br>2611.01909v1 · 2026-11-01 <a name="ax2611-01909"></a>· [总表](../../papers/README.md#ax2611-01909) | 图 2–4、表 2 | 干预读取头的查询和键，检验上游线性层对寻址的贡献。 |
| [How Do Recurrent and Attention Layers Divide Labor](https://arxiv.org/abs/2612.01267v2)<br>2612.01267v2 · 2026-12-02 <a name="ax2612-01267"></a>· [总表](../../papers/README.md#ax2612-01267) | 图 2–4、表 1 | 对携带和匹配进行反事实干预，并检查训练中的捷径。需区分受控题与语料训练。 |
| [Depth Hybrid Attention](https://arxiv.org/abs/2612.09634v1)<br>2612.09634v1 · 2026-12-06 <a name="ax2612-09634"></a>· [总表](../../papers/README.md#ax2612-09634) | 表 1–3 | 沿深度连接不同分支，比较跨层历史是否隔离。深度访问与时间访问有不同成本。 |

## 6 打分、门控与信息混合

| 原文与版本 | 建议先看 | 核对要点与局限 |
| --- | --- | --- |
| [Differential Transformer](https://arxiv.org/abs/2410.05258v2)<br>2410.05258v2 · 2025-04-07 <a name="ax2410-05258"></a>· [总表](../../papers/README.md#ax2410-05258) | 表 1–3 | 两组注意力图相减以改变噪声分配。3B 对照同时关心数值稳定性与头布局。 |
| [Multi-Token Attention](https://arxiv.org/abs/2504.00927v2)<br>2504.00927v2 · 2025-07-11 <a name="ax2504-00927"></a>· [总表](../../papers/README.md#ax2504-00927) | 表 1、§3 | 邻近 token 共同影响注意力分配。合成定位题有助于隔离局部组合能力。 |
| [Gated Attention](https://arxiv.org/abs/2505.06708v1)<br>2505.06708v1 · 2025-05-10 <a name="ax2505-06708"></a>· [总表](../../papers/README.md#ax2505-06708) | 表 1–4 | 分离门的位置、粒度与激活形式。关注同额外参数预算的比较。 |
| [Customizing the Inductive Biases of Softmax Attention](https://proceedings.mlr.press/v267/kuang25a.html)<br>PMLR 267 · kuang25a <a name="kuang25a"></a>· [总表](../../papers/README.md#kuang25a) | 表 1、图 3 | 用结构化矩阵修改双线性打分。上下文回归实验只回答特定归纳偏置问题。 |
| [Attention Sinks as Spectral Spikes](https://arxiv.org/abs/2611.20403v1)<br>2611.20403v1 · 2026-11-16 <a name="ax2611-20403"></a>· [总表](../../papers/README.md#ax2611-20403) | 表 1–2、图 3 | 考察门控、协方差谱和梯度分布。观测到的中间量需和任务质量配对。 |

## 7 外部、可更新与跨段记忆

| 原文与版本 | 建议先看 | 核对要点与局限 |
| --- | --- | --- |
| [Memorizing Transformers](https://arxiv.org/abs/2203.08913v1)<br>2203.08913v1 · 2022-03-16 <a name="ax2203-08913"></a>· [总表](../../papers/README.md#ax2203-08913) | 图 3、表 4 | 从外部近邻库读取旧表示，需控制文档边界和索引成本。 |
| [Infini-attention](https://arxiv.org/abs/2404.07143v2)<br>2404.07143v2 · 2024-08-09 <a name="ax2404-07143"></a>· [总表](../../papers/README.md#ax2404-07143) | 表 1–2 | 段内精确注意力与跨段压缩记忆并存，固定存储下仍有干扰。 |
| [Get More with LESS](https://proceedings.mlr.press/v235/dong24f.html)<br>PMLR 235 · dong24f <a name="dong24f"></a>· [总表](../../papers/README.md#dong24f) | 图 4–5 | 以递归状态补充被 KV 驱逐策略移除的历史，要对照单独的驱逐策略。 |
| [Learning to (Learn at Test Time) / TTT](https://arxiv.org/abs/2407.04620v4)<br>2407.04620v4 · 2025-08-31 <a name="ax2407-04620"></a>· [总表](../../papers/README.md#ax2407-04620) | 图 4–5、表 1 | 把状态看成可在线更新的模型权重。内循环损失与语言模型损失需分别衡量。 |
| [Titans](https://arxiv.org/abs/2501.00663v1)<br>2501.00663v1 · 2024-12-31 <a name="ax2501-00663"></a>· [总表](../../papers/README.md#ax2501-00663) | 图 3–5、表 1–2 | 比较长期神经记忆作为上下文、门和层的不同接法。记忆更新也消耗算力。 |
| [What Exact Recall Costs, and What It Misses](https://arxiv.org/abs/2612.13325v1)<br>2612.13325v1 · 2026-12-08 <a name="ax2612-13325"></a>· [总表](../../papers/README.md#ax2612-13325) | pp.3–5、图 3–4 | 比较精确重复与高分远端键可恢复的损失。全量打分的参照含额外计算。 |
