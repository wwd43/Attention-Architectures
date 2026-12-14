# 公开模型如何分配注意力计算

[返回综述](README.md) · [关键消融](evidence.md) · [配置与实现文件的指纹](model-sources.csv)

**核对日期为 2026 年 12 月 14 日。** 选取有公开结构说明、覆盖不同技术路线的前沿模型与小尺寸对照。这里的 SOTA 调研用于了解实际设计选择。模型排名取决于评测集、推理预算、工具和版本。缺少公开实现的闭源模型未参与结构推断。

## 13 份配置，六个模型家族

表中链接指向发布方配置。多模态模型只计语言主干，从 1 开始编号。模型卡和配置经公开镜像获取，参考实现部分来自 Transformers 主分支，访问路径及 SHA-256 见上方清单。浮动分支会变动，指纹只能用来判断文件是否相同。

| 发布配置 | 语言主干中观察到的结构 | 读表时要注意什么 |
| --- | --- | --- |
| [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) | 61 层，MLA 的 KV 潜变量维度 512，索引头 64，索引维度 128，选 2,048 个历史位置 | 选择减少主注意力读取量，索引器仍要打分 |
| [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) | 43 层，前两层仅窗口，21 层 CSA、20 层 HCA，窗口 128，CSA 选至多 512 个压缩条目 | 压缩条目与原始 token 的意义不同 |
| [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) | 61 层，前两层 HCA，合计 30 层 CSA、31 层 HCA，窗口 128，CSA 选至多 1,024 个压缩条目 | Flash 与 Pro 的开头两层安排有差异 |
| [GLM-5.1](https://huggingface.co/zai-org/GLM-5.1/blob/main/config.json) | 78 层，MLA 潜变量维度 512，DSA 索引头 32，维度 128，选 2,048 | 该配置没有 5.2 的逐层索引共享数组 |
| [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json) | 78 层，21 层自行选取，57 层沿用上游索引。刷新层为 1、2、3、7、11、…、75 | `indexer_types` 中的 `full` 表示执行完整索引器，注意力仍只读取被选位置 |
| [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json) | 60 层，稀疏标志前三层为 0，随后 57 层为 1。每块 128，选 16 块，局部块数为 1 | 16 × 128 是选块槽位上限，因果边界、局部块和分组影响实际读取 |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) | 18 层 Gated DeltaNet，6 层全注意力。全注意力 8 个查询头、2 个 KV 头 | 小尺寸机制实验的候选模型，不能直接代表大 MoE |
| [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json) | 45 层线性，15 层全注意力。全注意力 32 个查询头、2 个 KV 头 | 线性层值头数由小模型的 16 变成 64，每层状态成本不同 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json) | 30 层线性，10 层全注意力。全注意力 16 个查询头、2 个 KV 头 | 三个 Qwen 配置都在第 4、8、12… 层安排全注意力 |
| [Kimi Linear 48B-A3B](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/config.json) | 20 层 KDA，7 层全注意力，后者位于 4、8、12、16、20、24、27 | 论文的 3∶1 主体节奏与发布模型的总层数比例略有差异 |
| [Kimi K2.6](https://huggingface.co/moonshotai/Kimi-K2.6/blob/main/config.json) | 61 层，KV 低秩维度 512，内容与旋转位置部分维度分别为 128 和 64 | 该配置没有 K3 的 KDA 层表 |
| [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) | 69 层 KDA，24 层 Gated MLA。第 4、8、…、92 和 93 层用全注意力 | 末两层连续使用 MLA，另有 AttnRes。不能从代际跑分分离各项收益 |
| [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) | 50 层 1,024 窗口，10 层全注意力。每第 6 层做全局读取，局部和全局的 KV 头数分别为 16 和 4 | 全局头维度 512，局部 256。按层数推算显存会遗漏这一差别 |

## 从代码核对四处容易误读的地方

### DeepSeek 的压缩与稀疏选择可以拆开

看 [V4 报告 §2.3、pp.24–25](https://arxiv.org/pdf/2606.19348v1#page=9) 和 [参考推理代码](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py)。`Compressor` 在压缩率 4 时采用重叠处理。`Attention` 仅在这一分支建立 `Indexer`。HCA 用 128 倍压缩，访问可用的压缩历史。两者都把局部窗口和压缩条目的位置合并。统计 `compress_ratios` 时，只取前 `num_hidden_layers` 项，避免把额外预测层算入主干。

**可检验的推导。** 令当前可见长度为 $t$，CSA 的历史条目数量为 $\lfloor t/4\rfloor$。参考实现的选择上限是 $\min(k,\lfloor t/4\rfloor)$。Flash 的历史条目第一次超过预算发生在第 2,052 个 token，Pro 在第 4,100 个 token。还应逐查询排除因果掩码对应的无效槽位。这意味着在 2,048 长度下原样复现 Flash 的 $k=512$，无法由该分支区分选择器好坏。压缩本身仍会改变模型。这个计数没有包含窗口、重叠和索引器流量，不能换算成加速比。

### GLM 把选哪些位置和如何利用位置分开

[GLM-5.2 模型卡](https://huggingface.co/zai-org/GLM-5.2) 采用 IndexShare 的表述，链接的论文标题为 [IndexCache](https://arxiv.org/abs/2603.12201v1)。[Transformers 参考实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py) 中，`skip_topk` 决定是否直接使用 `prev_topk_indices`。共享层依然使用自己的表示计算注意力。对比共享方式时，应分别统计重算索引、共享位置、共享 KV 三件事。配置无法单独确定线上服务采用的内核。

### Qwen 与 Kimi 的三个门有不同作用

[Qwen3.5 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) 将 `linear_attention` 映射到 `Qwen3_5GatedDeltaNet`。全注意力分支在输出投影前做 `attn_output * sigmoid(gate)`。前者的遗忘门控制历史状态衰减，写入强度控制当前关联的纠正幅度，后者控制读取结果有多少进入残差流。把它们统称为门控会令消融失去解释力。[Kimi K3 模型卡](https://huggingface.co/moonshotai/Kimi-K3) 与 `linear_attn_config` 一致，同时明确了 Gated MLA 与 AttnRes。沿深度的残差聚合和沿序列的注意力应分别讨论。

### Gemma 的局部与全局层还改变了表示

[Gemma 4 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) 中的 `use_alternative_attention` 由 `attention_k_eq_v` 与非滑窗层共同触发。31B IT 配置打开这一选项，`num_kv_shared_layers` 为 0。层内 K 与 V 的关系、分组查询的 KV 头共享、不同层复用 KV 是不同操作。比较窗口比例时需分离这些变量。

## 从发布配置能推断多少

以上模型分别把资源分配到原始位置、压缩位置、递归状态、全局读取层和索引计算。两个系列都采用接近每四层一次全局读取，值得设为共同基线。最优频率是否随任务、位置编码、上下文长度和训练预算变化，仍需同一骨干的对照。相关证据见 [Kimi Linear 与 GLM-5 的实验](evidence.md)。
