# 检索范围与证据标准

[返回综述](README.md) · [纳入论文](papers.md) · [模型来源清单](model-sources.csv)

检索日为 2026 年 12 月 14 日。本文采用分层目的抽样，目标是比较不同架构的研究问题、证据和代价。主体覆盖 2022 年以来的自回归语言模型，补充较早的架构来源。原始研究、作者技术报告和发布实现优先。视觉、双向编码、翻译与系统论文仅用于方法起源或必要对照。

## 发现途径

| 来源 | 检索方式 | 用途和限制 |
| --- | --- | --- |
| [arXiv](https://arxiv.org/search/) 第一轮 | 20 组标题检索，每组按最近公告顺序取至多 50 项。820 条记录去重后 720 个 ID | 其中 561 个提交于 2026 年，近期偏重显著。搜索页解析到的最晚提交日期为 12 月 11 日 |
| arXiv 补查 | 9 组针对架构分支和模型报告中出现的术语的标题查询。181 条记录去重后 167 个 ID，与第一轮重叠 35 个 | 两轮合计 852 个不同 ID，包含跨领域命中。此数字只表示候选池大小 |
| ICML 目录 | [2022](https://proceedings.mlr.press/v162/)、[2023](https://proceedings.mlr.press/v202/)、[2024](https://proceedings.mlr.press/v235/)、[2025](https://proceedings.mlr.press/v267/) 四卷共解析 9,001 个标题，宽泛词表命中 480 项 | 补充 Perceiver AR、LESS、结构化打分、因果检索、XAttention 等。只检查了这四卷，其他会议的目录覆盖不完整 |
| 代表作和引文追溯 | 从论文的相关工作、实验基线和模型卡补查方法起源、后继与反证 | 补充漏检的历史论文。会议论文和同一 arXiv 论文合并处理 |
| 发布配置与实现 | 13 个语言主干配置、3 份模型卡和 4 个参考实现 | 核对层数、状态与索引语义，未运行远端代码。保留发布地址、实际下载地址和原始内容 SHA-256 |

不同来源有交集。通过上述途径取得 94 份 PDF，76 篇进入[阅读索引](papers.md)。其余包括错误领域命中、背景综述和暂未纳入的相近研究。XAttention 的会议 PDF 下载超时后，按题名从 arXiv 补取。该单篇定位未计入两轮标题查询。PDF 提取采用保留版面的文本，部分字体或多栏会导致顺序和符号错乱。数字按表头、所在段落和同表对照核查，对精密推导与后续引用应再看排版原件。

## 查询记录

下列短语各占一次查询，多段引号同属一组。arXiv 参数为 `searchtype=title`、`order=-announced_date_first`、`size=50`。网页会随日期更新。

<details>
<summary>第一轮 20 组</summary>

```text
"linear attention"
"sparse attention"
"attention" "language models"
"hybrid attention"
"KV cache"
"attention" "retrieval"
"attention" "gating"
"attention" "normalization"
"latent attention"
"delta net"
"attention" "compression"
"attention" "expressivity"
"state space" "language models"
"long context" "attention"
"attention" "memory"
"attention" "benchmark"
"Kimi Linear"
"DeepSeek" "V4"
"gated attention"
"attention" "position"
```

</details>

<details>
<summary>后续 9 组与会议目录词表</summary>

```text
"index" "sparse attention"
"indexer"
"hybrid" "recurrent" "attention"
"hybrid" "linear" "attention"
"layer" "sparse attention"
"compressed attention"
"hybrid" "position" "attention"
"IndexShare"
"attention residuals"
```

会议目录以不区分大小写的正则初筛。

```text
\b(attention|transformers?|recurrent|state space|long[ -]context|kv[ -]cache|mamba|sequence models?)\b
```

</details>

## 阅读与判断

1. 先按多个架构方向收集工作，兼顾早期机制与近期证据，再查看交叉对照。只在检索页出现的标题或摘要不支撑技术结论。
2. [阅读索引](papers.md) 给出每篇的重点查阅位置。阅读范围有差异，起源论文以方法章节为主。[实验页](evidence.md) 进一步核查了会影响判断的关键表格与反例。没有逐字通读全部论文，也未复现作者训练。
3. 区分同一骨干的控制实验、跨模型观察、理论假设和部署配置。估算的 FLOPs、内核耗时和端到端测量分开报告。预印本链接本身不意味着通过同行评审。
4. arXiv 的版本日期取 PDF 标记，初次提交日期可能更早。动态网页、镜像时间差和索引延迟都会产生遗漏。引用时可用版本号或哈希检查变化。
5. 任何“仍需验证”的判断只适用于本轮样本。近期工作和最熟悉的模型家族覆盖较多，缺少相等密度的跨会议、跨语种查新，不能据此主张首创、给论文数量做趋势统计或评定模型总排名。
