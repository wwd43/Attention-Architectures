"""Build the Markdown index and BibTeX library from catalog.csv, entirely offline."""

import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOPIC_QUESTIONS = {
    "origins": "从生成时回看源句，到每一层都能读上下文，发生了什么？",
    "weights": "改变分数、概率或读取后的输出，各有什么效果？",
    "positions": "相隔多远的两个位置仍能正确匹配？",
    "sparse": "怎样挑出少量值得精读的位置，又怎样发现漏选？",
    "compression": "压缩序列和压缩查询分别丢掉了哪些自由度？",
    "cache": "每个历史位置需要存几组键值、多少字节？",
    "sharing": "多层共用键值、候选位置或索引表示有什么差别？",
    "linear": "什么相似度能让历史先汇总、再接受查询？",
    "delta": "同一条事实被多次改写时，怎样遗忘与纠错？",
    "memory": "何时需要额外的槽位、检索库、时间层级或在线更新？",
    "ssm": "哪类递推可以展开成结构化注意力？",
    "hybrid": "哪些层构造查询，哪些层需要逐位置读取？",
    "systems": "怎样让减少的计算与访存变成实际加速？",
    "interpretation": "高权重或有规律的头是否真的影响预测？",
    "eval": "从精确复制到多证据推理，有效长度怎样变化？",
    "vision": "图像块、视频帧与文本在何处交换信息？",
    "structured": "图邻接关系和流式输入怎样限制可见范围？",
}
VENUES = {
    "AAAI": "Proceedings of the AAAI Conference on Artificial Intelligence",
    "ACL": "Proceedings of the Annual Meeting of the Association for Computational Linguistics",
    "COLM": "Conference on Language Modeling",
    "CVPR": "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition",
    "ECCV": "Computer Vision -- ECCV",
    "EMNLP": "Proceedings of the Conference on Empirical Methods in Natural Language Processing",
    "EMNLP-IJCNLP": "Proceedings of EMNLP-IJCNLP",
    "Findings of EMNLP": "Findings of the Association for Computational Linguistics: EMNLP",
    "ICCV": "Proceedings of the IEEE/CVF International Conference on Computer Vision",
    "ICLR": "International Conference on Learning Representations",
    "ICML": "Proceedings of the International Conference on Machine Learning",
    "IEEE TPAMI": "IEEE Transactions on Pattern Analysis and Machine Intelligence",
    "JMLR": "Journal of Machine Learning Research",
    "MLSys": "Proceedings of Machine Learning and Systems",
    "NAACL": "Proceedings of NAACL-HLT",
    "NeurIPS": "Advances in Neural Information Processing Systems",
    "SOSP": "Proceedings of the Symposium on Operating Systems Principles",
    "TACL": "Transactions of the Association for Computational Linguistics",
    "WACV": "Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision",
}
VENUE_FIELDS = {"article": "journal", "inproceedings": "booktitle", "techreport": "institution"}
DATE_LABELS = {"arxiv": "", "article": " · 刊", "inproceedings": " · 会", "techreport": " · 报告"}
ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})")


def load_records():
    with (HERE / "catalog.csv").open(encoding="utf-8-sig", newline="") as source:
        records = list(csv.DictReader(source))
    seen = defaultdict(set)
    topics = {}
    for line, row in enumerate(records, 2):
        if None in row or None in row.values():
            raise ValueError(f"catalog.csv line {line} has an unexpected number of columns")
        for field in ("key", "group", "topic", "label", "focus", "year", "title", "authors", "kind", "url"):
            if not row[field].strip():
                raise ValueError(f"catalog.csv line {line} requires {field}")
        if topics.setdefault(row["group"], row["topic"]) != row["topic"]:
            raise ValueError(f"Conflicting topic names for {row['group']}")
        if row["kind"] == "misc":
            if not row["arxiv"] or (row["venue"] and not row["venue"].endswith(" Workshop")):
                raise ValueError(f"Check preprint or workshop metadata for {row['key']}")
        elif row["kind"] not in VENUE_FIELDS or not row["venue"]:
            raise ValueError(f"Check publication metadata for {row['key']}")
        if row["venue"]:
            if not re.fullmatch(r"\d{4}", row["pub_year"]):
                raise ValueError(f"Missing publication year for {row['key']}")
        elif row["pub_year"] or row["url"] != f"https://arxiv.org/abs/{row['arxiv']}":
            raise ValueError(f"Inconsistent arXiv source for {row['key']}")
        if not re.fullmatch(r"0[1-9]|1[0-2]", row["month"]):
            raise ValueError(f"Invalid month for {row['key']}")
        if row["date_source"] not in DATE_LABELS:
            raise ValueError(f"Unknown date source for {row['key']}")
        if row["date_source"] == "arxiv":
            if not row["arxiv"]:
                raise ValueError(f"Missing arXiv ID for {row['key']}")
        elif row["date_source"] != row["kind"] or row["year"] != row["pub_year"]:
            raise ValueError(f"Inconsistent date source for {row['key']}")
        if row["openreview"] and not re.fullmatch(r"https://openreview\.net/forum\?id=[\w-]+", row["openreview"]):
            raise ValueError(f"Invalid OpenReview forum for {row['key']}")
        if not re.fullmatch(r"[a-z0-9-]+", row["key"]) or not re.fullmatch(r"\d{4}", row["year"]):
            raise ValueError(f"Check key and year on line {line}")
        for field in ("key", "title", "arxiv", "doi", "url", "openreview"):
            value = row[field].strip()
            if field not in ("url", "openreview"):
                value = value.casefold()
            if field == "title":
                value = re.sub(r"\W", "", unicodedata.normalize("NFKC", value))
            if value and value in seen[field]:
                raise ValueError(f"Duplicate {field} on line {line} ({row[field]})")
            seen[field].add(value)
        if row["arxiv"] and not re.fullmatch(r"\d{4}\.\d{4,5}", row["arxiv"]):
            raise ValueError(f"Use a version-free arXiv ID for {row['key']}")
        if row["reading_url"] and ARXIV_URL.findall(row["reading_url"]) != [row["arxiv"]]:
            raise ValueError(f"Wrong reading version for {row['key']}")
    return records


def notes(row):
    for route in row["routes"].split():
        yield f"路线 {route}", f"attention-history/lineages.md#route-{route}"
    if row["note"]:
        yield "精读", f"attention-history/history.md#note-{row['note']}"
    if row["conference"]:
        yield "主会解读", f"attention-history/venues-2026.md#paper-{row['conference']}"
    if row["supplement"]:
        yield "专题", f"attention-history/extensions.md#{row['supplement']}"
    if row["causal"] == "yes":
        yield "阅读定位", f"causal-attention/papers.md#{row['key']}"


def check_references(records):
    docs = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
            for p in (ROOT / "reviews").rglob("*") if p.suffix in {".md", ".svg"}}
    docs["README.md"] = (ROOT / "README.md").read_text(encoding="utf-8")
    known = {row["arxiv"] for row in records}
    sources = {row[field] for row in records for field in ("url", "openreview")}
    for filename, text in docs.items():
        missing = set(ARXIV_URL.findall(text)) - known
        for url in re.findall(r'https://[^\s)"<>#]+', text):
            if re.search(r"/virtual/\d{4}/poster/|proceedings.mlr.press/v\d+/[^/]+.html|"
                         r"aclanthology.org/|openaccess.thecvf.com/|openreview.net/forum|"
                         r"doi.org/10\.|cdn.openai.com/.*\.pdf", url) and url not in sources:
                missing.add(url)
        if missing:
            raise ValueError(f"Unlisted papers in {filename}: {sorted(missing)}")
    for row in records:
        for _, ref in notes(row):
            filename, anchor = ref.split("#")
            if docs["reviews/" + filename].count(f'name="{anchor}"') != 1:
                raise ValueError(f"Missing or duplicate target {ref}")


def source_label(row):
    if not row["venue"]:
        return f"arXiv {row['arxiv']}"
    label = f"{row['venue']} {row['pub_year']}"
    return label + " 技术报告" if row["kind"] == "techreport" else label


def source_links(row):
    links = [f"[{source_label(row)}]({row['url']})"]
    if row["arxiv"] and row["venue"]:
        url = f"https://arxiv.org/abs/{row['arxiv']}"
        label = f"arXiv {row['arxiv']}"
        if url == row["url"]:
            return f"{source_label(row)} · [{label}]({url})"
        links.append(f"[{label}]({url})")
    return " · ".join(links)


def source_summary(records):
    years = defaultdict(list)
    for row in records:
        period = row["year"] if row["year"] >= "2023" else "1992–2022"
        years[period].append(row)
    counts = Counter(row["kind"] for row in records)
    formal = counts["inproceedings"] + counts["article"]
    both = sum(bool(row["arxiv"]) for row in records if row["kind"] in ("inproceedings", "article"))
    lines = [f"**{formal} 篇有会议或期刊出处**（{formal / len(records):.1%}），其中 {both} 篇也有 arXiv 版本。"
             "同一工作只计一次。", "",
             "| 年表分组 | 会议论文 | 期刊 | Workshop | 技术报告 | 仅登记 arXiv | 合计 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for period, items in [*sorted(years.items()), ("合计", records)]:
        totals = Counter(row["kind"] for row in items)
        workshops = sum(row["venue"].endswith(" Workshop") for row in items)
        lines.append(f"| {period} | {totals['inproceedings']} | {totals['article']} | {workshops} | "
                     f"{totals['techreport']} | {totals['misc'] - workshops} | {len(items)} |")
    return "\n".join(lines)


def check_homepage(records):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    if source_summary(records) not in text:
        raise ValueError("Update the source counts in README.md using papers/README.md")
    for row in records:
        key = row["key"]
        prefix = f'| {row["year"]}-{row["month"]}{DATE_LABELS[row["date_source"]]} | <a name="{key}"></a>'
        suffix = f"](papers/README.md#{key})<br>{source_links(row)} | "
        if text.count(prefix) != 1 or text.count(suffix) != 1:
            raise ValueError(f"Check date or source links for {key} in README.md")


def markdown_row(row):
    author, *others = row["authors"].split(" and ")
    if others:
        author += " 等"
    links = [source_label(row)]
    if row["arxiv"] and row["venue"]:
        links.append(f"[arXiv {row['arxiv']}](https://arxiv.org/abs/{row['arxiv']})")
    if row["openreview"] and row["openreview"] != row["url"]:
        links.append(f"[OpenReview]({row['openreview']})")
    refs = [f"[{label}](../reviews/{path})" for label, path in notes(row)]
    date = f"{row['year']}-{row['month']}{DATE_LABELS[row['date_source']]}"
    return (f'| <a name="{row["key"]}"></a>{date}<br>**{row["label"]}** '
            f"| [{row['title']}]({row['url']})<br>{author} · {' · '.join(links)} "
            f"| {row['focus']}<br>{' · '.join(refs)} |")


def markdown(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["group"]].append(row)
    lines = ["# Attention 论文总表", "",
             "[返回首页](../README.md) · [筛选 CSV](catalog.csv) · [引用 BibTeX](attention.bib) · "
             "[按年查发展史](../reviews/attention-history/papers.md) · [按实验查因果注意力](../reviews/causal-attention/papers.md)", "",
             f"共 **{len(records)} 篇**论文与技术报告，分为 **{len(groups)} 个方向**。每篇选一个主方向，相关路线和原文定位可交叉查阅。"
             "页内搜索支持方法简称、原题、首位作者与 arXiv 编号。", "",
             '<a name="sources"></a>', "", "## 文献来源", "", source_summary(records), "",
             "按年表年月分组。左列默认用 arXiv 首次提交月，「会」「刊」「报告」标出采用的会议、期刊或报告月份。"
             "题名链接指向引用版本，BibTeX 采用该版本的署名和年份。", "",
             "会议论文含主会和 Findings，以会议名单或论文集为准，Workshop 单列。仅登记 arXiv 表示当前题录只引用预印本，后续录用或出版情况待核实。"
             "[排序与版本示例](../README.md#sources)", "",
             "[怎样维护与去重](../CONTRIBUTING.md#catalog) · [七条补充路线](../reviews/attention-history/extensions.md) · "
             "[2026 主会选读](../reviews/attention-history/venues-2026.md)", "", '<a name="topics"></a>', "",
             "## 按问题检索", "", "| 方向 | 篇数 | 研究问题 |", "| --- | ---: | --- |"]
    for group, items in groups.items():
        question = TOPIC_QUESTIONS.get(group, items[0]["focus"])
        lines.append(f"| [{items[0]['topic']}](#{group}) | {len(items)} | {question} |")
    for group, items in groups.items():
        lines.extend(["", f'<a name="{group}"></a>', "", f"## {items[0]['topic']}（{len(items)}）", "",
                      "| 时间与方法 | 题名、作者与来源 | 研究内容与笔记 |", "| --- | --- | --- |"])
        lines.extend(markdown_row(row) for row in sorted(items, key=lambda r: (r["year"], r["month"], r["key"])))
        lines.extend(["", "[返回方向列表](#topics)"])
    return "\n".join(lines) + "\n"


def bibtex(row):
    authors = row["authors"].split(" and ")
    if authors[0].endswith((" Team", "-Team", "-AI")):
        authors[0] = "{" + authors[0] + "}"
    title = row["title"].replace("n²", "$n^2$").replace("H₂O", "H$_2$O")
    fields = {"title": "{" + title + "}", "author": " and ".join(authors), "year": row["pub_year"] or row["year"]}
    if row["kind"] in VENUE_FIELDS:
        fields[VENUE_FIELDS[row["kind"]]] = VENUES.get(row["venue"], row["venue"])
    elif row["venue"]:
        fields["howpublished"] = row["venue"]
    if "proceedings.mlr.press/" in row["url"]:
        fields["series"] = "Proceedings of Machine Learning Research"
    fields.update(volume=row["volume"], number=row["issue"], pages=row["pages"].replace("-", "--"), doi=row["doi"])
    if row["arxiv"]:
        fields.update(archivePrefix="arXiv", eprint=row["arxiv"])
    fields["url"] = row["url"]
    lines = [f"@{row['kind']}{{{row['key']},"]
    for name, value in fields.items():
        if value:
            if name not in {"url", "doi"}:
                value = re.sub(r"([&%#])", r"\\\1", value)
            lines.append(f"  {name} = {{{value}}},")
    return "\n".join(lines) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate without writing files")
    args = parser.parse_args()
    records = load_records()
    check_references(records)
    outputs = {"README.md": markdown(records), "attention.bib": "\n".join(map(bibtex, records))}
    for filename, content in outputs.items():
        path = HERE / filename
        if path.exists() and path.read_text(encoding="utf-8") == content:
            continue
        if args.check:
            raise SystemExit(f"Out of date: {filename}. Run python papers/build.py")
        path.write_bytes(content.encode("utf-8"))
    if args.check:
        check_homepage(records)
    print(f"Verified {len(records)} papers, Markdown and BibTeX.")


if __name__ == "__main__":
    main()
