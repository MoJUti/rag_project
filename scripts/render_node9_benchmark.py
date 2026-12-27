"""从三份独立服务复测结果生成中文报告和矢量图，不连接数据库或模型。"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "storage/evaluations/zh_public_minibench_v0.1/reports"
FIGURE = "experiments/node9-vector-benchmark.svg"
PROFILES = {"default": "默认参数", "tuned": "单侧调优", "hnsw_matched": "双侧 HNSW"}
DB = {"chroma": "Chroma", "qdrant": "Qdrant"}
COLORS = ("#027561", "#3556B0")
INK, MUTED = "#142D35", "#536870"
K_VALUES = (1, 3, 5, 10)


def verify_group(report: dict, profile: str) -> tuple:
    """对照原始排名核算摘要，避免照搬配置名称里假定的质量结论。"""
    if report["profile"] != profile or tuple(report["k_values"]) != K_VALUES:
        raise ValueError("组别或检索深度不匹配")
    n, count = report["question_count"], report["chunk_count"]
    if n < 1 or count < 10 or report["fairness"]["distance"] != "cosine":
        raise ValueError("样本数量不足或距离函数不是 Cosine")
    if not report["fairness"]["same_cached_vectors"] or not report["fairness"]["same_query_order"]:
        raise ValueError("未复用相同缓存向量或查询顺序")
    references = []
    for key in DB:
        run = report[key]
        rows, latency = run["questions"], run["query_latency"]
        if run["build"]["count"] != count or len(rows) != n or len({r["question_id"] for r in rows}) != n:
            raise ValueError(f"{key} 写入条数或题目数量不符")
        if latency["sample_count"] != n * latency["measured_rounds"] or latency["p95_ms"] < latency["p50_ms"]:
            raise ValueError(f"{key} 延迟样本记录异常")
        if any(not math.isfinite(value) or value < 0 for value in measured(report, key)):
            raise ValueError(f"{key} 写入或查询耗时异常")
        exact, overlap = [], []
        for row in rows:
            ranked, target = row["ranked_chunk_ids"], row["exact_top_k_chunk_ids"]
            if any(len(seq) != 10 or len(set(seq)) != 10 for seq in (ranked, target)):
                raise ValueError(f"{key} 的 {row['question_id']} 排名有缺失或重复")
            exact.append(ranked[0] == target[0])
            overlap.append(len(set(ranked) & set(target)) / 10)
        fidelity = run["ann_fidelity"]
        if (round(statistics.fmean(exact), 6) != fidelity["exact_top_1_match_rate"]
                or round(statistics.fmean(overlap), 6) != fidelity["mean_exact_top_10_overlap"]):
            raise ValueError(f"{key} 近邻忠实度与逐题排名不符")
        for metric, value in run["summary"].items():
            if round(statistics.fmean(row["metrics"][metric] for row in rows), 6) != value:
                raise ValueError(f"{key} 指标 {metric} 与逐题结果不符")
        references.append(([(r["question_id"], r["query"], r["exact_top_k_chunk_ids"]) for r in rows],
                           latency["warmup_rounds"], latency["measured_rounds"]))
    if references[0] != references[1]:
        raise ValueError("两库的题目、精确排名或查询轮次不一致")
    return (report["dataset_id"], report["strategy"], report["embedding"], report["versions"],
            count, report.get("batch_size"), references[0])


def read_reports(directory: Path) -> dict:
    results = {}
    reference = None
    for profile in PROFILES:
        path = directory / f"node9_retest_{profile}_benchmark.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            actual = verify_group(data, profile)
            if reference and reference != actual:
                raise ValueError("三组数据的测试条件不一致，请核对重跑批次")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"复测报告校验失败，文件 {path.name}，原因 {exc}") from exc
        results[profile] = data
        reference = actual
    return results


def compare_rows(report: dict) -> list[tuple[dict, dict, int]]:
    """保持问题原有顺序，包含仅顺序变化而集合相同的题目。"""
    return [(a, b, len(set(a["ranked_chunk_ids"]) & set(b["ranked_chunk_ids"])))
            for a, b in zip(report["chroma"]["questions"], report["qdrant"]["questions"], strict=True)
            if a["ranked_chunk_ids"] != b["ranked_chunk_ids"]]


def measured(report: dict, db: str) -> tuple[float, float, float]:
    data = report[db]
    return data["build"]["write_seconds"], data["query_latency"]["p50_ms"], data["query_latency"]["p95_ms"]


def percent(value: float) -> str:
    return f"{value:.2%}"


def hits(run: dict, key: str) -> int:
    return sum(bool(row["metrics"][key]) for row in run["questions"])


def draw_chart(results: dict) -> str:
    """按列共用零起点比例尺，用标签直接标注数值和单位。"""
    report = results["default"]
    n, size, model = report["question_count"], report["chunk_count"], report["embedding"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="832" viewBox="0 0 1200 832" '
        'role="img" aria-labelledby="title desc" lang="zh-CN">',
        '<title id="title">Chroma 与 Qdrant 独立服务复测</title>',
        '<desc id="desc">各列按相同刻度比较三组写入和查询延迟，下方列出近邻忠实度与证据覆盖。</desc>',
        '<rect width="1200" height="832" fill="white"/>',
        '<g font-family="Segoe UI, Microsoft YaHei UI, Noto Sans CJK SC, sans-serif" '
        'style="font-variant-numeric:tabular-nums">',
    ]

    def text(x: int, y: int, content: str, size: int = 18, fill: str = INK,
             weight: int = 400, anchor: str = "start") -> None:
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(content)}</text>')

    def box(x: int, y: int, width: float, height: int, fill: str, radius: int = 0) -> None:
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" rx="{radius}" fill="{fill}"/>')

    text(34, 47, "Chroma 与 Qdrant 独立服务复测", 31, weight=700)
    text(34, 82, f"{size:,} 个切块   ·   {n} 道中文题   ·   {model['model']} / {model['dimensions']} 维   ·   Cosine",
         18, MUTED)
    for j, name in enumerate(DB.values()):
        box(880 + j * 150, 37, 17, 17, COLORS[j], 3)
        text(908 + j * 150, 53, name, 21, COLORS[j], 600)
    box(32, 108, 1136, 1, "#D8E1E4")
    text(36, 149, "耗时 ↓", 20, weight=700)
    labels = ("批量写入（秒）", "查询 P50（毫秒）", "查询 P95（毫秒）")
    scales = [max(measured(d, db)[i] for d in results.values() for db in DB) for i in range(3)]
    for i, label in enumerate(labels):
        text(296 + 300 * i, 149, label, 19, weight=600)
    for i, (profile, name) in enumerate(PROFILES.items()):
        top = 169 + i * 87
        text(36, top + 42, name, 18, weight=600)
        for j, db in enumerate(DB):
            y = top + j * 29 + 8
            text(186, y + 15, DB[db], 17, COLORS[j], 600)
            for col, value in enumerate(measured(results[profile], db)):
                x = 296 + col * 300
                box(x, y, 185, 16, "#EEF2F3", 4)
                box(x, y, 185 * value / (scales[col] or 1), 16, COLORS[j], 4)
                text(x + 259, y + 15, f"{value:.2f}", 18, INK, 600, "end")
        box(32, top + 74, 1136, 1, "#E1E8EB")
    text(36, 455, "每列从零开始，同列条形可直接比较。P50 为中位耗时，约 95% 的查询在 P95 所示时间内完成。", 17, MUTED)
    text(36, 515, "质量 ↑", 20, weight=700)
    headings = ("精确首位一致", "精确前十重合", "文档召回@10", "证据召回@10", "证据齐全题数")
    for i, name in enumerate(headings):
        text(430 + i * 181, 515, name, 17, MUTED, 600, "end")
    for i, (profile, name) in enumerate(PROFILES.items()):
        top = 533 + i * 86
        box(30, top, 1140, 79, "#F3F7F7" if i % 2 == 0 else "#FFFFFF", 8)
        text(44, top + 46, name, 18, weight=600)
        for j, db in enumerate(DB):
            run = results[profile][db]
            y = top + 29 + 32 * j
            text(186, y, DB[db], 17, COLORS[j], 600)
            fidelity, summary = run["ann_fidelity"], run["summary"]
            values = (percent(fidelity["exact_top_1_match_rate"]), percent(fidelity["mean_exact_top_10_overlap"]),
                      percent(summary["recall_at_10"]), percent(summary["evidence_recall_at_10"]),
                      f'{hits(run, "complete_evidence_hit_at_10")} / {n}')
            for col, value in enumerate(values):
                text(430 + col * 181, y, value, 18, INK, 600, "end")
    text(36, 811, "近邻忠实度对照穷举余弦排名。业务指标依据文档和原文标注核算，证据齐全要求前十块覆盖该题所有标注。", 17, MUTED)
    return "\n".join([*svg, "</g>", "</svg>", ""])


def _table(columns: str, rows: list[list[str]]) -> str:
    header = "| " + columns + " |"
    return "\n".join([header, "|" + " --- |" + " ---: |" * columns.count("|"),
                      *("| " + " | ".join(row) + " |" for row in rows)])


def _comparison(a: float, b: float) -> str:
    if math.isclose(a, b):
        return "两库相同"
    return f"{'Chroma' if a < b else 'Qdrant'} 低 {1 - min(a, b) / max(a, b):.1%}"


def conclusions(results: dict) -> str:
    report = results["hnsw_matched"]
    chroma, qdrant = report["chroma"], report["qdrant"]
    n = report["question_count"]
    durations = measured(report, "chroma"), measured(report, "qdrant")
    if all(a < b for a, b in zip(*durations, strict=True)):
        relative = [1 - a / b for a, b in zip(*durations, strict=True)]
        speed = (f"与 Qdrant 相比，Chroma 的写入耗时减少 {relative[0]:.1%}，"
                 f"查询 P50 降低 {relative[1]:.1%}，P95 降低 {relative[2]:.1%}")
    else:
        speed = "，".join(f"{name} {_comparison(a, b)}" for name, a, b in
                          zip(("写入耗时", "查询 P50", "查询 P95"), *durations, strict=True))
    headline = ("**本轮数据支持继续使用调优后的 Chroma，保留 Qdrant 作为可切换后端。**"
                if chroma["summary"] == qdrant["summary"]
                and durations[0][1] < durations[1][1] and durations[0][2] < durations[1][2]
                else "**按业务证据覆盖和查询尾延迟共同选择后端。**")
    default = hits(results["default"]["chroma"], "hit_at_10")
    tuned = hits(results["tuned"]["chroma"], "hit_at_10")
    c, q = ({r["question_id"] for r in report[db]["questions"] if not r["metrics"]["complete_evidence_hit_at_10"]}
            for db in DB)
    evidence = (f"双侧 HNSW 组中，两库都为 {n - len(c)}/{n} 题找齐了证据。"
                f"其余 {len(c)} 题完全相同，建议优先复核这些题的解析、切块边界和证据匹配。"
                if c == q and c else
                f"双侧 HNSW 组中，Chroma 有 {n - len(c)} 题找齐证据，Qdrant 有 {n - len(q)} 题找齐证据。")
    return (f"{headline} 双侧 HNSW 组中，{speed}。\n\n"
            f"Chroma 默认组的前十块命中了 {default}/{n} 题的相关文档，单侧调优组为 {tuned}/{n}。"
            + evidence)


def performance(results: dict) -> str:
    rows, ann, settings = [], [], []
    for profile, name in PROFILES.items():
        report = results[profile]
        a, b = (report[k]["build"] for k in DB)
        c, q = a["hnsw"], b["hnsw"]
        settings.append([name, f'{c["max_neighbors"]} / {c["ef_construction"]} / {c["ef_search"]}',
                         f'{q["m"]} / {q["ef_construct"]} / {"300" if profile == "hnsw_matched" else "默认"}',
                         f'{b["indexed_vectors_count"]:,}', str(b["segments_count"]),
                         f'{b["upload_seconds"]:.3f}', f'{b["index_seconds"]:.3f}'])
        for db, label in DB.items():
            run = report[db]
            seconds, p50, p95 = measured(report, db)
            rows.append([name, label, f"{seconds:.3f}", f'{run["build"]["ready_wait_seconds"]:.3f}',
                         f'{run["query_latency"]["mean_ms"]:.3f}', f"{p50:.2f}", f"{p95:.2f}"])
        diffs = compare_rows(report)
        n = report["question_count"]
        ann.append([name, *[percent(report[db]["ann_fidelity"][metric]) for db in DB
                            for metric in ("exact_top_1_match_rate", "mean_exact_top_10_overlap")],
                    percent(1 - sum(10 - shared for _, _, shared in diffs) / (10 * n)),
                    f"{n - len(diffs)}/{n}"])
    return "\n\n".join([
        "## 写入与查询性能",
        _table("组别 | 数据库 | 写入 s | 条数确认 s | 均值 ms | P50 ms | P95 ms", rows),
        "每次查询取前 10 个切块。记录客户端往返时间，包含序列化、网络和服务端查询。"
        "写入列不含最后核对条数的时间。Qdrant 双侧 HNSW 组单独等待建图，等待计入写入耗时。",
        "下表配置依次为每个节点的邻居数上限 M、建图搜索宽度、查询搜索宽度。Q 表示 Qdrant，上传与建图时间单位为秒。",
        _table("组别 | Chroma 配置 | Qdrant 配置 | Q 已索引向量 | Q 分段 | Q 上传 | Q 建图等待", settings),
        "默认参数组保留两库原设置。单侧调优组沿用节点 5 的小数据同质量调优方案，仅提高 Chroma 建图和搜索参数，目标是匹配当前小数据上的精确参考。"
        "Qdrant 已索引数为零时，结果反映小数据扫描行为。双侧 HNSW 组将 Qdrant 建图阈值从上传时的 50,000 KB 调至 1,000 KB，"
        "全扫阈值设为 10 KB，查询采用 `indexed_only=True`，建图完成后计时。Chroma 仅核对集合条数，未单独测量建图时间。",
        "## 近邻忠实度",
        _table("组别 | C 首位 | C 前十 | Q 首位 | Q 前十 | 跨库前十重合 | 跨库顺序全同", ann),
        "C 为 Chroma，Q 为 Qdrant。首位一致率与前十集合重合率均以全量 float32 余弦相似度排序为基准。"
        "跨库重合按两库各题前十交集计算，顺序全同要求十个切块逐位一致。"])


def business(results: dict) -> str:
    # 相同的指标行合并展示，仍保留每个组名与数据库的对应关系。
    grouped = {}
    for profile, name in PROFILES.items():
        for db, label in DB.items():
            summary = results[profile][db]["summary"]
            grouped.setdefault(tuple(sorted(summary.items())), []).append(f"{name} {label}")
    sections = ["## 业务检索质量",
                "每题以标注相关文档判定命中与召回。MRR 取首个相关切块的倒数名次均值，nDCG 按相关等级和位置评分，"
                "重复文档不重复计分。证据命中要求同一文档的一块文本覆盖标注引文至少 75% 的字符三元组，"
                "完整命中要求一题的全部引文均被覆盖。仅当全部汇总值相同时合并下表。"]
    for items, names in grouped.items():
        d = dict(items)
        rows = [[str(k), percent(d[f"hit_at_{k}"]), percent(d[f"recall_at_{k}"]), f'{d[f"ndcg_at_{k}"]:.4f}',
                 percent(d[f"evidence_recall_at_{k}"]), percent(d[f"complete_evidence_hit_at_{k}"])] for k in K_VALUES]
        sections += [f'**{"、".join(names)}**　MRR {d["mrr"]:.4f}',
                     _table("前 K 块 | 文档命中 | 文档召回 | nDCG | 证据召回 | 完整命中", rows)]
    return "\n\n".join(sections)


def differences(results: dict) -> str:
    rows = []
    regained = 0
    for profile, name in PROFILES.items():
        for a, b, common in compare_rows(results[profile]):
            left, right = a["metrics"], b["metrics"]
            if (profile == "default" and not left["hit_at_10"] and right["hit_at_10"]
                    and left["evidence_recall_at_10"] == right["evidence_recall_at_10"] == 0):
                regained += 1
            question = escape(" ".join(a["query"].split())).replace("|", "&#124;")
            rows.append([name, a["question_id"], question, f"{common}/10",
                         " / ".join(str(r["first_relevant_rank"] or "未命中") for r in (left, right)),
                         " / ".join(percent(r["evidence_recall_at_10"]) for r in (left, right)),
                         "相同" if left == right else "有变化"])
    if not rows:
        return "三组均没有跨库排名差异题。"
    note = (f"默认组有 {regained} 题仅 Qdrant 找到了相关文档，但两库都未在前十块中匹配到指定引文。"
            "这解释了文档命中率改善而证据召回率没有同步提高的现象。" if regained else "")
    return ("列出所有跨库前十排名有差异的题目。斜线两侧依次为 Chroma、Qdrant。最后一列比较该题在全部检索深度上的业务指标。\n\n"
            + _table("组别 | 编号 | 原问题 | 共同切块 | 首个相关名次 | 证据召回@10 | 业务指标", rows)
            + (f"\n\n{note}" if note else ""))


def render_report(results: dict) -> str:
    report = results["default"]
    sample = report["chroma"]["query_latency"]
    batch = report.get("batch_size")
    versions = report["versions"]
    return "\n\n".join([
        "# 节点 9 · Chroma 与 Qdrant 独立服务复测",
        conclusions(results),
        f"![三组独立服务在相同向量与查询上的性能、近邻忠实度和证据覆盖]({FIGURE})",
        "## 样本和口径",
        f'复用 `{report["dataset_id"]}` 中的 {report["question_count"]} 道题和 {report["chunk_count"]:,} 个 '
        f'`{report["strategy"]}` 切块，使用同一份 `{report["embedding"]["model"]}` / {report["embedding"]["dimensions"]} 维缓存向量。'
        f'每组每库对首题预热 {sample["warmup_rounds"]} 次，再按相同顺序串行查询 {sample["measured_rounds"]} 轮，'
        f'共 {sample["sample_count"]} 次。延迟取全部实测轮次，忠实度与业务指标仅取第一轮。'
        + (f"每批写入上限 {batch} 条。" if batch else ""),
        f'独立服务使用 `chromadb/chroma:1.5.9` 和 `qdrant/qdrant:v1.19.1`，'
        f'客户端版本分别为 `{versions["chromadb_client"]}` 和 `{versions["qdrant_client"]}`。'
        "本次只测向量检索，不计问题向量生成、BM25、重排、模型回答或前端渲染时间。",
        performance(results), business(results), "## 哪些题的前十排名发生了变化", differences(results),
        "## 解释边界",
        "写入载荷不同，Chroma 保存切块正文，Qdrant 保存切块编号与 Token 数。"
        "查询时 Chroma 返回编号与距离，Qdrant 带回编号字段。计时反映当前客户端和接口组合，不能直接推断底层引擎的纯计算速度。"
        "每组只建一次库，服务执行顺序固定，建图、缓存和主机负载可能引起波动。"
        "本轮没有复测资源峰值、并发吞吐、增量更新、大规模数据或最终回答正确率。"
        "上一轮结果见[节点 5 独立服务对比](05-Chroma与Qdrant独立服务对比.md)。",
        "## 复现",
        "本地已有三份 JSON 时，在项目根目录运行 `python scripts/render_node9_benchmark.py` 即可重建本页和配图。"
        "输入为 `storage/evaluations/zh_public_minibench_v0.1/reports/node9_retest_*_benchmark.json`。"
        "需要重测时先准备好缓存向量和两个独立服务，再分别执行以下命令。服务地址不同可另传 `--chroma-port` 与 `--qdrant-url`。"
        "每次会新建测试集合并刷新同组复测 JSON。",
        "```text\n" + "\n".join(f"python scripts/run_vector_server_benchmark.py --retest --profile {key}"
                                 for key in PROFILES) + "\npython scripts/render_node9_benchmark.py\n```"]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--output", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    try:
        results = read_reports(args.reports)
        report, chart = render_report(results), draw_chart(results)
        figure = args.output / FIGURE
        figure.parent.mkdir(exist_ok=True, parents=True)
        figure.write_text(chart, encoding="utf-8", newline="\n")
        (args.output / "节点9向量库复测.md").write_text(report, encoding="utf-8", newline="\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"生成复测报告失败，{exc}")


if __name__ == "__main__":
    main()
