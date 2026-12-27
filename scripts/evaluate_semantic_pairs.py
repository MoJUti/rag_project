"""节点6同证据异问法对照。默认离线，仅在显式指定时补齐新问题的向量。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import statistics
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config
from ingestion.document_model import stable_document_id
from ingestion.storage import StorageLayout
from retrieval.compatible_embeddings import CompatibleEmbeddingClient
from retrieval.embedding_cache import EmbeddingCache, text_sha256
from retrieval.hybrid_retriever import HybridRetrieverService, rrf_fuse
from scripts.evaluate_embedded_retrieval import load_chunk_catalog
from scripts.evaluate_node6_acceptance import score_question, verify_question_hash
from scripts.run_chunking_benchmark import read_jsonl
from scripts.run_node6_rerank_eval import save_cache

DATASET = "zh_public_minibench_v0.1"
BUNDLE = ROOT / "data/eval" / DATASET


def load_pairs() -> tuple[dict, list[dict]]:
    folder = BUNDLE / "annotations"
    lock = json.loads((folder / "semantic_pairs_v1.lock.json").read_text(encoding="utf-8"))
    source = folder / "acceptance_questions_v1.jsonl"
    changed = folder / "semantic_pairs_v1.jsonl"
    verify_question_hash(source, lock["acceptance_sha256"])
    verify_question_hash(changed, lock["questions_sha256"])
    original = {row["question_id"].removeprefix("accept-v1-"): row
                for row in read_jsonl(source) if row["answerable"]}
    pairs = read_jsonl(changed)
    if len(pairs) != len(original) or len(pairs) != lock["pair_count"] or (
            {row["id"] for row in pairs} != set(original)):
        raise ValueError("改写题必须与全部可回答原题一一对应")
    return lock, [dict(row, original=original[row["id"]]) for row in pairs]


def read_vectors(path: Path, texts: dict[str, str], lock: dict) -> dict[str, np.ndarray]:
    """仅打开已落盘的评测快照，校验文本和向量后归一化，避免额外创建旧缓存文件。"""
    if not path.exists():
        return {}
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"评测缓存尚有未合并的写入，请先关闭写入进程：{path.name}")
    result = {}
    sql = "SELECT item_id, text_sha256, vector FROM embeddings WHERE model=? AND dimensions=?"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for key, digest, raw in db.execute(sql, (lock["model"], lock["dimensions"])):
            if key not in texts:
                continue
            if digest != text_sha256(texts[key]) or len(raw) != lock["dimensions"] * 4:
                raise ValueError(f"缓存文本或维度与冻结数据不一致：{key}")
            values = np.frombuffer(raw, dtype=np.float32)
            norm = np.linalg.norm(values)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError(f"缓存向量含非有限值或全零：{key}")
            result[key] = values / norm
    return result


def embed_missing(path: Path, texts: dict[str, str], lock: dict, usage_path: Path) -> None:
    """逐批保存新问法及服务端实际返回的用量，续跑跳过已有结果。"""
    cached = read_vectors(path, texts, lock)
    missing = [key for key in texts if key not in cached]
    if not missing:
        return
    usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}
    model, dimensions = lock["model"], lock["dimensions"]
    client = CompatibleEmbeddingClient(config.embedding_base_url, os.getenv("DASHSCOPE_API_KEY", ""),
                                       model, dimensions)
    with closing(client), EmbeddingCache(path) as cache:
        for start in range(0, len(missing), 10):
            batch = missing[start:start + 10]
            try:
                values, tokens = client.embed([texts[key] for key in batch], max_attempts=1)
            except (ValueError, RuntimeError) as exc:
                raise RuntimeError(f"新问法向量请求失败，首题 {batch[0]}，请检查百炼连接和配置后续跑"
                                   f"（{type(exc.__cause__ or exc).__name__}）") from None
            cache.put_many([(key, texts[key], vector, None) for key, vector in zip(batch, values, strict=True)],
                           model, dimensions)
            usage[batch[0]] = {"ids": batch, "tokens": tokens}
            save_cache(usage_path, usage)


def rank_queries(queries: dict[str, str], vectors: dict, docs: list[Document],
                 matrix: np.ndarray | None, lexical: dict, lock: dict) -> dict:
    """任一问题缺向量时，整组向量及融合结果均待测，避免只统计已成功的子集。"""
    count, final = lock["per_route_k"], lock["final_k"]
    dense_ready = matrix is not None and queries.keys() <= vectors.keys()
    results = {method: {} for method in lock["profiles"]}
    for key, query in queries.items():
        ranked = {f"bm25_{name}": service.get_candidates(query, count) for name, service in lexical.items()}
        if dense_ready:
            order = np.argsort(-(matrix @ vectors[key]), kind="stable")
            dense = [docs[i] for i in order[:count]]
            ranked["dense"] = dense
            for name in lexical:
                ranked[f"hybrid_{name}"] = rrf_fuse([dense, ranked[f"bm25_{name}"]], final, lock["rrf_k"])
        for method, rows in ranked.items():
            results[method][key] = [doc.metadata["chunk_id"] for doc in rows[:final]]
    return results


def summarize(ranks: dict, pairs: list[dict], catalog: dict, mapping: dict, final_k: int) -> dict:
    if not ranks:
        return {"status": "missing_vectors"}
    scores = {}
    for pair in pairs:
        key = pair["id"]
        metrics = score_question(pair["original"], ranks[key], catalog, mapping)
        # 原评分器按传入切块评分，只在返回值名称里固定写了旧的 @6。
        scores[key] = {name.replace("_at_6", f"_at_{final_k}"): value for name, value in metrics.items()}
    missed = [key for key, row in scores.items() if not row[f"complete_evidence_at_{final_k}"]]
    averages = {metric: round(statistics.fmean(row[metric] for row in scores.values()), 6)
                for metric in next(iter(scores.values()))}
    return {"status": "measured", "summary": averages, "missed": missed,
            "scores": scores, "ranked_chunk_ids": ranks}


def compare_pairs(original: dict, changed: dict, pairs: list[dict]) -> dict:
    if any(group["status"] != "measured" for group in (original, changed)):
        return {"status": "missing_vectors"}
    before, after = set(original["missed"]), set(changed["missed"])
    by_type = {}
    for row in pairs:
        group = by_type.setdefault(row["type"], {"pairs": 0, "original_hits": 0, "changed_hits": 0})
        group["pairs"] += 1
        group["original_hits"] += row["id"] not in before
        group["changed_hits"] += row["id"] not in after
    return {"status": "measured", "lost": sorted(after - before), "gained": sorted(before - after),
            "both_missed": sorted(before & after), "by_type": by_type}


def main(embed: bool = False) -> None:
    lock, pairs = load_pairs()
    layout = StorageLayout.from_env(ROOT).evaluation(DATASET)
    catalog = load_chunk_catalog(layout.chunks / "structure_aware_v1")
    if hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest() != lock["catalog_sha256"]:
        raise ValueError("结构感知切块已变化，不能与冻结的问题向量和语料混用")
    mapping = {row["item_id"]: stable_document_id(row["sha256"]) for row in read_jsonl(BUNDLE / "manifest.jsonl")}
    corpus = {key: catalog[key]["text"] for key in sorted(catalog)}
    docs = [Document(page_content=text, metadata={"chunk_id": key}) for key, text in corpus.items()]
    lexical = {name: HybridRetrieverService(lambda *_: [], lambda: docs, lambda: len(docs),
                                            strategy_id="bm25", tokenizer_id=name)
               for name in ("char", "mixed")}
    folder = layout.embeddings / f"{lock['model']}-{lock['dimensions']}"
    chunks = read_vectors(folder / "embeddings.sqlite3", corpus, lock)
    matrix = np.stack([chunks[key] for key in corpus]) if len(chunks) == len(corpus) else None
    original = {row["id"]: row["original"]["query"] for row in pairs}
    changed = {row["id"]: row["query"] for row in pairs}
    old_texts = {"accept-v1-" + key: text for key, text in original.items()}
    old = read_vectors(folder / "acceptance_v1_embeddings.sqlite3", old_texts, lock)
    new_path = folder / "semantic_pairs_v1_embeddings.sqlite3"
    request_error = None
    if embed:
        if matrix is None or len(old) != len(original):
            raise ValueError("请先补齐公开评测切块与原题向量，未发起新问题请求")
        try:
            embed_missing(new_path, changed, lock, layout.reports / "semantic_pairs_v1_usage.json")
        except RuntimeError as exc:
            # 外部服务故障不丢弃离线对照，保存后仍明确报告失败。
            request_error = exc
    new = read_vectors(new_path, changed, lock)
    report = {"identity": lock, "cached": {"chunks": len(chunks), "original": len(old), "changed": len(new)}}
    for group, queries, vectors in (("original", original, {k.removeprefix("accept-v1-"): v for k, v in old.items()}),
                                    ("changed", changed, new)):
        results = rank_queries(queries, vectors, docs, matrix, lexical, lock)
        report[group] = {method: summarize(ranks, pairs, catalog, mapping, lock["final_k"])
                         for method, ranks in results.items()}
        for method, row in report[group].items():
            print(group, method, row.get("summary", row["status"]), row.get("missed", ""))
    report["comparison"] = {method: compare_pairs(report["original"][method], report["changed"][method], pairs)
                            for method in lock["profiles"]}
    output = layout.reports / "semantic_pairs_v1_report.json"
    save_cache(output, report)
    print(output)
    if request_error:
        raise request_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed-missing", action="store_true", help="通过百炼补齐缺失的新问题向量，可能产生费用")
    main(parser.parse_args().embed_missing)
