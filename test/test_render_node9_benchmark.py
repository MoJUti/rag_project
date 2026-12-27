"""用独立样本验证复测报告，不依赖本机缓存或在线服务。"""

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

from scripts.render_node9_benchmark import PROFILES, draw_chart, read_reports, render_report


def example() -> dict:
    metrics = {"mrr": 1, "first_relevant_rank": 1}
    for k in (1, 3, 5, 10):
        for metric in ("hit", "recall", "ndcg", "evidence_recall", "complete_evidence_hit"):
            metrics[f"{metric}_at_{k}"] = 1
    row = {"question_id": "test", "query": "A | B < C", "ranked_chunk_ids": list(range(10)),
           "exact_top_k_chunk_ids": list(range(10)), "metrics": metrics}
    run = {
        "questions": [row],
        "summary": {k: v for k, v in metrics.items() if k != "first_relevant_rank"},
        "ann_fidelity": {"exact_top_1_match_rate": 1, "mean_exact_top_10_overlap": 1},
        "query_latency": {"sample_count": 2, "measured_rounds": 2, "warmup_rounds": 1,
                          "p50_ms": 2.1, "p95_ms": 3.5, "mean_ms": 2.8},
        "build": {"count": 15, "write_seconds": 5.2, "ready_wait_seconds": 0.2,
                  "hnsw": {"max_neighbors": 32, "ef_construction": 200, "ef_search": 200}},
    }
    other = deepcopy(run)
    other["build"].update(hnsw={"m": 32, "ef_construct": 200}, indexed_vectors_count=15, segments_count=2,
                          upload_seconds=5, index_seconds=0.2)
    return {
        "profile": "default", "dataset_id": "demo", "strategy": "structure_aware_v1", "batch_size": 3,
        "fairness": {"distance": "cosine", "same_cached_vectors": True, "same_query_order": True},
        "question_count": 1, "chunk_count": 15, "k_values": [1, 3, 5, 10],
        "embedding": {"model": "A&B", "dimensions": 5},
        "versions": {"chromadb_client": "1", "qdrant_client": "2"},
        "chroma": run, "qdrant": other,
    }


class BenchmarkRenderTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = example()
        for name in PROFILES:
            self.save({**self.data, "profile": name})

    def save(self, report: dict) -> None:
        path = self.root / f'node9_retest_{report["profile"]}_benchmark.json'
        path.write_text(json.dumps(report), encoding="utf-8")

    def test_renders_report_and_parseable_svg_without_real_files(self) -> None:
        data = read_reports(self.root)
        report = render_report(data)
        self.assertIn("三组均没有跨库排名差异题", report)
        graph = ET.fromstring(draw_chart(data))
        labels = "".join(graph.itertext())
        self.assertIn("A&B", labels)
        self.assertIn("5.20", labels)
        self.assertIn("3.50", labels)
        for name in PROFILES.values():
            self.assertIn(name, labels)

    def test_distinguishes_changed_order_from_changed_membership(self) -> None:
        ids = self.data["qdrant"]["questions"][0]["ranked_chunk_ids"]
        ids[1], ids[2] = ids[2], ids[1]
        self.save(self.data)
        text = render_report(read_reports(self.root))
        self.assertIn("A &#124; B &lt; C | 10/10", text)
        self.assertIn("100.00% | 0/1", text)
        ids[-1] = 12
        self.data["qdrant"]["ann_fidelity"]["mean_exact_top_10_overlap"] = 0.9
        self.save(self.data)
        report = render_report(read_reports(self.root))
        self.assertIn("9/10", report)
        self.assertIn("90.00%", report)

    def test_rejects_stale_summaries_and_mixed_conditions(self) -> None:
        self.data["chroma"]["ann_fidelity"]["exact_top_1_match_rate"] = 0.8
        self.save(self.data)
        with self.assertRaisesRegex(ValueError, "近邻忠实度"):
            read_reports(self.root)
        self.save({**example(), "batch_size": 20})
        with self.assertRaisesRegex(ValueError, "测试条件不一致"):
            read_reports(self.root)

    def test_missing_report_has_filename(self) -> None:
        with self.assertRaisesRegex(ValueError, "node9_retest_default_benchmark.json"):
            read_reports(self.root / "missing")
