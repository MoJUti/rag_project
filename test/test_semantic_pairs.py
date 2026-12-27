"""同证据异问法评测的冻结、缓存边界和计分。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from langchain_core.documents import Document

from retrieval.embedding_cache import EmbeddingCache
from scripts.evaluate_semantic_pairs import compare_pairs, embed_missing, load_pairs, rank_queries, read_vectors, summarize


class SemanticPairsTest(unittest.TestCase):
    lock = {"model": "test", "dimensions": 2, "per_route_k": 2, "final_k": 1, "rrf_k": 60,
            "profiles": ["bm25_char", "dense", "hybrid_char"]}

    def test_all_answerable_questions_have_frozen_and_distinct_variants(self):
        lock, pairs = load_pairs()
        self.assertEqual(lock["pair_count"], 19)
        self.assertEqual(len({row["query"] for row in pairs}), 19)
        for row in pairs:
            source = row["original"]
            self.assertTrue(source["evidence"] and source["answerable"])
            self.assertEqual(source["question_id"], "accept-v1-" + row["id"])
            self.assertNotEqual(row["query"], source["query"])

    def test_read_only_cache_rejects_changed_text_and_zero_vector(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sample.sqlite3"
            self.assertEqual(read_vectors(path, {"a": "原文"}, self.lock), {})
            self.assertFalse(path.exists())
            with EmbeddingCache(path) as cache:
                cache.put_many([("a", "原文", [0, 2], None), ("b", "另一题", [0, 0], None)], "test", 2)
            with self.assertRaisesRegex(ValueError, "缓存文本"):
                read_vectors(path, {"a": "新问法"}, self.lock)
            with self.assertRaisesRegex(ValueError, "全零"):
                read_vectors(path, {"b": "另一题"}, self.lock)
            np.testing.assert_array_equal(read_vectors(path, {"a": "原文"}, self.lock)["a"], [0, 1])

    @patch("scripts.evaluate_semantic_pairs.CompatibleEmbeddingClient")
    def test_only_missing_questions_sent_once_and_usage_persisted(self, client_type):
        client = client_type.return_value
        client.embed.side_effect = [([[1, 0]] * 10, 42), RuntimeError("不可回显的原始错误"), ([[1, 0]], 3)]
        texts = {f"q{i}": f"公开问题{i}" for i in range(11)}
        with tempfile.TemporaryDirectory() as root:
            path, usage = Path(root) / "questions.sqlite3", Path(root) / "usage.json"
            with self.assertRaisesRegex(RuntimeError, "q10") as caught:
                embed_missing(path, texts, self.lock, usage)
            self.assertNotIn("不可回显", str(caught.exception))
            self.assertEqual(len(read_vectors(path, texts, self.lock)), 10)
            self.assertEqual(json.loads(usage.read_text(encoding="utf-8"))["q0"]["tokens"], 42)
            embed_missing(path, texts, self.lock, usage)
            client.embed.assert_called_with(["公开问题10"], max_attempts=1)
            embed_missing(path, texts, self.lock, usage)
            self.assertEqual(client.embed.call_count, 3)
            self.assertEqual(client.close.call_count, 2)
            self.assertEqual(len(read_vectors(path, texts, self.lock)), 11)

    def test_missing_vectors_skip_whole_dense_group_preserving_lexical(self):
        docs = [Document(page_content=k, metadata={"chunk_id": k}) for k in ("a", "b")]
        lexical = {"char": Mock()}
        lexical["char"].get_candidates.return_value = docs
        vectors = {"q": np.array([0, 1])}
        ranked = rank_queries({"q": "问题", "r": "另一题"}, vectors, docs, np.eye(2), lexical, self.lock)
        self.assertEqual(ranked["bm25_char"], {"q": ["a"], "r": ["a"]})
        self.assertEqual(ranked["dense"], {})
        self.assertEqual(ranked["hybrid_char"], {})
        self.assertEqual(summarize({}, [], {}, {}, 10), {"status": "missing_vectors"})
        complete = rank_queries({"q": "问题"}, vectors, docs, np.eye(2), lexical, self.lock)
        self.assertEqual(complete["dense"]["q"], ["b"])
        self.assertEqual(complete["hybrid_char"]["q"], ["b"])

    def test_group_recall_does_not_count_partial_evidence_as_complete(self):
        source = {"answerable": True, "relevant_document_groups": [["a"], ["b"]],
                  "evidence": [{"document_ids": [k], "quote": k, "locator": {"type": "line"}}
                               for k in ("a", "b")]}
        result = summarize({"x": ["c"]}, [{"id": "x", "original": source}],
                           {"c": {"document_id": "A", "text": "a"}}, {"a": "A", "b": "B"}, 10)
        self.assertEqual(result["summary"]["evidence_recall_at_10"], 0.5)
        self.assertEqual(result["summary"]["complete_evidence_at_10"], 0)
        self.assertEqual(result["missed"], ["x"])

    def test_compare_tracks_changed_hits_and_skips_unmeasured_groups(self):
        old = {"status": "measured", "missed": ["a", "b"]}
        new = {"status": "measured", "missed": ["b", "c"]}
        pairs = [{"id": key, "type": "改述"} for key in "abc"]
        comparison = compare_pairs(old, new, pairs)
        self.assertEqual(comparison["by_type"]["改述"], {"pairs": 3, "original_hits": 1, "changed_hits": 1})
        self.assertEqual(comparison["gained"], ["a"])
        self.assertEqual(comparison["lost"], ["c"])
        self.assertEqual(comparison["both_missed"], ["b"])
        self.assertEqual(compare_pairs(old, {"status": "missing_vectors"}, pairs), {"status": "missing_vectors"})
