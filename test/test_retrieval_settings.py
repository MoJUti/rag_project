"""检索选项的真实生效、候选来源和并发请求隔离。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from core import config
from generation.observability import stream_with_trace
from generation.rag_service import RagService
from retrieval.pipeline import RERANKER_FACTORIES
from retrieval.query_resolution import QUERY_RESOLVER_FACTORIES, QueryResolution
from retrieval.qwen_reranker import RerankResult
from retrieval.settings import RetrievalSettings, retrieval_options
from test.test_evidence_expansion import chunk, seed
from test.test_grounded_answers import FakeVectorService


class RetrievalSettingsTest(unittest.TestCase):
    def setUp(self) -> None:
        defaults = patch.multiple(config, retrieval_strategy="hybrid_rrf", bm25_tokenizer="char",
                                  query_resolution_strategy="original", rerank_strategy="none",
                                  evidence_expansion="none", evidence_chunks_directory="",
                                  hybrid_final_k=10, rerank_candidate_k=40)
        keys = patch.dict(os.environ, DASHSCOPE_API_KEY="test-dash", ZHIPU_API_KEY="test-zhipu")
        for item in (defaults, keys):
            item.start()
            self.addCleanup(item.stop)
        docs = [Document(page_content=text, metadata={"chunk_id": str(i), "source": "报告.md",
                                                      "private": "不该出现在候选的字段"})
                for i, text in enumerate(["甲合同", "乙发票", "丙通知", "丁报表"])]
        self.store = FakeVectorService(docs)
        self.store.backend_name = "chroma"
        self.store.get_scored_vector_docs = Mock(side_effect=lambda q, k: list(zip(docs[:k], [0.2, 0.4, 0.5, 0.6])))
        self.store.get_vector_docs = Mock(side_effect=AssertionError("不应重查向量"))
        self.service = RagService(self.store, RunnableLambda(lambda _: "已核对。[S1]"),
                                  history_factory=lambda _: InMemoryChatMessageHistory())

    def ask(self, session: str, **options: str | int) -> dict:
        run = config.build_session_config(session)
        if options:
            run["configurable"]["retrieval"] = options
        report = {}
        answer = "".join(stream_with_trace(self.service, "通知", run, report))
        self.assertIn("[S1]", answer)
        return report

    def test_trace_scores_and_true_rerank_movement(self) -> None:
        reranker = Mock()
        reranker.rerank.return_value = RerankResult([2, 1, 0], 20, "req", [0.9, 0.7, 0.3])
        with patch.dict(RERANKER_FACTORIES, {"qwen3.7-text-rerank": lambda: reranker}):
            report = self.ask("hybrid", rerank_strategy="qwen3.7-text-rerank",
                              hybrid_final_k=1, rerank_candidate_k=3)
        self.store.get_scored_vector_docs.assert_called_once_with("通知", 20)
        reranker.rerank.assert_called_once()
        reranker.close.assert_called_once()
        stages = {stage["stage"]: stage for stage in report["prepared"]["stages"]}
        self.assertIn("距离", stages["dense"]["metadata"]["score_label"])
        rows = {key: row["metadata"]["candidates"] for key, row in stages.items()
                if "candidates" in row["metadata"]}
        self.assertEqual(rows["dense"][0]["score"], 0.2)
        self.assertGreater(rows["bm25"][0]["score"], 0)
        self.assertEqual(rows["bm25"][0]["chunk_id"], "2")
        self.assertEqual(len(rows["fusion"]), 3)
        for row in rows["fusion"]:
            self.assertAlmostEqual(row["score"], 1 / (60 + row["dense_rank"]) + 1 / (60 + row["bm25_rank"]))
        self.assertEqual(rows["rerank"][0]["score"], 0.9)
        self.assertEqual(rows["rerank"][0]["previous_rank"], 3)
        self.assertEqual(rows["rerank"][0]["chunk_id"], rows["fusion"][2]["chunk_id"])
        self.assertEqual(stages["evidence"]["chunk_ids"], [rows["rerank"][0]["chunk_id"]])
        self.assertEqual(report["settings"]["hybrid_final_k"], 1)
        self.assertNotIn("不该出现在候选的字段", json.dumps(report, ensure_ascii=False))

    def test_parallel_overrides_do_not_alter_defaults_or_shared_bm25_budget(self) -> None:
        def run(index: int) -> tuple[int, dict]:
            size = index % 4 + 1
            return size, self.ask(f"session-{index}", retrieval_strategy="bm25", bm25_tokenizer="mixed",
                                  hybrid_final_k=size)

        with ThreadPoolExecutor(max_workers=4) as pool:
            for size, report in pool.map(run, range(8)):
                self.assertEqual(len(report["prepared"]["evidence"]), size)
                self.assertEqual(report["settings"]["bm25_tokenizer"], "mixed")
                self.assertNotIn("dense", [s["stage"] for s in report["prepared"]["stages"]])
        self.store.get_scored_vector_docs.assert_not_called()
        default = self.ask("default")
        self.assertEqual(default["settings"]["hybrid_final_k"], 10)
        self.assertEqual(default["settings"]["retrieval_strategy"], "hybrid_rrf")
        self.assertEqual(config.bm25_tokenizer, "char")

    def test_glm_resolution_and_missing_scores(self) -> None:
        resolver = Mock()
        resolver.resolve.return_value = QueryResolution("通知", "员工通知", "rewrite")
        self.store.get_scored_vector_docs.side_effect = lambda q, k: [(self.store.documents[0], None)]
        with patch.dict(QUERY_RESOLVER_FACTORIES, {"glm_history": lambda: resolver}):
            report = self.ask("resolution", retrieval_strategy="dense", query_resolution_strategy="glm_history")
        self.store.get_scored_vector_docs.assert_called_once_with("员工通知", 10)
        stages = {s["stage"]: s for s in report["prepared"]["stages"]}
        self.assertNotIn("bm25", stages)
        self.assertIsNone(stages["dense"]["metadata"]["candidates"][0]["score"])

    def test_unavailable_or_inconsistent_options_fail_before_recall(self) -> None:
        for options in ({"retrieval_strategy": "unknown"}, {"hybrid_final_k": 0}, {"hybrid_final_k": True},
                        {"evidence_expansion": "neighbors"}, {"query_resolution_strategy": "invalid"},
                        {"rerank_strategy": "qwen3.7-text-rerank", "rerank_candidate_k": 3},
                        {"rerank_strategy": "qwen3.7-text-rerank", "rerank_candidate_k": 41},
                        {"hybrid_final_k": 101}, {"hybrid_final_k": 41}, {"directory": "../other"}):
            with self.subTest(options=options), self.assertRaises(ValidationError):
                RetrievalSettings(**options)
        self.store.get_scored_vector_docs.assert_not_called()

    def test_missing_keys_leave_bm25_usable_and_hide_private_details(self) -> None:
        with patch.dict(os.environ, DASHSCOPE_API_KEY="", ZHIPU_API_KEY=""):
            state = retrieval_options()
            for name, choice in (("retrieval_strategy", "dense"), ("rerank_strategy", "qwen3.7-text-rerank"),
                                 ("query_resolution_strategy", "glm_history"), ("evidence_expansion", "neighbors")):
                row = next(item for item in state["options"][name] if item["id"] == choice)
                self.assertFalse(row["available"])
                self.assertTrue(row["reason"])
                with self.assertRaises(ValidationError):
                    RetrievalSettings(**{name: choice})
            self.assertNotIn("API_KEY", json.dumps(state))
            self.assertEqual(self.ask("bm25", retrieval_strategy="bm25")["status"], "completed")
            self.store.get_scored_vector_docs.assert_not_called()

    def test_neighbor_selection_validates_index_and_rechecks_after_replacement(self) -> None:
        rows = [chunk("a", "甲通知"), chunk("b", "乙发票")]
        self.store.documents[:] = [seed(item) for item in rows]
        with TemporaryDirectory() as tmp, patch.object(config, "evidence_chunks_directory", tmp):
            Path(tmp, "chunks.jsonl").write_text("\n".join(row.model_dump_json() for row in rows), encoding="utf-8")
            report = self.ask("expand", retrieval_strategy="dense", hybrid_final_k=1, evidence_expansion="neighbors")
            self.assertEqual(report["prepared"]["stages"][-1]["added_chunk_ids"], ["b"])
            self.store.documents[1].page_content = "已修改"
            with self.assertRaisesRegex(ValueError, "索引内容不一致"):
                self.ask("stale", retrieval_strategy="dense", hybrid_final_k=1, evidence_expansion="neighbors")

    def test_invalidation_also_refreshes_non_default_tokenizer(self) -> None:
        self.ask("first", retrieval_strategy="bm25", bm25_tokenizer="mixed")
        self.store.documents[2] = Document(page_content="新通知", metadata={"chunk_id": "new"})
        self.service.invalidate_retrieval()
        report = self.ask("second", retrieval_strategy="bm25", bm25_tokenizer="mixed")
        self.assertEqual(report["prepared"]["evidence"][0]["chunk_id"], "new")
