"""工作台切块与入库协议。使用独立存储和模拟嵌入，不访问真实模型。"""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from api.document_chunks import create_chunk_router
from api.documents import DocumentLibrary, create_document_router
from core import config
from generation.evidence import build_evidence
from infra.vector_store import VectorStoreService
from ingestion.document_model import ParseStatus
from ingestion.storage import KnowledgeBaseStorage, StorageLayout
from test.test_chunk_unicode import ByteEncoder


class MemoryAdapter:
    def __init__(self) -> None:
        self.rows = {}
        self.fail_after_insert = False
        self.incomplete = False

    def add_texts(self, texts, metadatas, ids):
        for key, text, metadata in zip(ids, texts, metadatas, strict=True):
            self.rows[key] = Document(page_content=text, metadata=metadata)
            if self.fail_after_insert:
                raise RuntimeError("SECRET")
            if self.incomplete:
                break
        return ids

    def get_document_chunks(self, document_id):
        return [row for row in self.rows.values() if row.metadata["document_id"] == document_id]

    def delete_chunks(self, ids):
        for key in ids:
            del self.rows[key]


class LocalEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


class WebChunkTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch("tiktoken.get_encoding", return_value=ByteEncoder()))
        self.library = DocumentLibrary(StorageLayout(self.root / "storage"), self.root / "dataset")
        self.adapter = MemoryAdapter()
        self.factory = Mock(return_value=VectorStoreService(adapter=self.adapter))
        self.reset = Mock()
        self.client = self.new_client()
        self.key = self.upload("# 章一\n\n收入增长。\n\n# 章二\n\n结论。")
        self.url = f"/api/documents/{self.key}"

    def new_client(self) -> TestClient:
        app = FastAPI()
        app.include_router(create_document_router(self.library))
        app.include_router(create_chunk_router(self.library, on_indexed=self.reset, store_factory=self.factory))
        client = TestClient(app)
        self.addCleanup(client.close)
        return client

    def upload(self, text: str) -> str:
        response = self.client.post("/api/documents", files={"file": ("资料.md", text.encode())})
        return response.json()["id"]

    def preview(self, **options) -> dict:
        response = self.client.post(self.url + "/chunks/preview", json=options)
        self.assertEqual(response.status_code, 200, response.text[:100])
        return response.json()

    def commit(self, result: dict, **options):
        return self.client.post(self.url + "/index", json={
            "preview_id": result["preview_id"], "confirm_embedding": True, **options,
        })

    def test_preview_has_no_external_or_index_side_effects(self) -> None:
        result = self.preview()
        self.assertEqual(result["config"]["max_tokens"], 800)
        self.assertEqual(result["strategy"], "structure_aware_v1")
        self.assertEqual([row["section_path"] for row in result["chunks"]], [["章一"], ["章二"]])
        self.assertEqual(result["chunks"][0]["locations"], ["行 3"])
        self.assertEqual(result["total_tokens"], sum(row["token_count"] for row in result["chunks"]))
        self.assertEqual(self.commit(result, confirm_embedding=False).status_code, 422)
        self.assertEqual(self.commit(result, confirm_embedding="true").status_code, 422)
        self.assertEqual(self.commit(result, chunks=[]).status_code, 422)
        self.factory.assert_not_called()
        self.assertEqual(self.client.get(self.url + "/chunks").status_code, 404)

    def test_preview_limits_version_and_tamper_checks(self) -> None:
        for invalid in [{"strategy": "bad"}, {"max_tokens": 102}, {"overlap_tokens": 800},
                        {"target_tokens": 11}, {"table_rows_per_chunk": 501}]:
            self.assertEqual(self.client.post(self.url + "/chunks/preview", json=invalid).status_code, 422)
        first = self.preview()
        second = self.preview(strategy="fixed_token_v1", target_tokens=100, max_tokens=150)
        self.assertNotEqual(first["config_hash"], second["config_hash"])
        self.assertEqual(self.commit(first).status_code, 409)
        with patch.object(config, "embedding_dimensions", 77):
            self.assertEqual(self.commit(second).status_code, 409)
        path = self.library.parsed_path(self.key)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["elements"][1]["text"] = "不同版本"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.commit(second).status_code, 409)
        self.factory.assert_not_called()

    def test_quality_gate_requires_explicit_acknowledgement_and_blocks_failures(self) -> None:
        doc = self.library.load(self.key)
        store = KnowledgeBaseStorage(self.library.layout)
        store.save_parsed_document(doc.model_copy(update={"status": ParseStatus.FAILED}))
        self.assertEqual(self.commit(self.preview(), accept_partial=True).status_code, 422)
        store.save_parsed_document(doc.model_copy(update={"status": ParseStatus.PARTIAL}))
        result = self.preview()
        self.assertEqual(self.commit(result).status_code, 422)
        self.factory.assert_not_called()
        self.assertEqual(self.commit(result, accept_partial=True).status_code, 200)

    def test_exact_preview_saved_and_duplicate_after_restart_does_not_embed(self) -> None:
        before = self.preview()
        self.assertEqual(self.commit(before).json(), {"indexed": True, "chunk_count": 2, "duplicate": False})
        self.assertEqual(self.client.get(self.url + "/chunks").json(), before)
        self.assertTrue(self.client.get(self.url).json()["indexed"])
        self.assertTrue(self.client.get("/api/documents").json()[0]["indexed"])
        docs = self.adapter.get_document_chunks(self.key)
        self.assertEqual([doc.page_content for doc in docs], [row["text"] for row in before["chunks"]])
        evidence = build_evidence(docs)
        self.assertEqual(evidence[0].document_id, self.key)
        self.assertEqual(evidence[0].locations[0]["line_start"], 3)
        self.client = self.new_client()
        self.assertTrue(self.commit(before).json()["duplicate"])
        self.assertEqual(self.commit(self.preview(strategy="fixed_token_v1")).status_code, 409)
        self.factory.assert_called_once()
        self.reset.assert_called_once()
        (self.library.layout.chunk_dir(self.key) / "chunks.jsonl").write_text("bad", encoding="utf-8")
        self.assertEqual(self.client.get(self.url + "/chunks").status_code, 409)

    def test_retry_after_write_or_verification_failure_does_not_leave_partial_rows(self) -> None:
        old = Document(page_content="旧记录", metadata={"document_id": "other"})
        self.adapter.rows["old"] = old
        preview = self.preview()
        self.adapter.fail_after_insert = True
        failed = self.commit(preview)
        self.assertEqual(failed.status_code, 503)
        self.assertNotIn("SECRET", failed.text)
        self.assertEqual(self.adapter.rows, {"old": old})
        self.adapter.fail_after_insert = False
        self.adapter.incomplete = True
        self.assertEqual(self.commit(preview).status_code, 503)
        self.assertEqual(self.adapter.rows, {"old": old})
        self.assertFalse(self.library.layout.chunk_dir(self.key).exists())
        self.reset.assert_not_called()
        self.adapter.incomplete = False
        self.assertTrue(self.commit(preview).json()["indexed"])
        self.assertEqual(len(self.adapter.rows), 3)

    def test_preexisting_legacy_vectors_are_preserved(self) -> None:
        old = Document(page_content="先前入库", metadata={"document_id": self.key})
        self.adapter.rows["existing"] = old
        self.assertEqual(self.commit(self.preview()).status_code, 409)
        self.assertEqual(self.adapter.rows, {"existing": old})

    def test_parallel_requests_cannot_replace_preview_or_embed_twice(self) -> None:
        preview = self.preview()
        started, resume = Event(), Event()
        insert = self.adapter.add_texts

        def held_insert(*args):
            started.set()
            if not resume.wait(10):
                raise TimeoutError("并发测试释放超时")
            return insert(*args)

        with patch.object(self.adapter, "add_texts", side_effect=held_insert), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.commit, preview)
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.client.get(self.url).json()["state"], "running")
                self.assertEqual(self.commit(preview).status_code, 409)
                self.assertEqual(self.client.post(self.url + "/chunks/preview", json={}).status_code, 409)
            finally:
                resume.set()
            self.assertEqual(pending.result().status_code, 200)
        self.factory.assert_called_once()
        self.assertEqual(self.client.get(self.url + "/chunks").json(), preview)

    def test_failed_rollback_is_reported_and_blocks_reinsertion(self) -> None:
        preview = self.preview()
        self.adapter.fail_after_insert = True
        with patch.object(self.adapter, "delete_chunks", side_effect=RuntimeError("SECRET")):
            failed = self.commit(preview)
        self.assertEqual(failed.status_code, 503)
        self.assertIn("回滚未确认", failed.json()["detail"])
        self.assertNotIn("SECRET", failed.text)
        self.assertEqual(len(self.adapter.rows), 1)
        self.assertFalse(self.library.indexed(self.key))
        self.assertEqual(self.commit(preview).status_code, 409)

    def test_legal_strategy_and_unrecognized_fallback_display_actual_strategy(self) -> None:
        fallback = self.preview(strategy="legal_article_v1")
        self.assertEqual(fallback["strategy"], "structure_aware_v1")
        self.assertTrue(fallback["warnings"])
        key = self.upload("第一条 " + "条文📚" * 60 + "\n第二条 乙\n第三条 丙")
        self.url = f"/api/documents/{key}"
        result = self.preview(strategy="legal_article_v1", target_tokens=64, max_tokens=96)
        self.assertEqual(result["strategy"], "legal_article_v1")
        self.assertEqual(result["recommended"], "legal_article_v1")
        self.assertTrue(all(row["token_count"] <= 96 for row in result["chunks"]))
        self.assertTrue(any("条款" in text for text in result["chunks"][0]["locations"]))

    def test_readonly_evaluation_preview_cannot_be_committed(self) -> None:
        path = self.library.parsed_path(self.key, readonly=True)
        path.parent.mkdir(parents=True)
        self.library.parsed_path(self.key).rename(path)
        self.assertEqual(self.commit(self.preview()).status_code, 404)
        self.factory.assert_not_called()

    def test_real_temporary_chroma_round_trip_without_paid_requests(self) -> None:
        with (
            patch.object(config, "persist_directory", str(self.root / "chroma")),
            patch.object(config, "collection_name", "web_documents_test"),
            patch.object(config, "chroma_mode", "local"),
            patch.object(config, "vector_store_backend", "chroma"),
            patch.object(config, "embedding_dimensions", 3),
            patch.dict("os.environ", ANONYMIZED_TELEMETRY="false"),
        ):
            store = VectorStoreService(embedding=LocalEmbeddings())
            self.factory.return_value = store
            before = self.preview()
            result = self.commit(before)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(len(store.get_document_chunks(self.key)), len(before["chunks"]))
            self.assertEqual(store.get_vector_docs("收入", 1)[0].metadata["source"], "资料.md")
            self.assertEqual(self.client.get(self.url + "/chunks").json(), before)
