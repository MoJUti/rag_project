"""通过工作台 HTTP 接口验证从上传到引用回放的闭环。"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import chromadb
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from api.documents import DocumentLibrary
from api.main import create_app
from api.sessions import SessionStore
from core import config
from generation.rag_service import RagService
from infra.vector_store import VectorStoreService
from ingestion.storage import StorageLayout
from test.test_chunk_unicode import ByteEncoder
from test.test_web_api import read_events
from test.test_web_documents_chunks import LocalEmbeddings


class WorkbenchIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(
            config, persist_directory=str(self.root / "chroma"), collection_name="workbench_integration",
            chroma_mode="local", vector_store_backend="chroma", embedding_dimensions=3,
            query_resolution_strategy="original", evidence_expansion="none", rerank_strategy="none",
            api_chat_provider="zhipu",
        ))
        self.enterContext(patch.dict("os.environ", ANONYMIZED_TELEMETRY="false",
                                     DASHSCOPE_API_KEY="", ZHIPU_API_KEY="", MINERU_API_TOKEN=""))
        self.enterContext(patch("requests.Session.request", side_effect=AssertionError("禁止外发文档")))
        self.enterContext(patch("httpx.HTTPTransport.handle_request", side_effect=AssertionError("禁止外部请求")))
        self.enterContext(patch("memory.session_context.encoding", return_value=None))
        self.enterContext(patch("tiktoken.get_encoding", return_value=ByteEncoder()))
        self.embeddings = LocalEmbeddings()
        self.embeddings.embed_documents = Mock(wraps=self.embeddings.embed_documents)
        self.embeddings.embed_query = Mock(side_effect=AssertionError("仅 BM25 时不应向量化问题"))
        self.enterContext(patch("infra.vector_store.CompatibleEmbeddings.from_env", return_value=self.embeddings))
        self.model = Mock(side_effect=self.answer_from_evidence)
        self.services = []

        # 强制每次创建的真实 Chroma 客户端只打开本测试目录，结束时逐个释放文件句柄。
        persistent_client = chromadb.PersistentClient

        def open_client(path):
            self.assertEqual(Path(path), self.root / "chroma")
            client = persistent_client(path=path)
            self.addCleanup(client.close)
            return client

        self.enterContext(patch("chromadb.PersistentClient", side_effect=open_client))
        self.client = self.open_app()

    def open_app(self):
        def factory(provider, history_factory):
            service = RagService(vector_service=VectorStoreService(embedding=self.embeddings),
                                 chat_model=RunnableLambda(lambda prompt: self.model(prompt)),
                                 history_factory=history_factory)
            self.services.append(service)
            return service

        library = DocumentLibrary(StorageLayout(self.root / "storage"), self.root / "dataset")
        with patch("api.main.DocumentLibrary", return_value=library):
            app = create_app(factory, SessionStore(str(self.root / "sessions")))
        return self.enterContext(TestClient(app, base_url="http://localhost"))

    @staticmethod
    def answer_from_evidence(prompt):
        # 模型替身只能摘录本轮第一条证据，召回错了就无法通过后续的原文核对。
        text = prompt.to_messages()[-1].content
        evidence, _ = json.JSONDecoder().raw_decode(text[text.index("[{"):])
        return evidence[0]["text"] + f"[{evidence[0]['citation_id']}]"

    def index(self, name, sentence):
        content = f"# 核验记录\n\n{sentence}\n\n# 附录\n\n材料已归档。\n\n# 说明\n\n公章已核对。".encode()
        before = self.embeddings.embed_documents.call_count
        uploaded = self.client.post("/api/documents", files={"file": (name, content, "text/markdown")})
        self.assertEqual(uploaded.status_code, 202, uploaded.text)
        doc_id = uploaded.json()["id"]
        url = f"/api/documents/{doc_id}"
        self.assertEqual(self.client.get(url).json()["state"], "ready")
        preview = self.client.post(url + "/chunks/preview", json={"strategy": "structure_aware_v1"})
        self.assertEqual(preview.status_code, 200, preview.text)
        result = preview.json()
        self.assertEqual(len(result["chunks"]), 3)
        self.assertIn(sentence, result["chunks"][0]["text"])
        self.assertFalse(self.client.get(url).json()["indexed"])
        self.assertEqual(self.embeddings.embed_documents.call_count, before)
        body = {"preview_id": result["preview_id"], "confirm_embedding": True}
        saved = self.client.post(url + "/index", json=body)
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json(), {"indexed": True, "duplicate": False, "chunk_count": 3})
        self.assertTrue(self.client.post(url + "/index", json=body).json()["duplicate"])
        self.assertEqual(self.embeddings.embed_documents.call_count, before + 1)
        self.assertEqual(self.client.get(url + "/chunks").json(), result)
        return doc_id, result["chunks"][0]["id"], content

    def ask(self, session, query, expected, document):
        response = self.client.post(f"/api/sessions/{session}/chat", json={
            "query": query, "retrieval": {"retrieval_strategy": "bm25", "bm25_tokenizer": "mixed",
                                          "hybrid_final_k": 1},
        })
        self.assertEqual(response.status_code, 200, response.text)
        events = read_events(response.text)
        self.assertEqual(events[0][0], "start")
        self.assertEqual(events[-1][0], "done", response.text)
        report = events[-1][1]["trace"]
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["prepared"], dict(events)["prepared"])
        self.assertEqual(report["settings"]["retrieval_strategy"], "bm25")
        answer = "".join(data["text"] for kind, data in events if kind == "token")
        self.assertIn(expected + "[S1]", answer)
        self.assertIn("行 3", answer)
        self.assertEqual(len(report["prepared"]["evidence"]), 1)
        evidence = report["prepared"]["evidence"][0]
        self.assertEqual(evidence["citation_id"], "S1")
        self.assertEqual((evidence["document_id"], evidence["chunk_id"]), document[:2])
        self.assertIn(evidence["source"], answer)
        self.assertEqual(evidence["locations"][0]["line_start"], 3)

        # 按前端点击引用后使用的文档 ID 与行号定位，核对解析元素和原文件字节。
        url = f"/api/documents/{evidence['document_id']}"
        elements = self.client.get(url).json()["elements"]
        line = evidence["locations"][0]["line_start"]
        self.assertIn(expected, [row["text"] for row in elements if row["source_location"].get("line_start") == line])
        self.assertEqual(self.client.get(url + "/source").content, document[2])
        return [{"role": "user", "content": query}, {"role": "assistant", "content": answer, "trace": report}]

    def messages(self, session):
        response = self.client.get(f"/api/sessions/{session}/messages")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_upload_preview_index_answer_citation_refresh_and_isolated_replay(self):
        first, second = (self.client.post("/api/sessions").json()["id"] for _ in range(2))
        old = "白鹭园验收日期为四月三日。"
        new = "青松谷负责人为郑工。"
        doc_a = self.index("验收记录.md", old)
        history = self.ask(first, "白鹭园哪天验收？", old, doc_a)
        self.assertEqual(self.messages(first), history)
        self.assertEqual(self.messages(second), [])
        self.assertEqual(self.services[-1].vector_service.count(), 3)

        doc_b = self.index("项目联络.md", new)
        history += self.ask(first, "青松谷负责人是谁？", new, doc_b)
        self.assertEqual(len(self.services), 2)
        self.assertEqual(self.services[-1].vector_service.count(), 6)
        self.assertEqual(history[-1]["trace"]["prepared"]["history"]["message_count"], 2)
        self.assertEqual(self.messages(first), history)
        separate = self.ask(second, "请查青松谷负责人。", new, doc_b)
        self.assertEqual(separate[-1]["trace"]["prepared"]["history"]["message_count"], 0)
        self.assertNotIn("白鹭园", str(self.model.call_args.args[0].to_messages()))
        self.embeddings.embed_query.assert_not_called()

        self.client = self.open_app()
        self.assertEqual(self.messages(first), history)
        self.assertEqual(self.messages(second), separate)
        self.assertEqual({row["id"] for row in self.client.get("/api/documents").json()}, {doc_a[0], doc_b[0]})
        self.assertEqual(self.model.call_count, 3)
