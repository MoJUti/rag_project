"""使用临时目录和接口替身验证文档工作台，不发送用户文件。"""

import json
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.documents import DocumentLibrary, EVALUATION, create_document_router
from api.document_chunks import create_chunk_router
from ingestion.document_model import sha256_file, stable_document_id
from ingestion.parsers.mineru_client import MinerUClient
from ingestion.parsers.mineru_contracts import MinerUExtractResult
from ingestion.parsers.qwen_vision import QwenVisionClient, QwenVisionResult
from ingestion.storage import StorageLayout
from test.test_chunk_unicode import ByteEncoder


class DocumentApiTests(unittest.TestCase):
    def setUp(self) -> None:
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.library = DocumentLibrary(StorageLayout(self.root / "storage"), self.root / "dataset")
        self.app = FastAPI()
        self.app.include_router(create_document_router(self.library))
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.enterContext(patch.dict(os.environ, MINERU_API_TOKEN="test", DASHSCOPE_API_KEY="test"))
        self.submit = self.enterContext(patch.object(MinerUClient, "submit_batch",
                                                     return_value=("test", ["mock"])))
        self.vision = self.enterContext(patch.object(QwenVisionClient, "extract"))
        self.enterContext(patch.object(requests.Session, "request", side_effect=AssertionError("禁止联网")))
        self.base = "/api/documents"

    def upload(self, name: str, content: bytes, confirm: bool = False):
        return self.client.post(self.base, files={"file": (name, content)},
                                data={"confirm_mineru": str(confirm).lower()})

    def mock_remote(self, name: str, items: list) -> None:
        async def extract(result, destination):
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "content_list.json").write_text(json.dumps(items), encoding="utf-8")

        self.enterContext(patch.object(MinerUClient, "upload_batch", new_callable=AsyncMock))
        self.enterContext(patch.object(MinerUClient, "wait_for_batch", return_value=[
            MinerUExtractResult(file_name=name, state="done")]))
        self.enterContext(patch.object(MinerUClient, "download_and_extract", side_effect=extract))

    def test_local_upload_preview_download_restart_and_duplicate(self) -> None:
        data = "# 说明\n\n测试内容 133\n".encode()
        response = self.upload("说明.md", data)
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["state"], "running")
        key = response.json()["id"]
        url = f"{self.base}/{key}"
        detail = self.client.get(url).json()
        self.assertEqual(detail["state"], "ready")
        self.assertEqual(detail["status"], "success")
        self.assertEqual(detail["score"], 1.0)
        self.assertEqual(detail["elements"][1]["location"], "行 3")
        self.assertEqual(detail["elements"][1]["source_location"]["line_start"], 3)
        self.assertNotIn("source_uri", detail)
        self.assertFalse(detail["indexed"])
        self.assertEqual(DocumentLibrary(self.library.layout).records()[0]["id"], key)
        self.assertEqual(self.upload("重复.md", data).json()["state"], "ready")
        self.assertEqual(len(self.client.get(self.base).json()), 1)
        download = self.client.get(url + "/source")
        self.assertEqual(download.content, data)
        self.assertIn("attachment", download.headers["content-disposition"])
        self.assertEqual(download.headers["x-content-type-options"], "nosniff")
        self.assertEqual(self.client.post(url + "/review", json={"confirm_qwen": True}).status_code, 409)
        self.submit.assert_not_called()
        self.vision.assert_not_called()

    def test_bad_names_empty_unsupported_and_limit(self) -> None:
        for name in ["../bad.md", "CON.txt", "c:bad.txt", "bad?.txt"]:
            with self.subTest(name=name):
                self.assertEqual(self.upload(name, b"text").status_code, 422)
        self.assertEqual(self.upload("empty.txt", b"").status_code, 422)
        self.assertEqual(self.upload("test.exe", b"text").status_code, 415)
        with patch("api.documents.MAX_BYTES", 4):
            self.assertEqual(self.upload("large.txt", b"12345").status_code, 413)
        self.assertEqual(self.client.get(self.base + "/bad/source").status_code, 422)
        self.assertEqual(self.client.get(self.base).json(), [])

    def test_whitespace_is_failed_not_a_successful_parse(self) -> None:
        key = self.upload("空白.txt", b" \n ").json()["id"]
        detail = self.client.get(f"{self.base}/{key}").json()
        self.assertEqual(detail["status"], "failed")
        self.assertFalse(detail["metrics"][0]["passed"])

    def test_remote_requires_consent_and_uses_html_route(self) -> None:
        for ext in ("html", "pdf", "docx", "ppt", "xlsx", "png"):
            self.assertEqual(self.upload("a." + ext, b"abc").status_code, 422)
        self.submit.assert_not_called()
        self.mock_remote("页面.html", [{"type": "text", "text": "示例"}])
        key = self.upload("页面.html", "<p>示例</p>".encode(), True).json()["id"]
        self.assertEqual(self.submit.call_args.args[0].model_version, "MinerU-HTML")
        self.assertEqual(self.client.get(f"{self.base}/{key}").json()["route"], "mineru_html")
        self.upload("另一个.html", "<p>示例</p>".encode(), True)
        self.submit.assert_awaited_once()
        self.vision.assert_not_called()

    def test_external_failure_is_visible_without_disclosing_token_and_can_retry(self) -> None:
        self.submit.side_effect = requests.Timeout("sk-secret-hidden")
        key = self.upload("报告.pdf", b"abc", True).json()["id"]
        error = self.client.get(f"{self.base}/{key}").json()
        self.assertEqual(error["state"], "error")
        self.assertIn("超时", error["error"])
        self.assertNotIn("secret", error["error"])
        self.assertEqual(self.upload("报告.pdf", b"abc", True).status_code, 202)
        self.assertEqual(self.submit.await_count, 2)

    def test_tls_failure_after_authorization_identifies_storage_stage_without_url(self) -> None:
        with patch.object(MinerUClient, "upload_batch", side_effect=requests.exceptions.SSLError("secret-url")):
            key = self.upload("报告.pdf", b"abc", True).json()["id"]
        error = self.client.get(f"{self.base}/{key}").json()
        self.assertEqual(error["state"], "error")
        self.assertIn("对象存储", error["stage"])
        self.assertIn("HTTPS", error["error"])
        self.assertNotIn("secret-url", error["error"])

    def test_review_is_explicit_and_does_not_reparse_or_resend(self) -> None:
        self.mock_remote("图.png", [{"type": "text", "text": "短", "page_idx": 0}])
        key = self.upload("图.png", b"test image", True).json()["id"]
        url = f"{self.base}/{key}"
        before = self.client.get(url).json()
        self.assertEqual(before["status"], "partial")
        self.assertTrue(before["can_review"])
        self.assertEqual(before["targets"][0]["locator"], "image:1")
        self.assertEqual(self.client.post(url + "/review", json={}).status_code, 422)
        self.vision.assert_not_called()
        self.vision.return_value = QwenVisionResult(model="fake", raw_text="", content={
            "observed_elements": [{"type": "paragraph", "verbatim_text": "识别后的图片文字"}]})
        self.assertEqual(self.client.post(url + "/review", json={"confirm_qwen": True}).status_code, 202)
        after = self.client.get(url).json()
        self.assertEqual(after["targets"][0]["status"], "resolved")
        self.assertFalse(after["can_review"])
        self.assertEqual(after["elements"][-1]["text"], "识别后的图片文字")
        self.assertEqual(self.client.post(url + "/review", json={"confirm_qwen": True}).status_code, 409)
        self.vision.assert_called_once()
        self.submit.assert_awaited_once()

    def test_pdf_only_problem_page_is_rendered_and_reviewed(self) -> None:
        from pypdf import PdfWriter

        pdf = PdfWriter()
        pdf.add_blank_page(width=120, height=60)
        pdf.add_blank_page(width=140, height=70)
        with io.BytesIO() as stream:
            pdf.write(stream)
            data = stream.getvalue()
        self.mock_remote("指标.pdf", [{"type": "text", "text": "正常页", "page_idx": 0},
                                       {"type": "chart", "text": "", "page_idx": 1}])
        key = self.upload("指标.pdf", data, True).json()["id"]
        url = f"{self.base}/{key}"
        self.assertEqual([t["page_number"] for t in self.client.get(url).json()["targets"]], [2])
        self.vision.return_value = QwenVisionResult(model="fake", raw_text="", content={
            "observed_elements": [{"type": "chart", "verbatim_text": "收入增长"}]})
        self.client.post(url + "/review", json={"confirm_qwen": True})
        self.vision.assert_called_once()
        images, prompt = self.vision.call_args.args
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].suffix, ".png")
        self.assertNotIn("正常页", prompt)
        doc = self.library.load(key)
        review = next(issue for issue in doc.issues if issue.code == "DOCUMENT_REVIEW_TARGETS")
        self.assertEqual(review.details["findings"][0]["render_details"]["page_number"], 2)

    def test_review_failure_preserves_original_and_does_not_expose_key(self) -> None:
        self.mock_remote("图片.jpg", [{"type": "text", "text": "少", "page_idx": 0}])
        key = self.upload("图片.jpg", b"test image", True).json()["id"]
        url = f"{self.base}/{key}"
        self.vision.side_effect = ValueError("SECRET")
        self.client.post(url + "/review", json={"confirm_qwen": True})
        detail = self.client.get(url).json()
        self.assertTrue(detail["can_review"])
        self.assertEqual(detail["elements"][0]["text"], "少")
        self.assertNotIn("SECRET", detail["error"])
        self.assertIn("复核", detail["error"])

    def test_readonly_evaluation_source_uses_manifest_and_digest(self) -> None:
        data = "原文".encode()
        key = self.upload("原文.md", data).json()["id"]
        library = DocumentLibrary(StorageLayout(self.root / "alt"), self.root / "dataset")
        path = library.layout.evaluation(EVALUATION).parsed / key / "parsed_document.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(self.library.parsed_path(key).read_bytes())
        self.assertTrue(library.detail(key)["readonly"])
        self.assertFalse(library.detail(key)["source_available"])
        self.assertEqual(library.records(), [])
        library.dataset.mkdir()
        source = library.dataset / "原文.md"
        source.write_bytes(data)
        digest = sha256_file(source)
        self.assertEqual(key, stable_document_id(digest))
        (library.dataset / "manifest.jsonl").write_text(
            json.dumps({"path": source.name, "sha256": digest}), encoding="utf-8")
        app = FastAPI()
        app.include_router(create_document_router(library))
        with TestClient(app) as client:
            self.assertEqual(client.get(f"{self.base}/{key}/source").content, data)
            source.write_bytes(b"changed")
            self.assertEqual(client.get(f"{self.base}/{key}/source").status_code, 409)

    def test_evaluation_list_is_independent_of_uploads_and_has_no_write_routes(self) -> None:
        data = "相同原件".encode()
        key = self.upload("上传.md", data).json()["id"]
        path = self.library.parsed_path(key, readonly=True)
        path.parent.mkdir(parents=True)
        record = json.loads(self.library.parsed_path(key).read_bytes())
        record["source"]["filename"] = "样本.md"
        record["elements"][0]["text"] = "评测版本"
        path.write_text(json.dumps(record), encoding="utf-8")
        self.library.dataset.mkdir()
        (self.library.dataset / "样本.md").write_bytes(data)
        (self.library.dataset / "manifest.jsonl").write_text(
            json.dumps({"path": "样本.md", "sha256": record["source"]["sha256"]}), encoding="utf-8")
        receipt = self.library.layout.chunk_dir(key) / "index.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text("{}", encoding="utf-8")
        evaluation = self.base + "/evaluations"
        self.assertEqual(self.client.get(self.base).json()[0]["filename"], "上传.md")
        sample = self.client.get(evaluation).json()
        self.assertEqual([s["filename"] for s in sample], ["样本.md"])
        self.assertTrue(sample[0]["readonly"])
        self.assertFalse(sample[0]["indexed"])
        self.assertNotIn("elements", sample[0])
        url = f"{evaluation}/{key}"
        detail = self.client.get(url).json()
        self.assertTrue(detail["readonly"])
        self.assertFalse(detail["indexed"])
        self.assertFalse(detail["can_review"])
        self.assertEqual(detail["elements"][0]["text"], "评测版本")
        self.assertEqual(self.client.get(url + "/source").content, data)
        self.assertTrue(self.client.get(f"{self.base}/{key}").json()["indexed"])
        self.app.include_router(create_chunk_router(self.library))
        with patch("tiktoken.get_encoding", return_value=ByteEncoder()):
            preview = self.client.post(url + "/chunks/preview", json={}).json()
        self.assertIn("评测版本", preview["chunks"][0]["text"])
        for suffix in ["/index", "/review"]:
            self.assertIn(self.client.post(url + suffix).status_code, {404, 405})
        self.submit.assert_not_called()
        self.vision.assert_not_called()

    def test_lists_cache_only_headers_and_invalidate_changed_files(self) -> None:
        key = self.upload("测试.txt", b"abc").json()["id"]
        path = self.library.parsed_path(key, readonly=True)
        path.parent.mkdir(parents=True)
        self.library.parsed_path(key).rename(path)
        self.assertEqual(self.client.get(self.base).json(), [])
        url = self.base + "/evaluations"
        self.assertEqual(self.client.get(url).json()[0]["status"], "success")
        with patch.object(Path, "read_bytes", side_effect=AssertionError("不应重读未变化的文件")):
            self.assertEqual(self.client.get(url).json()[0]["status"], "success")
        record = json.loads(path.read_bytes())
        record["status"] = "partial"
        path.write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(self.client.get(url).json()[0]["status"], "partial")
        path.write_text("损坏", encoding="utf-8")
        self.assertEqual(self.client.get(url).json()[0]["state"], "error")
