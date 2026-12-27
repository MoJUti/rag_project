"""本地文档工作台。解析、异常复核和入库必须分别触发。"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
import tempfile
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from threading import Lock
from typing import Callable

import requests
from fastapi import APIRouter, BackgroundTasks, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, StrictBool

from generation.evidence import location_label
from ingestion.chunking import _element_text
from ingestion.document_model import ParseStatus, ParsedDocument, SourceDocument, sha256_file, stable_document_id
from ingestion.parsers.execution import ParserExecutionService
from ingestion.parsers.mineru_client import MinerUApiError, MinerUClient
from ingestion.parsers.mineru_contracts import MinerUSettings
from ingestion.parsers.qwen_fallback import QwenDocumentReviewer
from ingestion.parsers.qwen_vision import QwenVisionClient, QwenVisionSettings
from ingestion.parsers.routing import ParseBatch, ParserRoute, detect_document_format, plan_document, route_for_format
from ingestion.storage import KnowledgeBaseStorage, StorageLayout
from ingestion.web_review import pending_targets, review_document, target_rows


logger = logging.getLogger(__name__)
MAX_BYTES = 200 * 1024 * 1024
EVALUATION = "zh_public_minibench_v0.1"
DOCUMENT_ID = re.compile(r"doc_[a-f0-9]{64}")


def _filename(name: str | None) -> str:
    # 同时处理两类路径分隔符和 Windows 设备名、备用数据流及尾点别名。
    if (not name or len(name) > 180 or name != name.strip(" .")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or PureWindowsPath(name).is_reserved()):
        raise HTTPException(422, "文件名不合法，请使用不含路径的普通文件名")
    try:
        detect_document_format(name)
    except ValueError as exc:
        raise HTTPException(415, str(exc)) from exc
    return name


def _summary(document_id: str, filename: str, size_bytes: int) -> dict:
    fmt = detect_document_format(filename)
    return {"id": document_id, "filename": filename, "format": fmt.value, "size_bytes": size_bytes,
            "route": route_for_format(fmt).value, "state": "running", "stage": "准备解析",
            "error": None, "status": None, "indexed": False}


class _Header(BaseModel):
    source: SourceDocument
    status: ParseStatus


@lru_cache(maxsize=512)
def _header(path: Path, mtime_ns: int, size: int) -> _Header:
    """以文件修改时间和大小区分版本。只缓存列表字段，不保留正文、表格和图片。"""
    return _Header.model_validate_json(path.read_bytes())


def _check_source(key: str, source: SourceDocument) -> None:
    if source.document_id != key or stable_document_id(source.sha256) != key:
        raise ValueError("文档指纹不一致")
    _filename(source.filename)


def _failure(exc: Exception) -> str:
    """第三方异常可能包含签名 URL、凭证或本地路径，界面只返回稳定分类。"""
    if isinstance(exc, (requests.Timeout, TimeoutError)):
        return "请求超时，请检查服务状态后重试"
    if isinstance(exc, requests.exceptions.SSLError):
        return "HTTPS 安全连接失败，请检查网络、代理和证书后再试"
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"服务返回 HTTP {exc.response.status_code}，请检查访问权限与额度"
    if isinstance(exc, requests.RequestException):
        return "连接失败，请检查服务地址和网络"
    if isinstance(exc, MinerUApiError):
        code = re.search(r"API 错误 ([A-Za-z0-9-]{1,12}):", str(exc))
        return f"MinerU 返回错误码 {code[1]}" if code else "MinerU 未能提供可用的解析结果"
    if isinstance(exc, OSError):
        return "文件读取或保存失败，请检查目录权限和磁盘空间"
    return f"无法处理文件或服务响应（{type(exc).__name__}），请检查格式和文件完整性"


class _ProgressMinerU(MinerUClient):
    def __init__(self, notify: Callable[[str], None], session: requests.Session) -> None:
        super().__init__(MinerUSettings.from_env(), session)
        self.notify = notify

    async def upload_batch(self, batch: ParseBatch, file_urls: list[str]) -> None:
        self.notify("上传原件至 MinerU 对象存储")
        await super().upload_batch(batch, file_urls)

    async def wait_for_batch(self, batch_id: str) -> list:
        self.notify("等待 MinerU 解析")
        results = await super().wait_for_batch(batch_id)
        self.notify("下载解析结果并核对原生内容")
        return results


class DocumentLibrary:
    """同一进程按文档互斥写入。解析结果跨重启保存，活动状态仅属于当前进程。"""

    def __init__(self, layout: StorageLayout | None = None, dataset: Path | None = None) -> None:
        self.layout = layout or StorageLayout.from_env()
        self.dataset = dataset or Path(__file__).resolve().parents[1] / "data" / "eval" / EVALUATION
        self.lock = Lock()
        self.jobs: dict[str, dict] = {}

    def parsed_path(self, key: str, *, readonly: bool = False) -> Path:
        if not DOCUMENT_ID.fullmatch(key):
            raise HTTPException(422, "文档编号不合法")
        base = self.layout.evaluation(EVALUATION).parsed if readonly else self.layout.parsed
        return base / key / "parsed_document.json"

    def indexed(self, key: str) -> bool:
        return (self.layout.chunk_dir(key) / "index.json").is_file()

    def load(self, key: str, *, readonly: bool = False) -> ParsedDocument:
        path = self.parsed_path(key, readonly=readonly)
        if not path.is_file():
            raise HTTPException(404, "未找到此文档的解析结果")
        try:
            doc = ParsedDocument.model_validate_json(path.read_bytes())
            _check_source(key, doc.source)
            return doc
        except (OSError, ValueError) as exc:
            raise HTTPException(409, "解析结果损坏或与文档编号不符，请重新检查文件") from exc

    def source(self, doc: ParsedDocument, readonly: bool = False) -> Path | None:
        # 老评测记录可能指向迁移前的绝对路径。仅信任固定清单和当前来源目录。
        if readonly:
            manifest = self.dataset / "manifest.jsonl"
            if not manifest.is_file():
                return None
            base = self.dataset.resolve()
            rows = (json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line)
            path = next((base / row["path"] for row in rows if row["sha256"] == doc.source.sha256), None)
        else:
            base = self.layout.source_dir(doc.source.document_id)
            path = base / _filename(doc.source.filename)
        return path if path and path.resolve().is_relative_to(base) and path.is_file() else None

    def summary(self, doc: ParsedDocument | _Header, readonly: bool = False) -> dict:
        src = doc.source
        return {**_summary(src.document_id, src.filename, src.size_bytes),
                "status": doc.status.value, "state": "ready", "stage": "解析完成",
                "indexed": not readonly and self.indexed(src.document_id), "readonly": readonly}

    def detail(self, key: str, *, readonly: bool = False) -> dict:
        with self.lock:
            job = None if readonly else self.jobs.get(key)
            if job and job["state"] in {"running", "error"}:
                return job.copy()
        readonly = readonly or not self.parsed_path(key).exists()
        doc = self.load(key, readonly=readonly)
        row = self.summary(doc, readonly)
        source = self.source(doc, readonly)
        elements = []
        for element in doc.elements:
            loc = element.source_location
            location = loc.model_dump(mode="json", exclude_none=True) if loc else {}
            elements.append({"id": element.element_id, "type": element.element_type.value,
                             "text": _element_text(element), "source_location": location,
                             "location": location_label([location])})
        return {**row, "source_available": source is not None, "elements": elements,
                "error": job["error"] if job else None, "score": doc.quality.overall_score,
                "metrics": [m.model_dump(include={"name", "score", "passed"}) for m in doc.quality.metrics],
                "issues": [i.model_dump(mode="json", include={"code", "message", "severity"}) for i in doc.issues],
                "targets": target_rows(doc),
                "can_review": bool(not readonly and source and not row["indexed"] and pending_targets(doc))}

    def records(self, *, readonly: bool = False) -> list[dict]:
        rows = {}
        directory = self.layout.evaluation(EVALUATION).parsed if readonly else self.layout.parsed
        modified = {}
        for file in directory.glob("doc_*/parsed_document.json"):
            key = file.parent.name
            if not DOCUMENT_ID.fullmatch(key):
                continue
            try:
                stat = file.stat()
                modified[key] = stat.st_mtime_ns
                header = _header(file, stat.st_mtime_ns, stat.st_size)
                _check_source(key, header.source)
                rows[key] = self.summary(header, readonly)
            except (HTTPException, ValueError, OSError):
                rows[key] = {**_summary(key, "不可读.txt", 0), "state": "error",
                             "stage": "读取失败", "readonly": readonly, "error": "无法读取解析记录，请检查文件"}
        if readonly:
            return sorted(rows.values(), key=lambda row: row["filename"].casefold())
        rows = dict(sorted(rows.items(), key=lambda pair: modified.get(pair[0], 0), reverse=True))
        with self.lock:
            rows.update({key: row.copy() for key, row in self.jobs.items() if row["state"] != "ready"})
        return list(rows.values())

    def reserve(self, row: dict, stage: str, *, review: ParsedDocument | None = None) -> dict:
        with self.lock:
            key = row["id"]
            if self.jobs.get(key, {}).get("state") == "running":
                raise HTTPException(409, "此文档有任务正在运行，请稍后重试")
            if row["status"] is None and self.parsed_path(key).is_file():
                raise HTTPException(409, "此文档已完成解析，请刷新列表")
            if review and (self.indexed(key) or review != self.load(key)):
                raise HTTPException(409, "文档已入库或内容已更新，请刷新后再复核")
            self.jobs[key] = dict(row, state="running", stage=stage, error=None)
            return self.jobs[key].copy()

    def finish(self, key: str) -> None:
        with self.lock:
            self.jobs.pop(key, None)

    def run(self, key: str, source: Path, doc: ParsedDocument | None = None) -> None:
        def notify(stage: str) -> None:
            with self.lock:
                self.jobs[key]["stage"] = stage

        try:
            with requests.Session() as session:
                if doc is None:
                    remote = self.jobs[key]["route"] != ParserRoute.LOCAL_TEXT
                    client = _ProgressMinerU(notify, session) if remote else None
                    parser = ParserExecutionService(mineru_client=client, storage_layout=self.layout)
                    asyncio.run(parser.parse_paths([source]))
                else:
                    reviewer = QwenDocumentReviewer(QwenVisionClient(QwenVisionSettings.from_env(), session))
                    updated = review_document(doc, source, self.layout.asset_dir(key), reviewer)
                    KnowledgeBaseStorage(self.layout).save_parsed_document(updated)
            self.finish(key)
        except Exception as exc:
            # 后台任务无法再修改已经发送的 HTTP 响应，保留阶段和错误供轮询。
            logger.error("文档任务失败：文档=%s，异常=%s", key, type(exc).__name__)
            with self.lock:
                job = self.jobs[key]
                job.update(state="ready" if doc else "error",
                           error=f"{job['filename']} · {job['stage']}失败：{_failure(exc)}")


class ReviewRequest(BaseModel):
    confirm_qwen: StrictBool = False


def create_document_router(library: DocumentLibrary) -> APIRouter:
    router = APIRouter(prefix="/api/documents", tags=["文档管理"])

    @router.get("")
    def documents() -> list[dict]:
        return library.records()

    @router.get("/evaluations")
    def evaluations() -> list[dict]:
        return library.records(readonly=True)

    @router.get("/evaluations/{key}")
    def evaluation(key: str) -> dict:
        return library.detail(key, readonly=True)

    @router.post("", status_code=202)
    def upload(file: UploadFile, tasks: BackgroundTasks, confirm_mineru: str = Form("false")) -> dict:
        name = _filename(file.filename)
        remote = route_for_format(detect_document_format(name)) != ParserRoute.LOCAL_TEXT
        if remote and confirm_mineru != "true":
            raise HTTPException(422, "此格式需要将原文件发给 MinerU，请先确认")
        if file.size is not None and file.size > MAX_BYTES:
            raise HTTPException(413, "文件超过 200 MiB 上限")
        if remote:
            try:
                MinerUSettings.from_env()
            except ValueError as exc:
                raise HTTPException(422, "请检查 MinerU 令牌及接口配置") from exc
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            with path.open("wb") as dest:
                while block := file.file.read(1024 * 1024):
                    if dest.tell() + len(block) > MAX_BYTES:
                        raise HTTPException(413, "文件超过 200 MiB 上限")
                    dest.write(block)
            size = path.stat().st_size
            if not size:
                raise HTTPException(422, "请上传非空文件")
            key = plan_document(path).document_id
            if library.parsed_path(key).is_file():
                return library.summary(library.load(key))
            row = library.reserve(_summary(key, name, size), "申请 MinerU 上传授权" if remote else "本地解析")
            try:
                source = KnowledgeBaseStorage(library.layout).save_source(path, key)
            except OSError as exc:
                library.finish(key)
                raise HTTPException(500, "保存原文件失败，请检查磁盘空间和文件名") from exc
        tasks.add_task(library.run, key, source)
        return row

    @router.get("/{key}")
    def detail(key: str) -> dict:
        return library.detail(key)

    def download(key: str, *, readonly: bool) -> FileResponse:
        doc = library.load(key, readonly=readonly)
        path = library.source(doc, readonly)
        if not path:
            raise HTTPException(404, "原文件不存在，仍可查看解析内容")
        if sha256_file(path) != doc.source.sha256:
            raise HTTPException(409, "原文件内容已变化，无法与解析结果对应")
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, filename=doc.source.filename, media_type=mime,
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})

    @router.get("/evaluations/{key}/source")
    def evaluation_source(key: str) -> FileResponse:
        return download(key, readonly=True)

    @router.get("/{key}/source")
    def source(key: str) -> FileResponse:
        return download(key, readonly=not library.parsed_path(key).exists())

    @router.post("/{key}/review", status_code=202)
    def review(key: str, body: ReviewRequest, tasks: BackgroundTasks) -> dict:
        if not body.confirm_qwen:
            raise HTTPException(422, "请先确认将异常区域和核对线索发给千问")
        doc = library.load(key)
        if library.indexed(key):
            raise HTTPException(409, "文档已入库，不能直接覆盖解析版本")
        if not pending_targets(doc):
            raise HTTPException(409, "没有待处理的视觉异常目标")
        source = library.source(doc)
        if not source or sha256_file(source) != doc.source.sha256:
            raise HTTPException(409, "原文件缺失或内容已变化，无法复核")
        try:
            QwenVisionSettings.from_env()
        except ValueError as exc:
            raise HTTPException(422, "请检查千问密钥及复核配置") from exc
        row = library.reserve(library.summary(doc), "千问复核异常区域", review=doc)
        tasks.add_task(library.run, key, source, doc)
        return row

    return router
