"""切块配置预览与显式入库。提交时只接受服务端生成的预览编号。"""

from __future__ import annotations

import json
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool

from api.documents import DocumentLibrary
from core import config
from generation.evidence import location_label
from infra.vector_store import VectorStoreService
from ingestion.chunk_models import KnowledgeChunk, stable_chunk_id
from ingestion.chunk_registry import build_chunker, recommend_strategy
from ingestion.chunking import ChunkingConfig, TokenCounter
from ingestion.document_model import ParseStatus, ParsedDocument, config_fingerprint, sha256_file


logger = logging.getLogger(__name__)


class PreviewRequest(ChunkingConfig):
    model_config = ConfigDict(extra="forbid", strict=True)
    strategy: Literal["structure_aware_v1", "fixed_token_v1", "legal_article_v1"] = "structure_aware_v1"


class IndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preview_id: str
    confirm_embedding: StrictBool = False
    accept_partial: StrictBool = False


def _index_config() -> dict:
    return {"backend": config.vector_store_backend, "collection": config.collection_name,
            "model": config.embedding_model_name, "dimensions": config.embedding_dimensions}


def _limit_chunks(chunks: list[KnowledgeChunk], limit: int, counter: TokenCounter) -> list[KnowledgeChunk]:
    """条文按字符估算，超长标题也可能挤占预算，最终仍以实际 Token 校验。"""
    if all(c.token_count <= limit for c in chunks):
        return chunks
    result = []
    for chunk in chunks:
        parts = counter.split(chunk.text, limit) if chunk.token_count > limit else [chunk.text]
        for text in parts:
            result.append(chunk.model_copy(update={
                "chunk_id": stable_chunk_id(chunk.document_id, chunk.strategy, len(result), text),
                "text": text, "token_count": counter.count(text),
            }))
    return result


def _locations(chunk: KnowledgeChunk) -> list[str]:
    labels = [location_label([loc.model_dump()]) for loc in chunk.source_locations]
    if not labels and chunk.metadata.get("article_no"):
        labels.append(location_label([chunk.metadata]))
    return list(dict.fromkeys(labels))


@dataclass
class Preview:
    info: dict
    chunks: list[KnowledgeChunk]

    def response(self) -> dict:
        return {**self.info, "chunks": [{
            "id": c.chunk_id, "type": c.chunk_type.value, "text": c.text,
            "token_count": c.token_count, "section_path": c.section_path,
            "locations": _locations(c), "element_ids": c.element_ids,
        } for c in self.chunks]}

    def metadata(self, doc: ParsedDocument, chunk: KnowledgeChunk) -> dict:
        data = chunk.model_dump(mode="json")
        result = {name: data[name] for name in ("document_id", "chunk_id", "strategy", "chunk_type", "token_count")}
        result.update(source=doc.source.filename, config_hash=self.info["config_hash"],
                      preview_id=self.info["preview_id"])
        for name in ("source_locations", "element_ids", "section_path", "asset_ids", "metadata"):
            result[name + "_json"] = json.dumps(data[name], ensure_ascii=False)
        for name in ("article_no", "chapter", "section"):
            if chunk.metadata.get(name):
                result[name] = chunk.metadata[name]
        return result

    def save(self, directory: Path) -> None:
        path = directory / "chunks.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for chunk in self.chunks:
                stream.write(chunk.model_dump_json() + "\n")
        record = {**self.info, "chunks_sha256": sha256_file(path)}
        (directory / "index.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def read(cls, directory: Path) -> Preview:
        if not (directory / "index.json").exists():
            raise HTTPException(404, "此文档尚未正式入库")
        try:
            info = json.loads((directory / "index.json").read_text(encoding="utf-8"))
            path = directory / "chunks.jsonl"
            if info["document_id"] != directory.name or info.pop("chunks_sha256") != sha256_file(path):
                raise ValueError("切块文件不匹配")
            with path.open(encoding="utf-8") as stream:
                return cls(info, [KnowledgeChunk.model_validate_json(line) for line in stream])
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise HTTPException(409, "正式切块文件缺失或校验失败，请检查入库记录") from exc


def build_preview(doc: ParsedDocument, request: PreviewRequest) -> Preview:
    options = ChunkingConfig(**request.model_dump(exclude={"strategy"}))
    chunker = build_chunker(request.strategy, options)
    try:
        chunks = _limit_chunks(chunker.chunk(doc), options.max_tokens, chunker.counter)
    except ValueError as exc:
        raise HTTPException(422, "切块失败，请检查文档标题长度或提高最大 Token") from exc
    strategy = chunks[0].strategy if chunks else request.strategy
    warnings = []
    if not chunks:
        warnings.append("没有可用的正文，请核对解析结果或更换策略。")
    if request.strategy != strategy:
        warnings.append("未找到可识别的法律条文，本次实际使用结构感知切块。")
    if any(not c.source_locations for c in chunks):
        warnings.append("部分切块缺少原文位置，只能通过文档或条款核对来源。")
    if chunker.counter._encoding is None:
        warnings.append("本机分词器不可用，Token 数为字符估算，可能与模型实际用量不同。")
    info = {
        "document_id": doc.source.document_id, "preview_id": uuid4().hex,
        "document_version": config_fingerprint(doc.model_dump(mode="json")),
        "config": options.model_dump(), "config_hash": options.fingerprint(),
        "strategy": strategy, "recommended": recommend_strategy(doc),
        "total_tokens": sum(c.token_count for c in chunks),
        "warnings": warnings, "index": _index_config(),
    }
    return Preview(info, chunks)


def _rollback(store: VectorStoreService, preview: Preview) -> None:
    # 只回滚由本次请求创建且能通过预览编号确认归属的点，不能按来源名删除。
    key = preview.info["document_id"]
    allowed = {c.chunk_id for c in preview.chunks}
    ids = [row.metadata.get("chunk_id") for row in store.get_document_chunks(key)
           if row.metadata.get("preview_id") == preview.info["preview_id"]]
    if not allowed.issuperset(ids):
        raise RuntimeError("无法确认切块归属")
    if ids:
        store.adapter.delete_chunks(ids)
        if any(row.metadata.get("preview_id") == preview.info["preview_id"]
               for row in store.get_document_chunks(key)):
            raise RuntimeError("仍有切块未回滚")


def _commit(directory: Path, doc: ParsedDocument, preview: Preview, store: VectorStoreService) -> None:
    key = doc.source.document_id
    if directory.exists():
        raise HTTPException(409, "已有正式切块目录，禁止覆盖原数据")
    if store.get_document_chunks(key):
        raise HTTPException(409, "向量库中已有此文档，请核对现有索引，禁止重复写入")
    directory.parent.mkdir(exist_ok=True, parents=True)
    # 暂存区与正式目录同盘，向量写入并逐条回读后再一次性发布文件。
    with TemporaryDirectory(dir=directory.parent, prefix=".staging-") as temp:
        staged = Path(temp) / key
        staged.mkdir()
        preview.save(staged)
        expected = {c.chunk_id: c.text for c in preview.chunks}
        try:
            for offset in range(0, len(preview.chunks), 100):
                batch = preview.chunks[offset:offset + 100]
                store.add_texts([c.text for c in batch], [preview.metadata(doc, c) for c in batch],
                                [c.chunk_id for c in batch])
            rows = store.get_document_chunks(key)
            verified = {r.metadata.get("chunk_id"): r.page_content for r in rows
                        if r.metadata.get("preview_id") == preview.info["preview_id"]}
            if len(rows) != len(preview.chunks) or verified != expected:
                raise RuntimeError("入库回读与预览不一致")
            staged.rename(directory)
        except Exception as exc:
            try:
                _rollback(store, preview)
            except Exception as rollback_error:
                logger.error("切块回滚未确认：文档=%s，类型=%s", key, type(rollback_error).__name__)
                raise HTTPException(503, "写入失败，回滚未确认，请先核查向量库再重试") from exc
            raise


def _index_error(exc: Exception) -> str:
    match = re.search(r"HTTP (\d{3})", str(exc))
    if match:
        return f"嵌入服务返回 HTTP {match[1]}，请检查模型权限和配额"
    if "DASHSCOPE_API_KEY" in str(exc):
        return "缺少百炼密钥，请检查服务配置"
    if "维" in str(exc):
        return "向量维度不匹配，请核对模型和集合"
    if "Embedding" in str(exc):
        return "生成向量失败，请检查嵌入服务连接或响应格式"
    if "回读" in str(exc):
        return "回读校验失败，本次切块已回滚"
    return f"保存切块或访问向量库失败（{type(exc).__name__}），请检查存储与服务状态"


def create_chunk_router(library: DocumentLibrary, on_indexed: Callable[[], None] | None = None,
                        store_factory: Callable[[], VectorStoreService] = VectorStoreService) -> APIRouter:
    router = APIRouter(prefix="/api/documents", tags=["切块和入库"])
    previews: OrderedDict[str, Preview] = OrderedDict()

    @router.post("/evaluations/{key}/chunks/preview")
    def preview_evaluation(key: str, body: PreviewRequest) -> dict:
        return build_preview(library.load(key, readonly=True), body).response()

    @router.post("/{key}/chunks/preview")
    def preview(key: str, body: PreviewRequest) -> dict:
        if not library.parsed_path(key).exists():
            return preview_evaluation(key, body)
        doc = library.load(key)
        result = build_preview(doc, body)
        with library.lock:
            if library.jobs.get(key, {}).get("state") == "running":
                raise HTTPException(409, "此文档有任务正在运行，请稍后再预览")
            previews[key] = result
            previews.move_to_end(key)
            if len(previews) > 8:
                previews.popitem(last=False)
        return result.response()

    @router.get("/{key}/chunks")
    def chunks(key: str) -> dict:
        library.parsed_path(key)
        return Preview.read(library.layout.chunk_dir(key)).response()

    @router.post("/{key}/index")
    def index(key: str, body: IndexRequest) -> dict:
        if not body.confirm_embedding:
            raise HTTPException(422, "请先确认将预览切块发送给嵌入服务并正式入库")
        doc = library.load(key)
        library.reserve(library.summary(doc), "生成向量并写入索引")
        try:
            directory = library.layout.chunk_dir(key)
            if library.indexed(key):
                saved = Preview.read(directory)
                if saved.info["preview_id"] == body.preview_id and saved.info["index"] == _index_config():
                    return {"indexed": True, "chunk_count": len(saved.chunks), "duplicate": True}
                raise HTTPException(409, "文档已入库，不允许直接覆盖现有索引")
            with library.lock:
                selected = previews.get(key)
            if not selected or selected.info["preview_id"] != body.preview_id:
                raise HTTPException(409, "预览已失效或不属于此文档，请重新预览")
            doc = library.load(key)
            source = library.source(doc)
            if (not source or sha256_file(source) != doc.source.sha256
                    or selected.info["document_version"] != config_fingerprint(doc.model_dump(mode="json"))
                    or selected.info["index"] != _index_config()):
                raise HTTPException(409, "原件、解析版本或索引配置已改变，请重新核对并预览")
            if doc.status == ParseStatus.FAILED or not selected.chunks:
                raise HTTPException(422, "解析失败或没有切块，无法入库")
            if doc.status == ParseStatus.PARTIAL and not body.accept_partial:
                raise HTTPException(422, "解析存在未解决问题，请核对后明确接受风险")
            store = store_factory()
            try:
                _commit(directory, doc, selected, store)
            finally:
                close = getattr(store.embedding, "close", None)
                if close:
                    close()
            if on_indexed:
                on_indexed()
            return {"indexed": True, "chunk_count": len(selected.chunks), "duplicate": False}
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("正式入库失败：文档=%s，类型=%s", key, type(exc).__name__)
            raise HTTPException(503, _index_error(exc)) from exc
        finally:
            library.finish(key)

    return router
