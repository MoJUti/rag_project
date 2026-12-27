"""Chroma 适配器：默认本地持久化，也可连接独立 HTTP 服务。"""

from __future__ import annotations

import ntpath
import os
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from core import config
from infra.vector_stores.base import VectorStoreAdapter, VectorStoreHealth


def local_chroma_path(directory: str | os.PathLike) -> str:
    """在 Windows 上避开 HNSW 读取已落盘索引时的非 ASCII 路径问题。"""
    path = os.fspath(directory)
    if os.name != "nt" or path.isascii():
        return path
    try:
        relative = ntpath.relpath(path, os.getcwd())
    except ValueError:
        # 跨盘不能用相对路径，始终保留用户指定的存储位置。
        return path
    return relative if relative.isascii() else path


class ChromaVectorStoreAdapter(VectorStoreAdapter):
    backend_name = "chroma"

    def __init__(self, embedding: Embeddings) -> None:
        self.embedding = embedding
        self.collection_name = config.collection_name
        self.mode = config.chroma_mode
        if self.mode == "local":
            self.client = chromadb.PersistentClient(path=local_chroma_path(config.persist_directory))
        elif self.mode == "http":
            self.client = chromadb.HttpClient(
                host=config.chroma_host,
                port=config.chroma_port,
                ssl=config.chroma_ssl,
            )
        else:
            raise ValueError("CHROMA_MODE 仅支持 local 或 http")

        existing = {collection.name for collection in self.client.list_collections()}
        kwargs: dict[str, Any] = {}
        if self.collection_name not in existing:
            kwargs["collection_configuration"] = {
                "hnsw": {
                    "space": "cosine",
                    "max_neighbors": config.chroma_hnsw_m,
                    "ef_construction": config.chroma_hnsw_ef_construction,
                    "ef_search": config.chroma_hnsw_ef_search,
                }
            }
        self.store = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embedding,
            **kwargs,
        )
        self._validate_existing_dimension()

    def _validate_existing_dimension(self) -> None:
        if self.store._collection.count() == 0:  # noqa: SLF001
            return
        data = self.store._collection.get(limit=1, include=["embeddings"])  # noqa: SLF001
        embeddings = data.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return
        actual = len(embeddings[0])
        if actual != config.embedding_dimensions:
            raise ValueError(
                f"Chroma 集合 {self.collection_name!r} 是 {actual} 维，"
                f"当前配置是 {config.embedding_dimensions} 维。请更换 VECTOR_COLLECTION，"
                "不要把不同维度的向量写入同一集合。"
            )

    def add_texts(
        self,
        texts: list[str],
        metadatas: list[dict] | None = None,
        ids: list[str] | None = None,
    ) -> list[str]:
        return self.store.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    def similarity_search(
        self,
        query: str,
        k: int,
        source_filter: str = "",
    ) -> list[Document]:
        return [doc for doc, _ in self.similarity_search_with_score(query, k, source_filter)]

    def similarity_search_with_score(
        self, query: str, k: int, source_filter: str = "",
    ) -> list[tuple[Document, float]]:
        """保留 Chroma 返回的原始距离，数值越小越接近。"""
        where = {"source": source_filter} if source_filter else None
        return self.store.similarity_search_with_score(query=query, k=k, filter=where)

    def get_all_documents(self) -> list[Document]:
        return self._read_documents()

    def get_document_chunks(self, document_id: str) -> list[Document]:
        return self._read_documents({"document_id": document_id})

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        """入库回滚仅接受明确的点 ID，禁止空条件删除。"""
        if not chunk_ids or any(not key.strip() for key in chunk_ids):
            raise ValueError("Chroma 回滚需要明确的切块 ID")
        self.store._collection.delete(ids=chunk_ids)  # noqa: SLF001

    def _read_documents(self, where: dict[str, str] | None = None) -> list[Document]:
        data = self.store._collection.get(where=where, include=["documents", "metadatas"])  # noqa: SLF001
        return [
            Document(page_content=text or "", metadata=metadata or {})
            for text, metadata in zip(
                data.get("documents") or [],
                data.get("metadatas") or [],
            )
        ]

    def count(self) -> int:
        return self.store._collection.count()  # noqa: SLF001

    def health_check(self) -> VectorStoreHealth:
        try:
            count = self.count()
            self.client.heartbeat()
            return VectorStoreHealth(
                backend=self.backend_name,
                status="ok",
                collection=self.collection_name,
                vector_count=count,
                vector_dimensions=config.embedding_dimensions,
                embedding_model=config.embedding_model_name,
                schema_version=config.vector_schema_version,
                mode=self.mode,
            )
        except Exception as exc:  # 健康检查必须返回状态，不把页面直接打崩
            return VectorStoreHealth(
                backend=self.backend_name,
                status="error",
                collection=self.collection_name,
                vector_count=0,
                vector_dimensions=config.embedding_dimensions,
                embedding_model=config.embedding_model_name,
                schema_version=config.vector_schema_version,
                mode=self.mode,
                detail=str(exc),
            )
