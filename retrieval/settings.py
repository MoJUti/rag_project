"""前后端共用的检索策略目录与单次请求配置。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core import config
from retrieval.hybrid_retriever import AVAILABLE_RETRIEVAL_STRATEGIES


MAX_K = 100
OPTIONS = {
    "retrieval_strategy": AVAILABLE_RETRIEVAL_STRATEGIES,
    "bm25_tokenizer": {"char": "单字", "mixed": "字词混合"},
    "rerank_strategy": {"none": "关闭", "qwen3.7-text-rerank": "千问 3.7 文本重排"},
    "query_resolution_strategy": {"original": "原问题", "glm_history": "GLM 历史消歧"},
    "evidence_expansion": {"none": "仅命中块", "neighbors": "同章节邻接块"},
}


def chunks_directory() -> Path | None:
    """仅接受服务端配置的目录，浏览器不能指定文件系统位置。"""
    if not config.evidence_chunks_directory:
        return None
    return Path(config.BASE_DIR) / config.evidence_chunks_directory


def _unavailable(strategy: str) -> str:
    if strategy in {"dense", "hybrid_rrf", "qwen3.7-text-rerank"} and not os.getenv("DASHSCOPE_API_KEY", "").strip():
        return "未配置百炼密钥"
    if strategy == "glm_history" and not os.getenv("ZHIPU_API_KEY", "").strip():
        return "未配置智谱密钥"
    if strategy == "neighbors":
        directory = chunks_directory()
        if not directory or not directory.is_dir() or not any(directory.rglob("chunks.jsonl")):
            return "未配置与当前索引匹配的切块目录"
    return ""


class RetrievalSettings(BaseModel):
    """缺省项跟随服务端设置；外部请求不能修改环境配置或提交任意插件。"""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, validate_default=True)
    retrieval_strategy: str = Field(default_factory=lambda: config.retrieval_strategy)
    bm25_tokenizer: str = Field(default_factory=lambda: config.bm25_tokenizer)
    rerank_strategy: str = Field(default_factory=lambda: config.rerank_strategy)
    query_resolution_strategy: str = Field(default_factory=lambda: config.query_resolution_strategy)
    evidence_expansion: str = Field(default_factory=lambda: config.evidence_expansion)
    hybrid_final_k: int = Field(default_factory=lambda: config.hybrid_final_k, ge=1, le=MAX_K)
    rerank_candidate_k: int = Field(default_factory=lambda: config.rerank_candidate_k, ge=1, le=MAX_K)

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        for name, options in OPTIONS.items():
            selected = getattr(self, name)
            if selected not in options:
                raise ValueError(f"不支持的检索选项：{name}")
            if name in self.model_fields_set and (reason := _unavailable(selected)):
                raise ValueError(f"{options[selected]}不可用：{reason}")
        rerank = self.rerank_strategy != "none"
        if rerank and self.rerank_candidate_k < self.hybrid_final_k:
            raise ValueError("重排候选数量不能小于最终块数")
        if self.retrieval_strategy == "hybrid_rrf":
            maximum = config.hybrid_vector_k + config.hybrid_bm25_k
            if (self.rerank_candidate_k if rerank else self.hybrid_final_k) > maximum:
                raise ValueError(f"混合召回的候选数量不能超过两路合计的 {maximum} 块")
        return self


def retrieval_options() -> dict:
    """仅公布可选项与准备状态，避免在配置请求中启动数据库或调用模型。"""
    options = {}
    for name, choices in OPTIONS.items():
        rows = []
        for key, label in choices.items():
            reason = _unavailable(key)
            rows.append({"id": key, "label": label, "available": not reason, "reason": reason})
        options[name] = rows
    return {"defaults": RetrievalSettings().model_dump(), "options": options, "max_k": MAX_K,
            "hybrid_max_k": min(MAX_K, config.hybrid_vector_k + config.hybrid_bm25_k)}
