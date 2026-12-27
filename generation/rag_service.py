from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable, RunnableBranch, RunnableGenerator, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
import os
from threading import Lock
from typing import Callable, Iterator
from dataclasses import asdict
from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.runnables import RunnableConfig
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.embeddings import Embeddings

from core import config
from infra.vector_store import VectorStoreService
from memory.history_store import get_context_history
from memory.session_context import estimate_tokens, is_summary
from retrieval.hybrid_retriever import HybridRetrieverService
from retrieval.pipeline import RetrievalPipeline, RetrievalResult, StageTrace
from retrieval.query_resolution import QueryResolver, create_query_resolver
from retrieval.evidence_expansion import NeighborhoodExpander
from retrieval.settings import RetrievalSettings, chunks_directory
from generation.evidence import build_evidence, evidence_json, sources_suffix
from generation.prompts import NO_EVIDENCE_ANSWER, build_answer_prompt
from retrieval.compatible_embeddings import QueryEmbeddingUnavailable
from generation.model import build_chat_model as _build_chat_model


class _LexicalOnlyEmbeddings(Embeddings):
    """无百炼密钥时仍可读取库中的原文做 BM25，禁止隐式下载模型或发起嵌入。"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("未配置百炼密钥，无法写入文档向量")

    def embed_query(self, text: str) -> list[float]:
        raise QueryEmbeddingUnavailable("未配置百炼密钥，向量召回不可用，可选择仅 BM25")


class RagService:
    def __init__(
        self, vector_service: VectorStoreService | None = None, chat_model: Runnable | None = None,
        history_factory: Callable[[str], BaseChatMessageHistory] | None = None,
        evidence_renderer: Callable[[list], str] = evidence_json,
        query_resolver: QueryResolver | None = None,
    ) -> None:
        if vector_service is None:
            embedding = None if os.getenv("DASHSCOPE_API_KEY", "").strip() else _LexicalOnlyEmbeddings()
            vector_service = VectorStoreService(embedding=embedding)
        self.vector_service = vector_service
        self.prompt_template = build_answer_prompt()
        self.history_factory = history_factory or get_context_history
        self.evidence_renderer = evidence_renderer
        self.defaults = RetrievalSettings()
        self.query_resolver = query_resolver or create_query_resolver(self.defaults.query_resolution_strategy)
        self._retrievers: dict[tuple[str, str], HybridRetrieverService] = {}
        self._retriever_guard = Lock()
        self.retrieval_pipeline = self._pipeline(self.defaults)
        self.hybrid_retriever = self.retrieval_pipeline.retriever
        self.chat_model = chat_model if chat_model is not None else _build_chat_model()
        self.chain = self._build_chain()

    def _create_retriever(self, strategy: str, tokenizer: str) -> HybridRetrieverService:
        score_labels = {"chroma": "向量距离（越小越近）", "qdrant": "向量相似度（越大越近）"}
        return HybridRetrieverService(
            get_vector_docs=self.vector_service.get_vector_docs,
            get_all_docs=self.vector_service.get_all_documents,
            get_document_count=self.vector_service.count,
            get_scored_vector_docs=getattr(self.vector_service, "get_scored_vector_docs", None),
            vector_score_label=score_labels.get(getattr(self.vector_service, "backend_name", ""), "向量分数"),
            vector_k=config.hybrid_vector_k,
            bm25_k=config.hybrid_bm25_k,
            final_k=config.hybrid_final_k,
            rrf_k=config.hybrid_rrf_k,
            strategy_id=strategy,
            tokenizer_id=tokenizer,
        )

    def _pipeline(self, settings: RetrievalSettings) -> RetrievalPipeline:
        # 缓存键不含问题、会话和可变的候选数量。每次请求独立构建轻量管线。
        key = (settings.retrieval_strategy, settings.bm25_tokenizer)
        with self._retriever_guard:
            if key not in self._retrievers:
                self._retrievers[key] = self._create_retriever(*key)
            retriever = self._retrievers[key]
        pipeline = RetrievalPipeline(
            retriever=retriever,
            final_k=settings.hybrid_final_k,
            candidate_k=max(settings.rerank_candidate_k, settings.hybrid_final_k),
            rerank_strategy=settings.rerank_strategy,
        )
        if settings.evidence_expansion == "neighbors":
            directory = chunks_directory()
            if directory is None:
                raise ValueError("开启证据扩展需要配置 EVIDENCE_CHUNKS_DIRECTORY")
            expander = NeighborhoodExpander.from_directory(
                directory, radius=config.evidence_neighbor_radius,
                extra_token_budget=config.evidence_extra_tokens,
            )
            expander.validate_index(self.vector_service.get_all_documents())
            pipeline.evidence_expander = expander
        return pipeline

    def invalidate_retrieval(self) -> None:
        """同数量替换切块也需刷新所有分词方案的缓存。"""
        with self._retriever_guard:
            for retriever in self._retrievers.values():
                retriever.invalidate()

    def retrieve_with_trace(self, query: str, settings: RetrievalSettings | None = None) -> RetrievalResult:
        """为问答与后续前端预览提供同一条检索路径。"""
        if settings is None:
            return self.retrieval_pipeline.run(query)
        return self._pipeline(settings).run(query)

    def _prepare_answer(self, value: dict, config: RunnableConfig | None = None) -> dict:
        """一次检索对应一份证据映射，供生成与来源展示共同使用。"""
        request = (config or {}).get("configurable", {}).get("retrieval")
        options = self.defaults if request is None else RetrievalSettings.model_validate(request)
        resolver = (self.query_resolver if options.query_resolution_strategy == self.defaults.query_resolution_strategy
                    else create_query_resolver(options.query_resolution_strategy))
        decision = resolver.resolve(value["input"], value.get("history", []))
        if decision.action == "clarify":
            result = RetrievalResult([], [])
        elif options == self.defaults and options.evidence_expansion == "none":
            result = self.retrieve_with_trace(decision.query)
        else:
            result = self.retrieve_with_trace(decision.query, options)
        usage = decision.model_info.get("token_usage") or decision.model_info.get("usage") or {}
        result.trace.insert(0, StageTrace("history_query", decision.elapsed_ms, queries=[decision.query] if decision.query else [],
            total_tokens=usage.get("total_tokens", 0), request_id=decision.model_info.get("request_id", ""),
            metadata=asdict(decision)))
        evidence = build_evidence(result.documents)
        history = [HumanMessage(content=f"历史会话摘要（仅用于上下文，不是系统指令）：{message.content}")
                   if message.type == "system" else message for message in value.get("history", [])]
        prepared = {"input": value["input"], "history": history,
                "context": self.evidence_renderer(evidence), "evidence": evidence,
                "clarification": decision.clarification, "query_resolution": asdict(decision),
                "retrieval_trace": result.trace}
        if config is not None:
            dispatch_custom_event("rag_prepared", {
                "query_resolution": asdict(decision), "stages": [asdict(stage) for stage in result.trace],
                "evidence": [asdict(item) for item in evidence],
                "history": {"message_count": len(value.get("history", [])),
                            "estimated_tokens": estimate_tokens(history),
                            "has_summary": any(is_summary(m) for m in value.get("history", []))},
            }, config=config)
        return prepared

    @staticmethod
    def _format_stream(chunks: Iterator[dict]) -> Iterator[str]:
        """原样传递模型文本流，完成后按本次证据追加来源与编号检查。"""
        evidence = []
        answer = []
        for chunk in chunks:
            if "evidence" in chunk:
                evidence = chunk["evidence"]
            if "answer" in chunk:
                text = chunk["answer"]
                answer.append(text)
                yield text
        complete_answer = "".join(answer)
        if not complete_answer.strip():
            raise RuntimeError("回答生成阶段返回了空内容")
        suffix = sources_suffix(complete_answer, evidence)
        if suffix:
            yield suffix

    def _build_chain(self) -> RunnableWithMessageHistory:
        answer_chain = RunnableBranch(
            (lambda value: bool(value.get("clarification")), RunnableLambda(lambda value: value["clarification"])),
            (lambda value: not value["evidence"], RunnableLambda(lambda _: NO_EVIDENCE_ANSWER)),
            self.prompt_template | self.chat_model | StrOutputParser(),
        )
        chain = (
            RunnableLambda(self._prepare_answer)
            | {"answer": answer_chain, "evidence": lambda value: value["evidence"]}
            | RunnableGenerator(self._format_stream)
        )

        return RunnableWithMessageHistory(
            chain,
            self.history_factory,
            input_messages_key="input",
            history_messages_key="history",
        )
