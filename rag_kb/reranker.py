"""
Reranker 重排序模块：在粗筛（向量检索 top-N）之后，用 Cross-Encoder 精排 top-K。

工业界作用：
- 向量相似度高 ≠ 语义相关度高，Cross-Encoder 做 query-chunk pair 联合编码判断更准
- 标准三段式 RAG：Retrieve → Rerank → Generate

Day 3 新增：BAAI/bge-reranker-v2-m3（多语言，中文友好，568M 参数）
"""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from sentence_transformers import CrossEncoder

# 推荐模型（按场景选择）：
# - bge-reranker-v2-m3：多语言，中文优秀，568M，本地可运行
# - bge-reranker-large：英文最佳，1.3B，需要 GPU
# - bge-reranker-v2-minicpm-layerwise：轻量，适合移动端
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


class RerankRetriever(BaseRetriever):
    """
    Two-stage retriever: vector coarse retrieval → Cross-Encoder fine ranking.

    Usage:
        base = vector_store.as_retriever(search_kwargs={"k": 20})
        reranker = RerankRetriever(base_retriever=base, top_n=4)
        docs = reranker.invoke("query")
    """

    base_retriever: BaseRetriever
    model_name: str = DEFAULT_RERANKER_MODEL
    top_n: int = 4
    _model: Any = None  # CrossEncoder instance, lazy-loaded

    class Config:
        arbitrary_types_allowed = True

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(
                self.model_name,
                max_length=512,
            )
        return self._model

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        # Stage 1: coarse retrieval
        candidates = self.base_retriever.invoke(query)
        if len(candidates) <= self.top_n:
            return candidates

        # Stage 2: Cross-Encoder fine ranking
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Sort by score descending, keep top_n
        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [doc for doc, _ in ranked[:self.top_n]]


def build_reranker_retriever(
    base_retriever: BaseRetriever,
    model_name: str = DEFAULT_RERANKER_MODEL,
    top_n: int = 4,
) -> RerankRetriever:
    """
    在 base_retriever 上包装 Cross-Encoder Reranker。

    Pipeline:
    1. base_retriever 返回 top-k 候选（建议 k=10~20）
    2. CrossEncoder 对每个 (query, chunk) 对打分
    3. 返回 top_n 个最高分的结果
    """
    return RerankRetriever(
        base_retriever=base_retriever,
        model_name=model_name,
        top_n=top_n,
    )
