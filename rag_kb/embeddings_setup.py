"""
Embedding 向量化：把文本块映射为稠密向量，供向量库索引与检索。

Day 2 升级：all-MiniLM-L6-v2 (384-dim, English) → bge-large-zh-v1.5 (1024-dim, Chinese)
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from rag_kb.config import AppConfig


def build_embeddings(cfg: AppConfig) -> Embeddings:
    """
    构建 Embeddings 客户端。

    策略（按优先级）：
    1. 若 EMBEDDING_MODEL 以 "openai:" 开头 → 走远程 OpenAI-compatible API
    2. 否则 → 本地 HuggingFace 模型（默认 bge-large-zh-v1.5，中文优化）
    """

    model = cfg.embedding_model

    # --- 远程 API 模式 ---
    if model.startswith("openai:"):
        from langchain_openai import OpenAIEmbeddings

        base = cfg.embedding_api_base or cfg.openai_api_base
        return OpenAIEmbeddings(
            model=model.removeprefix("openai:"),
            api_key=cfg.embedding_api_key,
            base_url=base,
        )

    # --- 本地 HuggingFace 模式（默认中文 BGE 模型）---
    from langchain_huggingface import HuggingFaceEmbeddings

    model_name = model or "BAAI/bge-large-zh-v1.5"

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
