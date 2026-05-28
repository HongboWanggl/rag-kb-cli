"""
向量库存储与检索：本示例使用 Chroma（本地持久化目录）。

【工业界作用】
- 向量库是 RAG 的“外置记忆”：支持海量片段的近似最近邻（ANN）检索。
【优化思路】
- 超大规模会用 Milvus、Weaviate、Pinecone 等，配合分片与副本；
- 混合检索：关键词（BM25）+ 向量融合（RRF）提升召回；
- 定期全量/增量重建索引，处理文档更新与 embedding 模型升级。
"""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def get_chroma(
    embeddings: Embeddings,
    persist_directory: str,
    collection_name: str,
) -> Chroma:
    """
    获取或创建持久化 Chroma 实例。

    persist_directory 下会生成本地数据库文件，无需单独启动 Chroma 服务进程。
    """

    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )


def ingest_documents(
    vector_store: Chroma,
    documents: list[Document],
) -> list[str]:
    """
    将文档块写入向量库；返回每条写入记录的主键 id 列表。

    add_documents 会调用 embedding 对文本批量向量化，再写入索引。
    """

    return vector_store.add_documents(documents)


def as_retriever(vector_store: Chroma, k: int = 4):
    """
    将向量库包装为 LangChain Retriever。

    search_kwargs={"k": k} 控制每次召回条数：k 过大易噪声，过小易缺信息。
    """

    return vector_store.as_retriever(search_kwargs={"k": k})
