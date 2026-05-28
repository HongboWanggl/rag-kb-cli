"""
文本分块：把长文档切成多个小块（chunk），以便向量检索更精准。

【工业界作用】
- Embedding 模型有上下文长度限制；过长文本向量会“平均化”，检索语义变模糊。
- 分块是 RAG 召回质量的关键杠杆之一：块太大噪声多，块太小上下文不全。
【优化思路】
- 按结构分块：Markdown/HTML 标题感知、代码按函数分块；
- 动态窗口：根据 token 数而非字符数切分；
- 重叠（chunk_overlap）保留跨边界上下文；
- 评估驱动：用离线问答集调 chunk_size / overlap / splitter 类型。
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_default_splitter(
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> RecursiveCharacterTextSplitter:
    """
    构造默认的递归字符切分器。

    separators 列表按优先级尝试断句符号；中文场景可加入 "。"、"！" 等。
    LangChain 官方推荐从 RecursiveCharacterTextSplitter 起步。
    """

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )


def split_documents(documents: list[Document], splitter: RecursiveCharacterTextSplitter | None = None) -> list[Document]:
    """对 Document 列表执行切分，返回更多、更小的 Document。"""

    sp = splitter or build_default_splitter()
    return sp.split_documents(documents)
