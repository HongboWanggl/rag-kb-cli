"""
RAG 检索增强生成链：Retriever 召回 + Prompt 组装 + LLM 生成。

【工业界作用】
- 把“检索”和“生成”编排成可观测、可替换、可 A/B 测试的标准流水线；
- 便于接入重排序（rerank）、多路召回、工具调用等扩展。
【优化思路】
- 对召回文档做 rerank（Cross-Encoder）再送入 LLM；
- 使用带引用的提示词，降低幻觉并在 UI 展示出处；
- 用 LangGraph 做多步验证（先检索→自检→再回答）用于高合规场景。
"""

from __future__ import annotations

from operator import itemgetter

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一个严谨的企业知识库助手。请仅依据给定的上下文回答问题；"
            "若上下文不足以回答，请明确说明“根据现有知识库无法确定”，不要编造。"
            "回答请使用简体中文，条理清晰。",
        ),
        (
            "human",
            "上下文：\n{context}\n\n问题：{question}",
        ),
    ]
)


def format_docs(docs) -> str:
    """将检索到的 Document 列表拼接为单一上下文字符串。"""

    parts: list[str] = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "unknown")
        parts.append(f"[片段{i} | 来源: {src}]\n{d.page_content}")
    return "\n\n".join(parts)


def build_rag_chain(retriever: BaseRetriever, llm: BaseChatModel) -> Runnable:
    """
    使用 LCEL（LangChain Expression Language）组装标准 RAG 链。

    数据流：
    question -> retriever -> format_docs -> context
    (context + question) -> ChatPrompt -> LLM -> 字符串回答
    """

    # RunnableLambda 包装自定义函数，使其可组合进链中
    retrieve_docs = itemgetter("question") | retriever
    rag_chain = (
        RunnablePassthrough.assign(context=retrieve_docs | RunnableLambda(format_docs))
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return rag_chain
