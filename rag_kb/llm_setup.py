"""
大语言模型 LLM：根据「检索到的上下文 + 用户问题」生成自然语言回答。

【工业界作用】
- 将“非结构化知识”转化为可交互的问答体验；可接入权限、日志、审核流。
【优化思路】
- 温度、top_p、最大 token 按业务调优；金融等场景倾向低温度；
- 引入引用角标、拒答策略、结构化输出（JSON）；
- 通过 LangSmith / 自建观测链路做全链路 trace 与回归评测。
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from rag_kb.config import AppConfig


def build_llm(cfg: AppConfig, temperature: float = 0.2) -> ChatOpenAI:
    """构建聊天模型；temperature 略低更利于事实性问答。"""

    return ChatOpenAI(
        model=cfg.llm_model,
        api_key=cfg.openai_api_key,
        base_url=cfg.openai_api_base,
        temperature=temperature,
    )
