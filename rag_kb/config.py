"""
集中管理环境变量与运行参数。

【工业界作用】
- 配置与代码分离：便于在不同环境（开发/测试/生产）切换模型、向量库路径，
  且避免把密钥写死在代码里造成泄露。
【优化思路】
- 使用配置中心（Vault、K8s Secret、云厂商密钥管理）托管敏感信息；
- 对 LLM/Embedding 做熔断、限流与成本监控（按 token 计费）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# 从项目根目录加载 .env（与 main.py 同级时由 main 先 chdir 或显式路径）
load_dotenv(override=True)


@dataclass(frozen=True)
class AppConfig:
    """应用级只读配置。"""

    # LLM
    openai_api_key: str
    openai_api_base: str | None
    llm_model: str

    # Embedding（可与 LLM 不同网关）
    embedding_api_key: str
    embedding_model: str
    embedding_api_base: str | None

    # Chroma
    chroma_persist_dir: str
    chroma_collection_name: str


def load_config() -> AppConfig:
    """从环境变量构建配置；缺关键项时尽早报错，避免运行到一半才失败。"""

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "未检测到 OPENAISEEK_API_KEY。请复制 .env.example 为 .env 并填写密钥。"
        )

    openai_base = os.getenv("OPENAI_BASE_URL", "").strip() or None
    embedding_base = os.getenv("EMBEDDING_API_BASE", "").strip() or None

    return AppConfig(
        openai_api_key=api_key,
        openai_api_base=openai_base,
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "deepseek-embedding").strip(),
        embedding_api_base=embedding_base,
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db").strip(),
        chroma_collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME", "rag_kb_demo"
        ).strip(),
    )
