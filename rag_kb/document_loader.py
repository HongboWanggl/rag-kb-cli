"""
文档加载：多格式文件 → LangChain Document 对象列表。

支持的格式：
- .txt  → TextLoader (utf-8)
- .pdf  → PyPDFLoader (pypdf)
- .docx → Docx2txtLoader
- .md   → UnstructuredMarkdownLoader

Day 4 升级：从仅支持 .txt 扩展到 .txt / .pdf / .docx / .md
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

# 格式 → (Loader 类, kwargs) 映射
_LOADER_REGISTRY: dict[str, tuple[type, dict]] = {
    ".txt":  (TextLoader, {"encoding": "utf-8"}),
    ".pdf":  (PyPDFLoader, {}),
    ".docx": (Docx2txtLoader, {}),
    ".md":   (UnstructuredMarkdownLoader, {}),
}

SUPPORTED_EXTENSIONS = frozenset(_LOADER_REGISTRY.keys())


def _enrich_metadata(docs: list[Document], source: str) -> list[Document]:
    """为每个 Document 补充 source 元数据。"""
    for d in docs:
        d.metadata = d.metadata or {}
        d.metadata.setdefault("source", source)
    return docs


def load_document(file_path: str | Path) -> list[Document]:
    """根据文件扩展名自动选择 Loader，加载单个文档。"""
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件: {path}")

    ext = path.suffix.lower()
    if ext not in _LOADER_REGISTRY:
        raise ValueError(
            f"不支持的文件格式: {ext}。支持的格式: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    loader_cls, kwargs = _LOADER_REGISTRY[ext]
    loader = loader_cls(str(path), **kwargs)
    docs = loader.load()
    return _enrich_metadata(docs, str(path))


def load_directory(dir_path: str | Path) -> list[Document]:
    """递归加载目录下所有支持的文件类型。"""
    root = Path(dir_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"不是有效目录: {root}")

    all_docs: list[Document] = []
    for ext, (loader_cls, kwargs) in _LOADER_REGISTRY.items():
        glob_pattern = f"**/*{ext}"
        try:
            loader = DirectoryLoader(
                str(root),
                glob=glob_pattern,
                loader_cls=loader_cls,
                loader_kwargs=kwargs,
                show_progress=False,
                use_multithreading=True,
                silent_errors=True,
            )
            docs = loader.load()
            all_docs.extend(_enrich_metadata(docs, str(root)))
        except Exception:
            continue

    return all_docs


def load_path(path: str | Path) -> list[Document]:
    """根据路径是文件还是目录，自动选择加载方式。"""
    p = Path(path).expanduser().resolve()
    if p.is_file():
        return load_document(p)
    if p.is_dir():
        return load_directory(p)
    raise FileNotFoundError(f"路径不存在: {p}")


# 保持向后兼容的别名
load_txt_file = load_document
load_txt_directory = load_directory
load_txt_path = load_path
