# RAG Knowledge Base CLI — Architecture Document

## 1. Project Overview

**Project**: `rag_kb_cli` — a minimal, runnable Retrieval-Augmented Generation (RAG) CLI tool built on LangChain.

**Purpose**: Ingest local `.txt` documents into a Chroma vector store, then answer user questions by retrieving relevant chunks and feeding them to an LLM with a prompt that constrains it to answer only from the provided context.

**Tech Stack**: Python 3.11+, LangChain ecosystem, ChromaDB, HuggingFace embeddings (local), OpenAI-compatible LLM API (DeepSeek via proxy).

---

## 2. Directory Structure

```
rag_kb_cli/
├── main.py                      # CLI entry point (argparse: ingest / ask)
├── test.py                      # Quick config & API connectivity smoke test
├── requirements.txt             # Core runtime dependencies
├── requirements-backend.txt     # Optional FastAPI backend dependencies
├── .env                         # Active runtime config (API keys, model, paths)
├── .env.example                 # Template config with placeholders
├── .gitignore                   # VCS ignore rules
├── README.md                    # User-facing documentation (ZH+EN)
├── architect.md                 # This document
├── data/
│   └── sample_kb.txt            # Demo knowledge base (RAG concepts explained)
└── rag_kb/                      # Core Python package
    ├── __init__.py              # Package marker, exports config
    ├── config.py                # Centralized config from .env → AppConfig dataclass
    ├── document_loader.py       # .txt file → List[Document]
    ├── text_splitter.py         # Document chunking (RecursiveCharacterTextSplitter)
    ├── embeddings_setup.py      # Embedding model factory (HuggingFace local default)
    ├── llm_setup.py             # LLM client factory (ChatOpenAI, OpenAI-compatible)
    ├── vector_store.py          # ChromaDB wrapper: persist, write, retrieve
    └── rag_chain.py             # LCEL chain assembly (retriever + prompt + LLM)
```

---

## 3. Architecture Diagram

```
                        ┌──────────────────────────┐
                        │        CLI (main.py)       │
                        │   ingest / ask subcommands │
                        └────────┬─────────┬─────────┘
                                 │         │
              ┌──────────────────┘         └──────────────────┐
              ▼                                                ▼
    ┌─────────────────┐                              ┌─────────────────┐
    │   Ingest Pipeline │                              │   Ask Pipeline   │
    └────────┬────────┘                              └────────┬────────┘
             │                                                │
    ┌────────▼────────┐                              ┌────────▼────────┐
    │ document_loader  │                              │   llm_setup.py   │
    │  .txt → Documents│                              │ ChatOpenAI(...)  │
    └────────┬────────┘                              └────────┬────────┘
             │                                                │
    ┌────────▼────────┐                              ┌────────▼────────┐
    │ text_splitter.py │                              │ embeddings_setup │
    │ Documents → Chunks│                             │ HuggingFace(...) │
    └────────┬────────┘                              └────────┬────────┘
             │                                                │
    ┌────────▼────────┐                              ┌────────▼────────┐
    │ embeddings_setup │                              │ vector_store.py  │
    │  embed chunks    │                              │ as_retriever(k)  │
    └────────┬────────┘                              └────────┬────────┘
             │                                                │
    ┌────────▼────────┐                              ┌────────▼────────┐
    │ vector_store.py  │                              │  rag_chain.py    │
    │ Chroma.persist() │                              │ LCEL composition │
    └─────────────────┘                              └────────┬────────┘
                                                              │
                                              ┌───────────────▼───────────────┐
                                              │  question                     │
                                              │    → retriever (top-k chunks) │
                                              │    → format_docs (context)    │
                                              │    → ChatPromptTemplate       │
                                              │    → LLM                      │
                                              │    → StrOutputParser          │
                                              │    → answer (str)             │
                                              └───────────────────────────────┘

                    ┌──────────────────────────────────┐
                    │           config.py               │
                    │   .env → AppConfig (frozen)       │
                    │   Provides all runtime parameters │
                    └──────────────────────────────────┘
```

---

## 4. Module Details

### 4.1 `config.py` — Central Configuration

- Reads `.env` via `python-dotenv`
- Validates required fields (`OPENAI_API_KEY`)
- Returns a frozen `AppConfig` dataclass with fields:
  - `openai_api_key`, `openai_api_base`, `llm_model`
  - `embedding_api_key`, `embedding_model`, `embedding_api_base`
  - `chroma_persist_dir`, `chroma_collection_name`
- **Consumed by**: every other module in `rag_kb/`

### 4.2 `document_loader.py` — Document Loading

- `load_txt_file(path)` — uses `TextLoader(encoding="utf-8")` for single `.txt`
- `load_txt_directory(path, glob)` — uses `DirectoryLoader` with multithreading
- `load_txt_path(path)` — auto-dispatches to file or directory loader
- **Output**: `List[Document]` with `source` metadata

### 4.3 `text_splitter.py` — Document Chunking

- `RecursiveCharacterTextSplitter` with Chinese-aware separators: `["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]`
- Parameters: `chunk_size=800`, `chunk_overlap=120`
- **Input**: `List[Document]` → **Output**: `List[Document]` (smaller chunks)

### 4.4 `embeddings_setup.py` — Embedding Model Factory

- **Default**: `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` — runs locally on CPU, 384-dim normalized vectors
- **Alternative** (commented out): OpenAI-compatible remote embeddings via `OpenAIEmbeddings`
- **Input**: `AppConfig` → **Output**: `Embeddings` instance

### 4.5 `llm_setup.py` — LLM Client Factory

- Uses `ChatOpenAI` with OpenAI-compatible base URL (works with DeepSeek, Qwen, etc.)
- Default temperature: `0.2` (prioritizes factual accuracy)
- **Input**: `AppConfig`, optional `temperature` → **Output**: `BaseChatModel`

### 4.6 `vector_store.py` — ChromaDB Wrapper

Three operations:
| Function | Purpose |
|---|---|
| `get_chroma(embeddings, cfg)` | Get or create persistent Chroma client |
| `ingest_documents(docs, chroma)` | Embed + write documents to Chroma |
| `as_retriever(chroma, k)` | Wrap as LangChain `Retriever` with top-k |

### 4.7 `rag_chain.py` — RAG Chain Assembly

Uses **LangChain Expression Language (LCEL)** to compose:

```
RunnableParallel({
    context:  itemgetter("question") | retriever | format_docs
    question: itemgetter("question")
})
| ChatPromptTemplate.from_messages([system_prompt, user_msg])
| llm
| StrOutputParser()
```

- `format_docs(docs)` — formats retrieved chunks with `[片段 N]` labels and source attribution
- System prompt instructs LLM to answer **only from provided context**, in Chinese, or say "无法回答该问题"
- **Input**: `question: str` → **Output**: `answer: str`

### 4.8 `main.py` — CLI Entry Point

| Subcommand | Function | Key Flags |
|---|---|---|
| `ingest` | Load docs → split → embed → persist | `--path`, `--reset` |
| `ask` | Retrieve top-k → prompt → LLM → answer | `--question`, `--k`, `--temperature` |

- `ask` without `--question` enters interactive REPL mode
- `ingest --reset` drops the Chroma collection before re-ingestion

---

## 5. Data Flow Summary

```
                   ┌──────────────┐
                   │  .txt files   │
                   └──────┬───────┘
                          │ TextLoader / DirectoryLoader
                   ┌──────▼───────┐
                   │  Documents    │  (page_content + metadata.source)
                   └──────┬───────┘
                          │ RecursiveCharacterTextSplitter (chunk=800, overlap=120)
                   ┌──────▼───────┐
                   │  Chunks       │  (~800 chars each, overlapping)
                   └──────┬───────┘
                          │ HuggingFaceEmbeddings (384-dim)
                   ┌──────▼───────┐
                   │  Vectors      │  stored in ChromaDB (persisted to ./chroma_db/)
                   └──────┬───────┘
                          │ similarity search (top-k)
                   ┌──────▼───────┐
                   │  Context      │  formatted with [片段 N] labels + sources
                   └──────┬───────┘
                          │ injected into ChatPromptTemplate
                   ┌──────▼───────┐
                   │  LLM Answer   │  Chinese, context-grounded, cites sources
                   └──────────────┘
```

---

## 6. Design Decisions & Rationale

| Decision | Rationale |
|---|---|
| **Local HuggingFace embeddings (default)** | Zero cost, offline-capable, no API key needed for embeddings |
| **ChromaDB (persisted)** | Lightweight, no server process, survives restarts, good for demos |
| **OpenAI-compatible LLM API** | Backend-agnostic: swap DeepSeek / Qwen / OpenAI by changing `.env` URL |
| **Frozen dataclass config** | Immutable after load, prevents accidental mutation, easy to reason about |
| **LCEL composition** | Declarative, readable, supports LangSmith tracing, easy to swap components |
| **Chinese-tuned text splitter** | Custom separators (`。！？；，`) preserve semantic boundaries in Chinese text |
| **Temperature 0.2 default** | Low temperature for factual RAG — reduces hallucination |
| **Interactive REPL mode** | Quick iteration for testing retrieval quality without re-typing CLI flags |

---

## 7. Extension Points

The codebase contains comments and scaffolding for these extensions:

1. **FAISS vector store** — swap `chromadb` for `faiss` for larger-scale, in-memory similarity search
2. **Remote embeddings** — uncomment `OpenAIEmbeddings` in `embeddings_setup.py` for API-based embeddings
3. **FastAPI backend** — `requirements-backend.txt` and README describe a planned `POST /ask` and `POST /ingest` API (not yet implemented in code)
4. **Desktop client** — `.gitignore` references `desktop/` (Tauri + React) for a GUI wrapper
5. **Multiple collection support** — `chroma_collection_name` in config could be parameterized per knowledge domain

---

## 8. Dependency Graph

```
main.py
 ├── config.py          (standalone, no internal deps)
 ├── document_loader.py (standalone)
 ├── text_splitter.py   (standalone)
 ├── embeddings_setup.py → config.py
 ├── llm_setup.py        → config.py
 ├── vector_store.py     → config.py, embeddings_setup.py
 └── rag_chain.py        → vector_store.py, llm_setup.py
```

No circular dependencies. Each module depends only on `config.py` and/or lower-level utility modules.
