# LangChain 简易 RAG 知识库（纯命令行）

面向 **Python + LangChain** 学习者的最小可运行示例：完整走通 **文档加载 → 分块 → Embedding → 向量库（Chroma 本地持久化）→ 相似度检索 → LLM 生成**。

## 完整依赖清单（requirements.txt）

| 包名 | 作用 |
|------|------|
| `langchain` | LangChain 主包与高层链能力 |
| `langchain-core` | LCEL、消息、提示词、Runnable 等核心抽象 |
| `langchain-community` | 社区集成（如 `TextLoader`、`DirectoryLoader`） |
| `langchain-openai` | OpenAI 兼容的 `ChatOpenAI`、`OpenAIEmbeddings` |
| `langchain-text-splitters` | 官方文本切分器（`RecursiveCharacterTextSplitter`） |
| `langchain-chroma` | 官方 Chroma 向量库封装 |
| `chromadb` | Chroma 本地嵌入式引擎 |
| `python-dotenv` | 从 `.env` 加载环境变量 |
| `openai` | OpenAI Python SDK（被 `langchain-openai` 使用） |

> 说明：你要求「Chroma 或 FAISS」。本仓库默认 **Chroma**（自带持久化目录，最适合本地练手）。若改 **FAISS**，可安装 `faiss-cpu` 与 `langchain-community` 中的 `FAISS` 向量库类，把 `rag_kb/vector_store.py` 换成 `from langchain_community.vectorstores import FAISS` 即可，其余 RAG 链可保持不变。

## 环境要求

- Windows / macOS / Linux 均可  
- **Python 3.10+**（推荐 3.11）

## 环境安装步骤

```powershell
cd c:\Users\19367\Desktop\LangChain\rag_kb_cli
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
copy .env.example .env
# 用编辑器打开 .env，填写 OPENAI_API_KEY，并按需修改模型名与 API 地址
```

> macOS / Linux 激活虚拟环境：`source .venv/bin/activate`

## 运行方法

### 1）导入知识（txt 文件或目录）

```powershell
# 导入示例知识库（单文件）
python main.py ingest --path .\data\sample_kb.txt

# 或导入整个目录下所有 txt（递归）
python main.py ingest --path .\data

# 若更换了 Embedding 模型或想清空旧索引重建
python main.py ingest --path .\data --reset
```

### 2）问答

```powershell
# 单次提问
python main.py ask -q "Chroma 适合什么场景？"

# 交互模式（多轮）
python main.py ask

# 调整检索条数与温度
python main.py ask -q "RAG 有哪些步骤？" --k 6 --temperature 0.1
```

## 使用教程（建议学习顺序）

1. 阅读 `rag_kb/config.py`：理解 **API Key / Base URL / 模型名** 如何与代码解耦。  
2. 阅读 `rag_kb/document_loader.py`：理解 **Document** 与 **metadata（来源）** 对可追溯性的意义。  
3. 阅读 `rag_kb/text_splitter.py`：理解 **chunk_size / overlap** 与中文 `separators` 对召回的影响。  
4. 阅读 `rag_kb/vector_store.py`：理解 **持久化目录** 与 **Retriever 的 k**。  
5. 阅读 `rag_kb/rag_chain.py`：理解 **LCEL** 如何把检索与生成拼成一条链。  
6. 对照 `main.py` 看 **ingest** 与 **ask** 如何串起全流程。

每份源码顶部都有 **「工业界作用 / 优化思路」** 注释，便于你对照真实业务扩展。

## 目录结构

```
rag_kb_cli/
  main.py                 # CLI 入口：ingest / ask
  requirements.txt
  .env.example
  data/
    sample_kb.txt         # 示例 txt，可自行替换
  rag_kb/
    config.py             # 环境变量与路径配置
    document_loader.py    # 文档加载
    text_splitter.py      # 文本分块
    embeddings_setup.py   # Embedding 客户端
    llm_setup.py          # LLM 客户端
    vector_store.py       # Chroma 写入与 Retriever
    rag_chain.py          # LCEL 组装 RAG
```

向量数据默认写入项目下的 `chroma_db/`（可在 `.env` 中修改 `CHROMA_PERSIST_DIR`）。

## 常见问题

- **ImportError / 版本不兼容**：请使用 `requirements.txt` 安装；若你本地已有旧版 LangChain，建议在全新 venv 中安装。  
- **编码错误**：`TextLoader` 默认 `utf-8`；若你的 txt 为 `gbk`，请在 `document_loader.py` 中改为 `encoding="gbk"`。  
- **429 / 限流**：降低并发、换更高配额账号，或在 `ingest` 时拆批（工业界会用队列与异步重试）。

## Windows 桌面助手框架（FastAPI + Tauri + React）

在 **不修改 `rag_kb/`** 的前提下，新增：

- `backend/`：FastAPI 服务；`backend/chat/rag_gateway.py` 通过 `rag_kb.rag_chain.build_rag_chain` 调用既有 RAG。
- `desktop/`：Tauri 2 桌面壳（系统托盘、全局快捷键 `Ctrl+Shift+Space` 唤起窗口）+ React 聊天与 `.txt` 上传。

### 额外依赖

```powershell
pip install -r requirements-backend.txt
```

桌面端还需要 **Node.js** 与 **Rust（rustup + MSVC 工具链）**；首次构建会下载依赖较慢。

### 启动顺序（开发）

1）在 `rag_kb_cli` 根目录启动 API：

```powershell
python -m backend
```

默认监听 `http://127.0.0.1:8765`。

2）另开终端启动桌面（开发模式会拉起 Vite）：

```powershell
cd desktop
npm install
npm run tauri dev
```

前端默认请求同一台机器的 `8765`；若端口不同，可在 `desktop` 下创建 `.env` 设置 `VITE_API_BASE=http://127.0.0.1:8765`。

### API 一览（骨架）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| POST | `/api/chat/` | JSON：`{ "message": "...", "session_id": null, "retrieve_k": 4, "temperature": 0.2 }` |
| POST | `/api/kb/upload` | `multipart/form-data` 字段名 `file`；查询参数 `reset=true` 清空集合后入库 |

`backend/memory/` 为会话记忆接口占位（`NullMemoryStore`），`ChatService` 中已预留 TODO。

## 许可证

学习示例代码，可自由修改使用。
