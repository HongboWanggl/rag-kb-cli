"""
RAG Knowledge Base — FastAPI 后端（供 Tauri 桌面端调用）
启动: python app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_kb.config import load_config
from rag_kb.embeddings_setup import build_embeddings
from rag_kb.llm_setup import build_llm
from rag_kb.rag_chain import build_rag_chain
from rag_kb.text_splitter import split_documents
from rag_kb.vector_store import as_retriever, get_chroma, ingest_documents
from rag_kb.document_loader import load_path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

cfg = load_config()
embeddings = build_embeddings(cfg)
store = get_chroma(embeddings, cfg.chroma_persist_dir, cfg.chroma_collection_name)
llm = build_llm(cfg, temperature=0.2)

app = FastAPI(title="RAG Knowledge Base")

# 允许桌面端跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    k: int = 4


class AskResponse(BaseModel):
    answer: str
    sources: list[str]


@app.post("/ask", response_model=AskResponse)
def api_ask(req: AskRequest):
    retriever = as_retriever(store, k=req.k)
    chain = build_rag_chain(retriever, llm)
    docs = retriever.invoke(req.question)
    answer = chain.invoke({"question": req.question})
    sources = [d.metadata.get("source", "unknown") for d in docs]
    return AskResponse(answer=answer, sources=sources)


@app.post("/ingest")
async def api_ingest(file: UploadFile = File(...)):
    tmp_dir = Path("data/uploads")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    file_path = tmp_dir / file.filename
    content = await file.read()
    file_path.write_bytes(content)
    docs = load_path(file_path)
    chunks = split_documents(docs)
    ids = ingest_documents(store, chunks)
    return {"status": "ok", "chunks": len(chunks), "ids": len(ids), "file": file.filename}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
