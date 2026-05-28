"""
命令行入口：ingest（入库）/ ask（问答）/ evaluate（质量评估）。

【工业界作用】
- CLI 常用于批处理离线建索引、运维重跑、快速冒烟测试；
- 线上多为 API 服务（FastAPI）+ 队列异步建索引。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 确保从项目根目录可导入包 rag_kb
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_kb.config import load_config
from rag_kb.document_loader import load_txt_path
from rag_kb.embeddings_setup import build_embeddings
from rag_kb.evaluation import (
    compare_results,
    load_eval_results,
    run_rag_pipeline,
    run_ragas_evaluation,
    save_eval_results,
)
from rag_kb.evaluator import (
    build_report,
    export_results,
    export_test_set,
    generate_test_set,
    load_test_set,
    print_compare_reports,
    print_report,
    run_evaluation,
)
from rag_kb.llm_setup import build_llm
from rag_kb.rag_chain import build_rag_chain
from rag_kb.reranker import build_reranker_retriever
from rag_kb.text_splitter import split_documents
from rag_kb.vector_store import as_retriever, get_chroma, ingest_documents


def reset_chroma_collection(persist_directory: str, collection_name: str) -> None:
    """
    删除指定集合，确保重新入库时不会与旧向量混存。

    直接调用 chromadb 官方客户端，避免不同版本 LangChain 封装差异。
    """

    import chromadb

    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_directory)
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        # 集合不存在等情况：忽略即可
        pass


def cmd_ingest(args: argparse.Namespace) -> None:
    """
    入库子命令：串联 RAG 前半段（直到向量写入）。

    标准流水线：
    1）读取配置与 Embedding / 向量库句柄
    2）加载文档（支持 .txt / .pdf / .docx / .md）
    3）切分为小块，提升检索粒度
    4）调用向量库的 add_documents：内部会对每个 chunk 做 embedding 并写入索引
    """

    # ---- A. 配置与模型客户端（Embedding 决定向量空间，更换模型通常需要重建索引）----
    cfg = load_config()
    embeddings = build_embeddings(cfg)

    # ---- B. 可选：清空旧集合，避免不同 embedding 模型产生的向量混在同一空间里 ----
    if args.reset:
        reset_chroma_collection(cfg.chroma_persist_dir, cfg.chroma_collection_name)

    store = get_chroma(
        embeddings,
        persist_directory=cfg.chroma_persist_dir,
        collection_name=cfg.chroma_collection_name,
    )

    # ---- C. 文档加载：多格式支持 .txt / .pdf / .docx / .md ----
    print(f"[1/4] 正在加载文档: {args.path}")
    docs = load_txt_path(args.path)
    print(f"      原始文档块数: {len(docs)}")
    ext_counts: dict[str, int] = {}
    for d in docs:
        src = d.metadata.get("source", "unknown")
        ext = Path(src).suffix.lower() or "none"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
    if ext_counts:
        parts = ", ".join(f"{ext}:{n}" for ext, n in sorted(ext_counts.items()))
        print(f"      格式分布: {parts}")

    # ---- D. 文本分块：控制每条向量对应的文本长度与重叠区 ----
    print("[2/4] 正在文本分块…")
    chunks = split_documents(docs)
    print(f"      分块后数量: {len(chunks)}")

    # ---- E. 向量化与持久化：这一步会真实调用远程/本地 embedding 接口 ----
    print("[3/4] 正在向量化并写入 Chroma（首次会较慢）…")
    ids = ingest_documents(store, chunks)
    print(f"[4/4] 写入完成，新增向量条数: {len(ids)}")
    print(f"      持久化目录: {Path(cfg.chroma_persist_dir).resolve()}")


def cmd_ask(args: argparse.Namespace) -> None:
    """
    问答子命令：串联 RAG 后半段（检索 + 可选Rerank + 生成）。

    当 --rerank 开启时，使用两阶段检索：
    1）向量检索粗筛 top-N（默认 20）
    2）Cross-Encoder Reranker 精排至 top-K（默认 4）
    3）LCEL 链生成最终回答
    """

    cfg = load_config()
    embeddings = build_embeddings(cfg)
    store = get_chroma(
        embeddings,
        persist_directory=cfg.chroma_persist_dir,
        collection_name=cfg.chroma_collection_name,
    )

    if args.rerank:
        # 两阶段：粗筛 retrieve_k → 精排 top-k
        base_retriever = as_retriever(store, k=args.retrieve_k)
        retriever = build_reranker_retriever(
            base_retriever,
            top_n=args.k,
        )
        print(f"[Reranker] 粗筛 {args.retrieve_k} → 精排 {args.k}")
    else:
        retriever = as_retriever(store, k=args.k)

    llm = build_llm(cfg, temperature=args.temperature)
    chain = build_rag_chain(retriever, llm)

    if args.question:
        answer = chain.invoke({"question": args.question})
        print(answer)
        return

    print("进入交互问答模式，输入空行或 Ctrl+C 结束。\n")
    while True:
        try:
            q = input("问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return
        if not q:
            print("再见。")
            return
        answer = chain.invoke({"question": q})
        print(f"回答> {answer}\n")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """
    评估子命令：运行 RAGAS 指标对当前 RAG pipeline 做量化评估。

    流程：
    1）加载测试问题集
    2）对每个问题执行 检索+生成
    3）用 RAGAS 计算 faithfulness / answer_relevancy / context_precision / context_recall
    4）保存结果 JSON，可选与 baseline 对比
    """
    cfg = load_config()
    embeddings = build_embeddings(cfg)
    store = get_chroma(
        embeddings,
        persist_directory=cfg.chroma_persist_dir,
        collection_name=cfg.chroma_collection_name,
    )

    retriever = as_retriever(store, k=args.k)
    llm = build_llm(cfg, temperature=0.0)
    chain = build_rag_chain(retriever, llm)

    # 加载测试问题
    questions_path = Path(args.questions)
    if not questions_path.exists():
        print(f"测试问题文件不存在: {questions_path}")
        return

    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
    print(f"已加载 {len(questions)} 个测试问题")

    # 执行 RAG pipeline
    print("正在执行 RAG 流程（检索 + 生成）…")
    results = run_rag_pipeline(retriever, chain, questions)
    print(f"完成 {len(results)} 条答案生成")

    # RAGAS 评估
    print("正在计算 RAGAS 指标…")
    evaluator_llm = build_llm(cfg, temperature=0.0)
    scores = run_ragas_evaluation(results, evaluator_llm)

    # 当前配置快照
    config_snapshot = {
        "embedding_model": cfg.embedding_model,
        "llm_model": cfg.llm_model,
        "k_retrieval": args.k,
    }

    # 打印结果
    print("\n" + "=" * 50)
    print("RAGAS 评估结果")
    print("=" * 50)
    for metric, value in scores.items():
        print(f"  {metric:25s}: {value:.4f}")
    print("=" * 50)

    # 保存结果
    output_path = Path(args.output)
    save_eval_results(scores, config_snapshot, output_path, results)
    print(f"\n结果已保存至: {output_path.resolve()}")

    # 与 baseline 对比
    if args.compare:
        baseline_path = Path(args.baseline)
        if baseline_path.exists():
            baseline = load_eval_results(baseline_path)
            report = compare_results(baseline, {"timestamp": "", "config": config_snapshot, "metrics": scores})
            print("\n" + report)
        else:
            print(f"Baseline 文件不存在: {baseline_path}")


def cmd_eval(args: argparse.Namespace) -> None:
    """
    轻量测评子命令：LLM-as-Judge 全流程 RAG 自动评估。

    功能：
    - --generate：从知识库自动生成 10 组 QA 测试集
    - --run：运行全指标测评（质量 4 项 + 性能 3 项）
    - --sweep-k：参数对比模式，一次测试多个 k 值并输出对比表

    示例：
      python main.py eval --generate           # 生成测试集
      python main.py eval --run                 # 默认 k=4 测评
      python main.py eval --run --k 8 --temp 0.0  # 自定义参数
      python main.py eval --run --sweep-k 4,8,12,16  # k 值扫参对比
    """
    from langchain_openai import ChatOpenAI

    cfg = load_config()
    embeddings = build_embeddings(cfg)
    store = get_chroma(
        embeddings,
        persist_directory=cfg.chroma_persist_dir,
        collection_name=cfg.chroma_collection_name,
    )

    # ── Mode 1: Generate test set ──
    if args.generate:
        print("正在从知识库提取文档片段…")
        existing = store.get()
        all_chunks = existing.get("documents", [])
        if not all_chunks:
            print("错误：知识库为空，请先运行 ingest 导入文档。")
            return
        print(f"已提取 {len(all_chunks)} 个片段，正在生成测试集（n={args.n_questions}）…")

        llm = build_llm(cfg, temperature=0.7)
        test_set = generate_test_set(all_chunks, llm, n=args.n_questions)
        out = export_test_set(test_set, args.output)
        print(f"已生成 {len(test_set)} 组问答 → {out.resolve()}")
        return

    # ── Mode 2: Run evaluation (single or sweep) ──
    if args.run:
        # Load test set
        q_path = Path(args.questions)
        if not q_path.exists():
            print(f"测试集不存在: {q_path}")
            print("请先运行: python main.py eval --generate")
            return

        test_set = load_test_set(q_path)
        print(f"已加载 {len(test_set)} 组测试问答\n")

        # Determine sweep values
        if args.sweep_k:
            k_values = [int(x.strip()) for x in args.sweep_k.split(",")]
        else:
            k_values = [args.k]

        # Run evaluation for each config
        reports: list = []
        for k_val in k_values:
            cfg_label = f"k={k_val}, temp={args.temp}"
            if args.top_p is not None:
                cfg_label += f", top_p={args.top_p}"

            # Build retriever
            retriever = as_retriever(store, k=k_val)

            # Build LLM with top_p support (not in build_llm)
            judge_llm = ChatOpenAI(
                model=cfg.llm_model,
                api_key=cfg.openai_api_key,
                base_url=cfg.openai_api_base,
                temperature=0.0,
            )
            gen_llm = ChatOpenAI(
                model=cfg.llm_model,
                api_key=cfg.openai_api_key,
                base_url=cfg.openai_api_base,
                temperature=args.temp,
                model_kwargs={"top_p": args.top_p} if args.top_p is not None else {},
            )

            chain = build_rag_chain(retriever, gen_llm)
            config_dict = {"k": k_val, "temp": args.temp, "top_p": args.top_p}

            print(f"正在测评: {cfg_label} …")
            results = run_evaluation(test_set, retriever, chain, judge_llm)
            report = build_report(results, "RAG Evaluation", config_dict)
            reports.append(report)

        # Print report(s)
        if len(reports) == 1:
            print_report(reports[0])
            export_results(reports[0], args.output)
            print(f"\n结果已保存 → {Path(args.output).resolve()}")
        else:
            print_compare_reports(reports)
            # Save the first (mid) result as representative
            mid_idx = len(reports) // 2
            export_results(reports[mid_idx], args.output)
            print(f"\n代表结果已保存 → {Path(args.output).resolve()}")

        return

    print("请指定操作: --generate 或 --run")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LangChain 简易 RAG 知识库 CLI（Chroma 本地向量库）"
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="导入文档到向量库 (.txt/.pdf/.docx/.md)")
    p_ingest.add_argument(
        "--path",
        required=True,
        help="文档路径（文件或目录），支持 .txt / .pdf / .docx / .md",
    )
    p_ingest.add_argument(
        "--reset",
        action="store_true",
        help="清空当前集合后重新入库（模型更换时建议使用）",
    )
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="基于已入库知识回答问题")
    p_ask.add_argument("--question", "-q", default="", help="单次提问；省略则进入交互模式")
    p_ask.add_argument("--k", type=int, default=4, help="最终送入 LLM 的片段数")
    p_ask.add_argument(
        "--rerank",
        action="store_true",
        help="启用 Cross-Encoder Reranker 两阶段检索",
    )
    p_ask.add_argument(
        "--retrieve-k",
        type=int,
        default=20,
        help="Reranker 第一阶段粗筛条数（仅 --rerank 时生效）",
    )
    p_ask.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="LLM 温度，越低越偏事实复述",
    )
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("evaluate", help="运行 RAGAS 质量评估")
    p_eval.add_argument(
        "--questions",
        default="eval_data/benchmark_questions.json",
        help="测试问题 JSON 文件路径",
    )
    p_eval.add_argument("--k", type=int, default=4, help="检索返回条数")
    p_eval.add_argument(
        "--output",
        default="eval_data/latest_results.json",
        help="评估结果输出路径",
    )
    p_eval.add_argument(
        "--baseline",
        default="eval_data/baseline_results.json",
        help="Baseline 结果文件路径",
    )
    p_eval.add_argument(
        "--compare",
        action="store_true",
        help="与 baseline 对比并输出差异报告",
    )
    p_eval.set_defaults(func=cmd_evaluate)

    p_eval2 = sub.add_parser("eval", help="轻量 RAG 测评（LLM-as-Judge，无外部依赖）")
    p_eval2.add_argument(
        "--generate", action="store_true",
        help="从知识库自动生成 10 组 QA 测试集",
    )
    p_eval2.add_argument(
        "--run", action="store_true",
        help="运行全指标测评",
    )
    p_eval2.add_argument(
        "--questions", default="eval_data/auto_test_set.json",
        help="测试集 JSON 路径（--run 时使用）",
    )
    p_eval2.add_argument(
        "--n-questions", type=int, default=10,
        help="生成测试集的问题数量",
    )
    p_eval2.add_argument("--k", type=int, default=4, help="检索 top-k")
    p_eval2.add_argument(
        "--top-p", type=float, default=None,
        help="LLM top_p 采样参数",
    )
    p_eval2.add_argument(
        "--temp", type=float, default=0.2,
        help="LLM temperature",
    )
    p_eval2.add_argument(
        "--sweep-k", type=str, default=None,
        help="k 值扫参对比，逗号分隔，如 4,8,12,16",
    )
    p_eval2.add_argument(
        "--output", default="eval_data/eval_output.json",
        help="测评结果输出路径",
    )
    p_eval2.set_defaults(func=cmd_eval)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
