"""
RAGAS 评估框架：量化 RAG pipeline 的检索与生成质量。

指标说明：
- faithfulness：答案是否严格基于检索到的上下文（反幻觉）
- answer_relevancy：答案与问题的相关程度
- context_precision：检索结果中相关 chunk 的占比（精确率）
- context_recall：ground_truth 中的关键信息是否被检索到（召回率）
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable


def run_rag_pipeline(
    retriever: BaseRetriever,
    rag_chain: Runnable,
    questions: list[dict],
) -> list[dict]:
    """对每个测试问题执行完整 RAG 流程：检索上下文 + 生成答案。"""
    results: list[dict] = []
    for item in questions:
        q = item["question"]
        docs = retriever.invoke(q)
        contexts = [d.page_content for d in docs]
        answer = rag_chain.invoke({"question": q})

        results.append({
            "question": q,
            "ground_truth": item.get("ground_truth", ""),
            "answer": answer,
            "contexts": contexts,
        })
    return results


def run_ragas_evaluation(
    results: list[dict],
    evaluator_llm: BaseChatModel,
) -> dict[str, Any]:
    """使用 RAGAS 计算各项质量指标。"""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics.collections import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    ragas_llm = LangchainLLMWrapper(evaluator_llm)

    dataset = Dataset.from_dict({
        "question": [r["question"] for r in results],
        "answer": [r["answer"] for r in results],
        "contexts": [r["contexts"] for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    })

    metrics = [faithfulness, answer_relevancy, context_precision]
    has_gt = any(r["ground_truth"] for r in results)
    if has_gt:
        metrics.append(context_recall)

    result = evaluate(dataset=dataset, metrics=metrics, llm=ragas_llm)

    scores: dict[str, Any] = {}
    for metric_name, score in result.scores.items():
        scores[metric_name] = round(float(score), 4)

    return scores


def save_eval_results(
    scores: dict[str, Any],
    config: dict[str, Any],
    output_path: str | Path,
    results: list[dict] | None = None,
) -> Path:
    """保存评估结果为结构化 JSON，便于前后对比。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "metrics": scores,
        "num_questions": len(results) if results else 0,
    }
    if results:
        record["details"] = [
            {
                "question": r["question"],
                "ground_truth": r.get("ground_truth", ""),
                "answer": r["answer"],
                "num_contexts": len(r["contexts"]),
            }
            for r in results
        ]

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    return output_path


def load_eval_results(path: str | Path) -> dict[str, Any]:
    """加载历史评估结果。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_results(
    baseline: dict[str, Any],
    current: dict[str, Any],
) -> str:
    """对比两次评估结果，生成可读的差异报告。"""
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("RAGAS 评估对比报告")
    lines.append("=" * 60)
    lines.append(f"Baseline: {baseline.get('timestamp', 'N/A')}")
    lines.append(f"Current:  {current.get('timestamp', 'N/A')}")
    lines.append(f"Baseline config: {baseline.get('config', {})}")
    lines.append(f"Current config:  {current.get('config', {})}")
    lines.append("-" * 60)

    baseline_metrics = baseline.get("metrics", {})
    current_metrics = current.get("metrics", {})

    all_metrics = sorted(set(baseline_metrics) | set(current_metrics))
    for metric in all_metrics:
        b_val = baseline_metrics.get(metric, "N/A")
        c_val = current_metrics.get(metric, "N/A")
        if isinstance(b_val, (int, float)) and isinstance(c_val, (int, float)):
            delta = c_val - b_val
            sign = "+" if delta >= 0 else ""
            lines.append(
                f"  {metric:25s}: {b_val:.4f} → {c_val:.4f}  ({sign}{delta:.4f})"
            )
        else:
            lines.append(f"  {metric:25s}: {b_val} → {c_val}")

    lines.append("-" * 60)

    # 平均提升
    deltas = []
    for m in all_metrics:
        b = baseline_metrics.get(m)
        c = current_metrics.get(m)
        if isinstance(b, (int, float)) and isinstance(c, (int, float)):
            deltas.append(c - b)

    if deltas:
        avg_delta = sum(deltas) / len(deltas)
        sign = "+" if avg_delta >= 0 else ""
        lines.append(f"平均变化: {sign}{avg_delta:.4f}")

    lines.append("=" * 60)
    return "\n".join(lines)


def auto_generate_qa(
    chunks: list[str],
    llm: BaseChatModel,
    num_questions: int = 20,
) -> list[dict]:
    """利用 LLM 从知识库片段自动生成问答对，用于扩充测试集。"""
    step = max(1, len(chunks) // num_questions)
    selected = chunks[::step][:num_questions]

    qa_pairs: list[dict] = []
    for i, chunk in enumerate(selected):
        prompt = (
            "你是一个测试数据集生成助手。请根据以下文本生成一个问答对。\n"
            "要求：问题应具体且可验证；答案应严格基于文本内容，不要编造额外信息。\n"
            "输出格式：\n"
            "Q: <问题>\n"
            "A: <答案>\n\n"
            f"文本：\n{chunk[:1200]}"
        )
        try:
            response = llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)

            question = ""
            answer = ""
            for line in content.strip().split("\n"):
                stripped = line.strip()
                if stripped.lower().startswith("q:") or stripped.startswith("Q："):
                    question = stripped[2:].strip()
                elif stripped.lower().startswith("a:") or stripped.startswith("A："):
                    answer = stripped[2:].strip()

            if question and answer:
                qa_pairs.append({"question": question, "ground_truth": answer})
        except Exception:
            continue

    return qa_pairs
