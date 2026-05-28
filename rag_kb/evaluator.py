"""
RAG 自动测评系统 — 零外部依赖，LLM-as-Judge 架构。

覆盖 4 大核心质量指标 + 3 项性能指标 + 自动测试集生成 + 参数对比。

指标说明：
  检索层：Context Precision（精确率）、Context Recall（召回率）
  生成层：Faithfulness（忠实度/反幻觉）、Answer Relevancy（答案相关性）
  性能层：E2E Latency、Retrieval Latency、Generation Latency、Token Estimate

架构：完全复用项目现有组件（config / retriever / rag_chain），LLM-as-Judge 评分。
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable


# ═══════════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════════

@dataclass
class EvalResult:
    """单条 QA 的完整测评结果。"""
    question: str
    ground_truth: str
    answer: str
    contexts: list[str]
    context_precision: float  # 0-1
    context_recall: float     # 0-1
    faithfulness: float       # 0-1
    answer_relevancy: float   # 0-1
    latency_e2e_ms: float
    latency_retrieval_ms: float
    latency_generation_ms: float
    token_estimate: int


@dataclass
class EvalReport:
    """聚合测评报告。"""
    title: str
    config: dict[str, Any]
    results: list[EvalResult] = field(default_factory=list)
    avg_context_precision: float = 0.0
    avg_context_recall: float = 0.0
    avg_faithfulness: float = 0.0
    avg_answer_relevancy: float = 0.0
    avg_latency_e2e_ms: float = 0.0
    avg_retrieval_ms: float = 0.0
    avg_generation_ms: float = 0.0
    avg_token_estimate: int = 0

    @property
    def composite_score(self) -> float:
        """质量综合分（四项等权平均）。"""
        return (
            self.avg_context_precision
            + self.avg_context_recall
            + self.avg_faithfulness
            + self.avg_answer_relevancy
        ) / 4.0


# ═══════════════════════════════════════════════════════════════
# Token Estimation (no tiktoken dependency)
# ═══════════════════════════════════════════════════════════════

def _estimate_tokens(text: str) -> int:
    """粗略估算 token 数。中文 ≈1.5 char/token, 其他 ≈4 char/token。"""
    if not text:
        return 1
    cn = sum(1 for c in text if '一' <= c <= '鿿' or '　' <= c <= '〿')
    other = len(text) - cn
    return max(1, math.ceil(cn / 1.5 + other / 4.0))


# ═══════════════════════════════════════════════════════════════
# LLM Response Parsers
# ═══════════════════════════════════════════════════════════════

def _parse_single_score(text: str, default: float = 3.0) -> float:
    """从 LLM 输出中提取 1-5 评分。"""
    # 优先匹配独立的 1-5 数字
    m = re.search(r'(?:评分|score|rating)[^\d]*([1-5])', text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m = re.search(r'\b([1-5])\b(?!\d)', text)
    if m:
        return float(m.group(1))
    # fallback
    m = re.search(r'(\d+)', text)
    if m:
        return float(min(max(int(m.group(1)), 1), 5))
    return default


def _parse_json_array(text: str, expected_len: int) -> list[int]:
    """从 LLM 输出中提取 JSON 整数数组。"""
    m = re.search(r'\[[\d,\s]+\]', text)
    if m:
        try:
            arr = json.loads(m.group())
            return [min(max(int(x), 1), 5) for x in arr[:expected_len]]
        except (json.JSONDecodeError, ValueError):
            pass
    return [3] * expected_len


# ═══════════════════════════════════════════════════════════════
# LLM-as-Judge Scoring Functions
# ═══════════════════════════════════════════════════════════════

def score_context_precision(
    question: str, contexts: list[str], judge: BaseChatModel
) -> float:
    """Context Precision: 检索结果中相关 chunk 的精确率 (0-1)。

    对每个 chunk 评估与问题的相关性，取均值。"""
    if not contexts:
        return 0.0

    ctx_lines = "\n".join(
        f"[{i+1}] {c[:250]}..." if len(c) > 250 else f"[{i+1}] {c}"
        for i, c in enumerate(contexts)
    )
    prompt = (
        "评估检索质量：请对以下每个上下文片段与问题的相关性打分（1-5）。\n"
        "1=无关 2=略有关 3=部分相关 4=相关 5=高度相关\n"
        f"\n问题：{question}\n\n上下文：\n{ctx_lines}\n\n"
        "请只输出一个 JSON 数组，如 [4,5,2,3]，无需其他文字。"
    )
    try:
        resp = judge.invoke(prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
        scores = _parse_json_array(content, len(contexts))
        return sum(scores) / (len(scores) * 5.0)
    except Exception:
        return 0.0


def score_context_recall(
    question: str, ground_truth: str, contexts: list[str], judge: BaseChatModel
) -> float:
    """Context Recall: ground_truth 中关键信息被检索到的比例 (0-1)。"""
    if not ground_truth or not contexts:
        return 0.0

    ctx_text = "\n---\n".join(c[:400] for c in contexts)
    prompt = (
        "评估检索覆盖度：标准答案中的关键信息在检索到的上下文中能找到多少？\n"
        "1=几乎找不到 2=少部分 3=约一半 4=大部分 5=完全覆盖\n"
        f"\n问题：{question}\n标准答案：{ground_truth}\n上下文：\n{ctx_text}\n\n"
        "请只输出一个 1-5 的整数评分。"
    )
    try:
        resp = judge.invoke(prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
        return _parse_single_score(content) / 5.0
    except Exception:
        return 0.0


def score_faithfulness(
    answer: str, contexts: list[str], judge: BaseChatModel
) -> float:
    """Faithfulness: 答案是否忠实于检索到的上下文（反幻觉）(0-1)。"""
    if not answer or not contexts:
        return 0.0

    ctx_text = "\n---\n".join(c[:400] for c in contexts)
    prompt = (
        "评估答案忠实度：回答中的陈述是否都能在上下文中找到明确依据？\n"
        "1=完全编造 2=大部分编造 3=部分有依据 4=大部分有依据 5=完全基于上下文\n"
        f"\n上下文：\n{ctx_text}\n\n回答：{answer}\n\n"
        "请只输出一个 1-5 的整数评分。"
    )
    try:
        resp = judge.invoke(prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
        return _parse_single_score(content) / 5.0
    except Exception:
        return 0.0


def score_answer_relevancy(
    question: str, answer: str, judge: BaseChatModel
) -> float:
    """Answer Relevancy: 回答是否直接且完整地回应了问题 (0-1)。"""
    if not answer:
        return 0.0

    prompt = (
        "评估答案相关性：回答在多大程度上直接回应了问题？\n"
        "1=不相关 2=略有关联 3=部分回应 4=基本回应 5=直接且完整回应\n"
        f"\n问题：{question}\n回答：{answer}\n\n"
        "请只输出一个 1-5 的整数评分。"
    )
    try:
        resp = judge.invoke(prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
        return _parse_single_score(content) / 5.0
    except Exception:
        return 0.0


# ═══════════════════════════════════════════════════════════════
# Test Set Generation
# ═══════════════════════════════════════════════════════════════

def generate_test_set(
    chunks: list[str],
    llm: BaseChatModel,
    n: int = 10,
) -> list[dict]:
    """从知识库 chunks 中自动生成 n 组 QA 测试对。

    Args:
        chunks: 知识库文本片段列表
        llm: 用于生成 QA 的 LLM
        n: 期望生成的 QA 对数

    Returns:
        [{"question": "...", "ground_truth": "..."}, ...]
    """
    step = max(1, len(chunks) // n)
    selected = chunks[::step][:n]

    qa_pairs: list[dict] = []
    for chunk in selected:
        prompt = (
            "你是一个 RAG 测试数据集生成器。根据以下文本生成一个可验证的问答对。\n"
            "要求：问题具体、答案严格基于文本、不要编造。\n"
            "输出格式（严格遵守）：\n"
            "Q: <问题>\n"
            "A: <答案>\n"
            f"\n文本：\n{chunk[:1200]}"
        )
        try:
            resp = llm.invoke(prompt)
            content = resp.content if hasattr(resp, "content") else str(resp)

            question, answer = "", ""
            for line in content.strip().split("\n"):
                s = line.strip()
                if s.lower().startswith("q:") or s.startswith("Q："):
                    question = s[2:].strip().lstrip("：:")
                elif s.lower().startswith("a:") or s.startswith("A："):
                    answer = s[2:].strip().lstrip("：:")

            if question and answer:
                qa_pairs.append({"question": question, "ground_truth": answer})
        except Exception:
            continue

    return qa_pairs


# ═══════════════════════════════════════════════════════════════
# Core Evaluation Pipeline
# ═══════════════════════════════════════════════════════════════

def run_evaluation(
    test_set: list[dict],
    retriever: BaseRetriever,
    rag_chain: Runnable,
    judge_llm: BaseChatModel,
) -> list[EvalResult]:
    """对测试集中每条 QA 执行完整 RAG 流程并计算全部指标。

    Args:
        test_set: [{"question": ..., "ground_truth": ...}, ...]
        retriever: LangChain BaseRetriever 实例
        rag_chain: build_rag_chain() 返回的 LCEL chain
        judge_llm: 用于 LLM-as-Judge 评分的模型（通常用同款 LLM）

    Returns:
        list[EvalResult] — 每条 QA 的完整测评数据
    """
    results: list[EvalResult] = []

    for idx, item in enumerate(test_set):
        q = item["question"]
        gt = item.get("ground_truth", "")

        # ── Stage 1: Retrieval (timed) ──
        t0 = time.perf_counter()
        try:
            docs = retriever.invoke(q)
        except Exception:
            docs = []
        t1 = time.perf_counter()
        contexts = [d.page_content for d in docs]
        retrieval_ms = (t1 - t0) * 1000.0

        # ── Stage 2: Generation (timed) ──
        try:
            answer = rag_chain.invoke({"question": q})
        except Exception:
            answer = "[ERROR] 生成失败"
        t2 = time.perf_counter()
        e2e_ms = (t2 - t0) * 1000.0
        gen_ms = max(0.0, e2e_ms - retrieval_ms)

        # ── Token Estimate ──
        ctx_joined = " ".join(contexts)
        token_est = _estimate_tokens(ctx_joined + answer)

        # ── Quality Scoring (LLM-as-Judge) ──
        cp = score_context_precision(q, contexts, judge_llm)
        cr = score_context_recall(q, gt, contexts, judge_llm) if gt else 0.0
        faith = score_faithfulness(answer, contexts, judge_llm)
        ar = score_answer_relevancy(q, answer, judge_llm)

        results.append(EvalResult(
            question=q,
            ground_truth=gt,
            answer=answer,
            contexts=contexts,
            context_precision=round(cp, 4),
            context_recall=round(cr, 4),
            faithfulness=round(faith, 4),
            answer_relevancy=round(ar, 4),
            latency_e2e_ms=round(e2e_ms, 1),
            latency_retrieval_ms=round(retrieval_ms, 1),
            latency_generation_ms=round(gen_ms, 1),
            token_estimate=token_est,
        ))

    return results


def build_report(
    results: list[EvalResult], title: str, config: dict[str, Any]
) -> EvalReport:
    """将测评结果列表聚合为汇总报告。"""
    report = EvalReport(title=title, config=config, results=results)
    n = len(results)
    if n == 0:
        return report

    report.avg_context_precision = sum(r.context_precision for r in results) / n
    report.avg_context_recall = sum(r.context_recall for r in results) / n
    report.avg_faithfulness = sum(r.faithfulness for r in results) / n
    report.avg_answer_relevancy = sum(r.answer_relevancy for r in results) / n
    report.avg_latency_e2e_ms = sum(r.latency_e2e_ms for r in results) / n
    report.avg_retrieval_ms = sum(r.latency_retrieval_ms for r in results) / n
    report.avg_generation_ms = sum(r.latency_generation_ms for r in results) / n
    report.avg_token_estimate = int(sum(r.token_estimate for r in results) / n)
    return report


# ═══════════════════════════════════════════════════════════════
# Report Rendering (Terminal ASCII Table)
# ═══════════════════════════════════════════════════════════════

_BAR = "─"
_TOP = "╔" + _BAR * 62 + "╗"
_MID = "╠" + _BAR * 62 + "╣"
_SEP = "╟" + _BAR * 34 + "┬" + _BAR * 27 + "╢"
_BOT = "╚" + _BAR * 62 + "╝"
_W = 62


def _bar_chart(val: float, width: int = 8) -> str:
    """0.82 → ████████░░"""
    filled = round(val * width)
    return "█" * filled + "░" * (width - filled)


def _fmt_val(v: float, precision: int = 4) -> str:
    return f"{v:.{precision}f}"


def print_report(report: EvalReport) -> None:
    """终端打印单次测评的格式化 ASCII 报告。"""
    cfg = report.config
    cfg_str = f"k={cfg.get('k','?')}  temp={cfg.get('temp','?')}  top_p={cfg.get('top_p','?')}"

    lines: list[str] = []
    lines.append(_TOP)
    lines.append(f"║  {report.title:^{_W-4}}║")
    lines.append(f"║  {cfg_str:<{_W-4}}║")
    lines.append(_MID)
    lines.append(f"║  {'QUALITY METRICS':<{_W-4}}║")
    lines.append(_SEP)

    def _row(label: str, value: float) -> str:
        bar = _bar_chart(value)
        return f"║  {label:<30} │ {_fmt_val(value):<6} {bar} ║"

    lines.append(_row("Context Precision", report.avg_context_precision))
    lines.append(_row("Context Recall", report.avg_context_recall))
    lines.append(_row("Faithfulness (anti-hallucination)", report.avg_faithfulness))
    lines.append(_row("Answer Relevancy", report.avg_answer_relevancy))

    lines.append(f"╟{'─'*34}┴{'─'*27}╢")
    comp = report.composite_score
    lines.append(f"║  {'Composite Score (unweighted avg)':<30} │ {_fmt_val(comp):<6} {_bar_chart(comp)} ║")

    lines.append(_MID)
    lines.append(f"║  {'PERFORMANCE METRICS':<{_W-4}}║")
    lines.append(_SEP)

    lines.append(f"║  {'E2E Latency (avg)':<30} │ {report.avg_latency_e2e_ms:>8.1f} ms ║")
    lines.append(f"║  {'Retrieval Latency (avg)':<30} │ {report.avg_retrieval_ms:>8.1f} ms ║")
    lines.append(f"║  {'Generation Latency (avg)':<30} │ {report.avg_generation_ms:>8.1f} ms ║")
    lines.append(f"║  {'Avg Token Estimate':<30} │ {report.avg_token_estimate:>8}    ║")
    lines.append(_BOT)

    print("\n".join(lines))


def print_compare_reports(reports: list[EvalReport]) -> None:
    """终端打印多组参数对比的测评报告（并排对比）。

    每组 report 代表一组配置（如 k=4, k=8, k=12）。
    """
    n = len(reports)
    if n == 0:
        return

    col_w = max(14, (62 - 22) // n)
    total_w = 22 + n * (col_w + 1)

    hline = "─" * total_w
    top = "╔" + hline[1:-1] + "╗"
    mid = "╠" + hline[1:-1] + "╣"
    bot = "╚" + hline[1:-1] + "╝"

    header_labels = []
    for r in reports:
        k = r.config.get("k", "?")
        t = r.config.get("temp", "?")
        header_labels.append(f"k={k},t={t}")

    lines: list[str] = []
    lines.append(top)
    lines.append(f"║ {'Parameter Sweep Comparison':^{total_w-4}}║")
    lines.append(mid)

    header = f"║ {'Metric':<20} │"
    for label in header_labels:
        header += f" {label:^{col_w}}│"
    lines.append(header)
    lines.append(f"╟{'─'*20}┼{'─'*(total_w-22)}╢")

    def _row(name: str, values: list[float], fmt: str = ".4f") -> str:
        row = f"║ {name:<20} │"
        for v in values:
            row += f" {v:{fmt}}".center(col_w + 1) + "│"
        return row

    metrics = [
        ("Context Precision",    [r.avg_context_precision for r in reports]),
        ("Context Recall",       [r.avg_context_recall for r in reports]),
        ("Faithfulness",         [r.avg_faithfulness for r in reports]),
        ("Answer Relevancy",     [r.avg_answer_relevancy for r in reports]),
        ("Composite Score",      [r.composite_score for r in reports]),
    ]
    for name, vals in metrics:
        lines.append(_row(name, vals))

    lines.append(f"╟{'─'*20}┼{'─'*(total_w-22)}╢")

    lines.append(_row("E2E Latency (ms)",     [r.avg_latency_e2e_ms for r in reports], ".0f"))
    lines.append(_row("Retrieval (ms)",       [r.avg_retrieval_ms for r in reports], ".0f"))
    lines.append(_row("Generation (ms)",      [r.avg_generation_ms for r in reports], ".0f"))
    lines.append(_row("Avg Tokens",           [float(r.avg_token_estimate) for r in reports], ".0f"))

    lines.append(bot)
    print("\n".join(lines))


# ═══════════════════════════════════════════════════════════════
# Persistence
# ═══════════════════════════════════════════════════════════════

def export_results(report: EvalReport, path: str | Path) -> Path:
    """将测评报告导出为轻量 JSON 文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    record: dict[str, Any] = {
        "title": report.title,
        "config": report.config,
        "num_questions": len(report.results),
        "metrics": {
            "context_precision": round(report.avg_context_precision, 4),
            "context_recall": round(report.avg_context_recall, 4),
            "faithfulness": round(report.avg_faithfulness, 4),
            "answer_relevancy": round(report.avg_answer_relevancy, 4),
            "composite_score": round(report.composite_score, 4),
        },
        "performance": {
            "avg_latency_e2e_ms": round(report.avg_latency_e2e_ms, 1),
            "avg_retrieval_ms": round(report.avg_retrieval_ms, 1),
            "avg_generation_ms": round(report.avg_generation_ms, 1),
            "avg_token_estimate": report.avg_token_estimate,
        },
        "details": [
            {
                "question": r.question,
                "ground_truth": r.ground_truth,
                "answer": r.answer[:500],
                "context_precision": r.context_precision,
                "context_recall": r.context_recall,
                "faithfulness": r.faithfulness,
                "answer_relevancy": r.answer_relevancy,
                "latency_ms": r.latency_e2e_ms,
                "tokens": r.token_estimate,
            }
            for r in report.results
        ],
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    return path


def export_test_set(test_set: list[dict], path: str | Path) -> Path:
    """保存生成的测试集为 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)
    return path


def load_test_set(path: str | Path) -> list[dict]:
    """加载测试集 JSON 文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
