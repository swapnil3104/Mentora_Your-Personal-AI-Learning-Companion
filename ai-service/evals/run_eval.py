#!/usr/bin/env python3
"""
Mentora RAG Evaluation Harness
==============================
Computes deterministic retrieval metrics (Hit Rate@K, Recall@K, Precision@K,
MRR, relevance score stats, latency breakdown) and optional Ragas LLM-as-judge
metrics (Faithfulness, Answer Relevancy, Context Precision, Context Recall)
using local Ollama models. Optionally exports traces to Arize Phoenix.

Usage:
  # Fast retrieval-only evaluation (no LLM generation or judge)
  python evals/run_eval.py --retrieval-only

  # Full retrieval + generation + Ragas evaluation with local Ollama
  python evals/run_eval.py --judge-model qwen2.5:3b --embedding-model bge-m3

  # Send OpenTelemetry traces to running Arize Phoenix UI
  python evals/run_eval.py --log-phoenix
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure ai-service/ is on sys.path
AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from app.core.config import settings
from app.core.observability import init_tracing, set_attr, start_span
from app.rag.rag_pipeline import rag_pipeline
from app.rag.retriever import rag_retriever
from app.schemas.rag_schema import RAGMode, RAGQueryRequest


def _safe_mean(values: List[float]) -> Optional[float]:
    clean = [v for v in values if v is not None and not math.isnan(v)]
    return round(statistics.mean(clean), 4) if clean else None


def compute_retrieval_metrics(
    retrieved_chunks: List[Dict[str, Any]],
    expected_chunk_ids: List[str],
    expected_pages: List[int],
    top_k: int,
) -> Dict[str, Any]:
    """
    Compute Hit Rate@K, Recall@K, Precision@K, MRR, and relevance score stats.
    Matches by expected_chunk_ids when provided, otherwise falls back to expected_pages.
    """
    chunks = retrieved_chunks[:top_k]
    scores = [float(c.get("relevance_score", 0.0)) for c in chunks]
    score_stats = {
        "score_mean": round(statistics.mean(scores), 4) if scores else None,
        "score_min": round(min(scores), 4) if scores else None,
        "score_max": round(max(scores), 4) if scores else None,
    }

    if expected_chunk_ids:
        expected_set = set(expected_chunk_ids)
        hits = [1 if c.get("chunk_id") in expected_set else 0 for c in chunks]
        total_expected = len(expected_set)
    elif expected_pages:
        expected_set = set(expected_pages)
        hits = [1 if c.get("page_number") in expected_set else 0 for c in chunks]
        total_expected = len(expected_set)
    else:
        return {
            "hit_at_k": None,
            "recall_at_k": None,
            "precision_at_k": None,
            "mrr": None,
            **score_stats,
        }

    hit_at_k = 1.0 if any(hits) else 0.0
    if expected_chunk_ids:
        matched_unique = len({c.get("chunk_id") for c in chunks if c.get("chunk_id") in expected_set})
    else:
        matched_unique = len({c.get("page_number") for c in chunks if c.get("page_number") in expected_set})

    recall_at_k = matched_unique / total_expected if total_expected > 0 else 0.0
    precision_at_k = sum(hits) / len(chunks) if chunks else 0.0

    mrr = 0.0
    for rank, is_hit in enumerate(hits, start=1):
        if is_hit:
            mrr = 1.0 / rank
            break

    return {
        "hit_at_k": round(hit_at_k, 4),
        "recall_at_k": round(recall_at_k, 4),
        "precision_at_k": round(precision_at_k, 4),
        "mrr": round(mrr, 4),
        **score_stats,
    }


def run_ragas_evaluation(
    ragas_rows: List[Dict[str, Any]],
    judge_model: str,
    embedding_model: str,
    ollama_base_url: str,
) -> Dict[str, Any]:
    """
    Execute Ragas metrics (faithfulness, answer_relevancy, context_precision,
    context_recall) using local Ollama as both LLM judge and embedding model.
    """
    try:
        from datasets import Dataset
        from langchain_ollama import ChatOllama, OllamaEmbeddings
        from ragas import RunConfig, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:
        return {
            "status": "skipped",
            "reason": f"Missing Ragas/Ollama dependencies: {e}. Run: pip install -r requirements-eval.txt",
        }

    if not ragas_rows:
        return {"status": "skipped", "reason": "No in-scope rows available for Ragas scoring."}

    llm = LangchainLLMWrapper(
        ChatOllama(
            model=judge_model,
            base_url=ollama_base_url,
            temperature=0.0,
            num_ctx=4096,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(
            model=embedding_model,
            base_url=ollama_base_url,
        )
    )

    dataset = Dataset.from_list(ragas_rows)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    print(
        f"\nRunning Ragas evaluation on {len(ragas_rows)} items "
        f"(judge={judge_model}, embeddings={embedding_model})..."
    )
    t0 = time.time()
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=180, max_workers=2),
        raise_exceptions=False,
    )
    duration_s = round(time.time() - t0, 2)

    df = result.to_pandas()
    summary_scores: Dict[str, Optional[float]] = {}
    for metric_col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric_col in df.columns:
            vals = [float(v) for v in df[metric_col].tolist() if v is not None and not (isinstance(v, float) and math.isnan(v))]
            summary_scores[metric_col] = _safe_mean(vals)

    per_item = df.to_dict(orient="records")
    # Convert NaN to None for valid JSON
    for row in per_item:
        for k, v in list(row.items()):
            if isinstance(v, float) and math.isnan(v):
                row[k] = None

    return {
        "status": "completed",
        "judge_model": judge_model,
        "embedding_model": embedding_model,
        "duration_s": duration_s,
        "summary": summary_scores,
        "per_item": per_item,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    meta = report["metadata"]
    ret = report["retrieval_summary"]
    ragas = report.get("ragas", {})

    lines = [
        "# Mentora RAG Evaluation Report",
        "",
        f"- **Timestamp (UTC):** {meta['timestamp']}",
        f"- **Dataset:** `{meta['dataset']}` ({meta['total_items']} items)",
        f"- **Mode:** {'retrieval-only' if meta['retrieval_only'] else 'full (retrieval + generation + ragas)'}",
        f"- **Top K:** {meta['top_k']} | **Min Relevance:** {meta['min_relevance']}",
        f"- **RAG Model:** `{meta['rag_model']}` | **Embedding Model:** `{meta['embedding_model']}`",
        f"- **Phoenix Tracing:** {'enabled' if meta['phoenix_enabled'] else 'disabled'}",
        "",
        "## Retrieval Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Hit Rate@{meta['top_k']} | {ret['hit_rate_at_k']} |",
        f"| Recall@{meta['top_k']} | {ret['recall_at_k']} |",
        f"| Precision@{meta['top_k']} | {ret['precision_at_k']} |",
        f"| MRR | {ret['mrr']} |",
        f"| Mean Relevance Score | {ret['score_mean']} |",
        f"| Min / Max Relevance Score | {ret['score_min']} / {ret['score_max']} |",
        f"| Avg Retrieval Latency (ms) | {ret['avg_retrieval_ms']} |",
        f"| Avg Total Latency (ms) | {ret['avg_total_ms']} |",
        f"| Abstention Accuracy | {ret['abstention_accuracy']} |",
        "",
    ]

    if ragas.get("status") == "completed":
        rs = ragas["summary"]
        lines += [
            "## Ragas Summary",
            "",
            f"- **Judge Model:** `{ragas['judge_model']}`",
            f"- **Duration:** {ragas['duration_s']}s",
            "",
            "| Metric | Score |",
            "| --- | --- |",
            f"| Faithfulness | {rs.get('faithfulness')} |",
            f"| Answer Relevancy | {rs.get('answer_relevancy')} |",
            f"| Context Precision | {rs.get('context_precision')} |",
            f"| Context Recall | {rs.get('context_recall')} |",
            "",
        ]
    elif ragas.get("status") == "skipped":
        lines += [
            "## Ragas Summary",
            "",
            f"_Skipped: {ragas.get('reason')}_",
            "",
        ]

    lines += [
        "## Per-Item Results",
        "",
        "| ID | Hit@K | Recall@K | Prec@K | MRR | Mean Score | Insufficient (Pred/Exp) | Total ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in report["items"]:
        m = item["retrieval_metrics"]
        lines.append(
            f"| `{item['id']}` | {m['hit_at_k']} | {m['recall_at_k']} | {m['precision_at_k']} | "
            f"{m['mrr']} | {m['score_mean']} | {item['insufficient_context']}/{item['expect_insufficient_context']} | "
            f"{item['total_ms']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mentora RAG Evaluation Harness")
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).parent / "dataset.sample.json"),
        help="Path to JSON evaluation dataset",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run only deterministic retrieval metrics (no LLM generation or Ragas)",
    )
    parser.add_argument("--top-k", type=int, default=settings.RAG_TOP_K)
    parser.add_argument("--min-relevance", type=float, default=settings.RAG_MIN_RELEVANCE)
    parser.add_argument("--rag-model", default=settings.LLM_MODEL)
    parser.add_argument("--judge-model", default="qwen2.5:3b")
    parser.add_argument("--embedding-model", default=settings.EMBEDDING_MODEL)
    parser.add_argument("--skip-ragas", action="store_true", help="Generate answers but skip Ragas scoring")
    parser.add_argument("--log-phoenix", action="store_true", help="Export OpenTelemetry spans to Arize Phoenix")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).parent / "results"),
        help="Directory to write JSON and Markdown evaluation reports",
    )
    args = parser.parse_args()

    phoenix_active = False
    if args.log_phoenix:
        phoenix_active = init_tracing(force=True, project_name="mentora-rag-eval")

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found at {dataset_path}", file=sys.stderr)
        sys.exit(1)

    with dataset_path.open("r", encoding="utf-8") as f:
        eval_items = json.load(f)

    print(f"Loaded {len(eval_items)} evaluation items from {dataset_path.name}")
    print(
        f"Config: top_k={args.top_k}, min_relevance={args.min_relevance}, "
        f"retrieval_only={args.retrieval_only}, phoenix={phoenix_active}"
    )

    item_results: List[Dict[str, Any]] = []
    ragas_rows: List[Dict[str, Any]] = []

    for idx, entry in enumerate(eval_items, start=1):
        item_id = entry.get("id", f"item_{idx}")
        query = entry["query"]
        user_id = entry["user_id"]
        document_id = entry.get("document_id")
        document_ids = entry.get("document_ids")
        ground_truth = entry.get("ground_truth", "")
        expected_chunk_ids = entry.get("expected_chunk_ids", [])
        expected_pages = entry.get("expected_pages", [])
        expect_insufficient = bool(entry.get("expect_insufficient_context", False))

        print(f"  [{idx}/{len(eval_items)}] {item_id} ...", end=" ", flush=True)

        with start_span(
            f"eval.item.{item_id}",
            span_kind="CHAIN",
            attributes={"eval.item_id": item_id, "input.value": query},
        ) as span:
            chunks = []
            ret_insufficient = False
            retrieval_ms = 0.0
            answer = ""
            total_ms = 0.0
            pred_insufficient = False

            if args.retrieval_only:
                t_ret0 = time.time()
                chunks, ret_insufficient = rag_retriever.retrieve(
                    query=query,
                    user_id=user_id,
                    document_id=document_id,
                    document_ids=document_ids,
                    top_k=args.top_k,
                    min_relevance=args.min_relevance,
                )
                retrieval_ms = round((time.time() - t_ret0) * 1000, 2)
                total_ms = retrieval_ms
                pred_insufficient = ret_insufficient
            else:
                t_tot0 = time.time()
                req = RAGQueryRequest(
                    query=query,
                    user_id=user_id,
                    document_id=document_id,
                    document_ids=document_ids,
                    top_k=args.top_k,
                    min_relevance=args.min_relevance,
                    mode=RAGMode.STANDARD,
                    model=args.rag_model,
                )
                resp = rag_pipeline.execute(req)
                total_ms = round((time.time() - t_tot0) * 1000, 2)
                retrieval_ms = total_ms
                answer = resp.answer
                pred_insufficient = resp.insufficient_context
                # Reuse retrieved citations without running a second retrieval pass
                chunks = [
                    {
                        "chunk_id": s.chunk_id,
                        "document_id": s.document_id,
                        "filename": s.document_name,
                        "page_number": s.page_number,
                        "relevance_score": s.relevance_score,
                        "content": s.snippet,
                    }
                    for s in resp.sources
                ]

                if not expect_insufficient:
                    from app.vector_store.chroma_client import chroma_store
                    chunk_ids = [s.chunk_id for s in resp.sources]
                    full_contexts = []
                    if chunk_ids:
                        fetched = chroma_store.collection.get(ids=chunk_ids, include=["documents"])
                        id_to_doc = dict(zip(fetched.get("ids", []), fetched.get("documents", [])))
                        full_contexts = [id_to_doc.get(cid, "") for cid in chunk_ids if id_to_doc.get(cid)]
                    ragas_rows.append(
                        {
                            "user_input": query,
                            "response": answer,
                            "retrieved_contexts": full_contexts or [s.snippet for s in resp.sources],
                            "reference": ground_truth,
                        }
                    )

            metrics = compute_retrieval_metrics(
                retrieved_chunks=chunks,
                expected_chunk_ids=expected_chunk_ids,
                expected_pages=expected_pages,
                top_k=args.top_k,
            )
            abstention_correct = (
                (pred_insufficient == expect_insufficient) if expect_insufficient else None
            )

            set_attr(span, "eval.hit_at_k", metrics["hit_at_k"])
            set_attr(span, "eval.recall_at_k", metrics["recall_at_k"])
            set_attr(span, "eval.mrr", metrics["mrr"])
            set_attr(span, "eval.insufficient_context", pred_insufficient)

            item_results.append(
                {
                    "id": item_id,
                    "query": query,
                    "user_id": user_id,
                    "expect_insufficient_context": expect_insufficient,
                    "insufficient_context": pred_insufficient,
                    "abstention_correct": abstention_correct,
                    "retrieved_count": len(chunks),
                    "retrieved_chunk_ids": [c.get("chunk_id") for c in chunks],
                    "retrieval_metrics": metrics,
                    "retrieval_ms": retrieval_ms,
                    "total_ms": total_ms,
                    "answer": answer if not args.retrieval_only else None,
                    "ground_truth": ground_truth,
                }
            )
            print(
                f"hit={metrics['hit_at_k']} recall={metrics['recall_at_k']} "
                f"mrr={metrics['mrr']} score={metrics['score_mean']} ({total_ms}ms)"
            )

    # Aggregate retrieval summary
    hits = [r["retrieval_metrics"]["hit_at_k"] for r in item_results]
    recalls = [r["retrieval_metrics"]["recall_at_k"] for r in item_results]
    precisions = [r["retrieval_metrics"]["precision_at_k"] for r in item_results]
    mrrs = [r["retrieval_metrics"]["mrr"] for r in item_results]
    scores_all = [r["retrieval_metrics"]["score_mean"] for r in item_results]
    scores_min = [r["retrieval_metrics"]["score_min"] for r in item_results if r["retrieval_metrics"]["score_min"] is not None]
    scores_max = [r["retrieval_metrics"]["score_max"] for r in item_results if r["retrieval_metrics"]["score_max"] is not None]
    abstentions = [1.0 if r["abstention_correct"] else 0.0 for r in item_results if r["abstention_correct"] is not None]

    retrieval_summary = {
        "hit_rate_at_k": _safe_mean(hits),
        "recall_at_k": _safe_mean(recalls),
        "precision_at_k": _safe_mean(precisions),
        "mrr": _safe_mean(mrrs),
        "score_mean": _safe_mean(scores_all),
        "score_min": round(min(scores_min), 4) if scores_min else None,
        "score_max": round(max(scores_max), 4) if scores_max else None,
        "avg_retrieval_ms": _safe_mean([r["retrieval_ms"] for r in item_results]),
        "avg_total_ms": _safe_mean([r["total_ms"] for r in item_results]),
        "abstention_accuracy": _safe_mean(abstentions),
    }

    # Optional Ragas evaluation
    if args.retrieval_only or args.skip_ragas:
        ragas_result = {
            "status": "skipped",
            "reason": "Skipped by flag (--retrieval-only or --skip-ragas).",
        }
    else:
        ragas_result = run_ragas_evaluation(
            ragas_rows=ragas_rows,
            judge_model=args.judge_model,
            embedding_model=args.embedding_model,
            ollama_base_url=settings.OLLAMA_BASE_URL,
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "metadata": {
            "timestamp": timestamp,
            "dataset": str(dataset_path),
            "total_items": len(eval_items),
            "retrieval_only": args.retrieval_only,
            "top_k": args.top_k,
            "min_relevance": args.min_relevance,
            "rag_model": args.rag_model,
            "embedding_model": args.embedding_model,
            "phoenix_enabled": phoenix_active,
        },
        "retrieval_summary": retrieval_summary,
        "ragas": ragas_result,
        "items": item_results,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"rag_eval_{timestamp}.json"
    md_path = output_dir / f"rag_eval_{timestamp}.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    print("\n=== Retrieval Summary ===")
    for k, v in retrieval_summary.items():
        print(f"  {k:22s}: {v}")

    if ragas_result.get("status") == "completed":
        print("\n=== Ragas Summary ===")
        for k, v in ragas_result["summary"].items():
            print(f"  {k:22s}: {v}")
    else:
        print(f"\nRagas: {ragas_result.get('reason')}")

    print(f"\nSaved JSON report    : {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
