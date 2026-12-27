#!/usr/bin/env python3
"""Quick parameter sweep over min_relevance, relative_score_ratio, and hybrid_vector_weight."""
import json
import sys
from pathlib import Path

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from app.rag.retriever import RAGRetriever

def main():
    items = json.load(open(Path(__file__).parent / "dataset.build_llm_book.json", encoding="utf-8"))
    in_scope = [i for i in items if not i["expect_insufficient_context"]]
    oos = [i for i in items if i["expect_insufficient_context"]]

    # Pre-fetch embeddings once by running with loose filter
    base = RAGRetriever(default_top_k=5, default_min_relevance=0.0, hybrid_enabled=False, relative_score_ratio=0.0)
    cached_in = [(i, base.retrieve(i["query"], i["user_id"], i["document_id"], top_k=20, min_relevance=0.0)[0]) for i in in_scope]
    cached_oos = [(i, base.retrieve(i["query"], i["user_id"], i["document_id"], top_k=20, min_relevance=0.0)[0]) for i in oos]

    configs = [
        (0.35, 0.00, 1.00),  # old baseline
        (0.50, 0.75, 1.00),  # dense-only, min=0.50, rel=0.75
        (0.50, 0.80, 1.00),
        (0.50, 0.85, 1.00),
        (0.50, 0.75, 0.85),
        (0.50, 0.75, 0.80),
        (0.50, 0.75, 0.65),
        (0.50, 0.82, 0.80),
        (0.50, 0.85, 0.80),
        (0.50, 0.85, 0.75),
    ]

    print(f"{'min':>5} {'rel':>5} {'w_vec':>5} | {'Hit@5':>6} {'Rec@5':>6} {'Prec@5':>6} {'MRR':>6} {'Abst':>6}")
    print("-" * 58)
    for mr, rr, wv in configs:
        r = RAGRetriever(default_top_k=5, default_min_relevance=mr, hybrid_enabled=(wv < 1.0), relative_score_ratio=rr, hybrid_vector_weight=wv)
        hits, recs, precs, mrrs = [], [], [], []
        for item, pool in cached_in:
            cs = [dict(c) for c in pool if c["relevance_score"] >= mr]
            if cs and rr > 0:
                top = max(c["relevance_score"] for c in cs)
                cs = [c for c in cs if c["relevance_score"] >= top * rr]
            if wv < 1.0 and cs:
                cs = r._hybrid_rerank(item["query"], cs)
            cs = cs[:5]
            exp = set(item["expected_pages"])
            hits.append(1.0 if any(c["page_number"] in exp for c in cs) else 0.0)
            recs.append(len({c["page_number"] for c in cs if c["page_number"] in exp}) / len(exp))
            precs.append(sum(1 for c in cs if c["page_number"] in exp) / len(cs) if cs else 0.0)
            mrrs.append(next((1.0 / rk for rk, c in enumerate(cs, 1) if c["page_number"] in exp), 0.0))

        abst_ok = 0
        for item, pool in cached_oos:
            cs = [c for c in pool if c["relevance_score"] >= mr]
            if not cs:
                abst_ok += 1
        print(f"{mr:5.2f} {rr:5.2f} {wv:5.2f} | {sum(hits)/len(hits):6.3f} {sum(recs)/len(recs):6.3f} {sum(precs)/len(precs):6.3f} {sum(mrrs)/len(mrrs):6.3f} {abst_ok/len(oos):6.2f}")

if __name__ == "__main__":
    main()
