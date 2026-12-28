from typing import List, Dict, Optional, Tuple
import math
import re
import hashlib
from collections import Counter
from app.embeddings.embedding_service import embedding_service
from app.vector_store.chroma_client import chroma_store
from app.core.config import settings
from app.core.logging import logger
from app.core.observability import start_span, set_attr, set_retrieval_documents
from app.rag.reranker import reranker

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+(?:[-.][a-zA-Z0-9_]+)*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "their", "this", "to", "what", "when", "where", "which", "who", "why",
    "with", "between", "into", "used", "using", "such", "there", "these",
}


class RAGRetriever:
    """
    Handles natural language query normalization, embedding generation,
    vector search with student isolation, duplicate filtering, absolute +
    relative relevance thresholding, and optional hybrid BM25 + RRF reranking.
    """

    def __init__(
        self,
        default_top_k: int = None,
        default_min_relevance: float = None,
        hybrid_enabled: Optional[bool] = None,
        relative_score_ratio: Optional[float] = None,
        hybrid_vector_weight: Optional[float] = None,
        reranker_enabled: Optional[bool] = None,
    ):
        self.default_top_k = default_top_k if default_top_k is not None else settings.RAG_TOP_K
        self.default_min_relevance = (
            default_min_relevance
            if default_min_relevance is not None
            else settings.RAG_MIN_RELEVANCE
        )
        self.hybrid_enabled = (
            hybrid_enabled if hybrid_enabled is not None else settings.RAG_HYBRID_ENABLED
        )
        self.relative_score_ratio = (
            relative_score_ratio
            if relative_score_ratio is not None
            else settings.RAG_RELATIVE_SCORE_RATIO
        )
        self.hybrid_vector_weight = (
            hybrid_vector_weight
            if hybrid_vector_weight is not None
            else settings.RAG_HYBRID_VECTOR_WEIGHT
        )
        self.reranker_enabled = (
            reranker_enabled
            if reranker_enabled is not None
            else settings.RAG_RERANKER_ENABLED
        )

    def normalize_query(self, query: str) -> str:
        """
        Normalizes natural language questions:
        - Strips whitespace
        - Strips numbering prefixes like '1.', 'Q1:', etc. (including chained prefixes)
        - Collapses repeated whitespace
        """
        if not query:
            return ""

        cleaned = re.sub(
            r"^(?:(?:[0-9]+[\.\:\)]|\bQ[0-9]*[\:\.]|\-)\s*)+",
            "",
            query.strip(),
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def deduplicate_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """
        Filters out duplicate chunks by chunk_id and text content hash.
        """
        seen_ids = set()
        seen_hashes = set()
        unique_chunks = []

        for chunk in chunks:
            cid = chunk.get("chunk_id")
            content = chunk.get("content", "").strip()

            if cid and cid in seen_ids:
                continue

            content_hash = hashlib.md5(content.encode("utf-8")).hexdigest()
            if content_hash in seen_hashes:
                continue

            if cid:
                seen_ids.add(cid)
            seen_hashes.add(content_hash)
            unique_chunks.append(chunk)

        return unique_chunks

    def _tokenize(self, text: str) -> List[str]:
        tokens = [t.lower() for t in _TOKEN_RE.findall(text or "")]
        return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]

    def _bm25_scores(self, query: str, chunks: List[Dict], k1: float = 1.5, b: float = 0.75) -> List[float]:
        """
        Lightweight pure-Python BM25 lexical scoring over the candidate chunk pool.
        """
        q_tokens = self._tokenize(query)
        if not q_tokens or not chunks:
            return [0.0] * len(chunks)

        doc_tokens = [self._tokenize(c.get("content", "")) for c in chunks]
        n_docs = len(doc_tokens)
        avgdl = sum(len(dt) for dt in doc_tokens) / max(n_docs, 1)

        df = Counter()
        for dt in doc_tokens:
            for term in set(dt):
                df[term] += 1

        scores: List[float] = []
        for dt in doc_tokens:
            dl = len(dt)
            tf = Counter(dt)
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                n_q = df.get(term, 0)
                idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1e-6)))
                score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-6))
            scores.append(score)
        return scores

    def _hybrid_rerank(self, query: str, chunks: List[Dict], rrf_k: int = 60) -> List[Dict]:
        """
        Combines dense cosine rank and BM25 lexical rank via weighted
        Reciprocal Rank Fusion (RRF), preserving original cosine relevance_score.
        """
        if len(chunks) <= 1:
            return chunks

        # Dense rank (1-indexed)
        dense_order = sorted(
            range(len(chunks)),
            key=lambda i: chunks[i].get("relevance_score", 0.0),
            reverse=True,
        )
        dense_rank = {idx: rank for rank, idx in enumerate(dense_order, start=1)}

        # BM25 rank (1-indexed)
        bm25 = self._bm25_scores(query, chunks)
        has_lexical_signal = any(s > 0.0 for s in bm25)
        if not has_lexical_signal:
            return [chunks[i] for i in dense_order]

        bm25_order = sorted(range(len(chunks)), key=lambda i: bm25[i], reverse=True)
        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        w_vec = max(0.0, min(1.0, self.hybrid_vector_weight))
        w_lex = 1.0 - w_vec

        fused: List[Tuple[float, int]] = []
        for i in range(len(chunks)):
            rrf = (w_vec / (rrf_k + dense_rank[i])) + (w_lex / (rrf_k + bm25_rank[i]))
            chunks[i]["bm25_score"] = round(bm25[i], 4)
            chunks[i]["hybrid_score"] = round(rrf, 6)
            fused.append((rrf, i))

        fused.sort(key=lambda pair: pair[0], reverse=True)
        return [chunks[i] for _, i in fused]

    def retrieve(
        self,
        query: str,
        user_id: str,
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        min_relevance: Optional[float] = None,
    ) -> Tuple[List[Dict], bool]:
        """
        Executes complete semantic + hybrid retrieval for a student query:
        1. Normalizes query
        2. Generates BGE-M3 query embedding
        3. Queries ChromaDB with strict student isolation and document filters
        4. Deduplicates chunks
        5. Filters by absolute minimum relevance threshold (prevents OOS leakage)
        6. Filters by relative score ratio vs top hit (reduces noisy tail chunks)
        7. Optionally applies hybrid BM25 + dense RRF reranking
        8. Caps to top_k

        Returns:
            Tuple of (filtered_chunks, insufficient_context_flag)
        """
        norm_query = self.normalize_query(query)
        if not norm_query:
            logger.warning("Empty query received for retrieval")
            return [], True

        k = top_k or self.default_top_k
        min_score = min_relevance if min_relevance is not None else self.default_min_relevance

        with start_span(
            "rag.retrieve",
            span_kind="RETRIEVER",
            attributes={
                "input.value": norm_query,
                "retrieval.top_k": k,
                "retrieval.min_relevance": min_score,
                "retrieval.hybrid_enabled": self.hybrid_enabled,
                "retrieval.relative_score_ratio": self.relative_score_ratio,
                "retrieval.user_id": user_id,
                "retrieval.document_id": document_id,
            },
        ) as span:
            # 1. Generate query embedding using BGE-M3
            query_embedding = embedding_service.generate_single(norm_query)

            # 2. Vector search via ChromaDB (fetch wider pool for hybrid reranking)
            fetch_k = max(k * 4, 20)
            raw_chunks = chroma_store.search_similar(
                query_embedding=query_embedding,
                user_id=user_id,
                document_id=document_id,
                document_ids=document_ids,
                top_k=fetch_k,
            )

            if not raw_chunks:
                logger.info(f"No chunks found for user '{user_id}' with query '{norm_query}'")
                set_attr(span, "retrieval.raw_count", 0)
                set_attr(span, "retrieval.final_count", 0)
                set_attr(span, "retrieval.insufficient_context", True)
                return [], True

            # 3. Deduplicate
            deduped = self.deduplicate_chunks(raw_chunks)

            # 4. Filter by absolute minimum relevance score threshold
            relevant_chunks = [
                c for c in deduped
                if c.get("relevance_score", 0.0) >= min_score
            ]

            # 5. Relative score-gap filter to drop noisy tail chunks on large PDFs
            if relevant_chunks and self.relative_score_ratio > 0.0:
                top_score = max(c.get("relevance_score", 0.0) for c in relevant_chunks)
                rel_floor = top_score * self.relative_score_ratio
                relevant_chunks = [
                    c for c in relevant_chunks
                    if c.get("relevance_score", 0.0) >= rel_floor
                ]

            # 6. Optional hybrid BM25 + dense RRF reranking
            if self.hybrid_enabled and relevant_chunks:
                ranked_chunks = self._hybrid_rerank(norm_query, relevant_chunks)
            else:
                ranked_chunks = relevant_chunks

            # 7. Optional cross-encoder reranking (FlashRank ONNX) over top pool
            if self.reranker_enabled and len(ranked_chunks) > 1:
                rerank_pool = ranked_chunks[: max(k * 3, 15)]
                final_chunks = reranker.rerank(norm_query, rerank_pool, top_k=k)
            else:
                final_chunks = ranked_chunks[:k]

            insufficient = len(final_chunks) == 0
            set_attr(span, "retrieval.raw_count", len(raw_chunks))
            set_attr(span, "retrieval.deduped_count", len(deduped))
            set_attr(span, "retrieval.after_filter_count", len(relevant_chunks))
            set_attr(span, "retrieval.final_count", len(final_chunks))
            set_attr(span, "retrieval.reranker_enabled", self.reranker_enabled)
            set_attr(span, "retrieval.insufficient_context", insufficient)
            set_retrieval_documents(span, final_chunks)

            logger.info(
                f"Retrieved {len(final_chunks)} chunks for query '{norm_query}' "
                f"(raw={len(raw_chunks)}, deduped={len(deduped)}, "
                f"filtered={len(relevant_chunks)}, hybrid={self.hybrid_enabled}, "
                f"rerank={self.reranker_enabled}, insufficient={insufficient})"
            )

            return final_chunks, insufficient


rag_retriever = RAGRetriever()
