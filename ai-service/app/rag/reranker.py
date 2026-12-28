"""
Optional lightweight cross-encoder reranker backed by FlashRank (ONNX Runtime).

Enabled via ``RAG_RERANKER_ENABLED=true``. Gracefully falls back to pass-through
ordering when disabled or when ``flashrank`` is not installed.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.core.logging import logger
from app.core.observability import set_attr, start_span


class CrossEncoderReranker:
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.RAG_RERANKER_MODEL
        self._ranker: Any = None
        self._unavailable = False

    def _get_ranker(self) -> Any:
        if self._ranker is not None:
            return self._ranker
        if self._unavailable:
            return None
        try:
            from flashrank import Ranker

            self._ranker = Ranker(model_name=self.model_name)
            logger.info(f"Initialized FlashRank reranker model='{self.model_name}'")
            return self._ranker
        except ImportError:
            logger.warning(
                "flashrank not installed; skipping cross-encoder reranking. "
                "Install with: pip install flashrank"
            )
            self._unavailable = True
            return None
        except Exception as e:
            logger.warning(f"Failed to initialize FlashRank reranker: {e}")
            self._unavailable = True
            return None

    def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """
        Reranks candidate chunks by cross-encoder relevance score while
        preserving each chunk's original cosine ``relevance_score``.
        """
        if len(chunks) <= 1:
            return chunks[:top_k]

        ranker = self._get_ranker()
        if ranker is None:
            return chunks[:top_k]

        with start_span(
            "rag.rerank",
            span_kind="RERANKER",
            attributes={
                "input.value": query,
                "reranker.model_name": self.model_name,
                "reranker.input_count": len(chunks),
                "reranker.top_k": top_k,
            },
        ) as span:
            try:
                from flashrank import RerankRequest

                passages = [
                    {"id": idx, "text": str(c.get("content", ""))}
                    for idx, c in enumerate(chunks)
                ]
                results = ranker.rerank(RerankRequest(query=query, passages=passages))
                reranked: List[Dict[str, Any]] = []
                for item in results[:top_k]:
                    orig = chunks[int(item["id"])]
                    orig["rerank_score"] = round(float(item.get("score", 0.0)), 6)
                    reranked.append(orig)
                set_attr(span, "reranker.output_count", len(reranked))
                if reranked:
                    set_attr(span, "reranker.top_score", reranked[0].get("rerank_score"))
                return reranked
            except Exception as e:
                logger.warning(f"Cross-encoder reranking failed, using prior order: {e}")
                return chunks[:top_k]


reranker = CrossEncoderReranker()
