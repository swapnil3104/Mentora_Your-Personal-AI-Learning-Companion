import re
from typing import List, Dict, Tuple
from app.core.config import settings
from app.core.logging import logger

_MIN_PARTIAL_CHUNK_TOKENS = 150
# Prevent model tokenizers (e.g. Qwen's <|endoftext|>) from interpreting literal
# special-token strings inside study documents as control/EOS tokens.
_SPECIAL_TOKEN_RE = re.compile(r"<\|([a-zA-Z0-9_]+)\|>")


class RAGContextBuilder:
    """
    Constructs clean, structured, and token-bounded context blocks from retrieved document chunks.
    Ensures exact preservation of page numbers, slide references, and source document metadata.
    Avoids silently discarding high-value chunks when remaining context budget is tight.
    """
    def __init__(self, max_context_tokens: int = None):
        self.max_context_tokens = max_context_tokens or settings.RAG_MAX_CONTEXT_TOKENS

    def estimate_tokens(self, text: str) -> int:
        """
        Fast token estimation based on character and word ratios (~1 token per 3.8 chars or 0.75 words).
        """
        if not text:
            return 0
        return max(len(text) // 4, int(len(text.split()) * 1.3))

    def _escape_special_tokens(self, text: str) -> str:
        """Breaks literal ``<|token|>`` sequences in prompt context so LLM tokenizers treat them as text."""
        return _SPECIAL_TOKEN_RE.sub(r"<\\|\1|>", text)

    def _trim_content_to_tokens(self, content: str, max_tokens: int) -> str:
        """Trims chunk content cleanly near a newline/sentence boundary to fit ``max_tokens``."""
        approx_chars = max(0, max_tokens * 3)
        if approx_chars <= 0 or len(content) <= approx_chars:
            return content
        candidate = content[:approx_chars]
        # Prefer cutting at the last newline or sentence end
        for sep in ("\n", ". ", "; ", " "):
            cut = candidate.rfind(sep)
            if cut >= int(approx_chars * 0.6):
                return candidate[: cut + (1 if sep == ". " else 0)].rstrip() + " ..."
        return candidate.rstrip() + " ..."

    def build_context(self, chunks: List[Dict]) -> Tuple[str, int, List[Dict]]:
        """
        Assembles formatted context string from retrieved chunks while staying within token limits.

        Returns:
            Tuple of:
            - context_string: Formatted text containing all included chunks
            - total_estimated_tokens: Estimated token count of the context block
            - included_chunks: The subset of chunks that fitted within the token window
        """
        if not chunks:
            return "No document context available.", 0, []

        formatted_blocks = []
        total_tokens = 0
        included_chunks = []

        for chunk in chunks:
            doc_id = chunk.get("document_id", "unknown_doc")
            filename = chunk.get("filename", "Document")
            page_num = chunk.get("page_number", 1)
            chunk_id = chunk.get("chunk_id", "unknown_chunk")
            content = self._escape_special_tokens(chunk.get("content", "").strip())

            header = f"--- [Document: {filename} (ID: {doc_id}), Page: {page_num}, Chunk: {chunk_id}] ---"
            block = f"{header}\n{content}\n"
            block_tokens = self.estimate_tokens(block)

            remaining = self.max_context_tokens - total_tokens
            if block_tokens > remaining:
                header_tokens = self.estimate_tokens(header) + 8
                avail_for_content = remaining - header_tokens
                if avail_for_content >= _MIN_PARTIAL_CHUNK_TOKENS:
                    trimmed_content = self._trim_content_to_tokens(content, avail_for_content)
                    trimmed_block = f"{header}\n{trimmed_content}\n"
                    trimmed_tokens = self.estimate_tokens(trimmed_block)
                    if trimmed_tokens <= remaining:
                        logger.info(
                            f"Trimmed chunk {chunk_id} to fit context budget "
                            f"({trimmed_tokens}/{remaining} tokens remaining)."
                        )
                        formatted_blocks.append(trimmed_block)
                        total_tokens += trimmed_tokens
                        included_chunks.append({**chunk, "content": trimmed_content, "truncated": True})
                        continue

                logger.warning(
                    f"Context token limit reached ({total_tokens}/{self.max_context_tokens}). "
                    f"Skipping chunk {chunk_id}."
                )
                continue

            formatted_blocks.append(block)
            total_tokens += block_tokens
            included_chunks.append(chunk)

        context_string = "\n".join(formatted_blocks)
        return context_string, total_tokens, included_chunks


rag_context_builder = RAGContextBuilder()
