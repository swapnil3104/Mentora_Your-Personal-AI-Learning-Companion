from typing import List, Dict
import re
from app.core.config import settings
from app.core.logging import logger

_NON_WS_RE = re.compile(r"\S+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    """
    Fast estimation of token count (~4 characters per token for English/academic text).
    """
    if not text:
        return 0
    return max(len(_NON_WS_RE.findall(text)), len(text) // 4)


def _make_chunk(
    document_id: str,
    user_id: str,
    filename: str,
    page_number: int,
    chunk_index: int,
    content: str,
) -> Dict:
    return {
        "chunk_id": f"{document_id}_p{page_number}_c{chunk_index}",
        "document_id": document_id,
        "user_id": user_id,
        "filename": filename,
        "page_number": page_number,
        "content": content,
        "token_count": estimate_tokens(content),
    }


def split_text_into_chunks(
    text: str,
    page_number: int,
    document_id: str,
    user_id: str,
    filename: str,
    target_tokens: int = None,
    overlap_tokens: int = None,
) -> List[Dict]:
    """
    Splits text on paragraph and sentence boundaries into token-bounded chunks.
    Preserves page_number, document_id, user_id, and filename metadata.
    """
    stripped = text.strip() if text else ""
    if not stripped:
        return []

    if target_tokens is None:
        target_tokens = settings.CHUNK_SIZE_TOKENS  # ~600 tokens
    if overlap_tokens is None:
        overlap_tokens = settings.CHUNK_OVERLAP_TOKENS  # ~90 tokens

    target_chars = target_tokens * 4
    overlap_chars = overlap_tokens * 4

    # If text is smaller than target, emit as a single chunk
    if len(stripped) <= target_chars:
        return [_make_chunk(document_id, user_id, filename, page_number, 0, stripped)]

    # Split into paragraphs first; split oversized paragraphs into sentences
    units: List[str] = []
    for paragraph in stripped.split("\n\n"):
        p = paragraph.strip()
        if not p:
            continue
        if len(p) > target_chars:
            units.extend(s.strip() for s in _SENTENCE_SPLIT_RE.split(p) if s.strip())
        else:
            units.append(p)

    chunks: List[Dict] = []
    current_chunk_units: List[str] = []
    current_length = 0
    chunk_index = 0

    for unit in units:
        unit_len = len(unit)
        sep = 1 if current_chunk_units else 0
        if current_length + sep + unit_len > target_chars and current_chunk_units:
            chunk_content = " ".join(current_chunk_units).strip()
            chunks.append(
                _make_chunk(document_id, user_id, filename, page_number, chunk_index, chunk_content)
            )
            chunk_index += 1

            # Build overlap from trailing units without O(n) insert(0, ...)
            overlap_units: List[str] = []
            overlap_accum = 0
            for trailing_unit in reversed(current_chunk_units):
                t_len = len(trailing_unit) + (1 if overlap_units else 0)
                if overlap_accum + t_len <= overlap_chars:
                    overlap_units.append(trailing_unit)
                    overlap_accum += t_len
                else:
                    break
            overlap_units.reverse()

            current_chunk_units = overlap_units
            current_length = overlap_accum

        current_length += unit_len + (1 if current_chunk_units else 0)
        current_chunk_units.append(unit)

    if current_chunk_units:
        chunk_content = " ".join(current_chunk_units).strip()
        chunks.append(
            _make_chunk(document_id, user_id, filename, page_number, chunk_index, chunk_content)
        )

    return chunks

def chunk_document(
    pages: List[Dict],
    document_id: str,
    user_id: str,
    filename: str,
) -> List[Dict]:
    """
    Takes extracted pages and returns a flat list of chunk dictionaries.
    """
    all_chunks = []
    for page in pages:
        page_chunks = split_text_into_chunks(
            text=page["text"],
            page_number=page["page_number"],
            document_id=document_id,
            user_id=user_id,
            filename=filename,
        )
        all_chunks.extend(page_chunks)

    logger.info(f"Chunked document {document_id} ({len(pages)} pages) into {len(all_chunks)} chunks")
    return all_chunks
