from typing import List, Dict, Optional
import re
from app.core.config import settings
from app.core.logging import logger

_NON_WS_RE = re.compile(r"\S+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Matches common running headers / section headings in textbooks & lecture notes:
# e.g. "CHAPTER 4 Implementing a GPT model from scratch", "4.2 Normalizing activations"
_CHAPTER_HEADER_RE = re.compile(
    r"^(?:chapter\s+\d+\s+.{3,80}|appendix\s+[a-z][—–\-:\s].{3,80})$",
    re.IGNORECASE,
)
_SECTION_HEADER_RE = re.compile(
    r"^\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\s+[A-Z][^\n]{3,80}$"
)
_RUNNING_PAGE_SECTION_RE = re.compile(
    r"^\d{1,4}\s+(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\s+[A-Z][^\n]{3,80})$"
)
_RUNNING_PAGE_CHAPTER_RE = re.compile(
    r"^\d{1,4}\s+(CHAPTER\s+\d+\s+[^\n]{3,80})$",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """
    Fast estimation of token count (~4 characters per token for English/academic text).
    """
    if not text:
        return 0
    return max(len(_NON_WS_RE.findall(text)), len(text) // 4)


def detect_section_heading(text: str, current_heading: str = "") -> str:
    """
    Extracts the most specific chapter or section heading appearing near the
    top of a page. Falls back to ``current_heading`` when none is found so
    continuation pages keep their section context.
    """
    if not text:
        return current_heading

    lines = [ln.strip() for ln in text.splitlines()[:6] if ln.strip()]
    best = current_heading

    for line in lines:
        if len(line) > 100:
            continue
        m_sec_run = _RUNNING_PAGE_SECTION_RE.match(line)
        if m_sec_run:
            return m_sec_run.group(1).strip()
        if _SECTION_HEADER_RE.match(line):
            return line
        m_chap_run = _RUNNING_PAGE_CHAPTER_RE.match(line)
        if m_chap_run:
            best = m_chap_run.group(1).strip()
            continue
        if _CHAPTER_HEADER_RE.match(line):
            best = line

    return best


def _build_context_prefix(filename: str, page_number: int, section_heading: str = "") -> str:
    """Builds a compact contextual header prepended to chunks before embedding."""
    title = re.sub(r"\.[^.]+$", "", filename or "Document").replace("_", " ").replace("-", " ").strip()
    parts = [title]
    if section_heading:
        parts.append(section_heading)
    parts.append(f"Page {page_number}")
    return f"[{' | '.join(parts)}]\n"


def _make_chunk(
    document_id: str,
    user_id: str,
    filename: str,
    page_number: int,
    chunk_index: int,
    content: str,
    section_heading: str = "",
    add_context_prefix: Optional[bool] = None,
) -> Dict:
    use_prefix = (
        settings.CHUNK_CONTEXT_PREFIX
        if add_context_prefix is None
        else add_context_prefix
    )
    final_content = content
    if use_prefix:
        prefix = _build_context_prefix(filename, page_number, section_heading)
        final_content = f"{prefix}{content}"

    return {
        "chunk_id": f"{document_id}_p{page_number}_c{chunk_index}",
        "document_id": document_id,
        "user_id": user_id,
        "filename": filename,
        "page_number": page_number,
        "section_heading": section_heading,
        "content": final_content,
        "token_count": estimate_tokens(final_content),
    }


def split_text_into_chunks(
    text: str,
    page_number: int,
    document_id: str,
    user_id: str,
    filename: str,
    target_tokens: int = None,
    overlap_tokens: int = None,
    section_heading: str = "",
    add_context_prefix: Optional[bool] = None,
) -> List[Dict]:
    """
    Splits text on paragraph and sentence boundaries into token-bounded chunks.
    Preserves page_number, document_id, user_id, filename, and section_heading metadata.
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
        return [
            _make_chunk(
                document_id, user_id, filename, page_number, 0, stripped,
                section_heading=section_heading,
                add_context_prefix=add_context_prefix,
            )
        ]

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
                _make_chunk(
                    document_id, user_id, filename, page_number, chunk_index, chunk_content,
                    section_heading=section_heading,
                    add_context_prefix=add_context_prefix,
                )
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
            _make_chunk(
                document_id, user_id, filename, page_number, chunk_index, chunk_content,
                section_heading=section_heading,
                add_context_prefix=add_context_prefix,
            )
        )

    return chunks


def _get_trailing_overlap(text: str, max_chars: int) -> str:
    """Extracts up to ``max_chars`` of trailing complete sentences for cross-page continuity."""
    stripped = (text or "").strip()
    if not stripped or max_chars <= 0:
        return ""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
    if not sentences:
        return ""
    picked: List[str] = []
    accum = 0
    for s in reversed(sentences):
        add = len(s) + (1 if picked else 0)
        if picked and accum + add > max_chars:
            break
        if not picked and len(s) > max_chars:
            return ""
        picked.append(s)
        accum += add
        if len(picked) >= 2:
            break
    picked.reverse()
    return " ".join(picked)


def chunk_document(
    pages: List[Dict],
    document_id: str,
    user_id: str,
    filename: str,
    cross_page_overlap: Optional[bool] = None,
) -> List[Dict]:
    """
    Takes extracted pages and returns a flat list of contextual chunk dictionaries,
    carrying active chapter/section headings and optional trailing overlap across
    page boundaries.
    """
    use_overlap = (
        settings.CHUNK_CROSS_PAGE_OVERLAP
        if cross_page_overlap is None
        else cross_page_overlap
    )
    overlap_chars = min(settings.CHUNK_OVERLAP_TOKENS * 4, 360)

    all_chunks = []
    current_heading = ""
    prev_page_tail = ""
    for page in pages:
        page_text = page["text"]
        current_heading = detect_section_heading(page_text, current_heading)

        if use_overlap and prev_page_tail:
            enriched_text = f"{prev_page_tail}\n{page_text}"
        else:
            enriched_text = page_text

        page_chunks = split_text_into_chunks(
            text=enriched_text,
            page_number=page["page_number"],
            document_id=document_id,
            user_id=user_id,
            filename=filename,
            section_heading=current_heading,
        )
        all_chunks.extend(page_chunks)

        if use_overlap:
            prev_page_tail = _get_trailing_overlap(page_text, overlap_chars)

    logger.info(f"Chunked document {document_id} ({len(pages)} pages) into {len(all_chunks)} chunks")
    return all_chunks
