from typing import List, Dict
import os
import re
import pymupdf
from app.core.config import settings
from app.document_processing.text_cleaner import clean_text
from app.core.logging import logger

_TOC_HEADER_RE = re.compile(r"^\s*(?:brief\s+)?contents\b|\btable\s+of\s+contents\b", re.IGNORECASE)
_DOT_LEADER_RE = re.compile(r"\.{4,}\s*\d+\s*$")
_ENDS_WITH_PAGE_NUM_RE = re.compile(r"\b\d{1,4}\s*$")
_COPYRIGHT_RE = re.compile(
    r"\b(?:isbn[-:\s]*\d|all\s+rights\s+reserved|copyright\s*©|printed\s+in\s+the)\b",
    re.IGNORECASE,
)


def _is_low_value_page(text: str, page_number: int, total_pages: int) -> bool:
    """
    Conservatively detects low-value boilerplate pages in multi-page PDFs
    (Table of Contents, copyright notices, and near-empty stub pages) so they
    do not pollute dense/lexical retrieval slots.
    """
    # Never aggressively filter short handouts/notes (<= 5 pages)
    if total_pages <= 5:
        return False

    stripped = text.strip()
    if len(stripped) < 80:
        return True

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    first_chunk = "\n".join(lines[:4])

    # 1. Explicit Table of Contents / Brief Contents pages
    if _TOC_HEADER_RE.search(first_chunk):
        num_ending = sum(1 for ln in lines if _ENDS_WITH_PAGE_NUM_RE.search(ln))
        if len(lines) >= 4 and (num_ending / len(lines)) >= 0.30:
            return True

    # 2. Pages dominated by dot-leader TOC entries (e.g. "2.5 Byte pair encoding .... 33")
    if len(lines) >= 6:
        dot_leader_count = sum(1 for ln in lines if _DOT_LEADER_RE.search(ln))
        if (dot_leader_count / len(lines)) >= 0.40:
            return True

    # 3. Frontmatter copyright / ISBN notice pages
    if page_number <= 10 and len(_COPYRIGHT_RE.findall(stripped)) >= 2 and len(stripped) < 2500:
        return True

    return False


def extract_pdf(file_path: str, filter_boilerplate: bool = None) -> List[Dict]:
    """
    Extracts text page-by-page from a PDF document using PyMuPDF.
    Returns a list of dicts: [{"page_number": int, "text": str}]
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found at: {file_path}")

    should_filter = (
        settings.PDF_FILTER_BOILERPLATE
        if filter_boilerplate is None
        else filter_boilerplate
    )

    pages = []
    skipped_boilerplate = 0
    try:
        doc = pymupdf.open(file_path)
    except Exception as e:
        logger.error(f"Failed to open PDF {file_path}: {e}")
        raise ValueError(f"Corrupted or invalid PDF file: {e}")

    try:
        total_pages = len(doc)
        logger.info(f"Extracting PDF {file_path} with {total_pages} pages")

        for page_idx in range(total_pages):
            page_num = page_idx + 1  # 1-indexed
            try:
                page = doc.load_page(page_idx)
                raw_text = page.get_text("text") or ""
                cleaned = clean_text(raw_text)
                if not cleaned:
                    continue
                if should_filter and _is_low_value_page(cleaned, page_num, total_pages):
                    skipped_boilerplate += 1
                    continue
                pages.append({
                    "page_number": page_num,
                    "text": cleaned,
                })
            except Exception as pe:
                logger.warning(f"Error extracting page {page_num} of {file_path}: {pe}")
                continue

    finally:
        doc.close()

    if skipped_boilerplate:
        logger.info(f"Skipped {skipped_boilerplate} boilerplate/TOC pages from {file_path}")

    if not pages:
        logger.warning(f"PDF {file_path} contained no readable text or is empty")

    return pages
