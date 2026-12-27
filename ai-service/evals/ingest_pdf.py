#!/usr/bin/env python3
"""
Ingests a multi-page PDF (or a page range) into Mentora's ChromaDB using the
exact production extractor, chunker, and Ollama embedding service, under an
isolated eval user_id so real student data is never touched.

Usage:
  python evals/ingest_pdf.py --pdf "d:/Downloads/Build-a-large-language-models.pdf" --start-page 23 --end-page 71
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

AI_SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from app.document_processing.chunker import chunk_document
from app.document_processing.extractors.pdf_extractor import extract_pdf
from app.embeddings.embedding_service import embedding_service
from app.vector_store.chroma_client import chroma_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF into isolated ChromaDB eval user")
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--user-id", default="eval-book-llm-scratch", help="Isolated eval user ID")
    parser.add_argument("--doc-id", default="book-build-llms-ch1-2", help="Document ID")
    parser.add_argument("--start-page", type=int, default=1, help="1-indexed start page (inclusive)")
    parser.add_argument("--end-page", type=int, default=None, help="1-indexed end page (inclusive)")
    parser.add_argument("--replace", action="store_true", help="Delete existing vectors for doc-id first")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    t0 = time.time()
    pages = extract_pdf(str(pdf_path))
    pages = [
        p
        for p in pages
        if p["page_number"] >= args.start_page
        and (args.end_page is None or p["page_number"] <= args.end_page)
    ]
    print(f"Extracted {len(pages)} pages (range {args.start_page}..{args.end_page or 'end'}) in {time.time() - t0:.2f}s")

    chunks = chunk_document(
        pages=pages,
        document_id=args.doc_id,
        user_id=args.user_id,
        filename=pdf_path.name,
    )
    print(f"Created {len(chunks)} chunks")

    if args.replace:
        deleted = chroma_store.delete_document_vectors(args.doc_id, user_id=args.user_id)
        if deleted:
            print(f"Deleted {deleted} existing vectors for doc_id={args.doc_id}")

    t_emb = time.time()
    embeddings = []
    for i, c in enumerate(chunks, start=1):
        embeddings.append(embedding_service.generate_single(c["content"]))
        if i % 10 == 0 or i == len(chunks):
            print(f"  Embedded {i}/{len(chunks)} chunks ({time.time() - t_emb:.1f}s)", flush=True)

    stored = chroma_store.store_chunks(chunks, embeddings)
    print(f"Done! Stored {stored} vectors for user_id='{args.user_id}', doc_id='{args.doc_id}' in {time.time() - t0:.2f}s total.")


if __name__ == "__main__":
    main()
