# Mentora — Project Improvements Changelog

A complete, chronological record of all major improvements made to **Mentora** from the initial v1.0 platform through RAG observability, evaluation, retrieval tuning, cross-encoder reranking, and hallucination mitigation.

---

## Timeline Overview

| Stage | Commit / Status | Summary |
| --- | --- | --- |
| **1. Initial Platform** | `764259a` → `d0ee31f` | Complete Mentora v1.0 microservices platform, README with screenshots, Docker/Nginx deployment, and unified `test_suite.py` |
| **2. Documentation & Diagram** | `1b0d5af` | Added RAG architecture pipeline diagram to `README.md` |
| **3. Cleanup, Optimization & A11y** | `b606af6` | Removed duplicate images, optimized chunker/cleaner/embedding/Ollama/AI service calls, fixed UI & accessibility issues |
| **4. RAG Observability, Evals & Hybrid Search** | `c9bbfa6` (pushed to `main`) | Added Arize Phoenix / OpenTelemetry tracing, Ragas + retrieval eval harness, hybrid BM25 + RRF retrieval, tuned thresholds, streaming parity, and Docker config fix |
| **5. Phase 1 — Ingestion & Contextual Chunking** | Uncommitted | Added PDF TOC/boilerplate filtering and contextual section-header chunking |
| **6. Phase 2 — Reranking, Cross-Page Overlap & Full Ragas** | Uncommitted | Added FlashRank ONNX cross-encoder reranker, cross-page overlap chunking, updated golden dataset, and ran full Ragas LLM-as-judge evaluation |
| **7. Anti-Hallucination & Consistency Fixes** | Uncommitted | Fixed context truncation, tightened verbatim grounding prompts, set `temperature=0.0` for factual Q&A, fixed Qwen `<\|endoftext\|>` control-token bug, synced all stale config/schema defaults, and added `flashrank` to requirements |

---

## 1. Platform Foundation (`764259a` → `d0ee31f`, `1b0d5af`)

- Built the 4-service architecture:
  - **PostgreSQL 16** (Prisma schema: `User`, `Document`, `Conversation`, `Visualization`)
  - **Backend API Gateway** (Node.js + Express, JWT auth, security headers, reverse proxy trust)
  - **AI Service** (Python + FastAPI, PyMuPDF/DOCX/PPTX/TXT extractors, ChromaDB, Ollama `bge-m3` + `qwen2.5:3b`, 6 visualization schemas)
  - **Frontend** (React + Vite SPA with code-splitting, Mermaid `securityLevel: 'strict'` XSS sandboxing, Nginx gateway)
- Added deployment automation (`docker-compose.yml`, multi-stage Dockerfiles, Nginx SSL template, `deploy.sh`, `deploy.bat`, `start_mentora.bat`, `stop_mentora.bat`).
- Added unified QA suite: `test_suite.py` (`--live`, `--suite`).
- Added the RAG architecture pipeline diagram to `README.md` (`1b0d5af`).

---

## 2. Optimization, Cleanup & UI/A11y Fixes (`b606af6`)

- **Asset cleanup:** Removed duplicate screenshots under `Docs/images/` (`ai-chat.jpg`, `dashboard.jpg`, `study-materials.png`).
- **AI service optimizations:** Refined `chunker.py`, `text_cleaner.py`, `embedding_service.py`, and `ollama_client.py`.
- **Backend service refactor:** Streamlined `backend/src/services/ai.service.js`.
- **Frontend UI & accessibility fixes:** Updated `App.jsx`, `AppRoutes.jsx`, `Sidebar.jsx`, `Input.jsx`, `Login.jsx`, `Register.jsx`, and `VisualLearningStudio.jsx`.

---

## 3. RAG Observability, Evaluation Harness & Hybrid Retrieval (`c9bbfa6`)

### Observability (Arize Phoenix / OpenTelemetry)
- Added opt-in OpenTelemetry tracing in `ai-service/app/core/observability.py` following **OpenInference** semantic conventions (`CHAIN`, `RETRIEVER`, `EMBEDDING`, `LLM`, `RERANKER`).
- Gracefully no-ops when `PHOENIX_ENABLED=false` or tracing packages are absent.
- Instrumented:
  - `ai-service/app/main.py` (`init_tracing()` on startup)
  - `ai-service/app/rag/rag_pipeline.py` (`rag.execute` & `rag.execute_stream` spans)
  - `ai-service/app/rag/retriever.py` (`rag.retrieve` span with `retrieval.documents` metadata/scores)
  - `ai-service/app/embeddings/embedding_service.py` (`embedding.generate` span)
  - `ai-service/app/llm/ollama_client.py` (`llm.ollama.generate` span with prompt/completion token counts and `done_reason`)
- Added `PHOENIX_ENABLED`, `PHOENIX_COLLECTOR_ENDPOINT`, and `PHOENIX_PROJECT_NAME` to `config.py`, `.env.example`, and `.env.production.example`.

### Evaluation Harness (`ai-service/evals/`)
- `run_eval.py` — Supports `--retrieval-only` (fast deterministic check) and full Ragas scoring (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) with local Ollama (`qwen2.5:3b` + `bge-m3`), optional `--log-phoenix`, and timestamped `.json` / `.md` reports in `ai-service/evals/results/`.
- `ingest_pdf.py` — Reusable PDF ingestion script targeting an isolated eval `user_id` (`eval-book-llm-scratch`) so real student data is never touched.
- `sweep_retrieval.py` — Grid sweep tool for tuning `min_relevance`, `relative_score_ratio`, and `hybrid_vector_weight`.
- `dataset.sample.json` — 7-item baseline dataset built from existing small ChromaDB PDFs.
- `dataset.build_llm_book.json` — 12-item golden dataset spanning Chapters 1–5 + 2 out-of-scope queries on *Build a Large Language Model (From Scratch)* (**299 pages**).
- `requirements-eval.txt` — Optional eval/observability dependencies (including Windows / Python 3.14 note for installing `ragas` with `--no-deps` to skip `scikit-network`).

### Hybrid Retrieval & Fixes
- Added pure-Python **BM25 + weighted Reciprocal Rank Fusion (RRF)** reranking in `retriever.py` (`RAG_HYBRID_ENABLED=True`, `RAG_HYBRID_VECTOR_WEIGHT=0.80`).
- Widened dense candidate pool (`max(k * 4, 20)`).
- Applied strict absolute relevance thresholding (`RAG_MIN_RELEVANCE=0.50`, up from `0.35`) **before** lexical reranking to prevent out-of-scope leakage.
- Added relative score-gap cutoff (`RAG_RELATIVE_SCORE_RATIO=0.82`) to drop weak tail chunks.
- Fixed streaming parity in `rag_pipeline.py`: `execute_stream()` now runs real `detect_insufficient_context()` on accumulated streamed output.
- Fixed `OLLAMA_MODEL` → `LLM_MODEL` mismatch in `docker-compose.yml`.

---

## 4. Phase 1 — Ingestion & Contextual Chunking (Uncommitted)

- **PDF TOC & boilerplate filtering** (`ai-service/app/document_processing/extractors/pdf_extractor.py`):
  - Skips Table of Contents, brief contents, dot-leader pages, copyright/ISBN frontmatter, and ultra-short stub pages (`PDF_FILTER_BOILERPLATE=True`).
  - Never aggressively filters short handouts (`<= 5` pages).
  - On the 299-page PDF, cleanly skipped **6** low-value boilerplate/TOC pages (`296 → 290` pages).
- **Contextual section-header chunking** (`ai-service/app/document_processing/chunker.py`):
  - Detects chapter/section headers near the top of pages and carries the active heading forward across continuation pages.
  - Prepends `[Document | Section | Page N]` to each chunk before embedding (`CHUNK_CONTEXT_PREFIX=True`).
  - Lifted 299-page book **MRR** from `0.850` → **`1.000`** (10/10 questions ranked #1).

---

## 5. Phase 2 — Cross-Encoder Reranking & Cross-Page Overlap (Uncommitted)

- **FlashRank ONNX Cross-Encoder Reranker** (`ai-service/app/rag/reranker.py`):
  - Added lightweight ONNX reranker (`ms-marco-MiniLM-L-12-v2`, ~21 MB, CPU-only, zero `transformers` dependency bloat) wired into `retriever.py` (`RAG_RERANKER_ENABLED=True`).
  - Gracefully falls back if `flashrank` is unavailable or disabled.
- **Cross-page overlap chunking** (`ai-service/app/document_processing/chunker.py`):
  - Carries trailing complete sentences (up to 2 sentences / 360 chars) from the previous page onto the start of the next page (`CHUNK_CROSS_PAGE_OVERLAP=True`).
  - On the 299-page PDF: `316 → 358` chunks with preserved page attribution.
- **Golden dataset update** (`ai-service/evals/dataset.build_llm_book.json`):
  - Added verified Chapter 2 summary pages (`p70`, `p71`) for `ch2_bpe_tokenization` and `ch2_positional_embeddings`.

---

## 6. Anti-Hallucination & Consistency Fixes (Uncommitted)

### Hallucination Reduction
- **Context builder truncation fix** (`ai-service/app/rag/context_builder.py` & `config.py`):
  - Raised `RAG_MAX_CONTEXT_TOKENS` from `3000` → **`3300`** (inside `LLM_NUM_CTX=4096`).
  - Changed `break` → `continue` so one oversized chunk does not discard smaller later chunks.
  - Added sentence/newline trimming when ≥ 150 tokens remain in budget.
  - Fixed `book-build-llms-full_p52_c0` being skipped on `ch2_special_context_tokens`.
- **Stricter verbatim grounding** (`ai-service/app/rag/prompt_builder.py`):
  - Requires exact verbatim copying of names, code identifiers, numbers, formulas, and special tokens.
  - Forbids substituting similar terms from pretraining memory.
  - Requires inline `[Page N]` citations for key factual claims.
- **Deterministic factual Q&A** (`ai-service/app/rag/rag_pipeline.py`):
  - Uses `temperature=0.0` for `standard` mode (both `execute()` and `execute_stream()`), keeping `settings.LLM_TEMPERATURE` (`0.2`) for `simple_explanation`.
- **Qwen `<|endoftext|>` control-token bug fix** (`context_builder.py` & `rag_pipeline.py`):
  - Discovered that raw `<|endoftext|>` inside textbook context is treated as an EOS/control token by `qwen2.5:3b` (causing it to output `"32"` instead of `"<|endoftext|>"`).
  - Escapes literal `<|token|>` sequences in prompt context before LLM inference and unescapes them cleanly in the final answer.
  - Live verified on `ch2_special_context_tokens`: now accurately outputs `<|unk|>` and `<|endoftext|>` with `[Page 54]`.

### Evaluation & Config Consistency
- Hardened `evals/run_eval.py`:
  - Added Ragas `RunConfig(timeout=180, max_workers=2)` to prevent Ollama overload/timeouts.
  - Removed duplicate `rag_retriever.retrieve()` calls per item.
- Synced stale config/schema defaults (`0.35` → `0.50`, `3000` → `3300`):
  - `ai-service/app/schemas/chat_schema.py`
  - `ai-service/app/schemas/rag_schema.py`
  - `docker-compose.yml`
  - `ai-service/.env.production.example`
- Added `flashrank>=0.2.10` to both `ai-service/requirements.txt` and `ai-service/requirements-eval.txt`.

---

## Measured Benchmark Progression

### 1. Full 299-Page Book (`Build-a-large-language-models.pdf`)

| Stage | Hit@5 | Recall@5 | Precision@5 | MRR | Abstention |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`min=0.35`, dense) | `1.000` | `0.640` | `0.400` | `0.833` | `0.50` |
| **Round 1** (`min=0.50`, `rel=0.82`, hybrid `0.80/0.20`) | `1.000` | `0.640` | `0.420` | `0.850` | `1.00` |
| **Phase 1** (+ TOC filter + section headers) | `1.000` | `0.640` | `0.405` | **`1.000`** | `1.00` |
| **Phase 2** (+ cross-page overlap + FlashRank + summary pages) | **`1.000`** | **`0.7017`** | **`0.500`** | `0.950` | **`1.00`** |

### 2. Full Ragas Evaluation (Phase 2, local Ollama `qwen2.5:3b` + `bge-m3`)

| Ragas Metric | Score | Notes |
| --- | :---: | --- |
| **Context Recall** | **`1.000`** | Every ground-truth fact was present in retrieved context |
| **Context Precision** | **`0.7944`** | Substantially higher than page-number `Precision@5` |
| **Answer Relevancy** | **`0.8586`** | Answers directly address student questions |
| **Faithfulness** | `0.4815` | Triggered the anti-hallucination fixes above (partly also due to 3B judge `0.0`/timeout artifacts) |

### 3. Original Small PDFs (`dataset.sample.json`)

| Stage | Hit@5 | Recall@5 | Precision@5 | MRR | Abstention |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `1.000` | `1.000` | `0.5833` | `1.000` | `1.00` |
| **Current** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.00`** |

### 4. System QA Suite (`python test_suite.py --live`)
- **22/25 passed, 0 failed** (3 skipped only when backend/AI/nginx are stopped; Ollama verified online).
- `python -m compileall` passed with 0 errors; FastAPI app imports cleanly (**10 routes**).

---

## Current Tuned RAG Defaults (`ai-service/app/core/config.py`)

| Setting | Value |
| --- | --- |
| `RAG_TOP_K` | `5` |
| `RAG_MIN_RELEVANCE` | `0.50` |
| `RAG_RELATIVE_SCORE_RATIO` | `0.82` |
| `RAG_HYBRID_ENABLED` | `True` |
| `RAG_HYBRID_VECTOR_WEIGHT` | `0.80` |
| `RAG_RERANKER_ENABLED` | `True` |
| `RAG_RERANKER_MODEL` | `ms-marco-MiniLM-L-12-v2` |
| `RAG_MAX_CONTEXT_TOKENS` | `3300` |
| `CHUNK_CONTEXT_PREFIX` | `True` |
| `CHUNK_CROSS_PAGE_OVERLAP` | `True` |
| `PDF_FILTER_BOILERPLATE` | `True` |
| `PHOENIX_ENABLED` | `False` (opt-in) |

---

## Quick Verification Commands

```powershell
# Unified project QA suite
python test_suite.py --live

# Fast retrieval-only benchmark (299-page book)
cd E:\Mentora\ai-service
python evals/run_eval.py --dataset evals/dataset.build_llm_book.json --retrieval-only

# Full Ragas evaluation (local Ollama)
python evals/run_eval.py --dataset evals/dataset.build_llm_book.json --judge-model qwen2.5:3b --embedding-model bge-m3

# Start Arize Phoenix UI for live tracing
pip install arize-phoenix
python -m phoenix.server.main serve
```

## Notes / Known Trade-Offs
- **Reranker latency:** FlashRank (`ms-marco-MiniLM-L-12-v2`) adds ~`0.5–1.3s` per query on CPU (`avg_retrieval_ms ≈ 890ms` vs `~53ms` without reranking). Set `RAG_RERANKER_ENABLED=false` if sub-100ms retrieval is preferred.
- **`qwen3.5:4b` thinking limit:** On long prompts, `qwen3.5:4b` can exhaust `LLM_NUM_PREDICT=1500` in thinking mode and fall back to `qwen2.5:3b`.
