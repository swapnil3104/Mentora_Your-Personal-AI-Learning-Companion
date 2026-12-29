# Mentora — Project Walkthrough

> **Understand. Visualize. Master.**
> A self-hosted, student-centric AI learning companion combining grounded Retrieval-Augmented Generation (RAG) with automated interactive visual knowledge mapping.

---

## 1. Executive Overview

**Mentora** transforms academic course materials—textbooks, lecture slides, research papers, and notes (`.pdf`, `.docx`, `.pptx`, `.txt`)—into an interactive, verifiable study workspace. It runs **100% locally** via Ollama (`qwen2.5:3b` + `bge-m3`) behind a decoupled REST/SSE microservice architecture, keeping private study materials on-premise while remaining flexible enough to swap model backends via configuration.

### Core Capabilities
- **Multi-Format Document Ingestion:** Parses `.pdf`, `.docx`, `.pptx`, and `.txt` with page/slide preservation, boilerplate filtering, and overlapping contextual chunking.
- **Grounded AI Study Chat:** Multi-turn RAG chat with SSE token streaming, hybrid BM25 + dense vector RRF search, FlashRank cross-encoder reranking, strict abstention on out-of-scope questions, and exact page-level citations.
- **Visual Learning Studio (6 Modalities):** Converts study topics or chat answers into **Mind Maps**, **Concept Maps**, **Flowcharts**, **Infographics**, **Process Diagrams**, and **Architecture Diagrams**, rendered via React Flow, sandboxed Mermaid.js, or custom SVG/HTML cards.
- **Multi-Tenant Security:** JWT authentication, strict per-user ownership scoping across PostgreSQL and ChromaDB, magic-byte/MIME upload checks, and Mermaid `securityLevel: 'strict'`.
- **Evaluation & Observability:** Automated CLI evaluation harness (`run_eval.py`) with retrieval metrics, Ragas end-to-end grading, and optional OpenTelemetry / Arize Phoenix tracing.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Client["Presentation Layer (Port 5173 / 80)"]
        SPA["React 18 + Vite SPA"]
        RF["React Flow (@xyflow/react)"]
        MM["Mermaid.js (Strict Sandbox)"]
        IG["Infographic Card Renderer"]
    end

    subgraph Backend["Application Gateway (Port 5000)"]
        EX["Node.js / Express API"]
        AUTH["JWT Auth Middleware"]
        PRISMA["Prisma ORM"]
        FS["Local File Storage (/uploads)"]
    end

    subgraph DB["Persistence Layer (Port 5432)"]
        PG[("PostgreSQL 16\nUsers, Docs, Chats, Visualizations")]
    end

    subgraph AI["AI Intelligence Service (Port 8000)"]
        FAST["FastAPI Microservice"]
        INGEST["Multi-Format Extractors & Chunker"]
        RAG["Hybrid RAG + FlashRank Reranker"]
        VIS["Visualization Generator & Validator"]
        CHROMA[("ChromaDB Vector Store\n(Persistent Local Index)")]
    end

    subgraph LLM["Inference Runtime (Port 11434)"]
        OLLAMA["Ollama Server"]
        GEN["qwen2.5:3b (LLM)"]
        EMB["bge-m3 (Embeddings)"]
    end

    SPA -->|"REST / SSE (/api/*)"| EX
    SPA --> RF
    SPA --> MM
    SPA --> IG
    EX --> AUTH
    EX --> PRISMA --> PG
    EX --> FS
    EX -->|"Internal HTTP / SSE"| FAST
    FAST --> INGEST --> CHROMA
    FAST --> RAG --> CHROMA
    FAST --> VIS
    FAST -->|"Embeddings & Generation"| OLLAMA
    OLLAMA --- GEN
    OLLAMA --- EMB
```

---

## 3. Repository Structure

```text
Mentora/
├── frontend/                     # React 18 + Vite + Tailwind CSS SPA
│   └── src/
│       ├── pages/
│       │   ├── Dashboard.jsx             # Stats, recent docs, chats, health
│       │   ├── StudyMaterials.jsx        # Upload, list, delete course docs
│       │   ├── AIStudyChat.jsx           # Streaming RAG chat + "Visualize This Answer"
│       │   ├── VisualLearningStudio.jsx  # 6-modality diagram generator & history
│       │   ├── Login.jsx
│       │   └── Register.jsx
│       ├── components/visualization/
│       │   ├── VisualizationCanvas.jsx   # Editor wrapper, state sync, toolbar
│       │   ├── ReactFlowRenderer.jsx     # Concept Map & Mind Map interactive canvas
│       │   ├── MermaidRenderer.jsx       # Flowchart, Process & Architecture diagrams
│       │   ├── InfographicRenderer.jsx   # Structured summary card renderer
│       │   ├── DiagramToolbar.jsx        # Zoom, Edit Nodes, Save Edits, Regenerate
│       │   ├── ExportMenu.jsx            # Vector SVG & high-res PNG export
│       │   ├── SourceReferences.jsx      # Expandable page-cited excerpts
│       │   └── VisualizationTypeSelector.jsx
│       ├── services/                     # Axios API clients (auth, doc, chat, vis)
│       ├── context/                      # AuthContext, ThemeContext
│       └── routes/AppRoutes.jsx
├── backend/                      # Node.js + Express + Prisma API Gateway
│   ├── prisma/schema.prisma              # PostgreSQL schema
│   ├── src/
│   │   ├── routes/                       # auth, documents, conversations, chat, visualizations, dashboard
│   │   ├── controllers/                  # HTTP handlers & response formatting
│   │   ├── services/                     # Business logic + ai.service.js HTTP/SSE client
│   │   ├── middleware/                   # JWT auth, upload validation, error handling
│   │   └── config/                       # environment.js, ai.config.js, database.js
│   └── tests/                            # auth, chat, document, security, visualization tests
├── ai-service/                   # Python + FastAPI AI Microservice
│   ├── app/
│   │   ├── api/                          # document, rag, chat, visualization routes
│   │   ├── document_processing/          # extractors (pdf, docx, pptx, txt), cleaner, chunker
│   │   ├── embeddings/                   # BGE-M3 embedding service
│   │   ├── vector_store/                 # ChromaDB client with user_id isolation
│   │   ├── rag/                          # retriever, reranker (FlashRank), context/prompt builders, citations
│   │   ├── chatbot/                      # Multi-turn chat orchestration
│   │   ├── visualization/                # generator, prompt_builder, validator
│   │   ├── llm/                          # Ollama HTTP client & response handler
│   │   ├── schemas/                      # Pydantic request/response contracts
│   │   └── core/                         # config.py, logging.py, observability.py
│   └── evals/                            # Datasets, run_eval.py, ingest_pdf.py, sweep_retrieval.py, results/
├── Docs/                         # PRD.md, ARCHITECTURE.md, IMPROVEMENTS.md, PROJECT_WALKTHROUGH.md
├── nginx/                        # Reverse proxy SSL templates
├── docker-compose.yml            # Full multi-container orchestration
├── start_mentora.bat             # Windows local full-stack launcher
├── stop_mentora.bat              # Windows launcher teardown
└── test_suite.py                 # Unified system verification script
```

---

## 4. Core Feature Walkthrough

### A. Authentication & Multi-Tenant Isolation
- Users register/log in via `/api/auth/register` and `/api/auth/login` (passwords hashed with `bcryptjs`, sessions backed by JWT).
- All protected endpoints scope queries by `req.user.id` in PostgreSQL and pass `user_id` into ChromaDB metadata filters so users can never view, edit, or delete another user's files, chats, or visualizations.

### B. Multi-Format Document Ingestion Pipeline
1. Student uploads a file via `POST /api/documents/upload` (`multer` + magic-byte/MIME validation).
2. Express persists metadata in PostgreSQL and calls `POST /ai/documents/process` on the FastAPI service.
3. Format-specific extractors (`pdf_extractor.py`, `docx_extractor.py`, `pptx_extractor.py`, `txt_extractor.py`) extract text while preserving page/slide numbers and filtering PDF boilerplate when `PDF_FILTER_BOILERPLATE=true`.
4. `chunker.py` splits content into **600-token chunks** with **90-token overlap** (configurable with cross-page overlap and context prefixes).
5. `embedding_service.py` generates dense embeddings via Ollama **`bge-m3`** and indexes them into ChromaDB under `mentora_study_materials`.

### C. Grounded RAG & AI Study Chat
`rag_retriever.retrieve()` ([retriever.py](file:///e:/Mentora/ai-service/app/rag/retriever.py)) executes a multi-stage retrieval pipeline:
1. **Query Normalization:** Strips numbering/question prefixes and collapses whitespace.
2. **Dense Vector Search:** Embeds query with `bge-m3` and fetches a wider candidate pool (`max(k * 4, 20)`) from ChromaDB scoped by `user_id` (and optional `document_id` / `document_ids`).
3. **Deduplication:** Drops duplicate `chunk_id`s and identical MD5 content hashes.
4. **Absolute & Relative Filtering:** Applies `RAG_MIN_RELEVANCE` (default `0.50`) and `RAG_RELATIVE_SCORE_RATIO` (default `0.82`) to remove noisy tail chunks.
5. **Hybrid BM25 + RRF Reranking:** Combines dense vector rank with BM25 lexical rank via Reciprocal Rank Fusion when `RAG_HYBRID_ENABLED=true`.
6. **Cross-Encoder Reranking:** Runs FlashRank (`ms-marco-MiniLM-L-12-v2`) over the top candidate pool when `RAG_RERANKER_ENABLED=true`.
7. **Abstention Guard:** If no chunks survive filtering, sets `insufficient_context=True` instead of hallucinating.
8. **Context Building & Citations:** `context_builder.py` packs chunks inside `RAG_MAX_CONTEXT_TOKENS` (3300) and escapes special `<|token|>` sequences; `citation_service.py` attaches verified document names, page numbers, chunk IDs, relevance scores, and snippets.

### D. Visual Learning Studio (6 Diagram Modalities)

| Visualization Type | Renderer Engine | Interactive Features |
|---|---|---|
| `concept_map` | **React Flow** (`@xyflow/react`) | Drag nodes, edit labels, save edits to DB, MiniMap, Controls, PNG/SVG export |
| `mind_map` | **React Flow** (`@xyflow/react`) | Radial branch layout (root → even 360° branches → grouped subtopics), edit labels, save edits |
| `flowchart` | **Mermaid.js** (`securityLevel: 'strict'`) | Zoom, fit-to-screen, dark/light theme matching, SVG/PNG export |
| `process_diagram` | **Mermaid.js** (`securityLevel: 'strict'`) | Sequential `LR` phase flow, zoom, theme matching, SVG/PNG export |
| `architecture_diagram` | **Mermaid.js** (`securityLevel: 'strict'`) | Multi-tier component layout, zoom, theme matching, SVG/PNG export |
| `infographic` | **Custom SVG / HTML Cards** | Title/summary banner, color-accented section cards, stats, exam takeaways, export |

#### Generation & Validation Flow
1. Frontend calls `POST /api/visualizations/generate` (either directly from `/studio` or via the **"Visualize This Answer"** modal in `/chat`, preserving `conversationId`, `chatResponseContext`, and existing source citations).
2. Backend verifies document/conversation ownership in PostgreSQL, formats sources to `snake_case`, and forwards to `POST /ai/visualization/generate`.
3. `VisualizationGenerator` runs shared RAG retrieval, merges any chat citations, prompts Ollama with `format="json"`, and passes the output through `VisualizationValidator`.
4. `VisualizationValidator` strips markdown fences, repairs common JSON issues (trailing commas, unescaped newlines), enforces node ID uniqueness and edge referential integrity, sanitizes dangerous markup (`<script>`, `javascript:`, `onerror=`, `click ... call/href`), and auto-constructs Mermaid syntax when missing.
5. If validation fails, the generator performs **1 strict retry**; if still invalid or context is insufficient, it returns a **safe synthesized fallback diagram** so the UI always receives a renderable structure.
6. Backend persists the visualization in PostgreSQL (`visualizations.generated_data` JSON column) and returns the saved record.

### E. Observability & Evaluation Harness
- **Tracing:** `app/core/observability.py` integrates optional OpenTelemetry / Arize Phoenix spans (`PHOENIX_ENABLED=true`, default `false`).
- **Evaluation:** `ai-service/evals/run_eval.py` runs both **retrieval-only** and **full RAG + Ragas** benchmarks, outputting timestamped `.json` and `.md` reports in `ai-service/evals/results/`.

---

## 5. Database Schema (PostgreSQL + Prisma)

Defined in [schema.prisma](file:///e:/Mentora/backend/prisma/schema.prisma):

| Table | Key Fields | Relationships |
|---|---|---|
| `users` | `id`, `name`, `email` (unique), `password_hash` | 1:N `documents`, `conversations`, `visualizations` |
| `documents` | `id`, `user_id`, `filename`, `file_type`, `storage_path`, `processing_status`, `page_count`, `file_size` | N:1 `users`, 1:N `message_sources`, `visualizations` |
| `conversations` | `id`, `user_id`, `title` | N:1 `users`, 1:N `messages`, `visualizations` |
| `messages` | `id`, `conversation_id`, `role`, `content` | N:1 `conversations`, 1:N `message_sources` |
| `message_sources` | `id`, `message_id`, `document_id`, `page_number`, `chunk_id`, `relevance_score`, `snippet` | N:1 `messages`, `documents` |
| `visualizations` | `id`, `user_id`, `document_id?`, `conversation_id?`, `visualization_type`, `title`, `generated_data` (JSON) | N:1 `users`, optional `documents` & `conversations` |

---

## 6. API Surface Summary

### Backend Gateway (`http://localhost:5000/api`)
- **Health:** `GET /api/health` (checks PostgreSQL + AI service + dependencies)
- **Auth:** `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`
- **Documents:** `POST /api/documents/upload`, `GET /api/documents`, `GET /api/documents/:id`, `DELETE /api/documents/:id`
- **Conversations & Chat:** `POST/GET/DELETE /api/conversations`, `POST /api/chat/message`, `POST /api/chat/stream` (SSE), `POST /api/chat/explain-simply`
- **Visualizations:** `POST /api/visualizations/generate`, `GET /api/visualizations`, `GET /api/visualizations/:id`, `PUT/PATCH /api/visualizations/:id`, `DELETE /api/visualizations/:id`
- **Dashboard:** `GET /api/dashboard`

### Internal AI Service (`http://127.0.0.1:8000`)
- **Health:** `GET /health`, `GET /ai/health`
- **Documents:** `POST /ai/documents/process`, `GET /ai/documents/:id/status`, `DELETE /ai/documents/:id`
- **RAG:** `POST /ai/rag/query`, `POST /ai/rag/retrieve`, `POST /ai/rag/explain-simply`, `GET /ai/rag/health`
- **Chat:** `POST /ai/chat/generate`, `POST /ai/chat/stream` (SSE)
- **Visualization:** `POST /ai/visualization/generate`, `POST /ai/visualization/validate`

---

## 7. Key Configuration (`ai-service/app/core/config.py`)

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama server endpoint |
| `LLM_MODEL` | `qwen2.5:3b` | Default generation & visualization model |
| `EMBEDDING_MODEL` | `bge-m3` | Dense embedding model |
| `CHUNK_SIZE_TOKENS` | `600` | Chunk token size |
| `CHUNK_OVERLAP_TOKENS` | `90` | Sliding window overlap |
| `CHUNK_CONTEXT_PREFIX` | `true` | Prepends document/section context to chunks |
| `CHUNK_CROSS_PAGE_OVERLAP` | `true` | Preserves overlap across page boundaries |
| `PDF_FILTER_BOILERPLATE` | `true` | Filters repeated PDF headers/footers |
| `RAG_TOP_K` | `5` | Final retrieved chunks per query |
| `RAG_MIN_RELEVANCE` | `0.50` | Absolute minimum relevance score |
| `RAG_RELATIVE_SCORE_RATIO` | `0.82` | Relative tail-chunk cutoff ratio |
| `RAG_HYBRID_ENABLED` | `true` | Enables hybrid BM25 + dense RRF |
| `RAG_HYBRID_VECTOR_WEIGHT` | `0.80` | Dense weight in hybrid RRF fusion |
| `RAG_RERANKER_ENABLED` | `true` | Enables FlashRank cross-encoder reranking |
| `RAG_RERANKER_MODEL` | `ms-marco-MiniLM-L-12-v2` | Cross-encoder reranker model |
| `RAG_MAX_CONTEXT_TOKENS` | `3300` | Context window budget for retrieved chunks |
| `LLM_TEMPERATURE` | `0.2` | Low temperature for factual grounding |
| `LLM_NUM_CTX` | `4096` | Ollama context length |
| `PHOENIX_ENABLED` | `false` | Enables OpenTelemetry / Phoenix tracing |

---

## 8. Running Mentora Locally

### Option A: Windows One-Click Launcher
Run `start_mentora.bat` from the repository root. It starts:
1. Ollama (`127.0.0.1:11434`)
2. AI Service (`127.0.0.1:8000`)
3. Backend API (`127.0.0.1:5000`)
4. Frontend Vite App (`http://localhost:5173`)

### Option B: Docker Compose
```bash
cp .env.production.example .env
docker compose build
docker compose up -d postgres
docker compose run --rm backend npx prisma migrate deploy
docker compose up -d
```

### Verification Commands
```bash
# Backend visualization API suite
cd backend && node tests/visualization.test.js

# Frontend production build
cd frontend && npm run build

# Full Python test suite (with live service probes)
python test_suite.py --live
```

---

## 9. Verified Metrics & Test Results

### A. RAG Benchmark — `dataset.build_llm_book.json` (12 items)

| Metric | Baseline (`062654Z`, min_rel=0.35) | Latest (`065444Z`, min_rel=0.50) | Change |
|---|---:|---:|---|
| Hit Rate@5 | 1.0000 | **1.0000** | Held steady |
| Recall@5 | 0.6400 | **0.7017** | +9.6% relative |
| Precision@5 | 0.4000 | **0.5000** | +25.0% relative |
| MRR | 0.8333 | **0.9500** | +14.0% relative (peaked at `1.0000` in `064145Z`) |
| Mean Relevance Score | 0.6116 | **0.6261** | +0.0145 |
| Abstention Accuracy | 0.5000 | **1.0000** | +50 percentage points |
| Avg Retrieval Latency | 57.75 ms | 890.30 ms | Higher due to reranker + full-run load |
| Avg Total Latency | — | 4661.53 ms | Full retrieval + generation |

**Ragas End-to-End Scores (`065444Z`, judge: `qwen2.5:3b`):**
- **Context Recall:** `1.0000`
- **Answer Relevancy:** `0.8586`
- **Context Precision:** `0.7944`
- **Faithfulness:** `0.4815`

### B. RAG Benchmark — `dataset.sample.json` (7 items)

| Metric | Baseline (`062052Z`, min_rel=0.35) | Latest (`064712Z`, min_rel=0.50) | Change |
|---|---:|---:|---|
| Hit Rate@5 | 1.0000 | **1.0000** | Held steady |
| Recall@5 | 1.0000 | **1.0000** | Held steady |
| Precision@5 | 0.5833 | **1.0000** | +71.4% relative |
| MRR | 1.0000 | **1.0000** | Held steady |
| Mean Relevance Score | 0.5795 | **0.6996** | +20.7% relative |
| Abstention Accuracy | 1.0000 | **1.0000** | Held steady |
| Avg Warm Retrieval Latency | — | **59.78 ms** | Fast warm query path |

### C. Application Test Suites & QA
- **Backend Visualization Tests (`backend/tests/visualization.test.js`):** **10/10 passed** (auth `401`, validation, CRUD, pagination, cross-user `404` isolation).
- **Frontend Production Build (`vite build`):** **Pass** (`2050` modules transformed, `43.23 s`, 0 errors).
- **Live Browser QA (`/studio`):** **Pass** — zero console errors, zero React runtime errors, zero failed network requests across Concept Map generation (10 nodes / 9 edges), Mermaid Flowchart generation, Mind Map radial layout, Saved Diagrams switching, and node editing + `PUT` save (`200 OK`).

---

## 10. Recent Visual Learning Studio Fixes (Commit `4ae9c44`)

1. **`VisualizationCanvas.jsx`:** Added `useEffect` to sync `currentData` and reset `hasEdits`, `isEditable`, `zoom`, and `saveSuccess` whenever `visualization?.id` or `visualization?.generatedData` changes. (Previously, switching or generating diagrams left the canvas blank or showing stale data and risked overwriting another diagram on save.)
2. **`ReactFlowRenderer.jsx`:** Fixed Mind Map branch angle calculation for even 360° spacing with subtopics grouped around parent branches; decoupled `isEditable` from `initialLayout` so toggling edit mode no longer wipes dragged positions; gated click-to-edit on `isEditable`; preserved node `category`, edge `type`, and `root_node.label` on save.
3. **`MermaidRenderer.jsx`:** Fixed DOM cleanup to remove the generated `uniqueId` / `d${uniqueId}` elements, cleared stale state when `chart` is empty, and switched Mermaid theme (`dark` vs `default`) to match the active UI theme.
4. **`ExportMenu.jsx`:** Added an `image.onerror` handler in `exportPNG` to revoke the blob URL and reset `downloading` on SVG decode failures.

---

## 11. Known Limitations & Next Opportunities

- **Faithfulness (`0.4815`):** Re-evaluate with a stronger LLM judge / generator and tighten prompt grounding instructions.
- **Broad Textbook Recall:** Queries `ch1_pretraining_foundation_model`, `ch2_bpe_tokenization`, and `ch3_multi_head_attention` had Recall@5 of `0.3333` — candidates for `top_k` / reranker-pool tuning.
- **API Status Code:** `POST /api/visualizations/generate` currently returns HTTP `500` instead of `400` when given an invalid `visualizationType`.
- **UI Polish:**
  - React Flow canvas background renders dark even in light mode.
  - Mind Map initial viewport can start slightly zoomed in until clicking **Fit View**.
  - Sidebar label `"Visual Learning ..."` truncates next to the `"6 Types"` badge.
  - Minor form accessibility warnings (inputs missing `id`/`name` or linked `<label>`).
- **Bundle Size:** Mermaid pulls in `elk-JD43GPKC-DOglgm2a.js` (~1.6 MB minified) — consider lazy loading if initial studio load time becomes noticeable.
