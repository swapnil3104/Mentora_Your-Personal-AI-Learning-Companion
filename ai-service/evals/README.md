# Mentora RAG Evaluation & Observability

This directory contains the offline RAG evaluation harness (**retrieval metrics + Ragas with local Ollama**) and instructions for live tracing with **Arize Phoenix**.

## 1. Install optional dependencies

```bash
pip install -r ai-service/requirements-eval.txt
```

To run the local Arize Phoenix UI server:

```bash
pip install arize-phoenix
python -m phoenix.server.main serve
```

Phoenix UI opens at `http://localhost:6006` and accepts OTLP HTTP traces at `http://127.0.0.1:6006/v1/traces`.

## 2. Enable live tracing in `ai-service`

Set in `ai-service/.env`:

```env
PHOENIX_ENABLED=true
PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces
PHOENIX_PROJECT_NAME=mentora-rag
```

Mentora emits OpenInference-compatible spans for:
- `rag.execute` (`CHAIN`) — query, answer, mode, context tokens, citations count, `insufficient_context`, total latency
- `rag.retrieve` (`RETRIEVER`) — retrieved documents with scores/metadata, raw vs deduped vs final counts
- `embedding.generate` (`EMBEDDING`) — model, text length, dimension, attempts
- `llm.ollama.generate` (`LLM`) — model, parameters, prompt/completion token counts, `done_reason`, duration

## 3. Run evaluations

Fast deterministic **retrieval-only** check (no LLM calls):

```bash
cd ai-service
python evals/run_eval.py --retrieval-only
```

Full evaluation (**retrieval metrics + generation + Ragas** using local Ollama):

```bash
cd ai-service
python evals/run_eval.py --judge-model qwen2.5:3b --embedding-model bge-m3
```

Send evaluation traces directly to Arize Phoenix:

```bash
cd ai-service
python evals/run_eval.py --log-phoenix
```

Reports are saved to `ai-service/evals/results/` as timestamped `.json` and `.md` files.

## 4. Customize your dataset

Copy `dataset.sample.json` and add entries with:
- `user_id` (required for ChromaDB student isolation)
- `document_id` (optional single-doc scope)
- `query`
- `ground_truth`
- `expected_chunk_ids` (preferred) or `expected_pages`
- `expect_insufficient_context` (`true` for out-of-scope abstention tests)
