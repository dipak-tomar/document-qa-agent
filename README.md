# Document Q&A Agent

A personal project: a service that ingests PDFs (including scanned ones), answers questions
about them with citations to the source page, and extracts structured data from invoices.
Built with Python, FastAPI, LangGraph, Postgres + pgvector, and a small Strands Agents
component, with an evaluation harness, Docker, CI and (undeployed) AWS Terraform.

All sample documents are synthetic (`scripts/make_samples.py`); every company, product and
number in them is invented.

- **Ingestion**: PDF text layer via pypdfium2; pages without text are rendered and OCR'd with Tesseract.
- **RAG**: page-scoped chunks, local embeddings (fastembed / bge-small) in pgvector, HNSW cosine index.
- **Retrieval**: dense (pgvector), keyword (Postgres full-text, GIN index) or hybrid (reciprocal rank
  fusion), chosen by config or per request; metadata filters (document, type, date range) inside the
  SQL query; a local lexical reranker and an optional LLM reranker; optional LLM query rewriting.
- **Agent**: LangGraph workflow: mandatory retrieval, a bounded tool-calling loop (`search_documents`,
  `read_page`), a schema-validated answer, and a deterministic grounding check on citations.
- **Extraction**: invoice fields into a Pydantic model, by LLM or by regex rules, plus arithmetic checks.
- **Strands Agents**: a separate "document brief" agent (model-driven loop, structured output).
- **Evals**: versioned golden sets (v1: 23 questions; v2: 45 questions over 7 documents), retrieval
  (recall@k, MRR, nDCG, latency per retrieval mode), answer and extraction metrics.
- **Runs without any API key**: an offline mode (extractive answerer) powers tests, CI and a baseline eval.
  An LLM is one env var away: OpenRouter (measured with `openai/gpt-4o-mini`), a local model via
  Ollama, or OpenAI / Anthropic directly.

## Results at a glance

On the project's own golden set (23 questions over 4 short synthetic PDFs), with
`openai/gpt-4o-mini` via OpenRouter the agent answered 20/20 answerable questions, each citing an
expected source page, and declined 3/3 unanswerable ones. A no-LLM extractive baseline with the
same retrieval answered 13/20 and declined 1/3. A full LLM eval run cost US$0.008. The set is
small and too easy for gpt-4o-mini (100% is a ceiling, not proof of perfection); the details and
caveats are in [`eval/RESULTS.md`](eval/RESULTS.md).

**Retrieval** (golden v2: 40 answerable questions over 7 synthetic documents, no LLM involved;
fastembed + pgvector + Postgres full-text, in Docker):

| Retrieval | recall@1 | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| dense | 0.750 | 1.000 | 0.875 | 0.907 |
| keyword | 0.825 | 1.000 | 0.918 | 0.939 |
| hybrid (RRF) | 0.775 | 1.000 | 0.894 | 0.921 |
| dense + lexical rerank | 0.900 | 1.000 | 0.952 | 0.964 |
| hybrid + lexical rerank | 0.875 | 1.000 | 0.938 | 0.953 |

Hybrid search did **not** beat keyword search alone on this set and beat dense by one question
at rank 1; the best ranking came from reranking. The set is small (a 0.025 step in recall@1 is one
question) and recall@5 is saturated. Latencies, per-question ranks, why hybrid lost (RRF ties)
and what was not measured are in [`eval/RETRIEVAL.md`](eval/RETRIEVAL.md).

The design rationale and trade-offs are in [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md).

## Architecture

```
                      ┌──────────────────────── FastAPI (src/docagent/api) ───────────────────────┐
  POST /documents ───►│ ingest: pypdfium2 text ─► (no text? render + Tesseract OCR) ─► chunk/page │
                      │         ─► embed (fastembed | hash | openai) ─► store                     │
  POST /ask ─────────►│ LangGraph agent (src/docagent/agent/graph.py)                             │
                      │   retrieve ─► agent ⇄ tools ─► respond ─► validate ─► answer + citations  │
  POST /search ──────►│ retrieval (src/docagent/retrieval): [rewrite] ─► dense | keyword | hybrid │
                      │   (RRF) + metadata filters ─► [rerank: lexical | llm] ─► top k            │
  POST /documents/{id}│                                                                           │
       /invoice ─────►│ invoice extraction (LLM structured output | regex rules) + checks         │
       /brief ───────►│ Strands agent: get_outline / read_page tools ─► DocumentBrief             │
                      └───────────────────────────────────┬───────────────────────────────────────┘
                                                          │
                     Postgres 16 + pgvector (documents, pages, chunks; HNSW + GIN full-text indexes)
                     or an in-memory store (cosine + BM25) for tests

  LLM provider (DOCAGENT_LLM_PROVIDER): offline (no LLM) | openrouter | ollama (local) | openai | anthropic
```

The Q&A graph:

```
START → retrieve → agent ──(tool calls, within budget)──► tools ──► agent
                     │
                     └──(done)──► respond ──► validate ──(ok)──► END
                                     ▲            │
                                     └──(retry once with feedback)
```

`retrieve` always runs one search (in the request's retrieval mode, with its filters), so a model
that never calls tools still gets evidence. Every
passage the model sees gets a short id (`S1`, `S2`, …); the model cites ids, and the server maps
them to document and page. `validate` drops ids that were never shown and refuses an
"answerable" answer that has no valid citation.

## Repository layout

```
src/docagent/
  config.py            all settings (env vars, prefix DOCAGENT_)
  ingest/              pdf.py (text + OCR), chunking.py, pipeline.py
  embeddings.py        hash | fastembed | openai
  store/               base.py (interface), memory.py, pgvector.py, migrations/ (numbered SQL)
  retrieval/           retriever.py (pipeline), fusion.py (RRF), rerank.py, rewrite.py, text.py
  llm.py               provider factory + OfflineChatModel
  agent/               tools.py, answerers.py, graph.py (LangGraph)
  extraction/          invoice.py (schema, LLM + rule extractors, consistency checks)
  review/brief.py      the Strands Agents part
  service.py           wires everything; used by API, CLI and eval
  api/main.py          FastAPI app
  evaluation/          harness.py (full eval), retrieval.py (retrieval modes compared)
  cli.py               docagent ingest | ask | search | eval | eval-retrieval
eval/golden/v1, v2/    versioned golden sets (see eval/golden/README.md)
eval/reports/          generated reports (JSON + Markdown)
data/samples/          synthetic PDFs (generated)
tests/                 pytest suite (no API key needed)
deploy/aws/            Terraform for ECS Fargate + RDS + ALB (validated, never applied)
docs/                  WALKTHROUGH.md (design decisions and trade-offs)
```

## Setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker (for Postgres, OCR, Ollama).
Tesseract on the host is optional; without it, scanned pages are reported in `warnings` and
the OCR tests are skipped (they run in Docker and CI).

```bash
uv sync                       # install
make test                     # 74 tests; pgvector/OCR ones skip if not available
cp .env.example .env          # optional; defaults work without it
```

## Run

**Quickest (no Docker, no key):** in-memory store, lexical embeddings, extractive answerer.

```bash
uv run docagent ask "How many days of annual leave do full-time employees receive?"
make run    # API on http://localhost:8000 (docs at /docs)
```

**Full stack in Docker** (Postgres + pgvector, fastembed embeddings, Tesseract OCR):

```bash
make up
curl -F "file=@data/samples/invoice_INV-2042_scanned.pdf" localhost:8000/documents
curl -F "file=@data/samples/halden_employee_handbook.pdf" localhost:8000/documents
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How many vacation days can I carry over?"}'
curl -s -X POST localhost:8000/documents/<doc_id>/invoice
# metadata for filters, hybrid search, reranking:
curl -F "file=@data/samples/invoice_INV-2043.pdf" -F doc_type=invoice -F doc_date=2026-06-18 localhost:8000/documents
curl -s localhost:8000/search -H 'content-type: application/json' -d '{"query": "VPN-417",
     "retrieval_mode": "hybrid", "reranker": "lexical", "filters": {"doc_types": ["guide"]}}'
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question": "What is the total due?",
     "retrieval_mode": "hybrid", "filters": {"doc_types": ["invoice"], "date_from": "2026-06-01"}}'
```

**With a local LLM (free, via Ollama in Docker):**

```bash
make up-ollama && make pull-model     # qwen2.5:3b, ~1.9 GB
```

Note: inside Docker on macOS, Ollama runs on CPU only (no Apple GPU access). With this setup each
LLM call took roughly 15-45 s during development, and a full eval with it was not completed.

**With a hosted LLM via OpenRouter** (what the measured LLM results use): put
`OPENROUTER_API_KEY=...` in `.env` (gitignored and excluded from the Docker build context; docker
compose passes it to the container at run time), then

```bash
GIT_COMMIT=$(git rev-parse --short HEAD) DOCAGENT_LLM_PROVIDER=openrouter docker compose up -d --build
```

The default model is `openai/gpt-4o-mini`; override with `DOCAGENT_LLM_MODEL`. OpenRouter speaks the
OpenAI API, so this uses the OpenAI client with `DOCAGENT_OPENROUTER_BASE_URL`
(default `https://openrouter.ai/api/v1`). `scripts/openrouter_usage.py` prints the key's spend so
far (never the key), which is how the costs in `eval/RESULTS.md` were measured.

**OpenAI or Anthropic directly:** `DOCAGENT_LLM_PROVIDER=openai` (or `anthropic`) with
`OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`). Implemented, but not run for this project.

### API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | status, configured providers, document count (no auth) |
| POST | `/documents` | multipart PDF upload; idempotent by SHA-256; optional `doc_type`, `doc_date` form fields (re-upload to change them) |
| GET | `/documents` | list documents (`ocr_pages` shows which pages were OCR'd) |
| POST | `/ask` | `{"question": "...", "doc_ids": [optional]}` → answer, citations, tool calls, warnings |
| POST | `/search` | `{"query": "...", "top_k": 5}` → ranked passages with scores, no answer |

`/ask` and `/search` also accept `retrieval_mode` (`dense`, `keyword`, `hybrid`), `reranker`
(`none`, `lexical`, `llm`), `rewrite_query` (bool) and `filters` (`doc_ids`, `doc_types`,
`date_from`, `date_to`); anything left out uses the configuration. Asking for an LLM step without
an LLM provider returns 400.
| POST | `/documents/{id}/invoice` | structured invoice fields + consistency warnings |
| POST | `/documents/{id}/brief` | Strands agent brief (needs an LLM provider; 503 in offline mode) |

If `DOCAGENT_API_KEY` is set, every endpoint except `/health` requires `X-API-Key`.

## Test and evaluate

```bash
make lint
make test
DOCAGENT_TEST_DATABASE_URL=postgresql://docagent:docagent@localhost:5433/docagent_test make test   # + pgvector tests
make test-docker                              # whole suite in the image: Tesseract + pgvector (after make up)
make eval                                     # offline baseline on the host
make eval-docker                              # inside the container: fastembed + pgvector + OCR
DOCAGENT_LLM_PROVIDER=ollama make eval-docker # with the local LLM (slow on CPU)
make eval-retrieval                           # retrieval modes compared on golden v2 (host)
make eval-retrieval-docker                    # same with fastembed + pgvector + Postgres full-text
```

Reports are written to `eval/reports/<golden>__<llm>__<embedding>.{json,md}` (with a suffix for a
non-default retrieval mode or reranker) and `eval/reports/retrieval__<golden>__<embedding>__<store>.{json,md}`.
The test suite needs no LLM: the tool-calling paths are driven by scripted fake models
(`tests/fakes.py`), for both LangGraph and Strands.

CI (`.github/workflows/ci.yml`) runs lint, the full test suite against a pgvector service
container with Tesseract installed, the offline eval and the offline retrieval eval (uploaded as
an artifact), and a Docker build + health-check smoke test, on every push to `main` and on pull
requests. It has not run on GitHub yet.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `DOCAGENT_LLM_PROVIDER` | `offline` | `offline`, `openrouter`, `ollama`, `openai`, `anthropic` |
| `DOCAGENT_LLM_MODEL` | provider default | `openai/gpt-4o-mini` (openrouter), `qwen2.5:3b`, `gpt-4o-mini`, `claude-haiku-5-5` |
| `OPENROUTER_API_KEY` | unset | needed for `openrouter`; read from env or `.env` |
| `DOCAGENT_OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | |
| `DOCAGENT_EMBEDDING_PROVIDER` | `hash` | `hash`, `fastembed`, `openai` (compose uses `fastembed`) |
| `DOCAGENT_STORE` | `memory` | `memory`, `pgvector` (compose uses `pgvector`) |
| `DOCAGENT_DATABASE_URL` | local compose DB | |
| `DOCAGENT_TOP_K` | `5` | chunks per search |
| `DOCAGENT_RETRIEVAL_MODE` | `dense` | `dense`, `keyword`, `hybrid`; per request: `retrieval_mode` |
| `DOCAGENT_RERANKER` | `none` | `none`, `lexical`, `llm` (needs an LLM provider; one extra call per search) |
| `DOCAGENT_QUERY_REWRITE` | `false` | rewrite the question with the LLM before the first search |
| `DOCAGENT_CANDIDATE_K` / `_RRF_K` | `20` / `60` | candidates per retriever before fusion/reranking; RRF constant |
| `DOCAGENT_MAX_AGENT_STEPS` | `3` | tool-calling rounds after the initial retrieval |
| `DOCAGENT_OCR_ENABLED` / `_DPI` / `_MAX_PAGES` | `true` / `200` / `30` | |
| `DOCAGENT_API_KEY` | unset | enables `X-API-Key` auth |

Changing the embedding model requires re-ingesting: the store records which embedder built it
and refuses to mix vectors (`make db-reset`). Schema changes are numbered SQL migrations
(`src/docagent/store/migrations/`) applied at start-up; a database created by an earlier version
is upgraded in place (the full-text column is filled for existing chunks).

The defaults (dense, no reranker) keep the published v1 results reproducible. On golden v2,
adding the lexical reranker gave the best ranking (MRR 0.952 against 0.875 for the default); it is
not made the default on that evidence alone, because the set is small and was written by the same
person as the reranker (see `eval/RETRIEVAL.md`).

## Deployment

`deploy/aws/` contains Terraform for ECS Fargate + ALB (HTTPS) + RDS PostgreSQL + Secrets
Manager + ECR. It passes `terraform validate` but has **not** been applied. See
[`deploy/aws/README.md`](deploy/aws/README.md).

## What was verified, and what was not

Verified locally on 2026-12-16 and 2026-12-17 (macOS, Docker Desktop):
- `ruff` clean; 74 tests: on the host 70 pass with 4 skipped without a test database, 73 pass with
  1 skipped (no Tesseract) against the compose Postgres; all 74 pass inside the API container
  (`make test-docker`, pgvector + Tesseract).
- Hybrid retrieval, filters and reranking: the retrieval eval in `eval/RETRIEVAL.md` (fastembed +
  pgvector in Docker, and hash + in-memory); `/search` and the start-up migration of the existing
  local database (11 chunks, created before this change) exercised over HTTP. With default
  settings the offline v1 evals (B and C in `eval/RESULTS.md`) reproduce exactly.
- The Docker stack starts; upload (including OCR of the scanned invoice), `/ask`, `/invoice` and
  `/brief` were exercised over HTTP.
- Three eval configurations, recorded in `eval/reports/` and summarised in `eval/RESULTS.md`,
  including `openai/gpt-4o-mini` via OpenRouter (total OpenRouter spend for the project: about
  US$0.018, measured).
- The Strands brief endpoint with gpt-4o-mini on two documents (checked by hand).
- `actionlint` passes on the CI workflow; `terraform validate` passes.

Not verified:
- OpenAI and Anthropic providers called directly (no keys used). A full eval with the local
  Ollama model (started, then stopped as too slow on CPU in Docker).
- The LLM reranker and LLM query rewriting against a real model (tested only with scripted fake
  models; no API calls were made for the retrieval work). An LLM answer eval on golden v2.
- The GitHub Actions workflow on GitHub itself, and the AWS deployment.
- Anything at scale: the golden sets are 23 and 45 questions over 4 and 7 short synthetic documents.

## License

No license has been chosen yet, so all rights are reserved by default.
