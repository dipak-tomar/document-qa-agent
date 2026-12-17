# Walkthrough: design and trade-offs

This document explains every component, why it was built that way, what it costs, and where
it stops working. Measured numbers live in [`eval/RESULTS.md`](../eval/RESULTS.md); this file
refers to them but does not repeat or extrapolate them.

## 1. What happens on a request

**Upload** (`POST /documents` → `service.ingest` → `ingest/pipeline.py`)
1. Hash the bytes (SHA-256). Same bytes already stored → return the existing document.
2. For each page, read the PDF text layer with pypdfium2. If a page has fewer than 25
   characters, treat it as scanned: render it to a bitmap and run Tesseract on it.
3. Split each page's text into chunks of at most ~700 characters on sentence boundaries,
   with ~120 characters of overlap. Chunks never cross pages.
4. Embed the chunks and write document, pages and chunks to the store in one transaction.

**Question** (`POST /ask` → `service.ask` → `agent/graph.py`)
1. `retrieve`: search with the user's question (top 5), in the configured or requested retrieval
   mode (dense, keyword or hybrid) with the request's metadata filters, optionally reranked and
   optionally with an LLM-rewritten query as well (section 2.13). The result is written into the
   message history as if the model had called `search_documents` itself.
2. `agent`: the chat model, with two tools bound, either stops or asks for more evidence
   (`search_documents` with other wording, or `read_page`). At most 3 rounds.
3. `tools`: validates the arguments against Pydantic schemas, runs the tool, and registers
   every passage as evidence with a short id (`S1`, `S2`, …).
4. `respond`: the model returns an `AnswerDraft` (`answerable`, `answer`, `source_ids`) via
   structured output.
5. `validate`: drops `source_ids` that do not exist; an answerable draft with no valid
   source is sent back once with feedback, and refused if it fails again.
6. The service turns source ids into citations (document, filename, page, quote).

## 2. Components

### 2.1 PDF ingestion and OCR (`ingest/pdf.py`)

**Choice:** pypdfium2 for text and rendering, Tesseract (via pytesseract) for OCR.

**Why:** pypdfium2 wraps PDFium (Chrome's PDF engine), is Apache/BSD licensed, and does both
text extraction and page rendering, so one dependency covers the text path and the OCR path.
PyMuPDF is faster and richer but AGPL-licensed, which matters if the code is ever reused
commercially. Tesseract is free, offline and standard.

**Scanned-page detection** is a heuristic: "fewer than `ocr_min_chars` characters in the text
layer". It is per page, so a mixed PDF (some pages scanned) works.

**Trade-offs and limits**
- Tesseract is weak on tables and degraded scans. In our own simulated scan it read
  "Postgres" as "Posigres", read one quantity as 4 instead of 1, and broke the table
  layout, so the rule-based extractor found no line items on the scanned invoice
  (see the extraction results). Cloud OCR (AWS Textract) or a vision-language model would
  handle layout far better, at a cost per page.
- Pages that have a text layer that is garbage (bad encoding) are not detected.
- Hostile PDFs: OCR rendering is capped at 25 megapixels per page, OCR at 30 pages per
  document, Tesseract at 60 s per page, uploads at 20 MB.

### 2.2 Chunking (`ingest/chunking.py`)

**Choice:** sentence packing into ~700 characters, ~120 characters overlap, page-scoped.

**Why page-scoped:** each chunk belongs to exactly one page, so citations can always name a
page. The cost is that a sentence split across a page break is split across two chunks.

**Why characters, not tokens:** no tokenizer dependency, and at this size the difference does
not matter. With longer documents you would size chunks in tokens of the embedding model.

**Limits:** tables are flattened into a sentence stream; there is no structure-aware chunking
(headings, sections). The sample documents are short, so most pages are a single chunk,
which makes this eval a weak test of chunking choices.

### 2.3 Embeddings (`embeddings.py`)

Three implementations behind one `Embedder` protocol:

| | What | Why it exists |
|---|---|---|
| `hash` | feature-hashed word unigrams + bigrams, 1024 dims | no model, no network, deterministic: tests and CI. It is really keyword search in vector form. |
| `fastembed` | BAAI/bge-small-en-v1.5 (384 dims) on ONNX Runtime | free, local, CPU-only, small (~70 MB), good quality for its size. The Docker image bakes it in. |
| `openai` | text-embedding-3-small | hosted option; not run in this project. |

(Embeddings stay local even when the LLM is hosted: OpenRouter is used for chat models only.)

The eval runs both `hash` and `fastembed` so the difference between lexical and semantic
retrieval is measured, not assumed. Measured: hit@1 0.65 → 0.80 and hit@5 0.85 → 1.00. I expected
the gain to come from the paraphrased questions; on this set it did not (4/6 → 5/6 paraphrased,
8/12 → 10/12 lexical), and six paraphrased questions are too few to conclude anything.

### 2.4 Vector store (`store/`)

**Choice:** Postgres 16 + pgvector, behind a `DocumentStore` protocol with an in-memory
implementation for tests.

**Why pgvector:** documents, pages and vectors sit in one transactional database: an ingest
fully happens or not at all, deletes cascade, metadata filters are SQL (`doc_id = ANY(...)`),
and it runs the same locally (Docker) and on AWS (RDS supports the extension). A dedicated
vector DB (Pinecone, Qdrant) makes sense when vectors are in the hundreds of millions or you
want managed ANN tuning; here it would be a second system to keep in sync.

**Details worth knowing**
- HNSW index with cosine distance (`<=>`). At this size a sequential scan is as fast; the
  index is there because it is what you would run with real volumes.
- The table's vector dimension is fixed, and vectors from different models are not
  comparable, so `store_meta` records which embedder built the table and the service refuses
  to start with a different one (`EmbeddingMismatchError`).
- Document ids are content-addressed (first 16 hex chars of the SHA-256), so re-uploads are
  idempotent and ids are stable across environments.
- Keyword search lives in the same database: a generated `tsvector` column with a GIN index
  (section 2.13). Schema changes are numbered SQL files in `store/migrations/`, applied at start-up
  under an advisory lock, with the applied version in `store_meta`. A database created before
  migrations existed is upgraded in place; Postgres fills the generated column for existing rows.

### 2.5 The agent graph (`agent/graph.py`, `agent/tools.py`)

**Why LangGraph:** the Q&A path needs control more than autonomy: a mandatory retrieval step,
a loop with a hard budget, and a validation step that is code rather than a prompt. A state
graph makes each step a plain function that can be unit-tested, and the routing explicit.

**Why not `create_react_agent` / prebuilt `ToolNode`:** the custom `tools` node does three
things the prebuilt one does not: validates arguments against our Pydantic schemas and returns
errors to the model instead of raising, registers evidence ids, and keeps a readable tool log.
It is about 15 lines.

**Why a mandatory first retrieval:** small models often skip tool calls. Seeding the
conversation with one search means every run has evidence, and the agent step only adds value
on top (reworded search, full-page read).

**Citations the model cannot fake:** the model never writes a page number. It cites `S`-ids
that the server assigned to passages it actually showed the model; `validate` drops any other
id. A wrong citation is still possible (citing a real but irrelevant passage); an invented
page is not.

**Tool names:** tools are bound from explicit OpenAI-format specs (`tool_specs()`), not by
passing the Pydantic classes. Passing the classes names the tools after the classes
(`SearchDocumentsArgs`), which silently broke every real tool call: the model called
`SearchDocumentsArgs`, the dispatcher only knew `search_documents`, and returned "unknown tool".
The unit tests passed because my scripted fake model used the names I intended. The first eval
run against a real model showed it in the tool log. There is now a regression test.

**Offline mode:** `OfflineChatModel` never calls tools, and the answer comes from
`ExtractiveAnswerer` (the evidence sentence with the highest word overlap with the question,
or a refusal below a threshold). It is a real baseline that the eval measures, and it lets the
whole API, graph and eval run in CI without a key.

**Limits:** no conversation memory (each question is independent); no streaming; the agent's
step budget is the same for every question; the extractive baseline cannot combine facts from
two sentences.

### 2.6 Schema-validated outputs (`agent/answerers.py`, `extraction/invoice.py`)

Every model output that the code depends on is a Pydantic model:
- Tool arguments: `SearchDocumentsArgs`, `ReadPageArgs` (validated before execution).
- Answers: `AnswerDraft`, requested with LangChain's `with_structured_output`, which uses the
  provider's native mechanism (JSON-schema constrained decoding on Ollama, tool calling or JSON
  schema on hosted APIs).
- Extraction: `Invoice` with `Decimal` amounts and `date` fields.
- Strands: `DocumentBrief` via Strands' `structured_output_model`.

**A lesson from measuring:** `source_ids` was first declared with a default of `[]`. With the
local 3B model, the model simply omitted the optional field, every answer had no citation, and
the validate step refused them all. Making the field required (no default) fixed it, because
constrained decoding then forces the model to produce it. Rule: if you need a field, make it
required in the schema, not just in the prompt.

**Retry policy:** one retry. A schema-validation error is fed back to the model (it is about the
model's own output). Provider errors are logged server-side and only the exception type is
reported to the client, never the message (it can contain request details).

### 2.7 Structured extraction (`extraction/invoice.py`)

Two extractors produce the same `Invoice` schema:
- `LLMInvoiceExtractor`: structured output over the whole document text. Handles any layout.
- `RuleInvoiceExtractor`: regular expressions for labelled fields and table rows.
  Deterministic and free, but tied to one layout.

`consistency_warnings` checks the arithmetic (line items vs subtotal, subtotal + tax vs total).
It caught a real bug during development: the first `Total` regex also matched the
"Sub**total**" line, so the total came out equal to the subtotal. The warning
"subtotal + tax != total" made that visible immediately; the fix was a word boundary (`\bTotal`).
That is the general point: validate extracted data against invariants you know, instead of
trusting any extractor (LLM or regex).

### 2.8 The Strands Agents part (`review/brief.py`)

**What:** `POST /documents/{id}/brief` runs a Strands agent with two tools scoped to one
document (`get_outline`, `read_page`) and returns a `DocumentBrief` (title, summary, key facts
with page numbers, open questions).

**Why Strands for this part:** the brief is an open-ended "read what you need, then summarise"
task where letting the model drive the loop is fine. Strands is built around that model-driven
loop (agent = model + tools + prompt) with very little code, and it has first-class Amazon
Bedrock support, which fits the AWS deployment story.

**Why not CrewAI:** CrewAI's value is coordinating several role-based agents with tasks and
delegation. One agent with two tools does not need that, and CrewAI brings a much larger
dependency tree into the same environment as LangChain/LangGraph.

**Why it is separate:** it only depends on the `DocumentStore` interface, not on the LangGraph
code, so the two frameworks do not leak into each other.

**Safety rails:** the tools are closures over one document id (the agent cannot read other
documents); a `BeforeModelCallEvent` hook cancels the run after 12 model calls; key facts that
cite a page beyond the document's length are dropped. In offline mode the endpoint returns 503
because there is no model to drive the loop.

### 2.9 API (`api/main.py`)

- FastAPI with Pydantic request/response models, so the OpenAPI docs at `/docs` are accurate.
- `/ask` is a plain `def` endpoint: FastAPI runs it in a threadpool, so the blocking LLM call
  does not block the event loop. Upload uses `run_in_threadpool` for OCR and embedding.
- Uploads: size limit, `%PDF` magic-byte check (415 otherwise), 422 for unreadable PDFs.
- Optional shared-secret auth (`DOCAGENT_API_KEY` → `X-API-Key`, compared in constant time;
  an empty value disables auth instead of becoming an empty password). It authenticates callers
  but has no notion of tenants: every key holder sees every document.
- The service object is created once per process in the lifespan handler; tests swap in an
  in-memory one.

### 2.10 Evaluation (`evaluation/harness.py`, `eval/golden/`)

**Golden set v1:** 23 hand-written questions over the 4 synthetic PDFs (20 answerable, 3
unanswerable), with expected document/pages and `must_include` key facts; plus expected fields
for 2 invoices. 6 questions are deliberately paraphrased (different words than the document),
one needs OCR, two hit a table. Versions are immutable once reported against.

**Metrics** (all deterministic string/set logic):
- Retrieval: hit@1, hit@5, MRR on the user's question, before any agent step.
- Answers: accuracy (answered and contains every key fact), fact recall, citation accuracy
  (cites an expected page), refusal accuracy on unanswerable questions, latency p50/p95.
- Extraction: exact field accuracy.

**Golden v2 and the retrieval eval:** v2 keeps v1's questions and adds 22 over three new
documents chosen to stress retrieval: identifiers (`VPN-417`, `KF-1187`, `INV-2043`), paraphrases,
two questions whose answer spans two pages, and three that are ambiguous without a metadata filter
("What is the total due?" for invoices dated June 2026). `docagent eval-retrieval` runs only the
retrieval step for each configuration and reports recall@1/3/5, MRR, nDCG@5 and latency.
Relevance is page-level (several chunks of one page count once), because the golden set labels
pages, not chunks. Latency is the median of 5 interleaved runs per question, so background load
affects every configuration alike. Results: [`eval/RETRIEVAL.md`](../eval/RETRIEVAL.md).

**Why no LLM-as-judge:** it adds cost, variance and its own bias, and for factual questions
with known key facts a string check is more trustworthy. The cost is strictness: "one hour" does
not match the key fact "1 hour", so some correct answers can score as wrong. The per-question
table in each report shows the actual answers so this can be checked by eye.

**Honest limits:** 23 questions is enough to catch regressions and compare configurations, not
to estimate real-world accuracy; the confidence interval on a 20-question accuracy is wide.
The documents and questions were written by the same person who built the system, which biases
results upwards. Latency numbers come from a laptop.

### 2.11 Tests (`tests/`)

- No test needs an LLM or network. Tool-calling paths are driven by scripted fakes:
  `ScriptedChatModel` (LangChain) replays `AIMessage`s with tool calls; `ScriptedStrandsModel`
  replays Strands stream events, including the structured-output tool call.
- What is tested: OCR (when Tesseract is present), chunk sizes/overlap, idempotent ingest,
  store behaviour (the same assertions against memory and pgvector), the agent loop budget,
  invalid tool arguments, unknown-citation retry/refusal, provider errors not leaking, API
  status codes and auth, the Strands loop cap, and that the eval runs end to end.
- Retrieval: RRF arithmetic and tie-breaking, keyword search on identifiers, metadata filters in
  every mode (same assertions against the memory store and Postgres), the migration of a database
  created with the old schema, SQL-injection-shaped keyword queries, both rerankers and the query
  rewriter (LLM ones through LangChain's real structured-output path with scripted fake models,
  including bad model output), recall/MRR/nDCG against hand-computed values, and the API options.
- `pytest -m postgres` and `-m ocr` mark the tests that need external pieces; they skip cleanly
  without them, and CI provides both.

### 2.12 Docker, CI, AWS

- **Dockerfile:** python:3.11-slim + Tesseract, dependencies installed with `uv sync --frozen`
  in their own layer, the embedding model downloaded at build time (no network needed at
  start), non-root user, health check. Trade-off: the image is large (about 2.5 GB on disk)
  because of ONNX Runtime, the two agent frameworks and their dependencies.
- **docker-compose:** Postgres+pgvector, the API, and Ollama behind a profile. Ports bound to
  127.0.0.1.
- **CI:** lint, tests with a pgvector service container and Tesseract, offline eval uploaded as
  an artifact, Docker build + health-check smoke test. Not yet run on GitHub.
- **AWS (not deployed):** ECS Fargate behind an HTTPS ALB, RDS PostgreSQL, Secrets Manager
  injected as env vars, ECR, CloudWatch logs. See `deploy/aws/README.md` for the deliberate
  simplifications.

### 2.13 Hybrid retrieval, filters, reranking, query rewriting (`retrieval/`)

**Pipeline** (`retrieval/retriever.py`), used by the agent, `POST /search` and the eval:

```
[rewrite query] -> dense | keyword | both -> [RRF fusion] -> [rerank] -> top k
```

With mode `dense` and nothing else enabled, this is exactly the original single vector search, so
the earlier results stay reproducible. Mode, reranker and rewriting are settings
(`DOCAGENT_RETRIEVAL_MODE`, `DOCAGENT_RERANKER`, `DOCAGENT_QUERY_REWRITE`) and can be overridden per
request.

**Keyword search: Postgres full-text.** `chunks.tsv` is a generated column
(`to_tsvector('english', text)`) with a GIN index. The query is turned into lexemes by the same
parser and stemmer (`to_tsvector` on the query), and those lexemes are ORed: `plainto_tsquery` and
`websearch_to_tsquery` AND every term, and a natural-language question almost never has every one
of its words in the passage that answers it. The lexemes are cast to `tsquery` without being parsed
again (quoted and escaped in SQL), so user text never becomes query syntax. Ranking is `ts_rank`
with length normalisation. Postgres' parser splits `VPN-417` into `vpn` and `-417`, the same way for
the document and the query, so identifiers still match. Why not BM25 in Postgres: it is not built
in (extensions such as ParadeDB's add it); `ts_rank` is simpler and good enough at this size. The
in-memory store uses BM25 over a small tokenizer (`retrieval/text.py`), so the two stores agree on
behaviour (which chunks match, filters) but not on exact scores.

**Fusion: reciprocal rank fusion** (`retrieval/fusion.py`), `score = sum(1 / (60 + rank))`. It
uses ranks only, so cosine similarities and `ts_rank` values, which live on different scales,
need no calibration, and it has one parameter. A known weakness showed up in the eval: with two
retrievers, "1st in dense, 2nd in keyword" and "2nd in dense, 1st in keyword" get exactly the same
score, and the tie-break (best single rank, then chunk id) cannot tell which retriever to trust.
Four v2 questions ended in such a tie at the top, and all four lost their rank-1 hit that way.

**Metadata filters** (`models.SearchFilters`: document ids, document types, date range) are WHERE
clauses in the same SQL statement as the vector or full-text search, with bound parameters. Filtering
afterwards would return fewer than k results, or none, when the filter is selective. For the HNSW
index, pgvector >= 0.8 is told to keep scanning until enough rows pass the filter
(`hnsw.iterative_scan`). The metadata (`doc_type`, `doc_date`) is supplied at upload, as a document
management system would; it is not extracted from the PDF. The agent's `read_page` tool obeys the
same filter, so the agent cannot read around it.

**Rerankers** (`retrieval/rerank.py`), behind a one-method interface:
- `lexical` (local, deterministic): IDF-weighted coverage of the query's terms (IDF over the
  candidates, so a word every candidate contains counts for nothing), plus matched word pairs, plus
  a small prior for the retriever's order. Chosen over a small cross-encoder because it needs no
  model download, adds nothing to the image and runs in about a millisecond for 20 candidates; the
  cost is that it only sees shared words. The weights were set once by hand, not tuned on the
  golden set.
- `llm` (off by default): the configured chat model returns passage ids in order (structured
  output). Ids it leaves out keep their retrieval order after the ranked ones, invented ids are
  ignored, and on any failure the retrieval order is kept, so a bad model response cannot lose
  recall or fail the request.

**Query rewriting** (`retrieval/rewrite.py`, off by default): the chat model rewrites the question
into document wording once, before the first search. The retriever then searches with both the
original and the rewritten query and fuses the results, so a poor rewrite adds noise but cannot
remove what the original query found. The agent's own later searches are not rewritten (the model
already wrote them).

**What was measured** (`eval/RETRIEVAL.md`): on golden v2 with fastembed and Postgres, MRR was 0.875
dense, 0.918 keyword, 0.894 hybrid, 0.952 dense + lexical rerank, 0.938 hybrid + lexical rerank.
Hybrid helped dense on table rows and lexical questions, not on identifiers (the RRF ties above),
and lost to keyword search alone; the reranker helped most. With the extractive answerer, none of this changed answer accuracy (all relevant pages
were already in the top 5). These are 40 questions written by the person who wrote the code.

## 3. Known limitations (summary)

- Small synthetic corpus; results say little about real documents.
- OCR quality is the weakest link for scanned documents, especially tables.
- Hybrid search did not beat keyword search alone on golden v2, and the reranker is lexical: it
  cannot recognise paraphrases. A cross-encoder reranker and weighted RRF are untested next steps.
- The LLM reranker and query rewriting have only been tested with fake models.
- No multi-tenancy, rate limiting, or background ingestion queue.
- Only one hosted model was measured (`openai/gpt-4o-mini` via OpenRouter). The direct OpenAI and
  Anthropic providers are implemented but were not run. The local Ollama path works but a full
  eval with it was not completed (CPU inference in Docker is slow).
- The golden set is too easy for gpt-4o-mini (100% on every metric), so it cannot rank stronger
  configurations.
