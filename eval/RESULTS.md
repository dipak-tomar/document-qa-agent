# Evaluation results

Only numbers that were actually measured are listed here. Each row links to the full report
(per-question answers, citations and tool calls). Golden set: `eval/golden/v1` (23 questions:
20 answerable, 3 unanswerable; 2 invoices with 8 checked fields each). All runs: code at commit
`1711832` (recorded as `e8ed4ee` in the generated reports, the same code before the history was
rewritten for publishing), 2026-12-16, inside the project's Docker image on a MacBook (Apple M1 Pro, Docker
Desktop), Postgres+pgvector or in-memory store as noted, Tesseract OCR available, top_k = 5.

## Summary

| Configuration | LLM cost of the run | Retrieval hit@1 / hit@5 / MRR | Answer accuracy | Fact recall | Citation accuracy | Refusal accuracy (3) | Invoice fields | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| **A.** LLM `openai/gpt-4o-mini` via OpenRouter + fastembed bge-small + pgvector ([report](reports/v1__openrouter-openai-gpt-4o-mini__fastembed-BAAI-bge-small-en-v1.5.md)) | US$0.0080 | 0.80 / 1.00 / 0.883 | 1.00 (20/20) | 1.00 | 1.00 | 1.00 (3/3) | 1.00 (16/16, LLM) | 2.43 s / 6.16 s |
| **B.** No LLM (extractive baseline) + fastembed bge-small + pgvector ([report](reports/v1__offline--__fastembed-BAAI-bge-small-en-v1.5.md)) | none | 0.80 / 1.00 / 0.883 | 0.65 (13/20) | 0.675 | 0.70 | 0.33 (1/3) | 0.94 (15/16, regex) | 0.03 s / 0.06 s |
| **C.** No LLM (extractive baseline) + hash (lexical) embeddings + in-memory ([report](reports/v1__offline--__hash-1024.md)) | none | 0.65 / 0.85 / 0.714 | 0.60 (12/20) | 0.625 | 0.65 | 0.33 (1/3) | 0.94 (15/16, regex) | 0.004 s / 0.006 s |

Retrieval metrics are computed on the user's question before any agent step, so A and B share
them (same embeddings, same store). "Answer accuracy" = answered and contains every key fact.

### Cost of all OpenRouter usage in this project

Measured as the change in the key's total usage reported by OpenRouter's `GET /api/v1/key`
(`scripts/openrouter_usage.py`), read before and 20-60 s after each step:

| Step | Cost (USD) |
|---|---|
| One smoke-test `/ask` + eval run 1 (superseded, see below) | 0.0081 |
| Eval run 2 (configuration A above) | 0.0080 |
| Strands brief, 2 documents | 0.0015 |
| **Total** | **0.0176** |

Model: `openai/gpt-4o-mini` through OpenRouter (listed at US$0.15 per million input tokens and
US$0.60 per million output tokens at the time of the run). Budget for the project: US$1.

Configurations B and C were re-run on 2026-12-17 with the hybrid-retrieval code (commit
`b89c009`) at its default settings (dense retrieval, no reranker): every summary metric and every
per-question retrieval rank and answer was identical to the reports above.

**Retrieval modes** (dense, keyword, hybrid, reranked) are compared on golden v2 in
[`RETRIEVAL.md`](RETRIEVAL.md), without an LLM.

## What the numbers say (and do not say)

- **The golden set is too easy for gpt-4o-mini.** Configuration A scored 100% on everything. That
  is a ceiling effect, not evidence that the system is perfect: 23 questions over 4 short synthetic
  documents written by the same person who built the system. The set cannot distinguish between
  stronger configurations. A v2 needs harder questions (multi-hop, comparisons across documents,
  longer and real documents).
- **The LLM matters most for answering, not retrieval.** With identical retrieval (A vs B), the
  extractive baseline answered 13/20 vs 20/20. The baseline fails when the answer needs two
  sentences (hb-02), when the question shares few words with the answer sentence (hb-09
  "minimum password length" vs "at least 14 characters long"), and it refused only 1 of 3
  unanswerable questions, because a sentence with some overlapping words passes its threshold.
- **Semantic embeddings improved retrieval** (C → B): hit@1 0.65 → 0.80, hit@5 0.85 → 1.00. On this
  set the gain was *not* concentrated on the paraphrased questions (hit@1 paraphrased 4/6 → 5/6;
  lexical 8/12 → 10/12). With only 6 paraphrased questions this says little either way.
- **OCR:** the scanned invoice question (inv-02) was answered correctly in all three runs. The
  regex extractor still missed the scanned invoice's line items (Tesseract broke the table layout);
  the LLM extractor got all 8 fields from the same OCR text, including the line-item count.
- **Agent tool use (run A):** in 4 of 23 questions the model asked for more evidence after the
  initial retrieval: one `read_page` (hb-10) and two or three reworded searches on each of the 3
  unanswerable questions before correctly declining.
- **Latency** in A is dominated by the hosted LLM calls (two per question: agent step + answer).
  These are single-laptop numbers over a home connection, not a benchmark.

## Strands brief (not scored by the harness)

`POST /documents/{id}/brief` with `openai/gpt-4o-mini` via OpenRouter, on the spec sheet (14.0 s,
11 key facts) and the handbook (11.0 s, 6 key facts). Outputs are in `reports/briefs/`. Checked by
hand against the documents: every key fact is stated in the document and carries the correct page
number. Two samples, so this is a functional check, not a quality measurement.

## Runs that produced no reportable numbers

- **Eval run 1 with gpt-4o-mini** (kept in `reports/superseded/`): its scores were identical to run 2,
  but it exposed a bug: the tools were bound under their Pydantic class names
  (`SearchDocumentsArgs`), so every extra tool call the model made returned "unknown tool". The
  unit tests passed because the scripted fake model used the intended names. Fixed in `1711832`
  with a regression test; run 2 is the valid one.
- **Local Ollama (`qwen2.5:3b`, CPU inside Docker):** a full eval was started and stopped before it
  finished (too slow on CPU), so no scores are reported for it. What it did show during
  development: generation ran at roughly 2-7 tokens/s on CPU in Docker (roughly 15-45 s per LLM call),
  and the model omitted the optional `source_ids` field until it was made required in the schema
  (see WALKTHROUGH 2.6).
- **OpenAI and Anthropic providers** directly: not run (no keys used).

## Reproduce

```bash
make up                                                     # B (needs Docker)
make eval-docker
docker compose run --rm --no-deps -e DOCAGENT_STORE=memory -e DOCAGENT_EMBEDDING_PROVIDER=hash \
  -v "$PWD/eval/reports:/app/eval/reports" api docagent eval   # C
# A: put OPENROUTER_API_KEY in .env (never commit it), then
DOCAGENT_LLM_PROVIDER=openrouter make eval-docker
```
