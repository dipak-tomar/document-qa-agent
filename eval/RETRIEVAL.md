# Retrieval results: dense vs keyword vs hybrid vs reranked

Only measured numbers are listed here; each table links to the generated report (per-question
ranks included). How each metric is computed is in the docstring of
[`src/docagent/evaluation/retrieval.py`](../src/docagent/evaluation/retrieval.py). No LLM was
used for any number on this page.

**Setup.** Golden set [`v2`](golden/README.md): 40 answerable questions over 7 synthetic
documents (19 pages). Each configuration retrieves the top 10 chunks for every question, with
the question's metadata filter if it has one (3 questions). Hybrid and reranked configurations
take 20 candidates per retriever; RRF uses k = 60. Code at commit `b89c009`, run on 2026-12-17
inside the project's Docker image on a MacBook (Apple M1 Pro, Docker Desktop, 10 CPUs given to
Docker).

Configurations:
- **dense**: pgvector cosine search on fastembed `BAAI/bge-small-en-v1.5` embeddings
- **keyword**: Postgres full-text search (`ts_rank` over a GIN-indexed `tsvector`, query = OR of its lexemes)
- **hybrid**: dense and keyword fused with reciprocal rank fusion
- **+rerank**: the local lexical reranker (`src/docagent/retrieval/rerank.py`) over the candidates

## Main result: fastembed + pgvector + Postgres full-text

[Report](reports/retrieval__v2__fastembed-BAAI-bge-small-en-v1.5__pgvector.md)

| Configuration | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 | latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| dense | 0.750 | 1.000 | 1.000 | 0.875 | 0.907 | 49.1 / 78.9 |
| keyword | 0.825 | 0.975 | 1.000 | 0.918 | 0.939 | 15.4 / 18.0 |
| hybrid | 0.775 | 0.975 | 1.000 | 0.894 | 0.921 | 62.0 / 94.0 |
| dense + rerank | **0.900** | 0.975 | 1.000 | **0.952** | **0.964** | 47.3 / 75.0 |
| hybrid + rerank | 0.875 | 0.950 | 1.000 | 0.938 | 0.953 | 62.6 / 90.6 |

MRR by question type (from the same report):

| tag | n | dense | keyword | hybrid | dense + rerank | hybrid + rerank |
|---|---|---|---|---|---|---|
| identifier (`VPN-417`, `INV-2043`, ...) | 6 | 0.750 | 1.000 | 0.750 | 1.000 | 1.000 |
| paraphrase | 13 | 0.872 | 0.785 | 0.865 | 0.853 | 0.846 |
| lexical | 14 | 0.917 | 0.964 | 0.964 | 1.000 | 0.964 |
| table | 2 | 0.333 | 1.000 | 0.500 | 1.000 | 1.000 |
| filtered | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi-page | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Secondary: hash embeddings + in-memory store (BM25)

The configuration that runs without Docker or a model (tests, CI). Same image, same date and
commit. [Report](reports/retrieval__v2__hash-1024__memory.md)

| Configuration | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 | latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| dense (hash) | 0.562 | 0.700 | 0.775 | 0.658 | 0.680 | 0.24 / 0.36 |
| keyword (BM25) | 0.850 | 0.925 | 0.975 | 0.917 | 0.928 | 0.06 / 0.10 |
| hybrid | 0.750 | 0.900 | 1.000 | 0.857 | 0.893 | 0.30 / 0.43 |
| dense + rerank | 0.825 | 0.950 | 1.000 | 0.899 | 0.924 | 1.42 / 1.58 |
| hybrid + rerank | 0.850 | 0.950 | 1.000 | 0.915 | 0.936 | 1.55 / 1.77 |

## What the numbers say (and do not say)

- **Hybrid did not beat keyword search alone on this set**, and beat dense only slightly (MRR
  0.894 vs 0.875 with fastembed; recall@1 0.775 vs 0.750, which is one question). With hash
  embeddings, hybrid was worse than BM25 alone (MRR 0.857 vs 0.917), because the hash "dense"
  retriever is itself a weak lexical retriever and fusion pulls in its mistakes.
- **Why hybrid loses ties.** With two retrievers, a chunk ranked 1st by dense and 2nd by keyword
  gets exactly the same RRF score as one ranked 2nd by dense and 1st by keyword. Four questions
  ended in such an exact tie at the top (`inv-03`, `inv-04`, `rn-02`: keyword had the right chunk
  first; `it-07`: dense had it first), and the tie-break (chunk id) put the wrong chunk first in
  all four. Weighted RRF or a score-aware tie-break would change this; neither was tried, to avoid
  tuning on the golden set.
- **The lexical reranker gave the best ranking here**: dense + rerank reached recall@1 0.900 and
  MRR 0.952 (a relevant chunk first on 37 of 40 questions, against 31 for dense). It fixed the
  identifier and table questions where dense ranked the right chunk 2nd or 3rd. On paraphrased
  questions it was slightly worse than dense (MRR 0.853 vs 0.872), as expected for a reranker
  that only counts shared words.
- **Dense search is still the best single retriever for paraphrases** (MRR 0.872 vs 0.785 for
  keyword), and keyword search for identifiers and table rows (1.000 vs 0.750 and 0.333).
- **recall@5 is 1.000 for every fastembed configuration**: with 19 short pages, the top 5 almost
  always contains the right page. This set can show differences at rank 1-3, not at depth.
- **Small numbers.** 40 questions; a difference of 0.025 in recall@1 is one question. Questions,
  documents and the reranker were all written by the same person, which biases results upwards
  and towards lexical methods (the reranker weights were set once and not tuned, but the person
  setting them had seen the documents).
- **Latency** is wall-clock time for the whole retrieval call, median of 5 interleaved runs per
  question. The machine was shared with other work during the run (load average about 18-24 on
  10 cores), so absolute values are inflated and only the ordering is informative: keyword search
  needs no embedding and was the fastest; dense time is dominated by embedding the query on CPU;
  hybrid adds the keyword query to that; the lexical reranker adds about 1 ms (visible in the
  in-memory table, lost in the noise in the Postgres one).

## Does better ranking change the answers?

Not with the extractive (no-LLM) answerer on this set. The full eval on golden v2 (fastembed,
pgvector, Tesseract, extractive answerer), run once per retrieval configuration on the same
date and commit, gave identical answer metrics in all four:

| Retrieval | hit@1 | MRR | Answer accuracy | Citation accuracy | Refusal accuracy (5) | Report |
|---|---|---|---|---|---|---|
| dense | 0.775 | 0.875 | 0.575 (23/40) | 0.65 | 0.40 | [md](reports/v2__offline--__fastembed-BAAI-bge-small-en-v1.5.md) |
| hybrid | 0.800 | 0.894 | 0.575 | 0.65 | 0.40 | [md](reports/v2__offline--__fastembed-BAAI-bge-small-en-v1.5__hybrid-rerank-none.md) |
| dense + rerank | 0.925 | 0.952 | 0.575 | 0.65 | 0.40 | [md](reports/v2__offline--__fastembed-BAAI-bge-small-en-v1.5__dense-rerank-lexical.md) |
| hybrid + rerank | 0.900 | 0.938 | 0.575 | 0.65 | 0.40 | [md](reports/v2__offline--__fastembed-BAAI-bge-small-en-v1.5__hybrid-rerank-lexical.md) |

(hit@1 here counts a question as a hit if *any* expected page is first, so it differs from
recall@1 on the two multi-page questions.) The extractive answerer picks the best-matching
sentence from all 5 retrieved passages (their order only breaks ties), and every configuration
already had a relevant page in its top 5, so reordering within the top 5 cannot change its
answers. An LLM answerer reads the passages in order and might react to ranking; that was not
measured (see below).

## Not measured

- The **LLM reranker** and **LLM query rewriting** are implemented and covered by tests with
  scripted fake models, but were not run against a real model, so there are no numbers for them.
  (Both are off by default. Running the retrieval eval with `--configs hybrid+rerank:llm` or
  `+rewrite` and `DOCAGENT_LLM_PROVIDER=openrouter` would measure them.)
- An LLM answer eval on v2 (the gpt-4o-mini numbers in [`RESULTS.md`](RESULTS.md) are on v1 with
  dense retrieval).
- Anything at scale: 19 pages is far below the size where HNSW vs GIN index behaviour, filter
  selectivity or reranking cost would matter.

## Reproduce

```bash
make up                         # Postgres + API image
make eval-retrieval-docker      # main table (fresh database docagent_eval each run)
docker compose run --rm --no-deps -e DOCAGENT_STORE=memory -e DOCAGENT_EMBEDDING_PROVIDER=hash \
  -v "$PWD/eval/reports:/app/eval/reports" api docagent eval-retrieval      # secondary table
# answer evals per retrieval configuration (after make eval-retrieval-docker created docagent_eval):
docker compose run --rm --no-deps -e DOCAGENT_DATABASE_URL=postgresql://docagent:docagent@db:5432/docagent_eval \
  -e DOCAGENT_RETRIEVAL_MODE=hybrid -e DOCAGENT_RERANKER=lexical \
  -v "$PWD/eval/reports:/app/eval/reports" api docagent eval --golden v2
make eval-retrieval             # on the host, no Docker (no OCR: the scanned invoice is not retrievable)
```
