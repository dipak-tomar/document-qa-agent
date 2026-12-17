# Retrieval eval: golden v2

- run at: 2026-12-17T05:37:45+00:00 (commit `b89c009`)
- embeddings: `fastembed:BAAI/bge-small-en-v1.5`, store: `pgvector`, keyword search: postgres full-text (ts_rank)
- corpus: 7 documents, 19 pages; 40 answerable questions
- ranked list depth 10; hybrid/rerank candidates per retriever: 20; RRF k=60
- latency: median of 5 interleaved timed runs per question, then p50 / p95 over questions; wall clock on one machine, so indicative only
- metric definitions: see `src/docagent/evaluation/retrieval.py`

| config | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 | latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| dense | 0.750 | 1.000 | 1.000 | 0.875 | 0.907 | 49.08 / 78.86 |
| keyword | 0.825 | 0.975 | 1.000 | 0.918 | 0.939 | 15.37 / 17.97 |
| hybrid | 0.775 | 0.975 | 1.000 | 0.894 | 0.921 | 62.04 / 94.01 |
| dense+rerank | 0.900 | 0.975 | 1.000 | 0.952 | 0.964 | 47.33 / 75.04 |
| hybrid+rerank | 0.875 | 0.950 | 1.000 | 0.938 | 0.953 | 62.62 / 90.62 |

## MRR by tag

| tag | n | dense | keyword | hybrid | dense+rerank | hybrid+rerank |
|---|---|---|---|---|---|---|
| filtered | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| identifier | 6 | 0.750 | 1.000 | 0.750 | 1.000 | 1.000 |
| lexical | 14 | 0.917 | 0.964 | 0.964 | 1.000 | 0.964 |
| multi-page | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ocr | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 13 | 0.872 | 0.785 | 0.865 | 0.853 | 0.846 |
| table | 2 | 0.333 | 1.000 | 0.500 | 1.000 | 1.000 |

## Rank of the first relevant chunk, per question (- = not in the top 10)

| id | tags | dense | keyword | hybrid | dense+rerank | hybrid+rerank |
|---|---|---|---|---|---|---|
| hb-01 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-02 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| hb-03 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-04 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| hb-05 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-06 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-07 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| hb-08 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-09 | lexical | 1 | 2 | 1 | 1 | 2 |
| hb-10 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| hb-11 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-12 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-13 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| k2-01 | paraphrase | 2 | 1 | 1 | 1 | 1 |
| k2-02 | table, lexical | 3 | 1 | 2 | 1 | 1 |
| k2-03 | table | 3 | 1 | 2 | 1 | 1 |
| k2-04 | lexical | 1 | 1 | 1 | 1 | 1 |
| k2-05 | lexical | 1 | 1 | 1 | 1 | 1 |
| inv-01 | lexical | 2 | 1 | 1 | 1 | 1 |
| inv-02 | ocr | 1 | 1 | 1 | 1 | 1 |
| it-01 | identifier | 1 | 1 | 1 | 1 | 1 |
| it-02 | lexical | 1 | 1 | 1 | 1 | 1 |
| it-03 | lexical | 1 | 1 | 1 | 1 | 1 |
| it-04 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| it-05 | paraphrase | 2 | 5 | 4 | 4 | 4 |
| it-06 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| it-07 | paraphrase | 1 | 2 | 2 | 2 | 2 |
| it-08 | paraphrase | 1 | 2 | 1 | 1 | 1 |
| it-09 | identifier | 1 | 1 | 1 | 1 | 1 |
| rn-01 | identifier | 1 | 1 | 1 | 1 | 1 |
| rn-02 | identifier | 2 | 1 | 2 | 1 | 1 |
| rn-03 | paraphrase | 1 | 2 | 1 | 1 | 1 |
| rn-04 | paraphrase | 3 | 2 | 2 | 3 | 4 |
| inv-03 | identifier | 2 | 1 | 2 | 1 | 1 |
| inv-04 | identifier | 2 | 1 | 2 | 1 | 1 |
| k2-06 | multi-page | 1 | 1 | 1 | 1 | 1 |
| hb-14 | multi-page | 1 | 1 | 1 | 1 | 1 |
| flt-01 | filtered | 1 | 1 | 1 | 1 | 1 |
| flt-02 | filtered | 1 | 1 | 1 | 1 | 1 |
| flt-03 | filtered | 1 | 1 | 1 | 1 | 1 |
