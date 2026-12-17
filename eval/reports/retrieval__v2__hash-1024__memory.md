# Retrieval eval: golden v2

- run at: 2026-12-17T05:38:01+00:00 (commit `b89c009`)
- embeddings: `hash-1024`, store: `memory`, keyword search: BM25 (in-memory)
- corpus: 7 documents, 19 pages; 40 answerable questions
- ranked list depth 10; hybrid/rerank candidates per retriever: 20; RRF k=60
- latency: median of 5 interleaved timed runs per question, then p50 / p95 over questions; wall clock on one machine, so indicative only
- metric definitions: see `src/docagent/evaluation/retrieval.py`

| config | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 | latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| dense | 0.562 | 0.700 | 0.775 | 0.658 | 0.680 | 0.24 / 0.36 |
| keyword | 0.850 | 0.925 | 0.975 | 0.917 | 0.928 | 0.06 / 0.1 |
| hybrid | 0.750 | 0.900 | 1.000 | 0.857 | 0.893 | 0.3 / 0.43 |
| dense+rerank | 0.825 | 0.950 | 1.000 | 0.899 | 0.924 | 1.42 / 1.58 |
| hybrid+rerank | 0.850 | 0.950 | 1.000 | 0.915 | 0.936 | 1.55 / 1.77 |

## MRR by tag

| tag | n | dense | keyword | hybrid | dense+rerank | hybrid+rerank |
|---|---|---|---|---|---|---|
| filtered | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| identifier | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| lexical | 14 | 0.667 | 0.964 | 0.827 | 0.952 | 0.952 |
| multi-page | 2 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| ocr | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| paraphrase | 13 | 0.460 | 0.782 | 0.804 | 0.791 | 0.791 |
| table | 2 | 0.000 | 1.000 | 0.250 | 0.667 | 1.000 |

## Rank of the first relevant chunk, per question (- = not in the top 10)

| id | tags | dense | keyword | hybrid | dense+rerank | hybrid+rerank |
|---|---|---|---|---|---|---|
| hb-01 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-02 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| hb-03 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-04 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| hb-05 | lexical | - | 1 | 1 | 1 | 1 |
| hb-06 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-07 | paraphrase | 8 | 6 | 4 | 4 | 4 |
| hb-08 | lexical | 1 | 1 | 1 | 1 | 1 |
| hb-09 | lexical | - | 2 | 3 | 3 | 3 |
| hb-10 | paraphrase | 4 | 1 | 1 | 1 | 1 |
| hb-11 | lexical | 3 | 1 | 2 | 1 | 1 |
| hb-12 | lexical | 2 | 1 | 1 | 1 | 1 |
| hb-13 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| k2-01 | paraphrase | 1 | 1 | 1 | 1 | 1 |
| k2-02 | table, lexical | - | 1 | 4 | 1 | 1 |
| k2-03 | table | - | 1 | 4 | 3 | 1 |
| k2-04 | lexical | 1 | 1 | 1 | 1 | 1 |
| k2-05 | lexical | 2 | 1 | 2 | 1 | 1 |
| inv-01 | lexical | 1 | 1 | 1 | 1 | 1 |
| inv-02 | ocr | 1 | 1 | 1 | 1 | 1 |
| it-01 | identifier | 1 | 1 | 1 | 1 | 1 |
| it-02 | lexical | 1 | 1 | 1 | 1 | 1 |
| it-03 | lexical | 1 | 1 | 1 | 1 | 1 |
| it-04 | paraphrase | 4 | 1 | 2 | 1 | 1 |
| it-05 | paraphrase | 6 | 4 | 2 | 3 | 3 |
| it-06 | paraphrase | 4 | 1 | 1 | 1 | 1 |
| it-07 | paraphrase | 2 | 2 | 1 | 2 | 2 |
| it-08 | paraphrase | 10 | 1 | 1 | 1 | 1 |
| it-09 | identifier | 1 | 1 | 1 | 1 | 1 |
| rn-01 | identifier | 1 | 1 | 1 | 1 | 1 |
| rn-02 | identifier | 1 | 1 | 1 | 1 | 1 |
| rn-03 | paraphrase | 3 | 1 | 1 | 1 | 1 |
| rn-04 | paraphrase | - | 4 | 5 | 5 | 5 |
| inv-03 | identifier | 1 | 1 | 1 | 1 | 1 |
| inv-04 | identifier | 1 | 1 | 1 | 1 | 1 |
| k2-06 | multi-page | 1 | 1 | 1 | 1 | 1 |
| hb-14 | multi-page | - | 1 | 1 | 1 | 1 |
| flt-01 | filtered | 1 | 1 | 1 | 1 | 1 |
| flt-02 | filtered | 1 | 1 | 1 | 1 | 1 |
| flt-03 | filtered | 1 | 1 | 1 | 1 | 1 |
