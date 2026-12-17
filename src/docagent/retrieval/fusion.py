"""Reciprocal rank fusion (Cormack, Clarke and Buettcher, SIGIR 2009).

    score(chunk) = sum over result lists of 1 / (k + rank)      (rank is 1-based)

Why RRF to combine dense and keyword results: it only uses ranks, so it needs no calibration
between scores that live on different scales (cosine similarity vs ts_rank or BM25), and it
has a single parameter, k (60 in the paper and here), which damps the weight of the very top
ranks. A chunk found by both retrievers beats one found by only one at a similar rank.
"""

from __future__ import annotations

from docagent.models import SearchHit


def reciprocal_rank_fusion(result_lists: list[list[SearchHit]], k: int = 60) -> list[SearchHit]:
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    hits: dict[str, SearchHit] = {}
    for results in result_lists:
        seen: set[str] = set()
        for rank, hit in enumerate(results, start=1):
            cid = hit.chunk.id
            if cid in seen:  # a list should not vote twice for the same chunk
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
            hits.setdefault(cid, hit)
    # deterministic order: fused score, then best single-list rank, then chunk id
    order = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid], cid))
    return [SearchHit(chunk=hits[cid].chunk, score=scores[cid]) for cid in order]
