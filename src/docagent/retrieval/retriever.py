"""The retrieval pipeline used by the agent, the /search endpoint and the eval:

    [rewrite query]  ->  dense | keyword | both  ->  [fuse with RRF]  ->  [rerank]  ->  top_k

    dense    pgvector cosine search on the query embedding
    keyword  Postgres full-text search (in-memory store: BM25)
    hybrid   both, fused with reciprocal rank fusion

With mode "dense", no rerank and no rewrite, this is exactly the original single vector
search (same hits, same cosine scores), so existing results stay reproducible.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from docagent.embeddings import Embedder
from docagent.models import SearchFilters, SearchHit
from docagent.retrieval.fusion import reciprocal_rank_fusion
from docagent.retrieval.rerank import Reranker
from docagent.retrieval.rewrite import QueryRewriter
from docagent.store.base import DocumentStore

RetrievalMode = Literal["dense", "keyword", "hybrid"]


class RetrievalOptions(BaseModel):
    mode: RetrievalMode = "dense"
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(20, ge=1, le=200)  # per retriever, before fusion / reranking
    rrf_k: int = Field(60, ge=0)
    rerank: bool = False
    rewrite: bool = False
    filters: SearchFilters | None = None


class RetrievalResult(BaseModel):
    hits: list[SearchHit]
    queries: list[str]  # the queries actually searched (original first, then a rewrite if any)


class Retriever:
    def __init__(
        self,
        store: DocumentStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        rewriter: QueryRewriter | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.rewriter = rewriter

    def retrieve(self, query: str, options: RetrievalOptions) -> RetrievalResult:
        queries = [query]
        if options.rewrite and self.rewriter is not None:
            rewritten = self.rewriter.rewrite(query)
            if rewritten and rewritten not in queries:
                queries.append(rewritten)

        reranking = options.rerank and self.reranker is not None
        needs_pool = reranking or options.mode == "hybrid" or len(queries) > 1
        pool = max(options.candidate_k, options.top_k) if needs_pool else options.top_k
        filters = options.filters if options.filters and not options.filters.is_empty() else None

        result_lists: list[list[SearchHit]] = []
        for q in queries:
            if options.mode in ("dense", "hybrid"):
                vector = self.embedder.embed_query(q)
                result_lists.append(self.store.dense_search(vector, pool, filters))
            if options.mode in ("keyword", "hybrid"):
                result_lists.append(self.store.keyword_search(q, pool, filters))

        if len(result_lists) == 1:
            hits = result_lists[0]
        else:
            hits = reciprocal_rank_fusion(result_lists, k=options.rrf_k)[:pool]
        if reranking:
            hits = self.reranker.rerank(query, hits)
        return RetrievalResult(hits=hits[: options.top_k], queries=queries)
