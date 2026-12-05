"""Hybrid retrieval (BM25 + dense) fused with Reciprocal Rank Fusion, then an
optional cross-encoder re-ranker.

RRF: score(d) = sum over retrievers of 1 / (k + rank_r(d)). It only uses
ranks, so it doesn't matter that BM25 and cosine scores are on different
scales. k=60 is the value from the original RRF paper.

Re-ranking: a cross-encoder reads (query, passage) *together*, like the
verifier, so it's far more accurate than a bi-encoder but too slow to run
on the whole corpus. We run it only on the fused top ~50.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol


class Retriever(Protocol):
    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]: ...


def reciprocal_rank_fusion(result_lists: list[list[tuple[str, float]]], k: int = 60,
                           weights: list[float] | None = None) -> list[tuple[str, float]]:
    weights = weights or [1.0] * len(result_lists)
    fused: dict[str, float] = {}
    for w, results in zip(weights, result_lists):
        for rank, (pid, _) in enumerate(results, 1):
            fused[pid] = fused.get(pid, 0.0) + w / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


def rerank_by_scores(score_pairs: Callable[[list[tuple[str, str]]], list[float]], query: str,
                     candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
    """candidates: list of (passage_id, passage_text). Shared by the PyTorch and ONNX re-rankers."""
    scores = score_pairs([(query, text) for _, text in candidates])
    return sorted(((pid, score) for (pid, _), score in zip(candidates, scores)), key=lambda x: -x[1])


def rerank_pool(fused_ids: list[str], dense_ids: list[str] | None, depth: int, dense_extra: int | None) -> list[str]:
    """The passages the cross-encoder scores: the best-fused ``depth``, then the dense
    retriever's top ``dense_extra`` that are not already in (deduplicated, in rank order).

    Why the dense extras: BM25 can't match across scripts (an English claim and a Hindi
    passage share no tokens), so a cross-lingual passage is found by the dense retriever
    alone. In the fusion it then gets only one list's RRF score and sits at fused ranks
    20-50, where a small ``depth`` cuts it. Adding the dense top few keeps those passages
    for a fraction of the cost of re-ranking all 50."""
    pool = list(fused_ids[:depth])
    if dense_extra and dense_ids:
        seen = set(pool)
        for pid in dense_ids[:dense_extra]:
            if pid not in seen:
                pool.append(pid)
                seen.add(pid)
    return pool


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 32,
                 revision: str | None = None, cache_dir: str | None = None, max_length: int | None = None):
        """max_length: tokens per (query, passage) pair; None keeps the model's own (512 for
        mmarco-mMiniLMv2). Shorter is faster (attention grows with the square of the length)
        but cuts long passages, and the relevance floor was tuned at 512."""
        from sentence_transformers import CrossEncoder
        model_options = {"revision": revision} if revision else {}
        if cache_dir:
            model_options["cache_folder"] = cache_dir
        if max_length:
            model_options["max_length"] = int(max_length)
        self.model = CrossEncoder(model_name, device=device, **model_options)
        self.batch_size = batch_size

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        return [float(score) for score in self.model.predict(pairs, batch_size=self.batch_size)]

    def rerank(self, query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        """candidates: list of (passage_id, passage_text)."""
        return rerank_by_scores(self.score_pairs, query, candidates)


class HybridRetriever:
    def __init__(self, passages: list[dict], retrievers: list[Retriever],
                 weights: list[float] | None = None, reranker=None,
                 candidates: int = 50, rrf_k: int = 60, rerank_depth: int | None = None,
                 rerank_dense_extra: int | None = None, dense_index: int | None = None):
        """candidates: how many passages each first-stage retriever returns and fusion keeps.
        rerank_depth: how many of the fused candidates the cross-encoder scores (None = all).
        Only the cross-encoder is expensive, so fusion still sees every candidate and the
        re-ranker sees only the best-fused ``rerank_depth``.
        rerank_dense_extra: also re-rank the dense retriever's top this many (``retrievers[dense_index]``),
        see ``rerank_pool``. None = off."""
        from .corpus import passage_text

        self.by_id = {p["id"]: p for p in passages}
        self._text = passage_text
        self.retrievers = retrievers
        self.weights = weights
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k
        if rerank_depth is not None and not 1 <= rerank_depth <= candidates:
            raise ValueError(f"rerank_depth must be between 1 and candidates ({candidates}), not {rerank_depth}")
        self.rerank_depth = rerank_depth or candidates
        if rerank_dense_extra and dense_index is None:
            raise ValueError("rerank_dense_extra needs the dense retriever (retrieval.use_dense: true)")
        self.rerank_dense_extra, self.dense_index = rerank_dense_extra, dense_index

    def first_stage(self, query: str) -> tuple[list[tuple[str, float]], list[str] | None]:
        """Every retriever's top ``candidates`` fused with RRF, and the dense list's ids (or None)."""
        lists = [r.search(query, self.candidates) for r in self.retrievers]
        fused = reciprocal_rank_fusion(lists, k=self.rrf_k, weights=self.weights)[: self.candidates]
        dense = [pid for pid, _ in lists[self.dense_index]] if self.dense_index is not None else None
        return fused, dense

    def fused(self, query: str) -> list[tuple[str, float]]:
        """First stage: every retriever's top ``candidates``, fused with RRF (no re-ranking)."""
        return self.first_stage(query)[0]

    def search(self, query: str, k: int = 5, checkpoint: Callable[[str], None] | None = None) -> list[dict]:
        """Return the top passages with their ranking score and optional re-ranker score.

        checkpoint: called with "rerank" after first-stage retrieval, before the cross-encoder
        (the slowest stage); it may raise to abandon a request that has timed out."""
        fused, dense = self.first_stage(query)
        if self.reranker is not None:
            if checkpoint is not None:
                checkpoint("rerank")
            pool = rerank_pool([pid for pid, _ in fused], dense, self.rerank_depth, self.rerank_dense_extra)
            fused = self.reranker.rerank(query, [(pid, self._text(self.by_id[pid])) for pid in pool])
            return [{**self.by_id[pid], "score": score, "rerank_score": score} for pid, score in fused[:k]]
        return [{**self.by_id[pid], "score": score} for pid, score in fused[:k]]
