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

from typing import Callable, Protocol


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


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 32,
                 revision: str | None = None, cache_dir: str | None = None):
        from sentence_transformers import CrossEncoder
        model_options = {"revision": revision} if revision else {}
        if cache_dir:
            model_options["cache_folder"] = cache_dir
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
                 candidates: int = 50, rrf_k: int = 60):
        from .corpus import passage_text

        self.by_id = {p["id"]: p for p in passages}
        self._text = passage_text
        self.retrievers = retrievers
        self.weights = weights
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 5, checkpoint: Callable[[str], None] | None = None) -> list[dict]:
        """Return the top passages with their ranking score and optional re-ranker score.

        checkpoint: called with "rerank" after first-stage retrieval, before the cross-encoder
        (the slowest stage); it may raise to abandon a request that has timed out."""
        lists = [r.search(query, self.candidates) for r in self.retrievers]
        fused = reciprocal_rank_fusion(lists, k=self.rrf_k, weights=self.weights)[: self.candidates]
        if self.reranker is not None:
            if checkpoint is not None:
                checkpoint("rerank")
            fused = self.reranker.rerank(query, [(pid, self._text(self.by_id[pid])) for pid, _ in fused])
            return [{**self.by_id[pid], "score": score, "rerank_score": score} for pid, score in fused[:k]]
        return [{**self.by_id[pid], "score": score} for pid, score in fused[:k]]
