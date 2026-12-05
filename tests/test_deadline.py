"""The pipeline's stage checkpoints, used by the API to drop requests that already timed out."""

import pytest

from verifact.pipeline.pipeline import DeadlineExceeded, PipelineSettings, VeriFactPipeline
from verifact.retrieval.hybrid import HybridRetriever

PASSAGES = [{"id": "p1", "title": "Ranchi", "text": "Ranchi is the capital of Jharkhand."},
            {"id": "p2", "title": "Patna", "text": "Patna is the capital of Bihar."}]


class Lexical:
    def search(self, query, k=50):
        return [("p1", 2.0), ("p2", 1.0)]


class Reranker:
    def __init__(self, log):
        self.log = log

    def rerank(self, query, candidates):
        self.log.append("reranked")
        return [(pid, 1.0) for pid, _ in candidates]


class Verifier:
    def __init__(self, log):
        self.log = log

    def predict(self, claims, evidences):
        self.log.append("verified")
        return [{"SUPPORTS": 0.9, "REFUTES": 0.05, "NOT ENOUGH INFO": 0.05} for _ in claims]


def make(log):
    retriever = HybridRetriever(PASSAGES, [Lexical()], reranker=Reranker(log))
    return VeriFactPipeline(retriever, Verifier(log), settings=PipelineSettings(min_rerank_score=0.0))


def test_checkpoints_run_between_stages_in_order():
    log = []
    verdict = make(log).verify("Ranchi is the capital of Jharkhand.", checkpoint=lambda stage: log.append(stage))
    assert log[:5] == ["retrieval", "rerank", "reranked", "verification", "verified"]
    assert verdict.verdict
    # Without a checkpoint the pipeline behaves exactly as before.
    plain = []
    assert make(plain).verify("Ranchi is the capital of Jharkhand.").verdict == verdict.verdict
    assert plain[:2] == ["reranked", "verified"]


@pytest.mark.parametrize("stop_at, ran", [("retrieval", []), ("rerank", []), ("verification", ["reranked"])])
def test_a_raising_checkpoint_abandons_the_remaining_work(stop_at, ran):
    log = []

    def checkpoint(stage):
        if stage == stop_at:
            raise DeadlineExceeded(stage)

    with pytest.raises(DeadlineExceeded):
        make(log).verify("Ranchi is the capital of Jharkhand.", checkpoint=checkpoint)
    assert log == ran


class Many:
    """A first-stage retriever returning every passage, best first."""

    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=50):
        return [(pid, float(len(self.ids) - i)) for i, pid in enumerate(self.ids[:k])]


def test_rerank_depth_limits_only_what_the_cross_encoder_scores():
    passages = [{"id": f"p{i}", "title": "", "text": f"passage {i}"} for i in range(10)]
    seen = []

    class Recorder:
        def rerank(self, query, candidates):
            seen.append([pid for pid, _ in candidates])
            return [(pid, 1.0) for pid, _ in candidates]

    ids = [p["id"] for p in passages]
    HybridRetriever(passages, [Many(ids)], reranker=Recorder(), candidates=10).search("q", k=3)
    HybridRetriever(passages, [Many(ids)], reranker=Recorder(), candidates=10, rerank_depth=4).search("q", k=3)
    assert seen == [ids, ids[:4]]            # default: all candidates (today's behaviour); else the best-fused 4
    for bad in (0, 11):
        with pytest.raises(ValueError, match="rerank_depth"):
            HybridRetriever(passages, [Many(ids)], reranker=Recorder(), candidates=10, rerank_depth=bad)


def test_build_passes_depth_and_max_length_from_the_config(monkeypatch, tmp_path):
    import verifact.pipeline.build as build

    made = {}

    class FakeCrossEncoder:
        def __init__(self, name, **kwargs):
            made.update(kwargs)

    monkeypatch.setattr(build, "CrossEncoderReranker", FakeCrossEncoder)
    retrieval = {"use_bm25": True, "use_dense": False, "use_reranker": True, "reranker_model": "x",
                 "candidates": 50, "rerank_depth": 20, "reranker_max_length": 256, "index_dir": str(tmp_path)}
    retriever = build.build_retriever({"retrieval": retrieval}, passages=PASSAGES)
    assert retriever.rerank_depth == 20 and made["max_length"] == 256
    retriever = build.build_retriever({"retrieval": {**retrieval, "rerank_depth": None}}, passages=PASSAGES)
    assert retriever.rerank_depth == 50      # null keeps today's behaviour


def test_rerank_pool_adds_dense_extras_once_in_rank_order():
    from verifact.retrieval.hybrid import rerank_pool

    fused, dense = ["a", "b", "c", "d"], ["c", "x", "y", "a", "z"]
    assert rerank_pool(fused, dense, depth=2, dense_extra=None) == ["a", "b"]
    assert rerank_pool(fused, dense, depth=2, dense_extra=3) == ["a", "b", "c", "x", "y"]
    assert rerank_pool(fused, dense, depth=3, dense_extra=2) == ["a", "b", "c", "x"]   # c not repeated
    assert rerank_pool(fused, None, depth=2, dense_extra=3) == ["a", "b"]


class Dense:
    def search(self, query, k=50):
        return [("p9", 0.9), ("p8", 0.8), ("p0", 0.7)]


def test_hybrid_reranks_fused_top_k_plus_dense_top_m():
    passages = [{"id": f"p{i}", "title": "", "text": f"passage {i}"} for i in range(10)]
    seen = []

    class Recorder:
        def rerank(self, query, candidates):
            seen.append([pid for pid, _ in candidates])
            return [(pid, 1.0) for pid, _ in candidates]

    ids = [p["id"] for p in passages]
    retriever = HybridRetriever(passages, [Many(ids), Dense()], reranker=Recorder(), candidates=10, rerank_depth=3,
                                rerank_dense_extra=2, dense_index=1)
    retriever.search("q", k=3)
    pool = seen[0]
    assert len(pool) == len(set(pool)) and pool[:3] == [pid for pid, _ in retriever.fused("q")][:3]
    assert {"p9", "p8"} <= set(pool) and len(pool) <= 5
    with pytest.raises(ValueError, match="dense retriever"):
        HybridRetriever(passages, [Many(ids)], reranker=Recorder(), candidates=10, rerank_dense_extra=2)
