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
