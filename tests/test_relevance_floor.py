from unittest.mock import Mock

import pytest

from verifact.labels import NEI, REFUTES, SUPPORTS
from verifact.pipeline.aggregate import NO_RELEVANT_EVIDENCE
from verifact.pipeline.build import build_pipeline
from verifact.pipeline.pipeline import PipelineSettings, VeriFactPipeline
from verifact.retrieval.hybrid import HybridRetriever


def _passage(pid, score):
    return {"id": pid, "text": f"Text for {pid}", "score": score, "rerank_score": score}


def test_below_floor_abstains_without_nli_and_exposes_score():
    passage = _passage("demonetisation", -2.0)
    search = Mock()
    search.search.return_value = [passage]
    verifier = Mock()
    pipeline = VeriFactPipeline(search, verifier, settings=PipelineSettings(min_rerank_score=-1.0))

    result = pipeline.verify("Donald Trump is the prime minister of India.")
    assert result.verdict == "UNVERIFIED"
    assert result.note == NO_RELEVANT_EVIDENCE
    claim = result.to_dict()["claims"][0]
    assert claim["label"] == NEI
    assert claim["reason"] == "no relevant evidence found"
    assert claim["best_evidence"] is None
    assert claim["evidence"] == []
    assert claim["retrieved_passages"] == [passage]
    verifier.predict.assert_not_called()


def test_matching_floor_allows_refuting_evidence_and_mixed_claims():
    search = Mock()
    search.search.side_effect = [[_passage("relevant", 0.3), _passage("irrelevant", 0.2)], []]
    verifier = Mock()
    verifier.predict.return_value = [{REFUTES: 0.95}]
    pipeline = VeriFactPipeline(search, verifier, claim_extractor=lambda _: ["first", "second"],
                                settings=PipelineSettings(min_rerank_score=0.3))
    result = pipeline.verify("First claim. Second claim.")
    assert result.verdict == "FALSE"
    assert result.claims[0].best_evidence["id"] == "relevant"
    assert [p["id"] for p in result.claims[0].retrieved_passages] == ["relevant", "irrelevant"]
    assert result.claims[1].reason == NO_RELEVANT_EVIDENCE
    verifier.predict.assert_called_once_with(["first"], ["Text for relevant"])


def test_null_floor_keeps_evidence_and_verdict_contract():
    passage = {"id": "p", "text": "Evidence", "score": 0.01}
    search = Mock()
    search.search.return_value = [passage]
    verifier = Mock()
    verifier.predict.return_value = [{SUPPORTS: 0.9}]
    result = VeriFactPipeline(search, verifier, settings=PipelineSettings(min_rerank_score=None)).verify(
        "India is in South Asia.")
    assert result.verdict == "TRUE"
    claim = result.to_dict()["claims"][0]
    assert claim == {"claim": "India is in South Asia.", "label": SUPPORTS, "confidence": 0.9,
                     "evidence": [{"passage": passage, "probs": {SUPPORTS: 0.9}}], "best_evidence": passage}
    verifier.predict.assert_called_once_with(["India is in South Asia."], ["Evidence"])


def test_rerank_score_is_distinct_from_a_fusion_score():
    sparse = Mock()
    sparse.search.return_value = [("p", 12.0)]
    passage = {"id": "p", "text": "Evidence"}
    plain = HybridRetriever([passage], [sparse]).search("q")[0]
    assert plain["score"] > 0
    assert "rerank_score" not in plain
    reranker = Mock()
    reranker.rerank.return_value = [("p", -3.2)]
    ranked = HybridRetriever([passage], [sparse], reranker=reranker).search("q")[0]
    assert ranked["rerank_score"] == ranked["score"] == -3.2


def test_active_floor_requires_reranker():
    with pytest.raises(ValueError, match="requires retrieval.use_reranker"):
        build_pipeline({"retrieval": {"use_reranker": False, "min_rerank_score": 0.0}})


def test_factcheck_style_claims_expect_abstention_in_every_language():
    """The no-evidence claims for the Stage 3b re-check (configs/relevance_factcheck_claims.yaml)
    are read by scripts/compare_relevance.py: each needs an id and a claim, and UNVERIFIED is
    the only right answer, since the KB has no evidence for any of them."""
    from pathlib import Path

    from verifact.config import load_config

    path = Path(__file__).resolve().parents[1] / "configs" / "relevance_factcheck_claims.yaml"
    claims = load_config(str(path))["demo_claims"]
    assert len({claim["id"] for claim in claims}) == len(claims) == 8
    assert all(claim["claim"].strip() and claim["expected_verdict"] == "UNVERIFIED" for claim in claims)
    assert {claim["language"] for claim in claims} == {"en", "hi", "hi-Latn"}
