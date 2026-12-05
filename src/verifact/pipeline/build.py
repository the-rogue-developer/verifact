"""Build a VeriFactPipeline from configs/pipeline.yaml."""

from __future__ import annotations

import math
from pathlib import Path

from ..labels import FAKE
from ..preprocess.claims import ClaimExtractor
from ..retrieval.bm25 import BM25Retriever
from ..retrieval.corpus import load_corpus
from ..retrieval.hybrid import CrossEncoderReranker, HybridRetriever
from .pipeline import PipelineSettings, VeriFactPipeline


def build_retriever(cfg: dict, passages: list[dict] | None = None, reranker=None,
                    cache_dir: str | None = None) -> HybridRetriever:
    """reranker: inject one (e.g. the ONNX re-ranker); None builds the PyTorch cross-encoder
    when retrieval.use_reranker is on. cache_dir: where Hub models are downloaded."""
    rcfg = cfg["retrieval"]
    passages = passages if passages is not None else load_corpus(rcfg["corpus"])
    index_dir = Path(rcfg.get("index_dir", "artifacts/index"))
    retrievers, weights = [], []

    if rcfg.get("use_bm25", True):
        bm25_path = index_dir / "bm25.pkl"
        retrievers.append(BM25Retriever.load(bm25_path, passages) if bm25_path.exists()
                          else BM25Retriever(passages))
        weights.append(rcfg.get("bm25_weight", 1.0))

    dense_index = None
    if rcfg.get("use_dense", True):
        from ..retrieval.dense import DenseRetriever, sentence_transformer_encoder

        dense_index = len(retrievers)
        enc = sentence_transformer_encoder(rcfg["dense_model"], revision=rcfg.get("dense_revision"),
                                           cache_dir=cache_dir)
        qp, pp = rcfg.get("query_prefix", "query: "), rcfg.get("passage_prefix", "passage: ")
        faiss_path = index_dir / "dense.faiss"
        retrievers.append(DenseRetriever.load(faiss_path, passages, enc, qp, pp) if faiss_path.exists()
                          else DenseRetriever(passages, enc, qp, pp))
        weights.append(rcfg.get("dense_weight", 1.0))

    if not retrievers:
        raise ValueError("Enable at least one of use_bm25 / use_dense")

    if not rcfg.get("use_reranker"):
        reranker = None
    elif reranker is None:
        reranker = CrossEncoderReranker(rcfg["reranker_model"], revision=rcfg.get("reranker_revision"),
                                        cache_dir=cache_dir, max_length=rcfg.get("reranker_max_length"))
    return HybridRetriever(passages, retrievers, weights, reranker,
                           candidates=rcfg.get("candidates", 50), rerank_depth=rcfg.get("rerank_depth"),
                           rerank_dense_extra=rcfg.get("rerank_dense_extra"), dense_index=dense_index)


def build_pipeline(cfg: dict, *, verifier=None, reranker=None, passages: list[dict] | None = None,
                   cache_dir: str | None = None) -> VeriFactPipeline:
    """verifier / reranker: inject other backends (the API passes the ONNX ones); None
    builds the PyTorch models named in the config."""
    from ..models.classifier import TextClassifier, Verifier

    retrieval = cfg["retrieval"]
    floor = retrieval.get("min_rerank_score")
    if floor is not None:
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not math.isfinite(floor):
            raise ValueError("retrieval.min_rerank_score must be a finite number or null")
        if not retrieval.get("use_reranker"):
            raise ValueError("retrieval.min_rerank_score requires retrieval.use_reranker: true")
    retriever = build_retriever(cfg, passages, reranker=reranker, cache_dir=cache_dir)
    verifier = verifier if verifier is not None else Verifier(cfg["verifier"]["model_dir"])

    extractor = ClaimExtractor(max_claims=cfg.get("claims", {}).get("max_claims", 5))
    cd = cfg.get("claim_detector") or {}
    if cd.get("model_dir"):
        clf = TextClassifier(cd["model_dir"])
        pos = cd.get("positive_label", "CHECKWORTHY")
        extractor.scorer = lambda sents: clf.positive_scores(sents, pos)
        extractor.threshold = cd.get("threshold", 0.5)

    style_scorer = None
    st = cfg.get("style") or {}
    if st.get("model_dir"):
        style_clf = TextClassifier(st["model_dir"])

        def style_scorer(text: str) -> float:
            return style_clf.positive_scores([text], FAKE)[0]

    p = cfg.get("pipeline", {})
    settings = PipelineSettings(
        top_k_evidence=p.get("top_k_evidence", 3),
        claim_threshold=p.get("claim_threshold", 0.6),
        rank_decay=p.get("rank_decay", 0.7),
        style_threshold=p.get("style_threshold", 0.7),
        min_rerank_score=floor,
    )
    return VeriFactPipeline(retriever, verifier, extractor, style_scorer, None, settings)
