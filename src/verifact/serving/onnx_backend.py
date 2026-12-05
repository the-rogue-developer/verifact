"""ONNX Runtime versions of the verifier and the cross-encoder re-ranker.

They have the same interfaces as the PyTorch classes (``Verifier.predict`` and
``CrossEncoderReranker.score_pairs`` / ``rerank``), so the pipeline doesn't know
which backend it is running. Tokenisation is the same function as in PyTorch
(``models.classifier.encode``); only the model maths differs.

Threads: each ONNX session has its own pool of ``threads`` intra-op threads.
The API runs up to ``max_concurrent_inference`` requests at once, so the
sessions sit in a pool of that size. Each running request gets its own session,
so two requests use 2 x threads cores and never fight over one thread pool.
That is why the default is threads = vCPUs / max_concurrent_inference.
"""

from __future__ import annotations

import queue
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..labels import normalise_label
from ..models.classifier import encode
from ..retrieval.hybrid import rerank_by_scores
from .export import read_manifest


def session_options(threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1          # one graph branch at a time: the work is inside each MatMul
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


class SessionPool:
    """``size`` sessions of one model; ``acquire()`` lends one to a single request."""

    def __init__(self, path: str | Path, size: int, threads: int):
        import onnxruntime as ort

        self._free: queue.Queue = queue.Queue()
        for _ in range(size):
            self._free.put(ort.InferenceSession(str(path), session_options(threads),
                                                providers=["CPUExecutionProvider"]))
        first = self._free.queue[0]
        self.input_names = [item.name for item in first.get_inputs()]

    @contextmanager
    def acquire(self):
        session = self._free.get()
        try:
            yield session
        finally:
            self._free.put(session)


class _OnnxModel:
    def __init__(self, onnx_dir: str | Path, variant: str = "int8", *, threads: int = 1, pool_size: int = 1,
                 batch_size: int = 32, expected_kind: str, expected_fingerprint: str | None = None):
        from transformers import AutoTokenizer

        self.dir = Path(onnx_dir)
        self.manifest = read_manifest(self.dir)
        if self.manifest["kind"] != expected_kind:
            raise ValueError(f"{self.dir} holds a {self.manifest['kind']} export, not a {expected_kind}")
        if expected_fingerprint and self.manifest["source_fingerprint"] != expected_fingerprint:
            raise ValueError(f"{self.dir} was exported from model {self.manifest['source_fingerprint']}, "
                             f"but the config names {expected_fingerprint}: re-run scripts/export_onnx.py")
        if variant not in self.manifest["files"]:
            raise ValueError(f"{self.dir} has no {variant} file (has {sorted(self.manifest['files'])})")
        self.variant = variant
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.dir))
        self.max_length = self.manifest["max_length"]
        self.batch_size = batch_size
        self.pool = SessionPool(self.dir / self.manifest["files"][variant]["name"], pool_size, threads)

    def logits(self, a: list[str], b: list[str]) -> np.ndarray:
        """Logits in input order, computed in batches of similar length.

        Why sort: each batch is padded to its longest pair, and attention cost grows with
        the square of the length. In input order almost every batch of 50 retrieval
        candidates holds one long passage, so all 32 rows ran at ~512 tokens and ONNX was
        slower than PyTorch (sentence-transformers' CrossEncoder.predict sorts the same
        way). Padding is masked out, so sorting changes speed, not the scores."""
        order = np.argsort([-(len(x) + len(y)) for x, y in zip(a, b)], kind="stable")
        out = []
        with self.pool.acquire() as session:
            for i in range(0, len(order), self.batch_size):
                batch = order[i:i + self.batch_size]
                enc = encode(self.tokenizer, [a[j] for j in batch], [b[j] for j in batch], self.max_length, "np")
                feed = {name: enc[name].astype(np.int64) for name in self.pool.input_names}
                out.append(session.run(["logits"], feed)[0])
        logits = np.empty_like(np.concatenate(out), dtype=np.float64)
        logits[order] = np.concatenate(out)
        return logits


class OnnxVerifier(_OnnxModel):
    """(claim, evidence) -> {SUPPORTS, REFUTES, NOT ENOUGH INFO} probabilities."""

    def __init__(self, onnx_dir: str | Path, variant: str = "int8", **kwargs):
        super().__init__(onnx_dir, variant, expected_kind="verifier", **kwargs)
        self.labels = [normalise_label(label) for label in self.manifest["labels"]]

    def predict(self, claims: list[str], evidences: list[str]) -> list[dict[str, float]]:
        if len(claims) != len(evidences):
            raise ValueError("claims and evidences must be the same length")
        if not claims:
            return []
        logits = self.logits(claims, evidences)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return [dict(zip(self.labels, map(float, row))) for row in probs]


class OnnxCrossEncoder(_OnnxModel):
    """(query, passage) -> raw relevance logit, the scale the relevance floor is tuned on."""

    def __init__(self, onnx_dir: str | Path, variant: str = "int8", max_length: int | None = None, **kwargs):
        super().__init__(onnx_dir, variant, expected_kind="reranker", **kwargs)
        if max_length:
            if max_length > self.max_length:
                raise ValueError(f"max_length {max_length} is above this export's {self.max_length}")
            self.max_length = int(max_length)

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        return [float(score) for score in self.logits([q for q, _ in pairs], [p for _, p in pairs])[:, 0]]

    def rerank(self, query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        return rerank_by_scores(self.score_pairs, query, candidates)
