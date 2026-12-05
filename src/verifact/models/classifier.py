"""Inference wrappers around fine-tuned models saved by train_classifier.py."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import torch

from ..labels import normalise_label


def _device(device: str | None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_task_meta(model_dir: str | Path) -> dict:
    """Read verifact_task.json written by train_classifier.py.

    Returns {} when it is missing, e.g. for an off-the-shelf model from the
    Hugging Face Hub (``model_dir`` is then a Hub id like
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", not a local folder).
    """
    meta_path = Path(model_dir) / "verifact_task.json"
    return json.loads(meta_path.read_text()) if meta_path.is_file() else {}


_TOKENIZER_LOCK = threading.Lock()


def encode(tokenizer, a: list[str], b: list[str] | None, max_length: int, tensors: str):
    """Tokenise one batch. Shared by the PyTorch and ONNX backends, so the two
    always see exactly the same input ids and differ only in the model maths.

    The lock: a fast (Rust) tokenizer changes its own truncation/padding settings
    inside the call, so two API threads using one tokenizer at once can fail with
    "Already borrowed". Tokenising a few pairs takes about a millisecond, so
    serialising it costs nothing measurable."""
    kwargs = dict(padding=True, max_length=max_length, return_tensors=tensors)
    with _TOKENIZER_LOCK:
        if b is not None:
            # "longest_first", not "only_second": it cuts the longer text, normally the
            # evidence, and still works when a claim alone exceeds max_length
            # (only_second can't shorten the claim and raises an error). Must match training.
            return tokenizer(a, b, truncation="longest_first", **kwargs)
        return tokenizer(a, truncation=True, **kwargs)


class _Base:
    def __init__(self, model_dir: str | Path, device: str | None = None, batch_size: int = 32,
                 *, revision: str | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        meta = load_task_meta(model_dir)
        # Pass a str, not a Path: on Windows Path("org/model") becomes "org\model",
        # which from_pretrained would no longer recognise as a Hub id.
        model_dir = str(model_dir)
        self.device = _device(device)
        model_options = {"revision": revision} if revision else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, **model_options)
        # .float(): transformers 5.x keeps the checkpoint's dtype, so a model saved
        # or published in fp16 would otherwise run in fp16, which is slow or
        # unsupported for some ops on CPU and gives different scores than training.
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, **model_options).float().to(self.device).eval()
        id2label = self.model.config.id2label
        self.labels = meta.get("labels") or [id2label[i] for i in range(len(id2label))]
        self.max_length = meta.get("max_length", 256)
        self.batch_size = batch_size

    @torch.inference_mode()
    def _probs(self, a: list[str], b: list[str] | None) -> list[dict[str, float]]:
        out = []
        for i in range(0, len(a), self.batch_size):
            bb = b[i:i + self.batch_size] if b is not None else None
            enc = encode(self.tokenizer, a[i:i + self.batch_size], bb, self.max_length, "pt")
            logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
            for row in torch.softmax(logits.float(), dim=-1).cpu().tolist():
                out.append(dict(zip(self.labels, row)))
        return out


class Verifier(_Base):
    """Claim-verification (NLI) model: (claim, evidence) -> label probabilities.

    Works with our fine-tuned models and with off-the-shelf NLI models whose
    config uses MNLI names (entailment / neutral / contradiction): those are
    mapped onto SUPPORTS / NOT ENOUGH INFO / REFUTES via normalise_label, so the
    pipeline and evaluate.py always see our label names.
    """

    def __init__(self, model_dir: str | Path, device: str | None = None, batch_size: int = 32,
                 *, revision: str | None = None):
        super().__init__(model_dir, device, batch_size, revision=revision)
        try:
            labels = [normalise_label(lab) for lab in self.labels]
        except ValueError as e:
            raise ValueError(f"{model_dir}: model labels {self.labels} can't be mapped to NLI labels ({e})") from e
        if len(set(labels)) != len(labels):
            raise ValueError(f"{model_dir}: model labels {self.labels} map to duplicate NLI labels {labels}")
        self.labels = labels

    def predict(self, claims: list[str], evidences: list[str]) -> list[dict[str, float]]:
        if len(claims) != len(evidences):
            raise ValueError("claims and evidences must be the same length")
        return self._probs(claims, evidences) if claims else []


class TextClassifier(_Base):
    """Single-text classifier: style baseline or claim detector."""

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        return self._probs(texts, None) if texts else []

    def positive_scores(self, texts: list[str], positive_label: str) -> list[float]:
        return [p[positive_label] for p in self.predict(texts)]
