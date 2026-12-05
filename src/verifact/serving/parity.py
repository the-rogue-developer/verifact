"""Helpers for scripts/check_onnx_parity.py: metrics, latency and the variant choice.

Kept in the package (not the script) so the selection rule is unit-tested.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

import numpy as np

from ..eval.metrics import classification_metrics
from ..labels import NLI_LABELS


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def present_labels(gold: list[str], labels: list[str] = NLI_LABELS) -> list[str]:
    """The labels that occur in ``gold``, in model order.

    Why: a set with no NOT ENOUGH INFO rows (test_time) would otherwise average in an
    F1 of 0 for that class and report ~0.64 instead of ~0.94. Same rule as
    ``models.train_classifier.present_labels``."""
    found = set(gold)
    return [label for label in labels if label in found] or list(labels)


def macro_f1(gold: list[str], predicted: list[str]) -> float:
    return classification_metrics(gold, predicted, present_labels(gold))["macro_f1"]


def median_ms(run: Callable[[object], object], batches: list, warmup: int = 3) -> float:
    """Median wall time of ``run(batch)`` over ``batches``, after ``warmup`` untimed calls.

    The median, not the mean: one slow call (a page fault, another process) should
    not decide which file is served."""
    for batch in batches[:warmup]:
        run(batch)
    times = []
    for batch in batches:
        began = time.perf_counter()
        run(batch)
        times.append((time.perf_counter() - began) * 1000)
    return statistics.median(times)


def select_variant(int8_gates: dict[str, bool], fp32_ok: bool, latency_ms: dict[str, float],
                   min_speedup: float) -> dict:
    """What a model is served with: "int8", "fp32" (ONNX files) or "pytorch".

    Gates first, then measured latency at the production batch shape:
      * int8 only if every int8 gate passes AND it is at least ``min_speedup`` faster
        than fp32; a smaller gain is not worth probabilities that differ from the
        trained model's.
      * otherwise fp32 if its exactness gate passes (int8 is quantised from the fp32
        graph, so a wrong fp32 export rules out both).
      * the chosen ONNX file must also be faster than PyTorch, or PyTorch is served:
        ONNX is only here for speed."""
    speedup = 1 - latency_ms["int8"] / latency_ms["fp32"] if latency_ms.get("fp32") else 0.0
    gates_ok = bool(int8_gates) and all(int8_gates.values())
    if not fp32_ok:
        choice, reason = "pytorch", "the fp32 export fails its exactness gate, so no ONNX file is trusted"
    elif gates_ok and speedup >= min_speedup:
        choice, reason = "int8", f"int8 gates pass and it is {speedup:.0%} faster than fp32"
    elif not gates_ok:
        choice, reason = "fp32", "an int8 gate fails"
    else:
        choice, reason = "fp32", f"int8 is only {speedup:.0%} faster than fp32 (needs >= {min_speedup:.0%})"
    torch_ms = latency_ms.get("pytorch")
    if choice != "pytorch" and torch_ms is not None and latency_ms[choice] >= torch_ms:
        reason = (f"{reason}; but ONNX {choice} ({latency_ms[choice]:.0f} ms) is not faster than "
                  f"PyTorch ({torch_ms:.0f} ms)")
        choice = "pytorch"
    return {"variant": choice, "reason": reason, "int8_speedup_vs_fp32": round(speedup, 4)}


def choose_sets(verifier_sets: dict[str, dict], names: list[str] | None) -> dict[str, dict]:
    """The verifier sets to check: all of them, or only the named ones (in config order).

    On the deployment host only sets that may be copied there are named (FEVER dev and the Hindi
    test): fact-check article text never leaves the laptop, so test_time is not even read."""
    if not names:
        return dict(verifier_sets)
    unknown = sorted(set(names) - set(verifier_sets))
    if unknown:
        raise ValueError(f"unknown verifier sets {unknown}; configured: {sorted(verifier_sets)}")
    return {name: spec for name, spec in verifier_sets.items() if name in names}
