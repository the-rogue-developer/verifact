"""Check that the ONNX exports give the same answers as PyTorch (pre-registered gates).

    python scripts/check_onnx_parity.py --config configs/serving.yaml

Gates (configs/serving.yaml, parity.gates), per model:
  verifier fp32   max probability difference <= 1e-4 (the export itself is right)
  verifier int8   label agreement >= 99%; macro-F1 within 0.5 points on each set;
                  same side of the 0.6 claim threshold (SUPPORTS and REFUTES) >= 99%
  reranker int8   Spearman >= 0.99 against PyTorch; the relevance-floor decision
                  (score >= min_rerank_score) flips on <= 0.5% of pairs
Selection, gates first and then measured latency (serving.parity.select_variant):
a model serves int8 only if all its int8 gates pass AND it is at least int8_min_speedup
faster than fp32 at the production batch shape (top_k_evidence pairs for the verifier,
one claim's candidates for the re-ranker); otherwise fp32 if its exactness gate passes.
The chosen file must also beat PyTorch's latency, or that model is served by PyTorch.
Macro-F1 averages over the labels present in each set's gold labels.
The models are loaded one at a time, so the peak memory is one model plus the indexes.
An end-to-end check runs every relevance claim through the PyTorch pipeline and the
selected ONNX pipeline and lists any verdict that changes.

Only metrics are written (results/serving/onnx_parity.json): no claim or passage text.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.eval.metrics import decide  # noqa: E402
from verifact.io import read_jsonl  # noqa: E402
from verifact.labels import NLI_LABELS, REFUTES, SUPPORTS  # noqa: E402
from verifact.serving.loader import inference_threads, load_serving_config  # noqa: E402
from verifact.serving.parity import (  # noqa: E402
    choose_sets,
    macro_f1,
    median_ms,
    present_labels,
    select_variant,
    spearman,
)


def sample(path: str, rows: int | None, seed: int) -> list[dict]:
    data = read_jsonl(path)
    return data if rows is None or rows >= len(data) else random.Random(seed).sample(data, rows)


def serving_batches(sets: dict[str, list[dict]], size: int, count: int) -> list[tuple[list[str], list[str]]]:
    """``count`` calls of ``size`` pairs, taken round-robin from every set: the shape the
    verifier sees in production (top_k_evidence pairs for one claim)."""
    pools = [rows for rows in sets.values() if rows]
    picked = [pools[i % len(pools)][i // len(pools)] for i in range(size * count)]
    return [([r["claim"] for r in picked[i:i + size]], [r["evidence"] for r in picked[i:i + size]])
            for i in range(0, len(picked), size)]


def verifier_parity(cfg: dict, threads: int) -> dict:
    """PyTorch, ONNX fp32 and ONNX int8 on every set, loaded ONE AT A TIME.

    Holding all three (~3 GB) plus the retrieval stage's models is what ran the laptop out
    of memory, so each model predicts every set, its probabilities are kept, and it is
    freed before the next one loads."""
    from verifact.models.classifier import Verifier
    from verifact.serving.onnx_backend import OnnxVerifier

    parity, pipeline = cfg["parity"], cfg["pipeline"]
    gates, threshold = parity["gates"], pipeline["pipeline"]["claim_threshold"]
    top_k = pipeline["pipeline"]["top_k_evidence"]
    onnx_dir, expected = cfg["serving"]["onnx"]["verifier"]["dir"], pipeline["verifier"]["sha256"]
    sets = {name: sample(spec["path"], spec["rows"], parity["seed"]) for name, spec in parity["verifier_sets"].items()}
    batches = serving_batches(sets, top_k, parity["latency_calls"])
    loaders = {"pytorch": lambda: Verifier(pipeline["verifier"]["model_dir"], device="cpu"),
               "fp32": lambda: OnnxVerifier(onnx_dir, "fp32", threads=threads, expected_fingerprint=expected),
               "int8": lambda: OnnxVerifier(onnx_dir, "int8", threads=threads, expected_fingerprint=expected)}
    probs, seconds, latency = {}, {}, {}
    for model_name, load in loaders.items():
        model = load()
        probs[model_name], seconds[model_name] = {}, {}
        for set_name, rows in sets.items():
            began = time.perf_counter()
            probs[model_name][set_name] = model.predict([r["claim"] for r in rows], [r["evidence"] for r in rows])
            seconds[model_name][set_name] = (time.perf_counter() - began) / len(rows)
        latency[model_name] = median_ms(lambda batch, model=model: model.predict(*batch), batches)
        print(model_name, "done; ms per", top_k, "pairs:", round(latency[model_name], 1), flush=True)
        del model
        gc.collect()

    def max_diff(a: list[dict], b: list[dict]) -> float:
        return max(max(abs(x[k] - y[k]) for k in NLI_LABELS) for x, y in zip(a, b))

    report, agree_all, threshold_all = {"sets": {}}, [], []
    for set_name, rows in sets.items():
        gold = [r["label"] for r in rows]
        ref, exact, quant = (probs[m][set_name] for m in ("pytorch", "fp32", "int8"))
        ref_labels, exact_labels, q_labels = decide(ref), decide(exact), decide(quant)
        agree = [a == b for a, b in zip(ref_labels, q_labels)]
        same_side = [(a[k] >= threshold) == (b[k] >= threshold) for a, b in zip(ref, quant) for k in (SUPPORTS, REFUTES)]
        agree_all += agree
        threshold_all += same_side
        f1 = {m: macro_f1(gold, labels) for m, labels in (("pytorch", ref_labels), ("fp32", exact_labels),
                                                          ("int8", q_labels))}
        report["sets"][set_name] = {
            "n": len(rows), "labels_in_gold": present_labels(gold),
            "label_agreement": float(np.mean(agree)), "threshold_agreement": float(np.mean(same_side)),
            "fp32_label_agreement": float(np.mean([a == b for a, b in zip(ref_labels, exact_labels)])),
            "macro_f1": f1, "macro_f1_drop_int8": f1["pytorch"] - f1["int8"],
            "max_prob_diff": {"fp32": max_diff(ref, exact), "int8": max_diff(ref, quant)},
            "seconds_per_pair": {m: seconds[m][set_name] for m in loaders},
        }
        print(set_name, json.dumps(report["sets"][set_name]), flush=True)
    report["fp32"] = {"n": sum(len(r) for r in sets.values()),
                      "max_prob_diff": max(s["max_prob_diff"]["fp32"] for s in report["sets"].values())}
    report["int8"] = {"label_agreement": float(np.mean(agree_all)), "threshold_agreement": float(np.mean(threshold_all)),
                      "worst_macro_f1_drop": max(s["macro_f1_drop_int8"] for s in report["sets"].values())}
    report["latency_ms"] = {"pairs_per_call": top_k, "calls": len(batches), "threads": threads,
                            "median": {m: round(v, 1) for m, v in latency.items()}}
    report["gates"] = {
        "fp32_max_prob_diff": report["fp32"]["max_prob_diff"] <= gates["fp32_max_prob_diff"],
        "int8_label_agreement": report["int8"]["label_agreement"] >= gates["int8_label_agreement"],
        "int8_macro_f1_drop": report["int8"]["worst_macro_f1_drop"] <= gates["int8_macro_f1_drop"],
        "int8_threshold_agreement": report["int8"]["threshold_agreement"] >= gates["int8_threshold_agreement"],
    }
    return report


def claim_texts(paths: list[str]) -> list[str]:
    claims = []
    for path in paths:
        data = load_config(path)
        claims += [item["claim"] for item in data.get("demo_claims", [])]
        for items in (data.get("extra_claims") or {}).values():
            claims += list(items)
    return list(dict.fromkeys(claims))


def reranker_parity(cfg: dict, threads: int, claims: list[str]) -> dict:
    from verifact.pipeline.build import build_retriever
    from verifact.retrieval.corpus import passage_text
    from verifact.retrieval.hybrid import CrossEncoderReranker
    from verifact.serving.onnx_backend import OnnxCrossEncoder

    parity, retrieval = cfg["parity"], cfg["pipeline"]["retrieval"]
    floor, top_k = retrieval["min_rerank_score"], cfg["pipeline"]["pipeline"]["top_k_evidence"]
    onnx_dir = cfg["serving"]["onnx"]["reranker"]["dir"]

    with open(parity["kb_pairs"], encoding="utf-8-sig") as handle:
        kb = [(row["claim"], row["passage"]) for row in csv.DictReader(handle)]
    # Fused (BM25 + dense) top-50 candidates for every relevance claim: the pairs the
    # re-ranker actually scores in production.
    first_stage = build_retriever({"retrieval": {**retrieval, "use_reranker": False}})
    candidates = {claim: [(p["id"], passage_text(p)) for p in first_stage.search(claim, retrieval["candidates"])]
                  for claim in claims}
    del first_stage                          # the e5 encoder and FAISS index are not needed below
    gc.collect()
    groups = [[(claim, text) for _, text in items] for claim, items in candidates.items()]
    pairs = kb + [pair for group in groups for pair in group]

    loaders = {"pytorch": lambda: CrossEncoderReranker(retrieval["reranker_model"],
                                                       revision=retrieval.get("reranker_revision")),
               "fp32": lambda: OnnxCrossEncoder(onnx_dir, "fp32", threads=threads),
               "int8": lambda: OnnxCrossEncoder(onnx_dir, "int8", threads=threads)}
    scores, latency = {}, {}
    for name, load in loaders.items():
        model = load()
        scores[name] = model.score_pairs(pairs)
        # One call = one claim's candidates, the production shape.
        latency[name] = median_ms(model.score_pairs, groups)
        print("reranker", name, "ms per claim:", round(latency[name], 1), flush=True)
        del model
        gc.collect()

    def kept(all_scores: list[float]) -> list[set[str]]:
        """Per claim: the passage ids that survive re-ranking (top_k, at or above the floor)."""
        out, offset = [], len(kb)
        for items in candidates.values():
            ranked = sorted(zip((pid for pid, _ in items), all_scores[offset:offset + len(items)]), key=lambda x: -x[1])
            out.append({pid for pid, score in ranked[:top_k] if score >= floor})
            offset += len(items)
        return out

    reference, reference_kept = scores["pytorch"], kept(scores["pytorch"])
    report = {"n_pairs": len(pairs), "kb_pairs": len(kb), "claims": len(claims), "variants": {},
              "latency_ms": {"pairs_per_call": retrieval["candidates"], "calls": len(groups), "threads": threads,
                             "median": {m: round(v, 1) for m, v in latency.items()}}}
    for name in ("fp32", "int8"):
        flips = [(a >= floor) != (b >= floor) for a, b in zip(reference, scores[name])]
        report["variants"][name] = {
            "spearman": spearman(reference, scores[name]),
            "max_abs_diff": float(np.max(np.abs(np.subtract(reference, scores[name])))),
            "floor_flip_rate": float(np.mean(flips)), "floor_flips": int(np.sum(flips)),
            "claims_with_changed_kept_evidence": sum(a != b for a, b in zip(reference_kept, kept(scores[name]))),
        }
        print("reranker", name, json.dumps(report["variants"][name]), flush=True)
    gates = parity["gates"]
    report["gates"] = {f"{name}_spearman": item["spearman"] >= gates["reranker_spearman"]
                       for name, item in report["variants"].items()}
    report["gates"].update({f"{name}_floor_flip_rate": item["floor_flip_rate"] <= gates["reranker_floor_flip_rate"]
                            for name, item in report["variants"].items()})
    return report


def end_to_end(cfg: dict, threads: int, claims: list[str], selected: dict) -> dict:
    """Every relevance claim through the PyTorch pipeline, then the selected ONNX one.

    The two pipelines are built one after the other (each holds an e5 encoder and a
    verifier), and only the verdict and claim labels are kept between them."""
    from verifact.pipeline.build import build_pipeline
    from verifact.serving.onnx_backend import OnnxCrossEncoder, OnnxVerifier

    pipeline_cfg, onnx = cfg["pipeline"], cfg["serving"]["onnx"]

    def run(**models) -> list[tuple[str, list[str]]]:
        pipe = build_pipeline(pipeline_cfg, **models)
        results = [pipe.verify(claim) for claim in claims]
        return [(r.verdict, [c.label for c in r.claims]) for r in results]

    reference = run()
    gc.collect()
    models = {}                              # a model selected as "pytorch" is left to build_pipeline
    if selected["verifier"] != "pytorch":
        models["verifier"] = OnnxVerifier(onnx["verifier"]["dir"], selected["verifier"], threads=threads,
                                          expected_fingerprint=pipeline_cfg["verifier"]["sha256"])
    if selected["reranker"] != "pytorch":
        models["reranker"] = OnnxCrossEncoder(onnx["reranker"]["dir"], selected["reranker"], threads=threads)
    onnx_results = run(**models)
    retrieval = pipeline_cfg["retrieval"]
    return {"messages": len(claims), "selected": selected,
            "retrieval": {key: retrieval.get(key) for key in ("candidates", "rerank_depth", "reranker_max_length",
                                                              "min_rerank_score")},
            "verdict_changes": sum(a[0] != b[0] for a, b in zip(reference, onnx_results)),
            "claim_label_changes": sum(a[1] != b[1] for a, b in zip(reference, onnx_results))}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/serving.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--sets", nargs="*", default=None,
                        help="Only these verifier sets (parity.verifier_sets names). On the deployment host: "
                             "fever_dev hindi_test; fact-check article text is never copied there")
    parser.add_argument("--stages", nargs="*", default=[],
                        choices=["verifier", "reranker", "end_to_end"],
                        help="Stages to redo even if finished. Finished stages are kept in a .partial.json file, so a run "
                             "stopped part-way (e.g. for memory) resumes without redoing them")
    args = parser.parse_args(argv)
    cfg = load_serving_config(args.config, args.set)
    cfg["parity"]["verifier_sets"] = choose_sets(cfg["parity"]["verifier_sets"], args.sets)
    threads = inference_threads(cfg["serving"])
    import torch

    torch.set_num_threads(threads)
    claims = claim_texts(cfg["parity"]["claims_configs"])
    out = Path(cfg["parity"]["output"])
    partial = out.with_suffix(".partial.json")
    done = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {}
    if not done and out.exists():
        # The committed report also holds finished stages. The verifier and re-ranker stages score
        # fixed pairs, so a retrieval change (e.g. rerank_depth) only needs --stages end_to_end.
        previous = json.loads(out.read_text(encoding="utf-8"))
        done = {name: previous[name] for name in ("verifier", "reranker", "end_to_end") if name in previous}

    def stage(name, run, valid=lambda result: True):
        if name in args.stages or name not in done or not valid(done[name]):
            done[name] = run()
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps(done, indent=1), encoding="utf-8")
            gc.collect()
        return done[name]

    verifier = stage("verifier", lambda: verifier_parity(cfg, threads))
    reranker = stage("reranker", lambda: reranker_parity(cfg, threads, claims))
    min_speedup = cfg["parity"]["gates"]["int8_min_speedup"]
    choice = {
        "verifier": select_variant({k: v for k, v in verifier["gates"].items() if k.startswith("int8")},
                                   verifier["gates"]["fp32_max_prob_diff"], verifier["latency_ms"]["median"], min_speedup),
        "reranker": select_variant({k: v for k, v in reranker["gates"].items() if k.startswith("int8")},
                                   reranker["gates"]["fp32_spearman"] and reranker["gates"]["fp32_floor_flip_rate"],
                                   reranker["latency_ms"]["median"], min_speedup),
    }
    selected = {model: item["variant"] for model, item in choice.items()}
    report = {"config": args.config, "threads": threads, "gates": cfg["parity"]["gates"],
              "verifier": verifier, "reranker": reranker, "selected": selected, "selection": choice,
              "end_to_end": stage("end_to_end", lambda: end_to_end(cfg, threads, claims, selected),
                                  valid=lambda result: result["selected"] == selected
                                  and result.get("retrieval") == {key: cfg["pipeline"]["retrieval"].get(key) for key in
                                                                  ("candidates", "rerank_depth", "reranker_max_length",
                                                                   "min_rerank_score")})}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    partial.unlink(missing_ok=True)          # the finished stages now live in the report itself
    print(json.dumps({"selection": choice, "end_to_end": report["end_to_end"]}))
    return report


if __name__ == "__main__":
    main()
