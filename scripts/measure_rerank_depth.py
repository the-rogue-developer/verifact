"""M1.5: how many candidates the cross-encoder re-ranks, latency against quality.

    python scripts/measure_rerank_depth.py            # ~1 hour on the laptop

Grid, limits and rule: configs/serving.yaml, section rerank_depth (fixed before the run).
For every setting (rerank_depth, optional rerank_dense_extra; reranker_max_length fixed) it
measures, against the first setting (today's 50 / 512):
  * single-user latency per message (one request at a time) through the served pipeline
    (ONNX verifier as in serving.onnx, PyTorch cross-encoder), on the laptop (the serving
    thread count) and on a simulated 2-vCPU host (a child process pinned to two logical CPUs);
  * cross-encoder latency per claim;
  * the 290 labelled KB pairs: relevant passages lost / gained as kept evidence, and claims
    whose floor decision changes (evidence kept vs abstain);
  * verdict changes on the 66 parity messages (each listed), and demo verdicts lost.

Settings already in results/serving/rerank_depth.json are not re-timed (their quality numbers are
recomputed and must match). Writes that file: ids and metrics only, no claim or passage text.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.retrieval.hybrid import rerank_pool  # noqa: E402
from verifact.serving.loader import inference_threads, load_serving_config  # noqa: E402
from verifact.serving.parity import median_ms  # noqa: E402
from verifact.serving.rerank_depth import kept_ids, propose, relevance_changes, verdict_changes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def messages(paths: list[str]) -> list[dict]:
    """The parity messages with stable ids: demo claims keep theirs, extra claims get
    <config stem>:<language>-<nn>. Same order and de-duplication as check_onnx_parity.py."""
    out, seen = [], set()
    for path in paths:
        data = load_config(path)
        items = [(c["id"], c["claim"], c.get("expected_verdict")) for c in data.get("demo_claims", [])]
        for lang, claims in (data.get("extra_claims") or {}).items():
            items += [(f"{Path(path).stem}:{lang}-{i:02d}", claim, None) for i, claim in enumerate(claims, 1)]
        for message_id, text, expected in items:
            if text not in seen:
                seen.add(text)
                out.append({"id": message_id, "text": text, "expected": expected})
    return out


def kb_claims(path: str) -> dict[str, dict]:
    claims: dict[str, dict] = {}
    with open(path, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            item = claims.setdefault(row["claim_id"], {"claim": row["claim"], "relevant": set(), "labelled": set(),
                                                       "pairs": []})
            item["labelled"].add(row["passage_id"])
            item["pairs"].append((row["claim"], row["passage"]))
            if row["relevant"].strip().lower() == "yes":
                item["relevant"].add(row["passage_id"])
    return claims


def build(cfg: dict, threads: int, max_length: int):
    """The served pipeline (ONNX verifier per serving.onnx, PyTorch cross-encoder) at max_length."""
    import copy

    import torch

    from verifact.pipeline.build import build_pipeline
    from verifact.serving.onnx_backend import OnnxVerifier

    torch.set_num_threads(threads)
    pipeline_cfg = copy.deepcopy(cfg["pipeline"])
    pipeline_cfg["retrieval"]["reranker_max_length"] = max_length
    onnx = cfg["serving"]["onnx"]["verifier"]
    verifier = None
    if onnx["variant"] != "pytorch":
        verifier = OnnxVerifier(onnx["dir"], onnx["variant"], threads=threads,
                                expected_fingerprint=pipeline_cfg["verifier"]["sha256"])
    return build_pipeline(pipeline_cfg, verifier=verifier)


def setting_name(setting: dict, max_length: int) -> str:
    extra = setting.get("dense_extra")
    return f"{setting['depth']}+{extra}d/{max_length}" if extra else f"{setting['depth']}/{max_length}"


def apply(retriever, setting: dict) -> None:
    retriever.rerank_depth = setting["depth"]
    retriever.rerank_dense_extra = setting.get("dense_extra")


def timed_verify(pipe, items: list[dict]) -> tuple[dict, list[float]]:
    verdicts, times = {}, []
    pipe.verify(items[0]["text"])                       # warm-up (first-call allocations)
    for item in items:
        began = time.perf_counter()
        verdicts[item["id"]] = pipe.verify(item["text"]).verdict
        times.append((time.perf_counter() - began) * 1000)
    return verdicts, times


def summary(times: list[float]) -> dict:
    return {"p50_ms": round(statistics.median(times), 1), "p95_ms": round(float(np.percentile(times, 95)), 1),
            "n": len(times)}


def first_stage(pipe, kb: dict) -> tuple[dict, dict]:
    fused, dense = {}, {}
    for c, item in kb.items():
        ranked, dense_ids = pipe.retriever.first_stage(item["claim"])
        fused[c], dense[c] = [pid for pid, _ in ranked], dense_ids
    return fused, dense


def pools(setting: dict, fused: dict, dense: dict) -> dict[str, list[str]]:
    return {c: rerank_pool(fused[c], dense[c], setting["depth"], setting.get("dense_extra")) for c in fused}


def ce_latency(pipe, kb: dict, pool: dict, claims: list[str]) -> float:
    retriever = pipe.retriever
    groups = [[(kb[c]["claim"], retriever._text(retriever.by_id[pid])) for pid in pool[c]] for c in claims]
    return round(median_ms(retriever.reranker.score_pairs, groups, warmup=1), 1)


def two_vcpu_phase(cfg: dict, out: Path, names: list[str]) -> None:
    """Child process: pinned to spec.two_vcpu.cpus, as many threads as CPUs. Measures only
    ``names`` and merges them into ``out`` (earlier settings in it are kept)."""
    import psutil

    spec = cfg["rerank_depth"]
    cpus = list(spec["two_vcpu"]["cpus"])
    psutil.Process().cpu_affinity(cpus)
    threads = len(cpus)
    items = messages(cfg["parity"]["claims_configs"])[: spec["two_vcpu"]["messages"]]
    kb = kb_claims(cfg["parity"]["kb_pairs"])
    kb = {c: kb[c] for c in list(kb)[: spec["two_vcpu"]["kb_claims"]]}
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"cpus": cpus, "threads": threads,
                                                                                "settings": {}}
    pipe = build(cfg, threads, spec["max_length"])
    fused, dense = first_stage(pipe, kb)
    for setting in spec["settings"]:
        name = setting_name(setting, spec["max_length"])
        if name not in names:
            continue
        apply(pipe.retriever, setting)
        _, times = timed_verify(pipe, items)
        result["settings"][name] = {"message": summary(times),
                                    "ce_ms_per_claim": ce_latency(pipe, kb, pools(setting, fused, dense), list(kb))}
        print("two_vcpu", name, json.dumps(result["settings"][name]), flush=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")      # saved after every setting


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/serving.yaml")
    parser.add_argument("--phase", choices=["all", "two_vcpu"], default="all")
    parser.add_argument("--out", default=None, help="two_vcpu phase only: where to write its JSON")
    parser.add_argument("--names", nargs="*", default=[], help="two_vcpu phase only: the settings to measure")
    parser.add_argument("--smoke", action="store_true",
                        help="3 messages and 3 KB claims, written under artifacts/: checks the script, measures nothing")
    args = parser.parse_args(argv)
    cfg = load_serving_config(args.config)
    spec = cfg["rerank_depth"]
    if args.smoke:
        spec.update(output="artifacts/rerank_depth_smoke.json", latency_kb_claims=2, smoke=3)
        spec["two_vcpu"].update(messages=2, kb_claims=2)
    if args.phase == "two_vcpu":
        two_vcpu_phase(cfg, Path(args.out), args.names)
        return {}

    pipeline_cfg, max_length = cfg["pipeline"], spec["max_length"]
    floor, top_k = pipeline_cfg["retrieval"]["min_rerank_score"], pipeline_cfg["pipeline"]["top_k_evidence"]
    threads = inference_threads(cfg["serving"])
    items = messages(cfg["parity"]["claims_configs"])[: spec.get("smoke")]
    kb = kb_claims(cfg["parity"]["kb_pairs"])
    if spec.get("smoke"):
        kb = dict(list(kb.items())[: spec["smoke"]])
    names = [setting_name(s, max_length) for s in spec["settings"]]
    base_name = names[0]                               # the first setting is the baseline (today's 50/512)

    # Settings already in the report keep their measured latency and verdict changes (no re-timing).
    # Progress of this run is saved after every setting, so a stopped run resumes. Both checkpoint
    # files are under artifacts/ (git-ignored) and hold ids, scores and timings only.
    out = Path(spec["output"])
    reported = ({item["name"]: item for item in json.loads(out.read_text(encoding="utf-8"))["settings"]}
                if out.exists() else {})
    partial = ROOT / "artifacts" / (out.stem + ".partial.json")
    saved = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {}
    laptop, scores, base_verdicts = saved.get("laptop", {}), saved.get("scores"), saved.get("base_verdicts")
    fused, dense = saved.get("fused"), saved.get("dense")
    todo = [s for s, name in zip(spec["settings"], names) if name not in reported and name not in laptop]

    def save() -> None:
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps({"fused": fused, "dense": dense, "scores": scores, "laptop": laptop,
                                       "base_verdicts": base_verdicts}), encoding="utf-8")

    need_pipe = todo or scores is None or base_verdicts is None
    pipe = None
    if need_pipe:
        pipe = build(cfg, threads, max_length)
        retriever = pipe.retriever
        if scores is None:
            # Every KB claim's whole candidate set (fused 50 + the dense extras any setting uses) is
            # scored once; each setting's pool is a subset. A pair's fp32 score does not depend on
            # which other pairs share its batch, so the cut is exact.
            fused, dense = first_stage(pipe, kb)
            extra = max(s.get("dense_extra") or 0 for s in spec["settings"])
            scores = {}
            for c, item in kb.items():
                ids = rerank_pool(fused[c], dense[c], len(fused[c]), extra)
                values = retriever.reranker.score_pairs([(item["claim"], retriever._text(retriever.by_id[pid]))
                                                         for pid in ids])
                scores[c] = dict(zip(ids, values))
            save()
        if base_verdicts is None:
            apply(retriever, spec["settings"][0])
            base_verdicts = laptop[base_name]["verdicts"] if base_name in laptop else timed_verify(pipe, items)[0]
            save()
        for setting in todo:
            name = setting_name(setting, max_length)
            apply(retriever, setting)
            verdicts, times = timed_verify(pipe, items)
            laptop[name] = {"verdicts": verdicts, "message": summary(times),
                            "ce_ms_per_claim": ce_latency(pipe, kb, pools(setting, fused, dense),
                                                          list(kb)[: spec["latency_kb_claims"]])}
            print("laptop", name, json.dumps(laptop[name]["message"]), laptop[name]["ce_ms_per_claim"], flush=True)
            save()
        del pipe, retriever
        gc.collect()

    child_out = ROOT / "artifacts" / (out.stem + ".two_vcpu.json")
    small_done = json.loads(child_out.read_text(encoding="utf-8"))["settings"] if child_out.exists() else {}
    missing = [n for n in names if n not in reported and n not in small_done]
    if missing:
        subprocess.run([sys.executable, __file__, "--config", args.config, "--phase", "two_vcpu", "--out", str(child_out),
                        "--names", *missing] + (["--smoke"] if args.smoke else []), cwd=ROOT, check=True)
    small = json.loads(child_out.read_text(encoding="utf-8"))

    kept = {name: {c: kept_ids(pool, scores[c], len(pool), top_k, floor) for c, pool in pools(s, fused, dense).items()}
            for s, name in zip(spec["settings"], names)}
    base_kept = kept[base_name]
    expected = {item["id"]: item["expected"] for item in items}
    settings = []
    for setting, name in zip(spec["settings"], names):
        old = reported.get(name)
        if old is not None:              # measured in an earlier run: keep its timings and verdict changes
            timing = {key: old[key] for key in ("laptop_single_user", "laptop_ce_ms_per_claim", "two_vcpu_single_user",
                                                "two_vcpu_ce_ms_per_claim", "cost_ms")}
            verdict = {key: old[key] for key in ("verdict_changes", "lost_demo_verdicts")}
        else:
            timing = {"laptop_single_user": laptop[name]["message"], "laptop_ce_ms_per_claim": laptop[name]["ce_ms_per_claim"],
                      "two_vcpu_single_user": small["settings"][name]["message"],
                      "two_vcpu_ce_ms_per_claim": small["settings"][name]["ce_ms_per_claim"],
                      "cost_ms": small["settings"][name]["message"]["p50_ms"]}
            verdict = verdict_changes(base_verdicts, laptop[name]["verdicts"], expected)
        pool_sizes = [len(pool) for pool in pools(setting, fused, dense).values()]
        settings.append({
            "name": name, "depth": setting["depth"], "dense_extra": setting.get("dense_extra"), "max_length": max_length,
            "mean_pairs_reranked": round(float(np.mean(pool_sizes)), 1), **timing,
            # The relevance floor acts per pair and a pair's score does not change with the setting, so
            # pair-level floor flips are 0 by construction. What can change is whether a claim keeps any
            # evidence at all (an abstention, "no relevant evidence").
            "floor_abstain_changes": sorted(c for c in kb if bool(kept[name][c]) != bool(base_kept[c])),
            **relevance_changes(base_kept, kept[name], {c: kb[c]["relevant"] for c in kb},
                                {c: kb[c]["labelled"] for c in kb}),
            **verdict})
        if old is not None and old.get("lost_relevant") != settings[-1]["lost_relevant"]:
            # Recomputed from fresh scores; it must match the earlier run, or the runs are not comparable.
            raise SystemExit(f"{name}: lost_relevant differs from the earlier run ({old['lost_relevant']} vs "
                             f"{settings[-1]['lost_relevant']}); delete {out} and measure every setting again")
    proposal = propose(settings, spec["rule"], "cost_ms")
    report = {"config": args.config, "baseline": base_name, "rule": spec["rule"], "proposal": proposal,
              "laptop_threads": threads, "two_vcpu": {"cpus": small["cpus"], "threads": small["threads"],
                                                     "messages": spec["two_vcpu"]["messages"],
                                                     "kb_claims": spec["two_vcpu"]["kb_claims"]},
              "messages": len(items), "kb_claims": len(kb),
              "kb_relevant": sum(len(c["relevant"]) for c in kb.values()),
              "kb_relevant_kept_at_baseline": sum(len(set(base_kept[c]) & kb[c]["relevant"]) for c in kb),
              "settings": settings}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    partial.unlink(missing_ok=True)
    print(json.dumps(proposal, indent=1))
    return report


if __name__ == "__main__":
    main()
