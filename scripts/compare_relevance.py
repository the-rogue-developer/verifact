"""Compare the eight archived/demo claims with the relevance floor off and on."""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verifact.config import load_config  # noqa: E402
from verifact.experiments.manifest import write_metadata  # noqa: E402
from verifact.pipeline.build import build_pipeline  # noqa: E402


def _outcome(result) -> dict:
    return {"verdict": result.verdict, "note": result.note, "claims": [
        {"claim": claim.claim, "label": claim.label, "reason": claim.reason,
         "evidence_id": claim.best_evidence["id"] if claim.best_evidence else None,
         "evidence_title": claim.best_evidence.get("title") if claim.best_evidence else None,
         "retrieved_scores": [{"id": p["id"], "rerank_score": p.get("rerank_score")} for p in
                              (claim.retrieved_passages if claim.retrieved_passages is not None
                               else [j.passage for j in claim.evidence])]}
        for claim in result.claims]}


def compare(pipe, claims: list[dict], threshold: float) -> dict:
    previous_floor = pipe.s.min_rerank_score
    results = []
    try:
        for query in claims:
            pipe.s.min_rerank_score = None
            off = _outcome(pipe.verify(query["claim"]))
            pipe.s.min_rerank_score = threshold
            on = _outcome(pipe.verify(query["claim"]))
            expected = query.get("expected_verdict")
            results.append({**query, "off": off, "on": on, "changed": off["verdict"] != on["verdict"],
                            "regression": expected == off["verdict"] and expected != on["verdict"]})
    finally:
        pipe.s.min_rerank_score = previous_floor
    return {"threshold": threshold, "results": results,
            "regressions": [row["id"] for row in results if row["regression"]]}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/relevance.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)["relevance"]
    pipeline = load_config(cfg["pipeline_config"])
    retrieval = pipeline["retrieval"]
    threshold = cfg["threshold"]
    if threshold is None:
        tuning = json.loads(Path(cfg["tuning_output"]).read_text(encoding="utf-8"))
        if tuning["reranker"]["name"] != retrieval["reranker_model"]:
            parser.error("the tuning report was produced with a different re-ranker")
        tuned_revision = tuning["reranker"]["revision"]
        if retrieval.get("reranker_revision") and retrieval["reranker_revision"] != tuned_revision:
            parser.error("the tuning report was produced with a different re-ranker revision")
        if tuned_revision:
            retrieval["reranker_revision"] = tuned_revision
        threshold = tuning["proposed_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)) or not math.isfinite(threshold):
        parser.error("relevance.threshold must be a finite number")
    # Validate the floor and re-ranker together at pipeline construction.
    retrieval["min_rerank_score"] = threshold
    pipe = build_pipeline(pipeline)
    report = compare(pipe, load_config(cfg["claims_config"])["demo_claims"], threshold)
    report["pipeline_config"] = pipeline
    for row in report["results"]:
        print(f"{row['id']:20} {row['off']['verdict']:17} -> {row['on']['verdict']:17} "
              f"{'REGRESSION' if row['regression'] else 'changed' if row['changed'] else ''}")
    print(f"Correct verdicts lost: {len(report['regressions'])}")
    write_metadata(Path(cfg["demo_output"]), report)
    print(f"Wrote scores and verdicts to {cfg['demo_output']}")
    return report


if __name__ == "__main__":
    main()
