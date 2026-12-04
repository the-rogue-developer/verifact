import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from verifact.config import load_config
from verifact.eval.evidence_diagnostics import score_evidence
from verifact.experiments import factcheck_matrix
from verifact.io import read_jsonl, write_jsonl
from verifact.labels import NEI, REFUTES, SUPPORTS

ROOT = Path(__file__).resolve().parents[1]


def pair(index, label, prefix, lang="en", text=None):
    return {"id": f"{prefix}-{index}", "claim": f"{prefix} claim {index}", "label": label, "lang": lang,
            "evidence": text or f"{prefix} evidence {index}"}


def test_verdict_ablation_and_language_shuffle():
    rows = [
        pair(1, REFUTES, "a", "en", "This is FALSE, but falsehood remains."),
        pair(2, SUPPORTS, "b", "en", "True information can be verified."),
        pair(3, REFUTES, "c", "hi", "यह झूठा है। लेकिन झूठापन अलग शब्द है।"),
        pair(4, SUPPORTS, "d", "hi", "यह सच है।"),
        pair(5, SUPPORTS, "e", "hi-Latn", "Yeh sach hai."),
    ]
    observed = []

    class Verifier:
        tokenizer = SimpleNamespace(mask_token="[MASK]")
        labels = [REFUTES, SUPPORTS]

        def predict(self, claims, evidence):
            assert claims == [row["claim"] for row in rows]
            observed.append(evidence)
            return [{REFUTES: 1.0} if " is false," in text.casefold() or " झूठा " in text
                    else {SUPPORTS: 1.0} for text in evidence]

    diagnostic = load_config(ROOT / "configs" / "nli_factcheck.yaml")["matrix"]["diagnostic"]
    scores = score_evidence(Verifier(), rows, two_way=True, diagnostic=diagnostic)
    assert observed[1][0] == "This is [MASK], but falsehood remains."
    assert observed[1][2] == "यह [MASK] है। लेकिन झूठापन अलग शब्द है।"
    assert observed[1][4] == "Yeh [MASK] hai."
    assert observed[2] == [rows[index]["evidence"] for index in [1, 0, 3, 2, 4]]
    assert scores["original"]["macro_f1"] == 1
    assert scores["masked_verdicts"]["macro_f1_drop"] > 0
    assert scores["masked_verdicts"]["changed_evidence_rows"] == 5
    assert scores["shuffled_evidence"]["changed_evidence_rows"] == 4


def test_matrix_trains_two_matched_arms_from_same_tiny_parent(tmp_path, tiny_nli_model_dir, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    config = load_config(ROOT / "configs" / "nli_factcheck.yaml")
    config["matrix"].update(root=str(tmp_path / "persistent"), scratch=str(tmp_path / "scratch"),
                            checkpoint_template=str(tmp_path / "seed-{seed}" / "best"),
                            checkpoint_gib=0, final_model_gib=0, reserve_gib=0,
                            evaluation_batch_size=4)
    config["model"]["max_length"] = 32
    config["train"].update(epochs=1, batch_size=2, eval_batch_size=2, checkpoint_steps=1,
                           fp16=False, final_fp16=False, num_workers=0)
    parent = tmp_path / "seed-42" / "best"
    shutil.copytree(tiny_nli_model_dir, parent)
    train = [pair(1, SUPPORTS, "train"), pair(2, REFUTES, "train")]
    dev = [pair(1, SUPPORTS, "dev", text="The date is correct."), pair(2, REFUTES, "dev", text="This is false.")]
    hindi = [pair(1, REFUTES, "hindi", "hi", text="यह झूठा है।")]
    frames = {name: hindi if name == "xfact_hindi" else dev for name in factcheck_matrix.EVALUATIONS}
    frames["test_time"] = [{**row, "overlap_bucket": bucket} for row, bucket in zip(dev, ["low", "high"])]
    for name in ("fever_dev", "hindi_test"):  # 3-way regression sets carry NEI
        frames[name] = dev + [pair(3, NEI, name, text="The weather was pleasant.")]
    paths = {}
    for name, rows in {**frames, "train": train, "dev": dev}.items():
        path = tmp_path / "input" / f"{name}.jsonl"
        write_jsonl(rows, path)
        paths[name] = path
    control_pool = {label: [pair(i, label, label) for i in range(4)] for label in (SUPPORTS, REFUTES)}
    baselines = {kind: {name: {"accuracy": 0.5, "macro_f1": 0.4, "majority_rate": 0.5}
                        for name in factcheck_matrix.TWO_WAY} for kind in ("claim_only", "overlap_only")}
    data = {"files": paths, "train": train, "held_out": frames, "text_only_baselines": baselines,
            "control_pool": control_pool, "reference_hashes": {"fixture": "test"}}
    results = factcheck_matrix.run_matrix(config, data, [42])
    assert set(results[42]) == {"baseline", "factcheck", "control"}
    assert results[42]["factcheck"]["test_publisher"]["masked_verdicts"]["changed_evidence_rows"] == 2
    assert {row["label"] for row in read_jsonl(tmp_path / "scratch" / "control" / "42.jsonl")} == {
        SUPPORTS, REFUTES,
    }
    job = tmp_path / "persistent" / "stage3" / "seed-42"
    assert all((job / arm / "trained.json").is_file() for arm in ("factcheck", "control"))
    assert (job / "baseline" / "evaluated.json").is_file()
    report = (job.parent / "RESULTS.md").read_text(encoding="utf-8")
    assert "paired by seed" in report
    assert report.index("xfact_test / original / macro_f1") < report.index("### All metrics")
    assert "| test_time / accuracy | 0.5000 | 0.5000 | 0.5000 |" in report
    assert "### Is the X-Fact gain real?" in report and "Verdict:" in report
    assert "predicted_refutes_rate" in results[42]["factcheck"]["xfact_hindi"]["original"]
    bucketed = results[42]["factcheck"]["test_time"]["original"]
    assert bucketed["overlap_low/n"] == 1 and bucketed["overlap_high/n"] == 1
    assert "overlap_low/n" not in results[42]["factcheck"]["test_publisher"]["original"]
    for name in ("fever_dev", "hindi_test"):
        assert {f"{NEI}/precision", f"{NEI}/recall"} <= set(results[42]["factcheck"][name]["original"])
    assert f"{NEI}/recall" not in results[42]["factcheck"]["test_time"]["original"]
    assert f"| fever_dev / original / {NEI}/recall |" in report
    assert factcheck_matrix.run_matrix(config, data, [42]) == results


def test_matrix_rejects_pilot_input_before_loading_datasets(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps({"profile": "pilot"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Pilot data is for review"):
        factcheck_matrix.prepare_inputs(tmp_path, {}, tmp_path / "generated")


def test_bucket_metrics_report_accuracy_and_recall_per_overlap_bucket():
    rows = [pair(1, SUPPORTS, "a"), pair(2, REFUTES, "b"), pair(3, REFUTES, "c"), pair(4, SUPPORTS, "d")]

    class Verifier:
        labels = [REFUTES, SUPPORTS]

        def predict(self, claims, evidence):
            return [{SUPPORTS: 1.0}] * len(claims)

    scores = score_evidence(Verifier(), rows, two_way=True, buckets=["low", "low", "high", "high"])
    buckets = scores["original"]["by_bucket"]
    assert buckets["low"] == {"n": 2, "label_counts": {SUPPORTS: 1, REFUTES: 1}, "accuracy": 0.5,
                              "recall": {SUPPORTS: 1.0, REFUTES: 0.0}}
    assert buckets["high"]["accuracy"] == 0.5
    with pytest.raises(ValueError, match="one bucket per row"):
        score_evidence(Verifier(), rows, two_way=True, buckets=["low"])


def test_text_diagnostics_tag_two_way_rows_and_score_both_baselines():
    shared = "apple brick cedar delta"
    train = [{"claim": f"apple brick cedar delta {i}", "evidence": shared, "label": SUPPORTS} for i in range(20)]
    train += [{"claim": f"eagle flint grove heron {i}", "evidence": shared, "label": REFUTES} for i in range(20)]
    evaluation = {name: train[18:22] for name in factcheck_matrix.EVALUATIONS}
    settings = {"edges": [0.5, 0.8], "names": ["low", "mid", "high"], "stopwords": set(),
                "claim_only": load_config(ROOT / "configs" / "factcheck_data.yaml")["claim_only_baseline"]}
    tagged, baselines = factcheck_matrix.text_diagnostics(train, evaluation, settings)
    assert [row["overlap_bucket"] for row in tagged["test_time"]] == ["high", "high", "low", "low"]
    assert "overlap_bucket" not in tagged["fever_dev"][0]
    assert set(baselines["overlap_only"]) >= set(factcheck_matrix.TWO_WAY)
    assert baselines["overlap_only"]["test_time"]["accuracy"] == 1.0
    with pytest.raises(ValueError, match="one more name"):
        factcheck_matrix.text_diagnostics(train, evaluation, {**settings, "names": ["low", "high"]})


def _arm(refutes, supports, f1, shuffled_f1, hindi_refutes):
    def two_way(gold_rate):
        original = {"accuracy": f1, "macro_f1": f1, f"{SUPPORTS}/recall": supports, f"{REFUTES}/recall": refutes,
                    "predicted_refutes_rate": 0.5, "gold_refutes_rate": gold_rate}
        return {"original": original, "shuffled_evidence": {**original, "macro_f1": shuffled_f1}}

    hindi = {"refutes_recall": hindi_refutes, "predicted_refutes_rate": hindi_refutes, "gold_refutes_rate": 1.0}
    return {"xfact_test": two_way(0.6), "xfact_ood": two_way(0.5),
            "xfact_hindi": {"original": hindi, "shuffled_evidence": hindi}}


def _seeds(stage3):
    task12 = _arm(0.50, 0.60, 0.55, 0.45, 0.30)
    return {seed: {"baseline": task12, "factcheck": stage3, "control": task12} for seed in (42, 13)}


CHECK = {"max_supports_recall_drop": 0.05, "min_shuffle_macro_f1_drop": 0.05}


def test_xfact_check_passes_a_gain_that_uses_the_evidence():
    report = factcheck_matrix.render_report(_seeds(_arm(0.62, 0.58, 0.62, 0.48, 0.55)), None, CHECK)
    assert "| REFUTES recall up | PASS (0.1200 ± 0.0000) | PASS (0.1200 ± 0.0000) | PASS (0.2500 ± 0.0000) |" in report
    assert "Verdict: xfact_test gain real; xfact_ood gain real; xfact_hindi gain real." in report
    assert report.index("### Is the X-Fact gain real?") < report.index("### All metrics")


def test_xfact_check_rejects_rumour_style_refutes_shortcut():
    # REFUTES recall rises, but SUPPORTS recall collapses and shuffled evidence scores just as well.
    report = factcheck_matrix.render_report(_seeds(_arm(0.90, 0.20, 0.56, 0.55, 0.85)), None, CHECK)
    assert "| SUPPORTS recall not collapsing | FAIL (-0.4000 ± 0.0000)" in report
    assert "| Shuffled evidence clearly worse | FAIL (0.0100 ± 0.0000)" in report
    # Hindi REFUTES recall went up, but it cannot count as real while X-Fact test fails.
    assert "xfact_hindi gain NOT shown to be real" in report


def test_xfact_section_lists_both_baselines_with_recall_and_shuffle():
    from verifact.experiments.factcheck_nli import _baseline_scores

    scores = _baseline_scores([SUPPORTS, REFUTES, REFUTES, REFUTES], [REFUTES, REFUTES, REFUTES, SUPPORTS])
    assert scores["recall"] == {SUPPORTS: 0.0, REFUTES: 2 / 3}
    assert (scores["predicted_refutes_rate"], scores["gold_refutes_rate"]) == (0.75, 0.75)
    hindi = _baseline_scores([REFUTES, REFUTES], [REFUTES, SUPPORTS])
    assert hindi["recall"] == {REFUTES: 0.5}
    baselines = {"claim_only": {name: scores for name in ("xfact_test", "xfact_ood")} | {"xfact_hindi": hindi},
                 "overlap_only": {name: {**scores, "shuffled_evidence": scores} for name in ("xfact_test", "xfact_ood")}
                 | {"xfact_hindi": {**hindi, "shuffled_evidence": hindi}}}
    report = factcheck_matrix.render_report(_seeds(_arm(0.62, 0.58, 0.62, 0.48, 0.55)), baselines, CHECK)
    assert "| Claim-only | 0.0000 | 0.6667 | 0.7500 |" in report and "same (ignores evidence)" in report
    assert "| Claim-only | n/a | 0.5000 |" in report  # X-Fact Hindi: no SUPPORTS
    assert "| Overlap-only | 0.0000 | 0.6667 | 0.7500 |" in report
    # Stage 3 Hindi REFUTES recall 0.55 vs the claim-only baseline's 0.50.
    assert "| REFUTES recall vs claim-only baseline (context, not judged) | -0.0467 ± 0.0000 | -0.0467 ± 0.0000 | 0.0500 ± 0.0000 |" in report


def test_stage3b_matrix_trains_given_arms_and_judges_success_criteria(tmp_path, tiny_nli_model_dir, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    config = load_config(ROOT / "configs" / "nli_factcheck_rehearsal.yaml")
    config["matrix"].update(root=str(tmp_path / "persistent"), scratch=str(tmp_path / "scratch"),
                            checkpoint_template=str(tmp_path / "seed-{seed}" / "best"),
                            checkpoint_gib=0, final_model_gib=0, reserve_gib=0, evaluation_batch_size=4)
    config["model"]["max_length"] = 32
    config["train"].update(epochs=1, batch_size=2, eval_batch_size=2, checkpoint_steps=1,
                           fp16=False, final_fp16=False, num_workers=0)
    shutil.copytree(tiny_nli_model_dir, tmp_path / "seed-42" / "best")
    nei = pair(3, NEI, "nei", text="The weather was pleasant.")
    dev = [pair(1, SUPPORTS, "dev", text="The date is correct."), pair(2, REFUTES, "dev", text="This is false.")]
    frames = {name: [pair(1, REFUTES, "hindi", "hi", text="यह झूठा है।")] if name == "xfact_hindi" else dev
              for name in factcheck_matrix.EVALUATIONS}
    for name in ("fever_dev", "hindi_test", "test_time_3way"):
        frames[name] = dev + [nei]
    arms = {"factcheck": [pair(1, SUPPORTS, "train"), pair(2, REFUTES, "train"), nei],
            "control": [pair(1, SUPPORTS, "fever"), pair(2, REFUTES, "fever"), pair(4, NEI, "fever")]}
    paths = {}
    for name, rows in {**frames, "dev": dev + [nei], **{f"arm_{arm}": rows for arm, rows in arms.items()}}.items():
        paths[name] = tmp_path / "input" / f"{name}.jsonl"
        write_jsonl(rows, paths[name])
    rehearsal = {"mix": {"total": 3, "parts": {"factcheck": 3, "fever": 0, "hindi": 0},
                         "labels": {"factcheck": {SUPPORTS: 1, REFUTES: 1, NEI: 1}}, "control_replacement": {}},
                 "overlap": {"mix": {NEI: {"n": 1, "mean": 0.0, "deciles": [0.0] * 9}}},
                 "overlap_only_3way": {"mix": {"combined_dev": {"majority_rate": 0.4, "macro_f1": 0.3,
                                                                "recall": {NEI: 0.2}, "precision": {NEI: 0.5}}}}}
    data = {"files": {name: path for name, path in paths.items() if not name.startswith("arm_")},
            "arm_files": {arm: paths[f"arm_{arm}"] for arm in arms}, "train": arms["factcheck"],
            "held_out": frames, "reference_hashes": {"fixture": "test"}, "rehearsal_report": rehearsal}
    results = factcheck_matrix.run_matrix(config, data, [42])
    scores = results[42]["factcheck"]
    assert {f"{NEI}/recall", f"{NEI}/support"} <= set(scores["test_time_3way"]["original"])
    report = (tmp_path / "persistent" / "stage3b" / "RESULTS.md").read_text(encoding="utf-8")
    assert report.startswith("## Stage 3b matched continuations")
    assert report.index("### Success criteria") < report.index("### X-Fact primary metrics")
    assert "Verdict: Stage 3b" in report and "Matched control" in report
    assert "3-way overlap-only baseline" in report and "test_time with NEI pairs" in report
