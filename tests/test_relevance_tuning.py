import csv
import json
import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

from verifact.eval.relevance import fever_pairs, tune_floor
from verifact.labels import REFUTES, SUPPORTS
from verifact.io import write_jsonl
from verifact.pipeline.pipeline import VeriFactPipeline

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    return runpy.run_path(str(ROOT / "scripts" / f"{name}.py"))["main"]


def test_fever_builder_balances_refutations_and_matches_unrelated_claims():
    inputs = {
        "en": [
            {"id": "apollo", "lang": "en", "source": "fever", "label": SUPPORTS,
             "claim": "Apollo reached the Moon", "evidence": "Apollo reached the Moon in 1969."},
            {"id": "sahara", "lang": "en", "source": "fever", "label": REFUTES,
             "claim": "Sahara lies in Asia", "evidence": "Sahara lies in Africa."},
            {"id": "ranchi", "lang": "en", "source": "fever", "label": SUPPORTS,
             "claim": "Ranchi anchors Jharkhand", "evidence": "Ranchi anchors Jharkhand."},
            {"id": "everest", "lang": "en", "source": "fever", "label": REFUTES,
             "claim": "Everest rises above Japan", "evidence": "Everest rises above Nepal."},
        ],
        "hi": [
            {"id": "ra", "lang": "hi", "source": "fever-mt", "label": SUPPORTS,
             "claim": "रांची झारखंड की राजधानी है", "evidence": "रांची झारखंड की राजधानी है"},
            {"id": "ta", "lang": "hi", "source": "fever-mt", "label": REFUTES,
             "claim": "ताजमहल मुंबई में है", "evidence": "ताजमहल आगरा में मौजूद है"},
            {"id": "mars", "lang": "hi", "source": "fever-mt", "label": SUPPORTS,
             "claim": "मंगलयान मंगल ग्रह पहुँचा", "evidence": "मंगलयान मंगल ग्रह पहुँचा"},
            {"id": "water", "lang": "hi", "source": "fever-mt", "label": REFUTES,
             "claim": "पानी पचास डिग्री पर उबलता", "evidence": "पानी सौ डिग्री पर उबलता"},
        ],
    }
    options = {"seed": 42, "positives_per_label": 3, "negative_candidates": 5, "max_donor_token_overlap": 0.2}
    result = fever_pairs(inputs, **options)
    assert result == fever_pairs(inputs, **options)
    assert len(result) == 16
    for language in inputs:
        positive, negative = [row for row in result if row["language"] == language and row["relevant"]], [
            row for row in result if row["language"] == language and not row["relevant"]]
        assert {p["evidence_type"] for p in positive} == {SUPPORTS, REFUTES}
        assert len(negative) == 4
        assert all(row["claim"] != row["donor_claim"] for row in negative)
        assert all(row["passage"] != next(p["passage"] for p in positive if p["claim"] == row["claim"])
                   for row in negative)


def test_fever_builder_skips_missing_optional_language_but_not_required(tmp_path, capsys):
    from verifact.io import read_jsonl

    en = tmp_path / "en.jsonl"
    write_jsonl([
        {"id": "apollo", "lang": "en", "source": "fever", "label": SUPPORTS,
         "claim": "Apollo reached the Moon", "evidence": "Apollo reached the Moon in 1969."},
        {"id": "sahara", "lang": "en", "source": "fever", "label": REFUTES,
         "claim": "Sahara lies in Asia", "evidence": "Sahara lies in Africa."},
        {"id": "ranchi", "lang": "en", "source": "fever", "label": SUPPORTS,
         "claim": "Ranchi anchors Jharkhand", "evidence": "Ranchi anchors Jharkhand."},
        {"id": "everest", "lang": "en", "source": "fever", "label": REFUTES,
         "claim": "Everest rises above Japan", "evidence": "Everest rises above Nepal."},
    ], en)
    missing = tmp_path / "no_such_hindi_dev.jsonl"
    out = tmp_path / "pairs.jsonl"
    common = [f"relevance.fever_pairs={out.as_posix()}", "relevance.positives_per_label=2"]

    _script("build_relevance_set")(["fever", "--set", *common, f"relevance.fever_inputs.en={en.as_posix()}",
                                    f"relevance.fever_inputs.hi={missing.as_posix()}"])
    assert "WARNING" in capsys.readouterr().err
    rows = read_jsonl(out)
    assert rows and {r["language"] for r in rows} == {"en"}

    # English is not optional: a missing English file must stop the script.
    with pytest.raises(SystemExit):
        _script("build_relevance_set")(["fever", "--set", *common, f"relevance.fever_inputs.en={missing.as_posix()}"])


def test_tuner_keeps_equal_scores_together_and_reports_polarity():
    rows = [{"relevant": True, "language": "en", "evidence_type": SUPPORTS},
            {"relevant": True, "language": "hi", "evidence_type": REFUTES},
            {"relevant": False, "language": "hi-Latn"},
            {"relevant": False, "language": "hi"}]
    result = tune_floor(rows, [0.9, -0.2, -0.2, -0.8])
    assert result["threshold"] == -0.2
    assert result["f1"] == pytest.approx(0.8)
    assert result["by_evidence_type"][REFUTES]["recall"] == 1
    assert result["by_evidence_type"][SUPPORTS]["precision"] == 0.5
    assert result["score_distribution"]["hi-Latn"]["irrelevant"]["median"] == -0.2
    assert result["score_distribution"]["hi-Latn"]["relevant"] == {"n": 0}


def test_kb_export_includes_all_languages_and_empty_annotation(tmp_path, monkeypatch):
    from verifact.pipeline import build

    retriever = Mock()
    retriever.search.return_value = [{"id": "p", "title": "Title", "text": "Body"}]
    monkeypatch.setattr(build, "build_retriever", lambda _: retriever)
    output = tmp_path / "manual.csv"
    _script("build_relevance_set")(["kb", "--set", f"relevance.kb_pairs={output.as_posix()}"])
    with output.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 58
    assert {r["language"] for r in rows} == {"en", "hi", "hi-Latn"}
    assert all(r["relevant"] == "" and r["passage"] == "Title. Body" for r in rows)
    assert sum(r["claim_id"].startswith("demo-") for r in rows) == 8
    assert all(call.kwargs == {"k": 5} for call in retriever.search.call_args_list)
    with pytest.raises(SystemExit):
        _script("build_relevance_set")(["kb", "--set", f"relevance.kb_pairs={output.as_posix()}"])


def test_tune_cli_logs_three_thresholds_using_fixture_scores(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from verifact.experiments import tracking
    from verifact.retrieval import hybrid

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setattr(tracking, "_commit_for_model", lambda *_: "b" * 40)
    ranker = Mock()
    ranker.score_pairs.side_effect = lambda pairs: [float(text) for _, text in pairs]
    monkeypatch.setattr(hybrid, "CrossEncoderReranker", lambda *args, **kwargs: ranker)
    fever = tmp_path / "fever.jsonl"
    kb = tmp_path / "kb.csv"
    out = tmp_path / "tuning.json"
    store = tmp_path / "mlruns"
    write_jsonl([{"claim": "c1", "language": "en", "passage": "0.8", "relevant": True, "evidence_type": REFUTES},
                 {"claim": "c2", "language": "en", "passage": "0.2", "relevant": False}], fever)
    kb.write_text("claim,language,passage,relevant\nhi,hi,0.4,yes\nhl,hi-Latn,0.1,no\n", encoding="utf-8")
    args = ["--set", f"relevance.fever_pairs={fever.as_posix()}", f"relevance.kb_pairs={kb.as_posix()}",
            f"relevance.tuning_output={out.as_posix()}", f"tracking.directory={store.as_posix()}"]
    result = _script("tune_relevance")(args)

    assert result == json.loads(out.read_text(encoding="utf-8"))
    assert result["fever"]["threshold"] == 0.8
    assert result["kb"]["threshold"] == result["proposed_threshold"] == 0.4
    assert result["combined"]["threshold"] == 0.4
    client = mlflow.MlflowClient(tracking_uri=store.as_uri())
    assert client.get_run(result["run_id"]).info.status == "FINISHED"
    assert "combined/f1/relevant" in client.get_run(result["run_id"]).data.metrics
    kb.write_text("claim,language,passage,relevant\nc1,en,0.4,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fill relevant"):
        _script("tune_relevance")(args)


def test_demo_reports_a_correct_verdict_lost(tmp_path, monkeypatch):
    from verifact.pipeline import build

    search = Mock()
    search.search.return_value = [{"id": "low", "title": "Title", "text": "Text", "rerank_score": -2.0}]
    verifier = Mock()
    verifier.predict.return_value = [{SUPPORTS: 0.9}]
    pipeline = VeriFactPipeline(search, verifier)
    monkeypatch.setattr(build, "build_pipeline", lambda _: pipeline)
    output = tmp_path / "compare.json"
    result = _script("compare_relevance")(["--set", "relevance.threshold=-1.0",
                                          f"relevance.demo_output={output.as_posix()}"])
    assert len(result["results"]) == 8
    assert result["regressions"] == ["demo-ranchi-hi"]
    assert result["results"][-1]["on"]["claims"][0]["reason"] == "no relevant evidence found"
    assert pipeline.s.min_rerank_score is None
