import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from verifact.config import load_config
from verifact.eval.evidence_diagnostics import score_evidence
from verifact.experiments import factcheck_matrix
from verifact.io import read_jsonl, write_jsonl
from verifact.labels import REFUTES, SUPPORTS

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
    paths = {}
    for name, rows in {**frames, "train": train, "dev": dev}.items():
        path = tmp_path / "input" / f"{name}.jsonl"
        write_jsonl(rows, path)
        paths[name] = path
    control_pool = {label: [pair(i, label, label) for i in range(4)] for label in (SUPPORTS, REFUTES)}
    data = {"files": paths, "train": train, "held_out": frames,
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
    assert "paired by seed" in (job.parent / "RESULTS.md").read_text(encoding="utf-8")
    assert factcheck_matrix.run_matrix(config, data, [42]) == results


def test_matrix_rejects_pilot_input_before_loading_datasets(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps({"profile": "pilot"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Pilot data is for review"):
        factcheck_matrix.prepare_inputs(tmp_path, {}, tmp_path / "generated")
