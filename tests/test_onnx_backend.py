"""ONNX export, the ONNX backends and the serving loader, on the tiny random BERT
fixtures (offline, CPU, a few seconds). Real-model parity is checked separately by
scripts/check_onnx_parity.py (results/serving/onnx_parity.json)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from verifact.labels import NLI_LABELS  # noqa: E402
from verifact.models.classifier import Verifier  # noqa: E402
from verifact.serving.export import export_model, model_fingerprint, read_manifest  # noqa: E402
from verifact.serving.loader import ServingConfigError, load_serving, load_serving_config  # noqa: E402
from verifact.serving.onnx_backend import OnnxCrossEncoder, OnnxVerifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ["Ranchi is the capital of Bihar.", "रांची झारखंड की राजधानी है।", "The Taj Mahal is in Agra."]
EVIDENCE = ["Ranchi is the capital of Jharkhand.", "रांची झारखंड राज्य की राजधानी है।", "The Taj Mahal is in Agra, India."]
EXPORT = dict(exporters=("torchscript",), quantisation={"op_types": ["Gather", "MatMul"], "include": None})


@pytest.fixture(scope="module")
def tiny_cross_encoder_dir(tiny_model_dir, tmp_path_factory) -> Path:
    from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification

    out = tmp_path_factory.mktemp("tiny_ce") / "model"
    config = BertConfig.from_pretrained(tiny_model_dir)
    config.num_labels = 1
    BertForSequenceClassification(config).save_pretrained(out)
    AutoTokenizer.from_pretrained(tiny_model_dir).save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def exported(tiny_nli_model_dir, tiny_cross_encoder_dir, tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("onnx")
    export_model("verifier", str(tiny_nli_model_dir), root / "verifier", **EXPORT)
    export_model("reranker", str(tiny_cross_encoder_dir), root / "reranker", **EXPORT)
    return root


def test_export_writes_a_manifest_tied_to_the_source_model(exported, tiny_nli_model_dir):
    manifest = read_manifest(exported / "verifier")
    assert manifest["source_fingerprint"] == model_fingerprint(tiny_nli_model_dir)
    assert set(manifest["files"]) == {"fp32", "int8"} and manifest["exporter"] == "torchscript"
    assert manifest["checks"]["fp32_max_abs_logit_diff"] < 1e-4
    assert manifest["labels"] == NLI_LABELS


def test_onnx_verifier_matches_pytorch(exported, tiny_nli_model_dir):
    reference = Verifier(tiny_nli_model_dir, device="cpu").predict(CLAIMS, EVIDENCE)
    fp32 = OnnxVerifier(exported / "verifier", "fp32", threads=1).predict(CLAIMS, EVIDENCE)
    for a, b in zip(reference, fp32):
        assert set(a) == set(b) == set(NLI_LABELS)
        assert max(abs(a[k] - b[k]) for k in a) < 1e-4
    int8 = OnnxVerifier(exported / "verifier", "int8", threads=1, pool_size=2).predict(CLAIMS, EVIDENCE)
    assert all(abs(sum(row.values()) - 1) < 1e-6 for row in int8)
    assert OnnxVerifier(exported / "verifier", "fp32").predict([], []) == []


def test_onnx_models_refuse_a_mismatched_export(exported):
    with pytest.raises(ValueError, match="exported from model"):
        OnnxVerifier(exported / "verifier", "fp32", expected_fingerprint="0" * 64)
    with pytest.raises(ValueError, match="not a verifier"):
        OnnxVerifier(exported / "reranker", "fp32")
    with pytest.raises(ValueError, match="no int4 file"):
        OnnxVerifier(exported / "verifier", "int4")


def test_onnx_cross_encoder_gives_the_raw_logit_and_ranks_by_it(exported, tiny_cross_encoder_dir):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_cross_encoder_dir)
    model = AutoModelForSequenceClassification.from_pretrained(tiny_cross_encoder_dir).eval()
    with torch.inference_mode():
        enc = tokenizer(CLAIMS, EVIDENCE, padding=True, truncation=True, max_length=512, return_tensors="pt")
        reference = model(**enc).logits[:, 0].numpy()
    scorer = OnnxCrossEncoder(exported / "reranker", "fp32")
    scores = scorer.score_pairs(list(zip(CLAIMS, EVIDENCE)))
    assert np.allclose(scores, reference, atol=1e-4)
    ranked = scorer.rerank(CLAIMS[0], [("a", EVIDENCE[0]), ("b", EVIDENCE[1]), ("c", EVIDENCE[2])])
    assert [score for _, score in ranked] == sorted((score for _, score in ranked), reverse=True)


def test_length_sorted_batches_keep_input_order_and_scores(exported):
    # Pairs are batched by length for speed; each score must still land on its own pair,
    # and must equal scoring that pair alone (padding is masked out).
    scorer = OnnxCrossEncoder(exported / "reranker", "fp32", batch_size=2)
    pairs = [(CLAIMS[i % len(CLAIMS)], EVIDENCE[i % len(EVIDENCE)] * (1 + i % 4)) for i in range(7)]
    batched = scorer.score_pairs(pairs)
    alone = [scorer.score_pairs([pair])[0] for pair in pairs]
    assert np.allclose(batched, alone, atol=1e-4)
    assert scorer.score_pairs([]) == []


@pytest.fixture
def serving_config(tmp_path, exported, tiny_nli_model_dir, tiny_cross_encoder_dir):
    def write(backend="onnx", onnx_root=None, corpus=None, sha=None, reranker_variant="int8") -> dict:
        pipeline = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
        pipeline["retrieval"].update(corpus=str(corpus or ROOT / "data" / "sample" / "corpus_docs.jsonl"),
                                     index_dir=str(tmp_path / "no_index"), use_dense=False, use_reranker=True,
                                     reranker_model=str(tiny_cross_encoder_dir), reranker_revision=None,
                                     min_rerank_score=-1000.0)
        pipeline["verifier"].update(model_dir=str(tiny_nli_model_dir), sha256=sha or model_fingerprint(tiny_nli_model_dir))
        (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump(pipeline, allow_unicode=True), encoding="utf-8")
        cfg = yaml.safe_load((ROOT / "configs" / "serving.yaml").read_text(encoding="utf-8"))
        root = Path(onnx_root or exported)
        cfg["serving"].update(pipeline_config=str(tmp_path / "pipeline.yaml"), backend=backend, threads=1,
                              onnx={"verifier": {"dir": str(root / "verifier"), "variant": "fp32"},
                                    "reranker": {"dir": str(root / "reranker"), "variant": reranker_variant}})
        path = tmp_path / "serving.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        return load_serving_config(path)
    return write


def test_loader_serves_onnx_and_falls_back_to_pytorch(serving_config, tmp_path):
    loaded = load_serving(serving_config("onnx"))
    assert (loaded.info["verifier_backend"], loaded.info["reranker_backend"]) == ("onnx-fp32", "onnx-int8")
    verdict = loaded.pipeline.verify("Ranchi is the capital of Bihar, says a viral message.")
    assert verdict.verdict in {"TRUE", "FALSE", "PARTLY VERIFIED", "UNVERIFIED"}

    fallback = load_serving(serving_config("auto", onnx_root=tmp_path / "missing"))
    assert fallback.info["verifier_backend"] == "pytorch" and fallback.info["reranker_backend"] == "pytorch"
    with pytest.raises(FileNotFoundError):
        load_serving(serving_config("onnx", onnx_root=tmp_path / "missing"))


def test_loader_keeps_a_model_on_pytorch_when_parity_chose_it(serving_config):
    # Parity may pick ONNX for the verifier but PyTorch for the re-ranker (ONNX slower there).
    loaded = load_serving(serving_config("onnx", reranker_variant="pytorch"))
    assert (loaded.info["verifier_backend"], loaded.info["reranker_backend"]) == ("onnx-fp32", "pytorch")
    assert loaded.pipeline.verify("Ranchi is the capital of Bihar.").verdict


def test_loader_refuses_other_models_and_disallowed_corpus_sources(serving_config, tmp_path):
    with pytest.raises(ValueError, match="exported from model"):
        load_serving(serving_config("onnx", sha="1" * 64))
    with pytest.raises(ServingConfigError, match="verifier.sha256"):
        load_serving(serving_config("pytorch", sha="1" * 64))
    corpus = tmp_path / "corpus.jsonl"
    rows = [json.loads(line) for line in (ROOT / "data" / "sample" / "corpus_docs.jsonl").read_text(
        encoding="utf-8").splitlines()]
    rows[0]["source"] = "google-factcheck"
    corpus.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    with pytest.raises(ServingConfigError, match="allowed_sources"):
        load_serving(serving_config("onnx", corpus=corpus))


def test_reranker_export_must_match_the_configured_model(serving_config, exported, tmp_path):
    copy = tmp_path / "copied"
    shutil.copytree(exported, copy)
    manifest = json.loads((copy / "reranker" / "export_manifest.json").read_text())
    manifest["source"] = "some/other-cross-encoder"
    (copy / "reranker" / "export_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ServingConfigError, match="re-ranker"):
        load_serving(serving_config("auto", onnx_root=copy))


def test_cross_encoder_max_length_truncates_and_is_capped_by_the_export(exported, tiny_cross_encoder_dir):
    long_pair = [(CLAIMS[0], " ".join([EVIDENCE[0]] * 60))]
    full = OnnxCrossEncoder(exported / "reranker", "fp32")
    short = OnnxCrossEncoder(exported / "reranker", "fp32", max_length=16)
    assert short.max_length == 16 and short.score_pairs(long_pair) != full.score_pairs(long_pair)
    with pytest.raises(ValueError, match="above this export"):
        OnnxCrossEncoder(exported / "reranker", "fp32", max_length=full.max_length + 1)

    from verifact.retrieval.hybrid import CrossEncoderReranker

    torch_short = CrossEncoderReranker(str(tiny_cross_encoder_dir), max_length=16)
    # The tiny fixture saves no activation, so sentence-transformers applies a sigmoid to its one
    # logit (the real mmarco model is configured for raw logits). Compare on the logit scale.
    prob = np.array(torch_short.score_pairs(long_pair))
    assert np.allclose(np.log(prob / (1 - prob)), short.score_pairs(long_pair), atol=1e-4)
