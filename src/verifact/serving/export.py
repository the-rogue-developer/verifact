"""Export the verifier and the re-ranker to ONNX, then quantise them to int8.

Why ONNX: ONNX Runtime runs a fixed graph with fused CPU kernels. Unlike PyTorch
eager mode, it has no Python work per layer, so CPU serving is faster and the
image doesn't need PyTorch to serve the main path (PyTorch stays as the fallback).

Why dynamic int8 quantisation: the weights are stored as 8-bit integers (with a
float scale per output channel). Activations are quantised on the fly for each
input, so no calibration data is needed. The matrix multiplications then use int8
kernels (VNNI on x86, dot-product instructions on ARM64). For mDeBERTa, about 70%
of the 278M weights are the 251k-word embedding table, so the file shrinks about 4x.

Every export writes ``export_manifest.json``: the source model's fingerprint
(the same one ``trained.json`` records), the hash of each ONNX file and the
input names. The API refuses ONNX files whose source fingerprint does not match
the configured model, so a stale export can never be served by mistake.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..experiments.manifest import fingerprint_path
from ..experiments.tracking import MODEL_RUN_RECORD
from ..models.classifier import encode, load_task_meta

MANIFEST = "export_manifest.json"
FILES = {"fp32": "model.onnx", "int8": "model.int8.onnx"}
_SAMPLE = (["The Eiffel Tower is in Paris.", "रांची झारखंड की राजधानी है।"],
           ["The Eiffel Tower is a wrought-iron tower in Paris, France, built in 1889.",
            "रांची भारत के झारखंड राज्य की राजधानी है।"])


def model_fingerprint(model_dir: str | Path) -> str:
    """The fingerprint training records for a model folder (run record excluded)."""
    return fingerprint_path(model_dir, exclude=MODEL_RUN_RECORD)["sha256"]


def file_sha256(path: str | Path) -> str:
    return fingerprint_path(path)["sha256"]


class _LogitsOnly:
    """Wrap a sequence classifier so the exported graph has one output, ``logits``."""

    def __new__(cls, model, input_names: list[str]):
        import torch

        class Wrapper(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model

            def forward(self, *args):
                return self.model(**dict(zip(input_names, args))).logits

        return Wrapper().eval()


def _export_graph(model, inputs: dict, path: Path, opset: int, exporters: list[str]) -> tuple[str, dict]:
    """Try each exporter in order; return the one that worked and why earlier ones failed.

    ``dynamo`` is PyTorch's current exporter (torch.export). ``torchscript`` is the
    older tracing exporter. Some attention code (DeBERTa's relative-position
    attention) traces with only one of the two, so both are allowed."""
    import torch

    names = list(inputs)
    wrapper = _LogitsOnly(model, names)
    args = tuple(inputs[name] for name in names)
    errors = {}
    for exporter in exporters:
        try:
            if exporter == "dynamo":
                batch, seq = torch.export.Dim("batch", min=1, max=256), torch.export.Dim("seq", min=2, max=512)
                torch.onnx.export(wrapper, args, str(path), input_names=names, output_names=["logits"],
                                  dynamic_shapes=tuple({0: batch, 1: seq} for _ in names),
                                  opset_version=opset, dynamo=True, external_data=False)
            elif exporter == "torchscript":
                axes = {name: {0: "batch", 1: "seq"} for name in names} | {"logits": {0: "batch"}}
                torch.onnx.export(wrapper, args, str(path), input_names=names, output_names=["logits"],
                                  dynamic_axes=axes, opset_version=opset, dynamo=False)
            else:
                raise ValueError(f"unknown exporter {exporter!r}")
            return exporter, errors
        except Exception as error:  # noqa: BLE001 - try the next exporter, report all failures at the end
            errors[exporter] = f"{type(error).__name__}: {str(error)[:300]}"
            for leftover in (path, path.with_name(path.name + ".data")):
                leftover.unlink(missing_ok=True)
    raise RuntimeError(f"every ONNX exporter failed: {errors}")


def quantisable_nodes(fp32: Path, profile: dict) -> list[str] | None:
    """Node names to quantise under ``profile`` (None = every node of those op types).

    profile: {"op_types": [...], "include": [name substrings] or null}. Only nodes
    whose weight is a stored initializer are picked: a MatMul between two
    activations (attention scores) is never quantised."""
    if not profile.get("include"):
        return None
    import onnx

    graph = onnx.load(str(fp32), load_external_data=False).graph
    weights = {init.name for init in graph.initializer}
    return [node.name for node in graph.node
            if node.op_type in profile["op_types"] and any(name in weights for name in node.input)
            and any(pattern in node.name for pattern in profile["include"])]


def quantise(fp32: Path, int8: Path, profile: dict | None = None) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    profile = profile or {"op_types": ["MatMul", "Gather"], "include": None}
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=list(profile["op_types"]), nodes_to_quantize=quantisable_nodes(fp32, profile),
                     extra_options={"MatMulConstBOnly": True})


def onnx_max_diff(path: Path, inputs: dict, reference: np.ndarray) -> float:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {i.name: inputs[i.name].numpy().astype(np.int64) for i in session.get_inputs()}
    return float(np.abs(session.run(["logits"], feed)[0] - reference).max())


def export_model(kind: str, source: str, out_dir: str | Path, *, revision: str | None = None,
                 max_length: int | None = None, opset: int = 17,
                 exporters: tuple[str, ...] = ("dynamo", "torchscript"), int8: bool = True,
                 quantisation: dict | None = None) -> dict:
    """Export ``source`` (a local model folder or a Hub id) and write the manifest.

    kind: "verifier" (softmax over NLI labels, read from verifact_task.json / config)
    or "reranker" (one raw logit, the cross-encoder score the relevance floor uses).
    quantisation: which layers become int8 (see ``quantisable_nodes``); configs/serving.yaml
    explains the profile chosen for each model.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if kind not in {"verifier", "reranker"}:
        raise ValueError(f"kind must be verifier or reranker, not {kind!r}")
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    options = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(str(source), **options)
    model = AutoModelForSequenceClassification.from_pretrained(str(source), **options).float().eval()
    meta = load_task_meta(source)
    if max_length is None:
        max_length = meta.get("max_length", 256) if kind == "verifier" else 512
    tokenizer.save_pretrained(out)
    model.config.save_pretrained(out)
    if meta:
        (out / "verifact_task.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    inputs = dict(encode(tokenizer, *_SAMPLE, max_length, "pt"))
    import inspect

    # The signature, not __code__: transformers wraps forward() in decorators.
    accepted = set(inspect.signature(model.forward).parameters)
    inputs = {name: tensor for name, tensor in inputs.items() if name in accepted}
    with torch.inference_mode():
        reference = model(**inputs).logits.float().numpy()
    exporter, exporter_errors = _export_graph(model, inputs, out / FILES["fp32"], opset, list(exporters))
    files = {"fp32": FILES["fp32"]}
    checks = {"fp32_max_abs_logit_diff": onnx_max_diff(out / FILES["fp32"], inputs, reference)}
    if int8:
        quantise(out / FILES["fp32"], out / FILES["int8"], quantisation)
        files["int8"] = FILES["int8"]
        checks["int8_max_abs_logit_diff"] = onnx_max_diff(out / FILES["int8"], inputs, reference)

    import onnxruntime

    source_path = Path(str(source))
    manifest = {
        "kind": kind,
        "source": str(source),
        "revision": revision,
        "source_fingerprint": model_fingerprint(source_path) if source_path.is_dir() else None,
        "inputs": list(inputs),
        "max_length": max_length,
        "labels": [model.config.id2label[i] for i in range(model.config.num_labels)],
        "files": {variant: {"name": name, "sha256": file_sha256(out / name),
                            "bytes": (out / name).stat().st_size} for variant, name in files.items()},
        "exporter": exporter,
        "exporter_errors": exporter_errors,
        "quantisation": quantisation,
        "opset": opset,
        "checks": checks,
        "versions": {"torch": torch.__version__, "onnxruntime": onnxruntime.__version__},
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def read_manifest(onnx_dir: str | Path) -> dict:
    path = Path(onnx_dir) / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run scripts/export_onnx.py")
    return json.loads(path.read_text(encoding="utf-8"))
