"""Fine-tune a pretrained transformer for sequence classification.

One training script for three models, chosen by the config's ``task.type``:
    * ``pair``   - claim verification (NLI): [CLS] claim [SEP] evidence [SEP] -> 3 labels
    * ``single`` - BERT style baseline (text -> REAL/FAKE) or claim detector

How the verifier works: the pretrained encoder reads claim and evidence
together, so self-attention lets every claim token attend to every evidence
token. The final hidden state of the first token ([CLS]) goes through a
linear classification head, trained with (optionally class-weighted)
cross-entropy.

Run:  python scripts/train.py --config configs/nli_fever.yaml
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from ..eval.metrics import classification_metrics
from ..experiments.checkpoints import CheckpointPause
from ..io import read_jsonl
from ..labels import NLI_LABELS, STYLE_LABELS

if TYPE_CHECKING:
    from ..experiments.checkpoints import CheckpointStore
    from ..experiments.tracking import ExperimentRun

log = logging.getLogger(__name__)


def _label_list(cfg: dict) -> list[str]:
    labels = cfg["task"].get("labels")
    if labels:
        return labels
    return NLI_LABELS if cfg["task"]["type"] == "pair" else STYLE_LABELS


def _filter_labels(rows: list[dict], labels: list[str]) -> list[dict]:
    keep = [r for r in rows if r["label"] in labels]
    if len(keep) < len(rows):
        log.warning("Dropped %d rows whose label is not in %s", len(rows) - len(keep), labels)
    return keep


def compute_class_weights(rows: list[dict], labels: list[str]) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1. Helps the rare classes
    (NOT ENOUGH INFO is usually underrepresented)."""
    counts = Counter(r["label"] for r in rows)
    freq = np.array([counts.get(lab, 0) for lab in labels], dtype=np.float64)
    freq = np.where(freq == 0, 1.0, freq)
    w = freq.sum() / (len(labels) * freq)
    return torch.tensor(w / w.mean(), dtype=torch.float)


def train(cfg: dict, *, run: ExperimentRun | None = None,
          checkpoints: CheckpointStore | None = None) -> dict:
    """Train and evaluate. Returns the dev (and, if given, test) metrics."""
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    task, data, tcfg = cfg["task"], cfg["data"], cfg["train"]
    labels = _label_list(cfg)
    label2id = {lab: i for i, lab in enumerate(labels)}
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(tcfg.get("seed", 42))

    if run is not None:
        for split in ("train", "dev", "test"):
            if data.get(split):
                run.dataset(split, data[split])
    train_rows = _filter_labels(read_jsonl(data["train"]), labels)
    dev_rows = _filter_labels(read_jsonl(data["dev"]), labels)
    if data.get("max_train"):
        train_rows = train_rows[: data["max_train"]]
    log.info("train=%d dev=%d labels=%s", len(train_rows), len(dev_rows), dict(Counter(r["label"] for r in train_rows)))

    model_name = cfg["model"]["name"]
    revision = cfg["model"].get("revision")
    if run is not None:
        run.dataset("train", data["train"], train_rows)
        run.dataset("dev", data["dev"], dev_rows)
        revision = run.model_input(model_name, revision)
    model_options = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **model_options)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels), label2id=label2id, **model_options,
        id2label={i: lab for lab, i in label2id.items()},
        ignore_mismatched_sizes=True,  # lets you start from an already fine-tuned NLI head
    )
    # Keep the master weights in fp32. transformers 5.x loads weights in the
    # checkpoint's own dtype, and mDeBERTa's Hub weights are stored in fp16.
    # Mixed-precision training (fp16=True) needs fp32 weights: it runs the
    # forward pass in fp16 but keeps fp32 weights and gradients so tiny
    # updates aren't rounded to zero. With fp16 weights the gradient scaler
    # fails with "ValueError: Attempting to unscale FP16 gradients".
    model = model.float()
    max_len = cfg["model"].get("max_length", 256)
    is_pair = task["type"] == "pair"

    def to_dataset(rows):
        ds = Dataset.from_list([
            {"a": r["claim"] if is_pair else (r.get("text") or r["claim"]),
             "b": r["evidence"] if is_pair else "",
             "label": label2id[r["label"]]}
            for r in rows
        ])

        def tok(batch):
            if is_pair:
                # "longest_first" removes tokens from whichever text is longer until the
                # pair fits. Usually that is the evidence, so the claim stays whole, as
                # with "only_second". But some X-Fact claims alone exceed max_length, and
                # "only_second" (which may only cut the evidence) then raises an error.
                return tokenizer(batch["a"], batch["b"], truncation="longest_first", max_length=max_len)
            return tokenizer(batch["a"], truncation=True, max_length=max_len)

        return ds.map(tok, batched=True, remove_columns=["a", "b"])

    train_ds, dev_ds = to_dataset(train_rows), to_dataset(dev_rows)

    class_weights = compute_class_weights(train_rows, labels) if tcfg.get("class_weights", True) else None
    if class_weights is not None:
        log.info("class weights: %s", dict(zip(labels, class_weights.tolist())))

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            y = inputs.pop("labels")
            outputs = model(**inputs)
            w = class_weights.to(outputs.logits.device) if class_weights is not None else None
            loss = nn.functional.cross_entropy(outputs.logits, y, weight=w)
            return (loss, outputs) if return_outputs else loss

    # Checkpoint selection scores macro-F1 over the labels the dev set actually
    # contains. A 3-label model on a 2-label dev set would otherwise average in
    # an always-zero NOT ENOUGH INFO F1 (Stage 3 reported 0.63 for a ~0.95 model).
    dev_labels = present_labels(labels, dev_rows)

    def compute_metrics(eval_pred):
        logits, y = eval_pred
        pred = np.argmax(logits, axis=-1)
        m = classification_metrics([labels[i] for i in y], [labels[i] for i in pred], dev_labels)
        return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    use_cuda = torch.cuda.is_available()
    # Warmup as an absolute step count: works on transformers 4.x and 5.x
    # (5.x removed the warmup_ratio argument).
    steps_per_epoch = math.ceil(len(train_ds) / (tcfg.get("batch_size", 16) * tcfg.get("grad_accum", 1)))
    max_steps = tcfg.get("max_steps", -1)
    total_steps = max_steps if max_steps > 0 else steps_per_epoch * tcfg.get("epochs", 3)
    warmup_steps = int(total_steps * tcfg.get("warmup_ratio", 0.06))
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_options = {}
    callbacks = []
    resume = None
    if checkpoints is None:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=tcfg.get("patience", 2)))
    else:
        checkpoint_steps = tcfg["checkpoint_steps"]
        if not isinstance(checkpoint_steps, int) or checkpoint_steps < 1:
            raise ValueError("checkpoint_steps must be a positive integer")
        checkpoint_options["save_steps"] = checkpoint_steps
        resume = checkpoints.restore(checkpoint_dir)

        class PublishCheckpoint(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                if state.global_step == state.max_steps and tcfg.get("skip_final_resume_checkpoint"):
                    return control
                if run is not None:
                    run.client.log_metric(run.run_id, "checkpoint/step", state.global_step, step=state.global_step)
                pause = state.global_step == tcfg.get("pause_after_checkpoint")
                checkpoints.save(checkpoint_dir / f"checkpoint-{state.global_step}", publish=not pause)
                if pause:
                    raise CheckpointPause(f"Smoke checkpoint {state.global_step} saved. Rerun to resume.")
                return control

        callbacks.append(PublishCheckpoint())

    args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        learning_rate=float(tcfg.get("learning_rate", 2e-5)),
        per_device_train_batch_size=tcfg.get("batch_size", 16),
        per_device_eval_batch_size=tcfg.get("eval_batch_size", 64),
        gradient_accumulation_steps=tcfg.get("grad_accum", 1),
        num_train_epochs=tcfg.get("epochs", 3),
        max_steps=max_steps,
        weight_decay=tcfg.get("weight_decay", 0.01),
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="steps" if checkpoints is not None else "epoch",
        save_total_limit=1,
        load_best_model_at_end=checkpoints is None,
        **checkpoint_options,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=use_cuda and tcfg.get("fp16", True),
        logging_steps=tcfg.get("logging_steps", 50),
        logging_first_step=run is not None,
        report_to=tcfg.get("report_to", "none"),  # set "wandb" to use Weights & Biases
        seed=tcfg.get("seed", 42),
        dataloader_num_workers=tcfg.get("num_workers", 2 if use_cuda else 0),
    )
    if run is not None:
        run.artifact("training/arguments.json", args.to_dict())
        if checkpoints is not None:
            run.record["resumed_checkpoint"] = resume.name if resume else None
            run.artifact("provenance.json", run.record)

    trainer = WeightedTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )
    if resume is None:
        trainer.train()
    else:
        trainer.train(resume_from_checkpoint=str(resume))

    results = {"dev": _evaluate_rows(trainer, dev_rows, to_dataset, labels)}
    if data.get("test"):
        test_rows = _filter_labels(read_jsonl(data["test"]), labels)
        results["test"] = _evaluate_rows(trainer, test_rows, to_dataset, labels)
        if run is not None:
            run.dataset("test", data["test"], test_rows)
    if run is not None:
        run.training_loss(trainer.state.log_history)
        for split, metrics in results.items():
            run.metrics(split, metrics)
    if tcfg.get("final_fp16"):
        trainer.model.half()
    best_dir = out_dir / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    (best_dir / "verifact_task.json").write_text(json.dumps({"type": task["type"], "labels": labels,
                                                              "max_length": max_len}))
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    log.info("dev macro-F1=%.4f", results["dev"]["macro_f1"])
    return results


def _evaluate_rows(trainer, rows, to_dataset, labels) -> dict:
    out = trainer.predict(to_dataset(rows))
    pred = np.argmax(out.predictions, axis=-1)
    return classification_metrics([r["label"] for r in rows], [labels[i] for i in pred], present_labels(labels, rows))


def present_labels(labels: list[str], rows: list[dict]) -> list[str]:
    """The model's labels that occur in ``rows``, in model order (all of them if none occur)."""
    gold = {row["label"] for row in rows}
    return [label for label in labels if label in gold] or list(labels)
