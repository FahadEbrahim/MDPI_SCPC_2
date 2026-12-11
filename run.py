"""Fine-tune one SCPC configuration and export held-out predictions and run metadata."""
import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

from scpc_data import DATASETS, ROOT, load_parts, make_folds

MODELS = {
    "codebert": ("microsoft/codebert-base", "3b0952feddeffad0063f274080e3c23d75e7eb39"),
    "graphcodebert": ("microsoft/graphcodebert-base", "2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d"),
    "codeberta": ("huggingface/CodeBERTa-small-v1", "e93b5898cff07f03f1c1c09cde284d1b85962363"),
    "codet5": ("Salesforce/codet5-small", "b1ee9570c289f21b5922b9c768a1ce12957bf968"),
    "plbart": ("uclanlp/plbart-base", "cf5287241fcff3819f6ade49635dc2d77efee032"),
    "unixcoder": ("microsoft/unixcoder-base-nine", "5f0dc256eb0904af496d427451da5d7f90261676"),
    "modernbert": ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8"),
}


def parser():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    cmd.add_argument("--dataset", choices=DATASETS, required=True)
    cmd.add_argument("--model", choices=MODELS, required=True)
    cmd.add_argument("--method", choices=("fft", "houlsby", "pfeiffer", "lora"), required=True)
    cmd.add_argument("--learning-rate", type=float, required=True)
    cmd.add_argument("--epochs", type=int, default=15)
    cmd.add_argument("--batch-size", type=int, default=16)
    cmd.add_argument("--max-length", type=int, default=512)
    cmd.add_argument("--seed", type=int, default=42)
    cmd.add_argument("--fold", type=int, choices=range(1, 6), help="One-based outer fold, omit for the single split")
    cmd.add_argument("--preprocess", action="store_true")
    cmd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cmd.add_argument("--offline", action="store_true", help="Require cached model files")
    cmd.add_argument("--validation-only", action="store_true", help="Select a learning rate using validation F1")
    cmd.add_argument("--output", type=Path, required=True)
    cmd.add_argument("--smoke", action="store_true", help="One training step on a small class-balanced slice")
    return cmd


def preprocess_java(code):
    # Same regular expressions as upstream run_scpd.py and run_scpd_kfold.py.
    code = re.sub(r"^import\s+.*?;\s*$", "", code, flags=re.MULTILINE)
    code = re.sub(r"//.*", "", code)
    return re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL).strip()


def setup_model(args):
    from adapters import AutoAdapterModel, DoubleSeqBnConfig, LoRAConfig, SeqBnConfig, init
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    model_id, revision = MODELS[args.model]
    hf_args = dict(revision=revision, trust_remote_code=False, local_files_only=args.offline)
    tokenizer = AutoTokenizer.from_pretrained(model_id, model_max_length=args.max_length, **hf_args)
    config = AutoConfig.from_pretrained(model_id, num_labels=2, **hf_args)
    if args.model == "modernbert":
        # AdapterHub's thread-local state cannot be traced by the optional
        # ModernBERT MLP compilation on the pinned PyTorch CUDA stack.
        config.reference_compile = False
    if args.method == "fft" or args.model in ("codet5", "modernbert"):
        model = AutoModelForSequenceClassification.from_pretrained(model_id, config=config, **hf_args)
        if args.method != "fft":
            init(model)
    else:
        model = AutoAdapterModel.from_pretrained(model_id, config=config, **hf_args)
        model.add_classification_head("scpc", num_labels=2)
    if args.method != "fft":
        adapter = {
            "houlsby": DoubleSeqBnConfig(reduction_factor=16),
            "pfeiffer": SeqBnConfig(reduction_factor=16),
            "lora": LoRAConfig(r=8, alpha=8),
        }[args.method]
        model.add_adapter("scpc", config=adapter)
        model.train_adapter("scpc")
    return tokenizer, model


def train(args, parts):
    import numpy as np
    import torch
    from adapters import AdapterTrainer
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    class WeightedLossMixin:
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            outputs = model(**inputs)
            logits = outputs.logits
            loss = torch.nn.functional.cross_entropy(
                logits, inputs["labels"], weight=class_weights.to(logits.device),
            )
            return (loss, outputs) if return_outputs else loss

    class FullTrainer(WeightedLossMixin, Trainer):
        pass

    class PeftTrainer(WeightedLossMixin, AdapterTrainer):
        pass

    def encode(rows):
        first = [row["code_1"] for row in rows]
        second = [row["code_2"] for row in rows]
        if args.preprocess:
            first, second = [preprocess_java(x) for x in first], [preprocess_java(x) for x in second]
        tensors = tokenizer(first, second, max_length=args.max_length, truncation=True, padding="max_length")
        return Dataset.from_dict({
            "input_ids": tensors["input_ids"],
            "attention_mask": tensors["attention_mask"],
            "labels": [row["labels"] for row in rows],
        })

    def metrics(prediction):
        labels = prediction.label_ids
        predictions = np.argmax(prediction.predictions, axis=1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "precision": precision_score(labels, predictions, zero_division=0),
            "recall": recall_score(labels, predictions, zero_division=0),
            "f1": f1_score(labels, predictions, zero_division=0),
        }

    from tempfile import TemporaryDirectory

    use_gpu = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if not use_gpu:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    else:
        torch.cuda.reset_peak_memory_stats()
    set_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    tokenizer, model = setup_model(args)
    class_counts = np.bincount([row["labels"] for row in parts["train"]], minlength=2)
    class_weights = torch.tensor(1 - class_counts / class_counts.sum(), dtype=torch.float32)
    train_data, validation = encode(parts["train"]), encode(parts["validation"])
    target, target_rows = validation, parts["validation"]
    if not args.validation_only:
        target, target_rows = encode(parts["test"]), parts["test"]
    phase = "validation" if args.validation_only else "test"
    best_model_stats = {}
    with TemporaryDirectory(prefix="scpc-checkpoints-") as checkpoints:
        settings = TrainingArguments(
            output_dir=checkpoints,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            max_steps=1 if args.smoke else -1,
            learning_rate=args.learning_rate,
            optim="adamw_torch",
            lr_scheduler_type="linear",
            weight_decay=0.0,
            seed=args.seed,
            data_seed=args.seed,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            report_to=[],
            use_cpu=not use_gpu,
            disable_tqdm=True,
        )
        trainer_class = FullTrainer if args.method == "fft" else PeftTrainer
        trainer = trainer_class(
            model=model,
            args=settings,
            train_dataset=train_data,
            eval_dataset=validation,
            compute_metrics=metrics,
            preprocess_logits_for_metrics=lambda logits, labels: logits[0] if isinstance(logits, tuple) else logits,
            callbacks=[EarlyStoppingCallback(3 if args.fold is None else 5)],
        )
        params = list(model.parameters())
        train_params = sum(parameter.numel() for parameter in params if parameter.requires_grad)
        total_params = sum(parameter.numel() for parameter in params)
        started = time.perf_counter()
        trained = trainer.train()
        if use_gpu:
            torch.cuda.synchronize()
        train_elapsed = time.perf_counter() - started
        train_peak = torch.cuda.max_memory_allocated() if use_gpu else None
        if trainer.state.best_model_checkpoint:
            checkpoint = Path(trainer.state.best_model_checkpoint)
            weight_files = [entry.stat().st_size for entry in checkpoint.rglob("*.safetensors")]
            best_model_stats["saved_weights_bytes"] = sum(weight_files)
        if args.fold is None and args.method == "lora":
            model.merge_adapter("scpc")
        predictions = trainer.predict(target, metric_key_prefix=phase)
        peak = torch.cuda.max_memory_allocated() if use_gpu else None
        peak_reserved = torch.cuda.max_memory_reserved() if use_gpu else None
        best_model_stats["best_validation_f1"] = trainer.state.best_metric
        best_model_stats["epochs_completed"] = trainer.state.epoch
        best_model_stats["learning_history"] = trainer.state.log_history
    predicted_labels = np.argmax(predictions.predictions, axis=1)
    csv_fields = ["row_id", "filename_1", "filename_2", "labels", "notes", "predicted_label"]
    with (args.output / f"{phase}_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row, predicted in zip(target_rows, predicted_labels, strict=True):
            writer.writerow({**row, "predicted_label": int(predicted)})
    return {
        "hardware": {
            "device": torch.cuda.get_device_name() if use_gpu else platform.machine(),
            "cuda_version": torch.version.cuda,
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
        },
        "model_execution": {"reference_compile": getattr(model.config, "reference_compile", None)},
        "metrics": {**trained.metrics, **predictions.metrics},
        "train_elapsed_seconds": train_elapsed,
        "train_peak_cuda_allocated_bytes": train_peak,
        "peak_cuda_allocated_bytes": peak,
        "peak_cuda_reserved_bytes": peak_reserved,
        "trainable_parameters": train_params,
        "total_parameters": total_params,
        **best_model_stats,
    }


def main():
    started = time.perf_counter()
    cmd = parser()
    args = cmd.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8 or args.learning_rate <= 0:
        cmd.error("Epochs, batch size and learning rate must be positive and max length must be at least eight")
    parts = load_parts(args.dataset_root, args.dataset)
    if args.fold:
        parts = list(make_folds(parts, args.seed))[args.fold - 1]
    if args.smoke:
        parts = {
            name: [row for label in (0, 1) for row in [r for r in rows if r["labels"] == label][:2]]
            for name, rows in parts.items()
        }
    if args.output.exists() and any(args.output.iterdir()):
        cmd.error(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    repo_revision = None
    if (ROOT / ".git").exists():
        repo_revision = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"], capture_output=True, text=True,
        ).stdout.strip() or None
    result = {
        "provenance": "smoke test" if args.smoke else "fresh rerun",
        "code_revision": repo_revision,
        "command": [sys.executable, *sys.argv],
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model": MODELS[args.model],
        "split_membership": {name: [r["row_id"] for r in rows] for name, rows in parts.items()},
        "environment": {package: version(package) for package in (
            "torch", "transformers", "adapters", "datasets", "numpy", "scikit-learn", "accelerate",
        )},
    }
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    result.update(train(args, parts))
    result["elapsed_seconds"] = time.perf_counter() - started
    (args.output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("provenance", "elapsed_seconds", "metrics", "peak_cuda_allocated_bytes")}, indent=2))


if __name__ == "__main__":
    main()
