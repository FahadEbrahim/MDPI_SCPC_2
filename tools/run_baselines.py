"""Score the pinned SCPC input splits with JPlag and Dolos."""

import argparse
import csv
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .baseline_tools import batch_scores, read_input_pairs, sha256_file

SETTINGS = Path(__file__).resolve().parent
DATASETS = ("conplag1", "conplag2", "irplag", "progpedia19")
JPLAG_SHA256 = "f2d2b98ce57018d074be023583ce5d1801240e67dd37344ef7834e63ba7e521f"


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_ids(labels, protocol):
    ids = list(labels)
    if protocol == "single":
        return {"": [pair_id for pair_id in ids if "_test_" in pair_id]}

    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return {
        str(fold): [ids[index] for index in test]
        for fold, (_, test) in enumerate(splitter.split(ids, list(labels.values())), 1)
    }


def run_fold(config, inputs, selected, args):
    pairs, labels, documents = inputs
    if config.get("population") == "all":
        candidates = pairs.values()
    elif config.get("population") == "fold":
        candidates = (pairs[pair_id] for pair_id in selected)
    else:
        candidates = (pair for pair_id, pair in pairs.items() if "_train_" not in pair_id)
    population = {doc for pair in candidates for doc in pair}
    targets = {pairs[pair_id] for pair_id in selected}
    observed = batch_scores(config, targets, population, documents, args)

    threshold = float(config["threshold"])
    key = {field: config.get(field, "") for field in ("dataset", "tool", "fold")}
    predictions = []
    for pair_id in selected:
        score = observed.get(pairs[pair_id], 0.0)
        predictions.append({
            **key, "pair_id": pair_id, "label": labels[pair_id],
            "score": score, "pred": int(score >= threshold),
        })
    counts = Counter((row["label"], row["pred"]) for row in predictions)
    tp, fp, fn, tn = (counts[pair] for pair in ((1, 1), (0, 1), (1, 0), (0, 0)))
    metrics = {
        **config, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "pairs": len(predictions),
    }
    return predictions, metrics


def summary(folds):
    groups = defaultdict(list)
    for fold in folds:
        groups[fold["dataset"], fold["tool"]].append(fold)
    for (dataset, tool), group in groups.items():
        row = {"dataset": dataset, "tool": tool, "folds": len(group)}
        for metric in ("precision", "recall", "f1"):
            values = [fold[metric] for fold in group]
            row[metric] = statistics.mean(values)
            row[f"{metric}_sd"] = statistics.pstdev(values)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    protocols = ("cv", "single") if (SETTINGS / "single_settings.csv").is_file() else ("cv",)
    parser.add_argument("--protocol", choices=protocols, default="cv")
    parser.set_defaults(single_settings="appendix_b")
    if "single" in protocols:
        parser.add_argument("--single-settings", choices=("appendix_b", "legacy"), default="appendix_b")
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--dataset-root", type=Path, default=SETTINGS.parent / "dataset")
    parser.add_argument("--jplag-jar", type=Path, required=True, help="Path to the JPlag 6.2.0 JAR.")
    parser.add_argument("--dolos", default="dolos", help="Dolos 2.7.1 executable.")
    parser.add_argument("--timeout", type=int, default=180, help="Timeout in seconds per tool invocation.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.protocol == "single" and args.fold:
        parser.error("--fold applies to the cross-validation protocol")
    if args.protocol == "cv" and args.single_settings != "appendix_b":
        parser.error("--single-settings applies to the single-split protocol")
    if sha256_file(args.jplag_jar) != JPLAG_SHA256:
        parser.error("Expected the pinned JPlag 6.2.0 JAR")
    version = subprocess.check_output([args.dolos, "--version"], text=True, timeout=15).splitlines()
    if not version or version[0] != "Dolos v2.7.1":
        parser.error("Expected Dolos 2.7.1")

    with (SETTINGS / f"{args.protocol}_settings.csv").open(encoding="utf-8", newline="") as stream:
        settings = list(csv.DictReader(stream))
    inputs, membership = {}, {}
    folds, predictions = [], []
    for config in settings:
        dataset = config["dataset"]
        fold = config.get("fold", "")
        if args.dataset and dataset not in args.dataset:
            continue
        if args.fold and fold != str(args.fold):
            continue
        if config.get("archive", args.single_settings) != args.single_settings:
            continue
        if dataset not in inputs:
            inputs[dataset] = read_input_pairs(args.dataset_root, dataset)
            membership[dataset] = split_ids(inputs[dataset][1], args.protocol)
        scored, metrics = run_fold(config, inputs[dataset], membership[dataset][fold], args)
        predictions.extend(scored)
        folds.append(metrics)
        print(f"{dataset} {config['tool']} {fold or args.single_settings}: {len(scored)} pairs", flush=True)
    if not folds:
        parser.error("No settings match the requested selection")
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "predictions.csv", predictions)
    write_rows(args.out / "fold_metrics.csv", folds)
    write_rows(args.out / "summary.csv", list(summary(folds)))


if __name__ == "__main__":
    csv.field_size_limit(sys.maxsize)
    main()
