"""Verify complete fresh-result groups against the held-out SCPC prediction CSVs."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(run_root):
    results = defaultdict(list)
    for path in sorted(run_root.rglob("run.json")):
        run = json.loads(path.read_text())
        settings = run["settings"]
        if settings["smoke"] or settings["validation_only"]:
            continue
        ground_truth = read_csv(path.parent / "test_predictions.csv")
        test_ids = [row["row_id"] for row in ground_truth]
        if test_ids != run["split_membership"]["test"]:
            raise ValueError(f"Mismatched test row membership in {path.parent}")
        counts = Counter((row["labels"], row["predicted_label"]) for row in ground_truth)
        tp, fp, fn = (counts[pair] for pair in (("1", "1"), ("0", "1"), ("1", "0")))
        f1 = (2 * tp) / (2 * tp + fp + fn) if tp else 0.0
        if abs(f1 - run["metrics"]["test_f1"]) > 1e-12:
            raise ValueError(f"Prediction F1 disagrees with runner metadata: {path}")
        key = tuple(settings[name] for name in ("dataset", "model", "method", "preprocess", "max_length", "learning_rate"))
        results[key].append((settings["fold"] or 0, f1))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = summarize(args.runs)
    output = []
    for key, folds in results.items():
        dataset, model, method, preprocess, length, lr = key
        by_fold = dict(folds)
        if len(by_fold) != len(folds):
            raise ValueError(f"Repeated runs for {key}. Choose one run per fold explicitly.")
        # A full single-split group has one result, a full CV group has all five.
        for single in (True, False):
            available = {i: values for i, values in by_fold.items() if (i == 0) == single}
            if not available:
                continue
            complete = set(available) == ({0} if single else set(range(1, 6)))
            values = list(available.values())
            output.append({
                "dataset": dataset, "model": model, "method": method, "split": "single" if single else "cv",
                "preprocess": preprocess, "max_length": length, "learning_rate": lr,
                "verified_fold_f1": json.dumps(dict(sorted(available.items()))),
                "complete": complete, "mean_f1": mean(values) if complete else None,
                "sd_f1": stdev(values) if complete and not single else None,
            })
    if not output:
        raise SystemExit("No fresh held-out runs found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, output[0])
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
