"""Download the public SCPC CSVs or check an existing copy."""
import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REVISION = "135afa02e7784da53f57dfdaf17e71ae0b4de28f"
SOURCE_URL = f"https://raw.githubusercontent.com/FahadEbrahim/SCPC/{REVISION}/"
DATASETS = ("conplag1", "conplag2", "irplag", "progpedia19")
PARTS = ("train", "validation", "test")


def read_part(stream, part):
    reader = csv.DictReader(stream)
    required = {"code_1", "code_2", "labels"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError(f"{part}: expected code_1, code_2 and labels columns")
    rows = []
    for index, row in enumerate(reader):
        label = int(row["labels"])
        if label not in (0, 1):
            raise ValueError(f"{part}: label at row {index + 1} is outside 0 and 1")
        if row["code_1"] is None or row["code_2"] is None:
            raise ValueError(f"{part}: incomplete source code pair at row {index + 1}")
        rows.append({**row, "labels": label, "row_id": f"{part}:{index}"})
    if not rows:
        raise ValueError(f"{part}: no labelled pairs")
    return rows


def load_parts(root, dataset):
    parts = {}
    for part in PARTS:
        path = root / dataset / f"{part}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            parts[part] = read_part(stream, part)
    return parts


def make_folds(parts, seed):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, train_test_split

    combined = [row for part in PARTS for row in parts[part]]
    labels = np.array([row["labels"] for row in combined])
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for outer_train, test in splitter.split(labels, labels):
        train, validation = train_test_split(
            outer_train, test_size=0.15, random_state=seed, stratify=labels[outer_train],
        )
        yield {
            "train": [combined[i] for i in sorted(train)],
            "validation": [combined[i] for i in sorted(validation)],
            "test": [combined[i] for i in test],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for name in args.dataset or DATASETS:
        if args.download:
            for part in PARTS:
                destination = args.dataset_root / name / f"{part}.csv"
                if destination.exists():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with urlopen(f"{SOURCE_URL}dataset/{name}/{part}.csv", timeout=45) as response:
                    raw = response.read()
                with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
                    temporary = Path(file.name)
                try:
                    temporary.write_bytes(raw)
                    with temporary.open(encoding="utf-8-sig", newline="") as stream:
                        read_part(stream, part)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
        parts = load_parts(args.dataset_root, name)
        print(name, ", ".join(f"{part}={len(rows)}" for part, rows in parts.items()))


if __name__ == "__main__":
    main()
