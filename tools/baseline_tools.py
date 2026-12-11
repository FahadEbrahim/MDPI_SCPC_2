"""Run the pinned JPlag and Dolos batch commands on original Java snippets."""

import csv
import os
import subprocess
import tempfile
import zipfile
from hashlib import file_digest, sha1
from pathlib import Path


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_input_pairs(root, dataset):
    pairs, labels, documents = {}, {}, {}
    for split in ("train", "validation", "test"):
        path = root / dataset / f"{split}.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream), 1):
                pair_id = f"{dataset}_{split}_{index:06d}"
                endpoints = []
                for side, suffix in ((1, "a"), (2, "b")):
                    code = row[f"code_{side}"]
                    default_name = f"{dataset}_{split}_{suffix}_{index}"
                    name = Path((row[f"filename_{side}"] or default_name).strip()).name or "unknown"
                    fingerprint = sha1(code.encode("utf-8")).hexdigest()[:16]
                    document_id = f"{name}|{fingerprint}"
                    endpoints.append(document_id)
                    documents[document_id] = code
                if endpoints[0] != endpoints[1]:
                    pairs[pair_id] = tuple(sorted(endpoints))
                    labels[pair_id] = int(row["labels"])
    return pairs, labels, documents


def batch_scores(settings, targets, population, documents, args):
    tool = settings["tool"]
    jplag = tool == "jplag"
    names = {}
    with tempfile.TemporaryDirectory(prefix=f"{tool}-baseline-") as temp:
        stage = Path(temp)
        source = stage / "submissions"
        source.mkdir()
        output = stage / "report"
        archive_path = stage / "submissions.zip"
        for index, doc in enumerate(sorted(population), 1):
            name = f"s{index:06d}" if jplag else f"f{index:06d}.java"
            names[name] = doc
            path = source / name
            if jplag:
                path.mkdir()
                path /= "Main.java"
            path.write_text(documents[doc].replace("\x00", " "), encoding="utf-8")
        env = os.environ.copy()
        if jplag:
            command = ["java", "-jar", str(args.jplag_jar), "-l", "java", "--csv-export",
                       "--cluster-skip", "-M", "RUN", "-t", settings["jplag_min_tokens"],
                       "-r", str(output), str(source)]
            csv_path = output / "results.csv"
            left_column, right_column = "submissionName1", "submissionName2"
            score_column = settings["jplag_similarity_field"]
        else:
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name in names:
                    archive.write(source / name, arcname=name)
            command = [args.dolos, "run", str(archive_path), "-l", "java", "-f", "csv", "-o", str(output),
                       "-S", "0", "-k", settings["dolos_kgram_length"], "-w", settings["dolos_kgrams_in_window"]]
            node_options = env.get("NODE_OPTIONS", "")
            if "--max-old-space-size" not in node_options:
                env["NODE_OPTIONS"] = f"{node_options} --max-old-space-size=8192".strip()
            csv_path = output / "pairs.csv"
            left_column, right_column, score_column = "leftFilePath", "rightFilePath", "similarity"
        job = subprocess.run(command, env=env, text=True, capture_output=True, timeout=args.timeout)
        if job.returncode or not csv_path.is_file():
            raise RuntimeError(f"{tool} did not produce its score CSV.\n{job.stdout[-4000:]}\n{job.stderr[-4000:]}")
        scores = {}
        with csv_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {left_column, right_column, score_column}.issubset(reader.fieldnames or ()):
                raise ValueError(f"Unexpected {tool} score CSV header: {reader.fieldnames}")
            for row in reader:
                pair = tuple(sorted((names[Path(row[left_column]).name], names[Path(row[right_column]).name])))
                if pair in targets:
                    scores[pair] = min(1.0, max(0.0, float(row[score_column])))
    return scores
