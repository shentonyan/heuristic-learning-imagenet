"""Re-score published predictions using independent ILSVRC2012 validation labels.

Python 3.9+, standard library only. Arguments: cloned repository, TensorFlow label file.
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS_URL = "https://raw.githubusercontent.com/tensorflow/models/2dd332f51fda25f291331af4dca125f5fb9674d6/research/slim/datasets/imagenet_2012_validation_synset_labels.txt"
LABELS_SHA256 = "313fc3f23c864dde9183c9a368809065765dd1b657a6904fded44e3e46d34604"

def check(test, message):
    if not test:
        raise ValueError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", nargs="?", type=Path, default=ROOT.parent / "bnn")
    parser.add_argument("labels", nargs="?", type=Path, default=ROOT / "tf-val.txt")
    args = parser.parse_args()
    data = args.labels.read_bytes() if args.labels.is_file() else urllib.request.urlopen(LABELS_URL, timeout=45).read()
    check(digest(data) == LABELS_SHA256, "Unexpected TensorFlow validation labels SHA256")
    lines = data.decode("ascii").splitlines()
    wnids = sorted(set(lines))
    check(len(wnids) == 1000 and set(Counter(lines).values()) == {50}, "Expected 1,000 classes with 50 examples each")
    check(all(re.fullmatch("n[0-9]{8}", x) for x in wnids), "Malformed synset")
    mapping = {w: i for i, w in enumerate(wnids)}
    targets = {f"ILSVRC2012_val_{i:08d}.JPEG": mapping[w] for i, w in enumerate(lines, 1)}
    report = {"labels_source": LABELS_URL, "labels_sha256": digest(data), "labels": len(lines), "classes": len(wnids)}
    first_images = None
    correct = {}
    for version in ("6.2", "6.3"):
        root = args.repo / "imagenet" / version / "evaluation"
        with (root / "classes.csv").open(encoding="ascii", newline="") as stream:
            classes = [(int(r["class_id"]), r["wnid"]) for r in csv.DictReader(stream)]
        check(sorted(classes) == list(enumerate(wnids)), "Class mapping differs from sorted synsets")
        path = root / "valid.csv.gz"
        images = {}
        hits = set()
        top5 = mismatches = 0
        with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["filename"]
                check(name not in images and name in targets, "Duplicate or invalid filename")
                images[name] = row["sha256"]
                label = targets[name]
                pred = tuple(int(row[f"pred{j}"]) for j in range(1, 6))
                check(len(set(pred)) == 5 and 0 <= min(pred) <= max(pred) < 1000, "Malformed prediction")
                mismatches += int(row["true_class"]) != label
                if pred[0] == label:
                    hits.add(name)
                top5 += label in pred
        check(images.keys() == targets.keys(), "Missing filenames")
        if first_images is None:
            first_images = images
        check(first_images == images, "Mismatch in published image hashes across versions")
        correct[version] = hits
        report[version] = {
            "predictions_sha256": digest(path.read_bytes()),
            "files": len(images), "unique_reported_sha256": len(set(images.values())),
            "class_mapping_matches": True, "ground_truth_differences": mismatches,
            "top1": len(hits), "top5": top5, "top1_pct": 100*len(hits)/len(images), "top5_pct": 100*top5/len(images),
        }
    old, new = correct["6.2"], correct["6.3"]
    report["paired_top1"] = {"both": len(old & new), "only_6.2": len(old-new), "only_6.3": len(new-old), "neither": len(lines)-len(old|new)}
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

