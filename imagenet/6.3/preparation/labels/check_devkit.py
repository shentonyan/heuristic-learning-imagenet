"""Optional cross-check against ImageNet's devkit as parsed by torchvision.

Requires scipy and the local ILSVRC2012_devkit_t12.tar.gz.
See https://github.com/pytorch/vision/blob/main/torchvision/datasets/imagenet.py
"""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
import scipy.io

def verify():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devkit", type=Path, nargs="?", default=root / "ILSVRC2012_devkit_t12.tar.gz")
    parser.add_argument("labels", type=Path, nargs="?", default=root / "tf-val.txt")
    args = parser.parse_args()
    buf = args.devkit.read_bytes()
    md5 = hashlib.md5(buf).hexdigest()
    if md5 != "fa75699e90414af021442c21a62c3abf":
        raise ValueError("Devkit checksum differs from torchvision reference")
    with tarfile.open(fileobj=io.BytesIO(buf), mode="r:gz") as tar:
        base = "ILSVRC2012_devkit_t12/data/"
        meta = scipy.io.loadmat(io.BytesIO(tar.extractfile(base+"meta.mat").read()), squeeze_me=True)["synsets"]
        numbers = tar.extractfile(base+"ILSVRC2012_validation_ground_truth.txt").read().splitlines()
    classes = {int(r[0]): str(r[1]) for r in meta if r[4] == 0}
    wnids = [classes[int(i)] for i in numbers]
    expected = args.labels.read_text(encoding="ascii").splitlines()
    if len(classes) != 1000 or len(wnids) != 50000 or len(expected) != 50000:
        raise ValueError("Incorrect image or class count")
    print(json.dumps({
        "devkit_md5": md5,
        "devkit_sha256": hashlib.sha256(buf).hexdigest(),
        "devkit_classes": len(classes), "devkit_validation": len(wnids),
        "tf_labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "mismatches": sum(a != b for a, b in zip(wnids, expected)),
    }, indent=2))
    if wnids != expected:
        raise ValueError("Label mismatch against TensorFlow")

if __name__ == "__main__":
    verify()
