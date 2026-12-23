"""Prepare Tiny-ImageNet-200 in the ImageFolder layout used by nas.data.

Split (seeded, stratified, reproducible):
  train/ : 90% of the official train images (450 per class)
  val/   : 10% of the official train images (50 per class)   -> model selection
  test/  : the official, labelled validation set (50 per class) -> held out
The official test set has no labels and is not used.

Usage:
    python scripts/prepare_tiny_imagenet.py --zip datasets/downloads/tiny-imagenet/tiny-imagenet-200.zip \
        --output datasets/tinyimagenet [--seed 42]
Writes <output>/MANIFEST.json with the archive hash, split seed, per-split counts and
a hash of every file list. Refuses to overwrite an existing output directory.
"""

import argparse
import hashlib
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_members(archive):
    for info in archive.infolist():
        name = PurePosixPath(info.filename)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"Unsafe path in archive: {info.filename}")
        yield info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-per-class", type=int, default=50)
    args = parser.parse_args(argv)
    zip_path, output = Path(args.zip), Path(args.output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    raw = output.parent / (output.name + "_raw")
    if not raw.exists():
        with zipfile.ZipFile(zip_path) as archive:
            for info in safe_members(archive):
                archive.extract(info, raw)
    root = raw / "tiny-imagenet-200"
    wnids = sorted((root / "wnids.txt").read_text().split())
    if len(wnids) != 200:
        raise ValueError(f"Expected 200 classes, found {len(wnids)}")
    rng = random.Random(args.seed)
    plan = {"train": [], "val": [], "test": []}
    for wnid in wnids:
        images = sorted((root / "train" / wnid / "images").glob("*.JPEG"))
        if len(images) != 500:
            raise ValueError(f"{wnid}: expected 500 train images, found {len(images)}")
        shuffled = images[:]
        rng.shuffle(shuffled)
        plan["val"] += [(wnid, p) for p in sorted(shuffled[:args.val_per_class])]
        plan["train"] += [(wnid, p) for p in sorted(shuffled[args.val_per_class:])]
    annotations = (root / "val" / "val_annotations.txt").read_text().splitlines()
    for line in annotations:
        name, wnid = line.split("\t")[:2]
        plan["test"].append((wnid, root / "val" / "images" / name))
    tmp = output.parent / (output.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    counts, list_hashes = {}, {}
    for split, items in plan.items():
        names = []
        for wnid, source in items:
            target = tmp / split / wnid / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            names.append(f"{wnid}/{source.name}")
        names.sort()
        counts[split] = len(names)
        list_hashes[split] = hashlib.sha256("\n".join(names).encode()).hexdigest()
    overlap = ({n for _, p in plan["train"] for n in [p.name]} & {p.name for _, p in plan["val"]})
    if overlap:
        raise ValueError("train/val overlap")
    tmp.rename(output)
    manifest = {
        "dataset": "tiny-imagenet-200",
        "source": "http://cs231n.stanford.edu/tiny-imagenet-200.zip",
        "archive_sha256": sha256(zip_path),
        "split_seed": args.seed,
        "split_rule": "train/val: stratified from official train (450/50 per class); test: official labelled val",
        "classes": len(wnids),
        "counts": counts,
        "file_list_sha256": list_hashes,
        "test_partition_note": "test/ is held out; open it only for the final, logged evaluation.",
    }
    (output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.rmtree(raw)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
