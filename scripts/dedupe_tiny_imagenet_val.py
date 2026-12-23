"""Move validation images that are byte-identical to a train image out of Tiny-ImageNet val.

2026-11-29: 5 images of the official Tiny-ImageNet train set occur twice under
different class labels (known label noise); our stratified split put one copy in train and
one in val, and nas/data.py refuses such a split. The val copy is moved to
datasets/tinyimagenet_excluded/val/<wnid>/ (not deleted) and MANIFEST.json records it.
Only train/ and val/ are read; test/ is not touched.
"""

import hashlib
import json
import os
import shutil
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets/tinyimagenet"
EXCLUDED = ROOT / "datasets/tinyimagenet_excluded"


def list_hash(split_dir):
    names = sorted(f"{p.parent.name}/{p.name}" for p in split_dir.rglob("*") if p.is_file())
    return len(names), hashlib.sha256("\n".join(names).encode()).hexdigest()


def main():
    manifest_path = DATA / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "excluded_val" in manifest:
        raise SystemExit("already deduplicated")
    count, digest = list_hash(DATA / "val")
    if (count, digest) != (manifest["counts"]["val"], manifest["file_list_sha256"]["val"]):
        raise SystemExit("val folder does not match MANIFEST.json")
    train = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in (DATA / "train").rglob("*") if p.is_file()}
    moved = []
    for path in sorted(p for p in (DATA / "val").rglob("*") if p.is_file()):
        twin = train.get(hashlib.sha256(path.read_bytes()).hexdigest())
        if twin is None:
            continue
        target = EXCLUDED / "val" / path.parent.name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        moved.append({"val_file": f"{path.parent.name}/{path.name}",
                      "identical_train_file": f"{twin.parent.name}/{twin.name}",
                      "same_label": path.parent.name == twin.parent.name})
    count, digest = list_hash(DATA / "val")
    manifest["file_list_sha256_before_dedup"] = {"val": manifest["file_list_sha256"]["val"]}
    manifest["counts"]["val"] = count
    manifest["file_list_sha256"]["val"] = digest
    manifest["excluded_val"] = {
        "date": date.today().isoformat(), "script": "scripts/dedupe_tiny_imagenet_val.py",
        "reason": "byte-identical to a train image (official train label noise); moved to "
                  "datasets/tinyimagenet_excluded/val", "files": moved}
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, manifest_path)
    print(json.dumps(manifest["excluded_val"], indent=2), "\nval count", count)


if __name__ == "__main__":
    main()
