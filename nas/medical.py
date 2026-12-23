"""Explicit, group-disjoint medical dataset manifests."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .preprocessing import resize


FIELDS = ("image", "label", "group", "split")
SPLITS = ("train", "val", "test")


def resolve_image(root, image):
    root = Path(root).resolve()
    path = (root / image).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Image must be an existing file inside dataset root: {image}")
    return path


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not set(FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"Manifest must contain columns {FIELDS}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    seen_images, group_splits = set(), {}
    for row in rows:
        for field in FIELDS:
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Empty {field} in manifest")
            row[field] = value.strip()
        if row["split"] not in SPLITS:
            raise ValueError(f"Invalid split: {row['split']}")
        if row["image"] in seen_images:
            raise ValueError(f"Image listed more than once: {row['image']}")
        seen_images.add(row["image"])
        existing = group_splits.setdefault(row["group"], row["split"])
        if existing != row["split"]:
            raise ValueError(f"Group appears in multiple splits: {row['group']}")
    if {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Manifest must contain nonempty train, val and test splits")
    return rows


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


def audit_images(root, rows, splits):
    """Reject duplicate content across requested partitions."""
    seen = {}
    for row in rows:
        if row["split"] not in splits:
            continue
        path = resolve_image(root, row["image"])
        signature = digest(path)
        previous = seen.setdefault(signature, (row["split"], row["label"]))
        if previous[0] != row["split"]:
            raise ValueError("Identical image content occurs across dataset splits")
        if previous[1] != row["label"]:
            raise ValueError("Identical image content has conflicting labels")


class MedicalDataset(Dataset):
    def __init__(self, rows, root, classes, split, transform):
        if len(set(classes)) != len(classes) or not classes:
            raise ValueError("class_names must be nonempty and unique")
        self.samples = []
        self.transform = transform
        for row in rows:
            if row["split"] == split:
                if row["label"] not in classes:
                    raise ValueError(f"Unknown class: {row['label']}")
                self.samples.append((resolve_image(root, row["image"]), classes.index(row["label"])))
        if not self.samples:
            raise ValueError(f"Empty {split} split")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), target


def medical_datasets(config, include_test=False):
    classes = config["class_names"]
    if len(classes) != int(config["num_classes"]):
        raise ValueError("class_names must match num_classes")
    rows = read_manifest(config["manifest"])
    root = config["root"]
    splits = SPLITS if include_test else ("train", "val")
    audit_images(root, rows, splits)
    mean = config.get("mean", [0.485, 0.456, 0.406])
    std = config.get("std", [0.229, 0.224, 0.225])
    common = [resize(config), transforms.ToTensor(),
              transforms.Normalize(mean, std)]
    augmentation = ([transforms.RandomHorizontalFlip(p=config.get("horizontal_flip_probability", .5))]
                    if config.get("horizontal_flip", False) else [])
    return tuple(MedicalDataset(rows, root, classes, split,
                                transforms.Compose(augmentation + common if split == "train" else common))
                 for split in splits)


def assign_group_splits(rows, seed, validation_fraction, test_fraction, attempts=1000):
    """Assign whole groups reproducibly; class representation is required in each split."""
    val, test = float(validation_fraction), float(test_fraction)
    if not 0 < val < 1 or not 0 < test < 1 or val + test >= 1:
        raise ValueError("Split fractions must be positive and sum to less than one")
    if attempts < 1:
        raise ValueError("attempts must be positive")
    if not rows or any(not isinstance(row.get(k), str) or not row[k].strip()
                       for row in rows for k in ("image", "label", "group")):
        raise ValueError("Each image requires a nonempty image, label and group")
    images = [row["image"] for row in rows]
    if len(images) != len(set(images)):
        raise ValueError("Input image paths must be unique")
    groups = sorted({row["group"] for row in rows})
    n = len(groups)
    nval, ntest = max(1, round(n * val)), max(1, round(n * test))
    if n - nval - ntest < 1:
        raise ValueError("Too few groups for requested fractions")
    labels = sorted({row["label"] for row in rows})
    for label in labels:
        if len({r["group"] for r in rows if r["label"] == label}) < 3:
            raise ValueError(f"Class {label!r} occurs in fewer than three groups")
    rng = np.random.default_rng(seed)
    best = None
    counts = {label: sum(r["label"] == label for r in rows) for label in labels}
    target = {"train": 1 - val - test, "val": val, "test": test}
    for _ in range(attempts):
        order = rng.permutation(groups)
        mapping = {g: "test" for g in order[:ntest]}
        mapping.update({g: "val" for g in order[ntest:ntest + nval]})
        mapping.update({g: "train" for g in order[ntest + nval:]})
        split_counts = {s: {label: 0 for label in labels} for s in SPLITS}
        for row in rows:
            split_counts[mapping[row["group"]]][row["label"]] += 1
        if any(split_counts[s][label] == 0 for s in SPLITS for label in labels):
            continue
        error = sum((split_counts[s][label] / counts[label] - target[s]) ** 2
                    for s in SPLITS for label in labels)
        if best is None or error < best[0]:
            best = (error, mapping)
    if best is None:
        raise ValueError("Could not place every class in each group-disjoint split; revise data or fractions")
    return [{**row, "split": best[1][row["group"]]} for row in rows]


def prepare_manifest(rows, root, output, seed, validation_fraction, test_fraction):
    """Create and audit a manifest as an explicit data-preparation step."""
    assigned = assign_group_splits(rows, seed, validation_fraction, test_fraction)
    audit_images(root, assigned, SPLITS)
    output = Path(output)
    report_path = output.with_name(output.name + ".provenance.json")
    if report_path.exists():
        raise FileExistsError(f"Provenance file already exists: {report_path}")
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(assigned)
    report = {"seed": seed, "algorithm": "best of 1000 seeded group permutations",
              "requested_validation_fraction": validation_fraction,
              "requested_test_fraction": test_fraction,
              "manifest_sha256": digest(output).hex(),
              "samples": {s: sum(r["split"] == s for r in assigned) for s in SPLITS},
              "groups": {s: len({r["group"] for r in assigned if r["split"] == s}) for s in SPLITS}}
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report


def read_label_group_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not {"image", "label", "group"}.issubset(reader.fieldnames):
            raise ValueError("Input CSV requires image,label,group columns")
        rows = list(reader)
        if any(not isinstance(row.get(k), str) or not row[k].strip()
               for row in rows for k in ("image", "label", "group")):
            raise ValueError("Each image requires a nonempty image, label and group")
        return [{k: row[k].strip() for k in ("image", "label", "group")} for row in rows]


def read_isic2019(ground_truth, groups_csv, classes, image_dir):
    """Read official one-hot ground truth and a user-supplied image-to-group map."""
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("ISIC classes must be nonempty and unique")
    with Path(groups_csv).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not {"image", "group"}.issubset(reader.fieldnames):
            raise ValueError("ISIC group CSV requires image,group columns")
        groups = {}
        for row in reader:
            image, group = row["image"].strip(), row["group"].strip()
            if not image or not group or image in groups:
                raise ValueError("ISIC group IDs must be unique and nonempty")
            groups[image] = group
    with Path(ground_truth).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not {"image", *classes}.issubset(reader.fieldnames):
            raise ValueError("ISIC ground truth is missing requested class columns")
        rows = []
        for row in reader:
            image = row["image"].strip()
            if image not in groups:
                raise ValueError(f"Missing group ID for image {image}")
            values = [float(row[name]) for name in classes]
            if any(value not in (0.0, 1.0) for value in values) or sum(values) != 1:
                raise ValueError(f"Expected exactly one ISIC class for image {image}")
            rows.append({"image": str(Path(image_dir) / (image + ".jpg")),
                         "label": classes[values.index(1.0)], "group": groups[image]})
    return rows
