import csv
import json
from pathlib import Path

from PIL import Image
import pytest
import yaml

from nas.data import loaders, test_loader as make_test_loader
from nas.experiment import run_search
from nas.finalize import finalize
from nas.medical import assign_group_splits, prepare_manifest, read_manifest, read_isic2019, read_label_group_csv
from nas.provenance import search_data_fingerprint


def make_rows(root):
    rows = []
    for label in range(2):
        for group in range(5):
            image = f"image_{label}_{group}.png"
            Image.new("RGB", (4, 4), (label * 100, group * 30, 7)).save(root / image)
            rows.append({"image": image, "label": str(label), "group": f"{label}_{group}"})
    return rows


def test_group_splits_and_no_test_images_in_search(tmp_path, monkeypatch):
    rows = make_rows(tmp_path)
    assert assign_group_splits(rows, 7, .2, .2) == assign_group_splits(rows, 7, .2, .2)
    manifest = tmp_path / "manifest.csv"
    report = prepare_manifest(rows, tmp_path, manifest, 7, .2, .2)
    assert report["samples"] == {"train": 6, "val": 2, "test": 2}
    assert (tmp_path / "manifest.csv.provenance.json").is_file()
    assigned = read_manifest(manifest)
    test_names = {r["image"] for r in assigned if r["split"] == "test"}
    from nas import medical
    original_digest = medical.digest
    def reject_test(path):
        assert path.name not in test_names
        return original_digest(path)
    monkeypatch.setattr(medical, "digest", reject_test)
    config = dict(name="brain_tumor", root=str(tmp_path), manifest=str(manifest),
                  class_names=["0", "1"], num_classes=2, batch_size=2)
    train, val = loaders(config, 7)
    assert len(train.dataset) == 6 and len(val.dataset) == 2
    assert next(iter(train))[0].shape == (2, 3, 224, 224)
    fingerprint = search_data_fingerprint(config, train, val)
    train_image = next(r["image"] for r in assigned if r["split"] == "train")
    Image.new("RGB", (4, 4), (254, 253, 252)).save(tmp_path / train_image)
    assert fingerprint != search_data_fingerprint(config, train, val)
    monkeypatch.setattr(medical, "digest", original_digest)
    assert len(make_test_loader(config, 7).dataset) == 2


def test_leakage_and_missing_groups_rejected(tmp_path):
    rows = make_rows(tmp_path)
    rows[0]["group"] = rows[1]["group"]
    assigned = assign_group_splits(rows, 1, .2, .2)
    assigned[0]["split"] = "train"
    assigned[1]["split"] = "test"
    path = tmp_path / "bad.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "label", "group", "split"])
        writer.writeheader()
        writer.writerows(assigned)
    with pytest.raises(ValueError, match="multiple splits"):
        read_manifest(path)
    rows[0]["group"] = ""
    with pytest.raises(ValueError, match="nonempty"):
        assign_group_splits(rows, 1, .2, .2)


def test_isic_one_hot_and_explicit_groups(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("image,MEL,NV\nISIC_1,1,0\nISIC_2,0,1\n", encoding="utf-8")
    groups = tmp_path / "groups.csv"
    groups.write_text("image,group\nISIC_1,p1\nISIC_2,p2\n", encoding="utf-8")
    rows = read_isic2019(labels, groups, ["MEL", "NV"], "images")
    assert rows[0]["label"] == "MEL" and rows[1]["group"] == "p2"
    groups.write_text("image,group\nISIC_1,p1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing group"):
        read_isic2019(labels, groups, ["MEL", "NV"], "images")
    malformed = tmp_path / "malformed.csv"
    malformed.write_text("image,label,group\nimage.png,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty"):
        read_label_group_csv(malformed)


def test_identical_cross_split_images_are_rejected(tmp_path):
    rows = make_rows(tmp_path)
    assigned = assign_group_splits(rows, 7, .2, .2)
    train = next(r for r in assigned if r["split"] == "train")
    val = next(r for r in assigned if r["split"] == "val")
    (tmp_path / val["image"]).write_bytes((tmp_path / train["image"]).read_bytes())
    with pytest.raises(ValueError, match="Identical"):
        prepare_manifest(rows, tmp_path, tmp_path / "manifest.csv", 7, .2, .2)


def test_identical_images_with_conflicting_labels_rejected(tmp_path):
    rows = make_rows(tmp_path)
    rows[5]["group"] = rows[0]["group"]
    (tmp_path / rows[5]["image"]).write_bytes((tmp_path / rows[0]["image"]).read_bytes())
    with pytest.raises(ValueError, match="conflicting labels"):
        prepare_manifest(rows, tmp_path, tmp_path / "manifest.csv", 7, .2, .2)


def test_grouped_search_then_held_out_finalization(tmp_path):
    rows = make_rows(tmp_path)
    manifest = tmp_path / "manifest.csv"
    prepare_manifest(rows, tmp_path, manifest, 7, .2, .2)
    config = yaml.safe_load((Path("configs") / "smoke.yaml").read_text(encoding="utf-8"))
    config["dataset"] = dict(name="brain_tumor", root=str(tmp_path), manifest=str(manifest),
                             class_names=["0", "1"], num_classes=2, batch_size=2,
                             loss={"name": "focal", "class_weights": "balanced"})
    config["search"].update(algorithm="random", population=1, iterations=1,
                            latency_warmup=0, latency_repeats=1)
    experiment = run_search(config, tmp_path / "results")
    run = next(experiment.glob("run_*"))
    assert json.loads((run / "run.json").read_text())["effective_loss"]["name"] == "focal"
    final = finalize(run, 1)
    metrics = json.loads((final / "metrics.json").read_text())
    assert sum(map(sum, metrics["test"]["confusion_matrix"])) == 2
    assert len(json.loads((final / "final.json").read_text())["test_data_fingerprint"]) == 64
