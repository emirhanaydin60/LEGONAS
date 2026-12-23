import json
import sys
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from nas.cache import file_hash
from recovery_compatibility import (
    RECOVERY_SOURCE_COMPATIBILITY_POLICIES,
    WINDOWS_ATOMIC_REPLACE_POLICY,
    _POLICIES,
    _fingerprint,
    _sha256_file,
    apply_recovery_source_compatibility,
    validate_recovery_source_compatibility,
)


SEARCH_SOURCE_FILES = (
    "__init__.py", "common.py", "early_stopping.py", "evolution.py",
    "fitness.py", "gwo.py", "nsga2.py", "pareto.py", "pso.py",
    "random_search.py",
)


def _source_fixture(tmp_path):
    package_root = tmp_path / "nas"
    optimization = package_root / "optimization"
    optimization.mkdir(parents=True)
    policy_files = _POLICIES[WINDOWS_ATOMIC_REPLACE_POLICY]
    actual = {}
    for name in (
            "advanced_blocks.py", "cache.py", "checkpoint.py", "config.py",
            "data.py", "evaluation.py", "experiment.py", "flops.py", "losses.py",
            "medical.py", "models.py", "preprocessing.py", "provenance.py",
            "search_space.py", "training.py"):
        path = package_root / name
        path.write_text(f"# synthetic {name}\n", encoding="utf-8")
        actual[name] = file_hash(path)

    source_hasher = dict(actual)
    recorded_sources = dict(actual)
    for name, hashes in policy_files.items():
        source_hasher[name] = hashes["active_sha256"]
        recorded_sources[name] = hashes["journal_sha256"]

    recorded_search = {}
    search_hasher = {}
    for name in SEARCH_SOURCE_FILES:
        path = optimization / name
        path.write_text(f"# synthetic optimizer {name}\n", encoding="utf-8")
        digest = file_hash(path)
        relative = f"optimization\\{name}"
        recorded_search[relative] = digest
        search_hasher[relative] = digest

    def file_hasher(path):
        path = Path(path).resolve()
        try:
            relative = path.relative_to(package_root.resolve())
        except ValueError:
            return file_hash(path)
        relative_text = str(relative).replace("/", "\\")
        if relative_text in source_hasher:
            return source_hasher[relative_text]
        if relative_text in search_hasher:
            return search_hasher[relative_text]
        raise AssertionError(f"Unexpected source path requested: {relative}")

    experiment = tmp_path / "experiment"
    experiment.mkdir()
    payload = {
        "version": 1,
        "sources": recorded_sources,
        "search_sources": recorded_search,
        "records": [],
        "pending": {"run_id": "run_completed"},
    }
    journal = {**payload, "checksum": _fingerprint(payload)}
    journal_path = experiment / "search_checkpoint.json"
    journal_path.write_text(json.dumps(journal), encoding="utf-8")
    return experiment, package_root, journal, file_hasher


def test_windows_policy_accepts_only_the_exact_atomic_replace_source_pair(tmp_path):
    experiment, package_root, journal, file_hasher = _source_fixture(tmp_path)

    report = validate_recovery_source_compatibility(
        experiment,
        WINDOWS_ATOMIC_REPLACE_POLICY,
        platform_name="nt",
        package_root=package_root,
        file_hasher=file_hasher,
    )

    assert report["applied"] is True
    assert report["journal_source_hashes_preserved"] is True
    assert set(report["source_changes"]) == {"cache.py", "training.py"}
    assert report["source_changes"]["cache.py"]["journal_sha256"] == \
        _POLICIES[WINDOWS_ATOMIC_REPLACE_POLICY]["cache.py"]["journal_sha256"]
    assert report["source_changes"]["training.py"]["active_sha256"] == \
        _POLICIES[WINDOWS_ATOMIC_REPLACE_POLICY]["training.py"]["active_sha256"]
    assert report["strict_search_source_count"] == len(SEARCH_SOURCE_FILES)
    assert json.loads(
        (experiment / "search_checkpoint.json").read_text(
            encoding="utf-8"))["checksum"] == journal["checksum"]


@pytest.mark.parametrize(
    "mutation, message",
    [
        ("cache_old_hash", "outside policy"),
        ("training_current_hash", "outside policy"),
        ("unrelated_hash", "outside policy"),
        ("search_hash", "Optimizer/search source mismatch"),
        ("journal_checksum", "checksum is invalid"),
    ],
)
def test_windows_policy_rejects_unapproved_hash_or_journal_changes(
        tmp_path, mutation, message):
    experiment, package_root, journal, file_hasher = _source_fixture(tmp_path)
    current = json.loads(
        (experiment / "search_checkpoint.json").read_text(encoding="utf-8"))
    if mutation == "cache_old_hash":
        current["sources"]["cache.py"] = "0" * 64
    elif mutation == "training_current_hash":
        original_file_hasher = file_hasher
        file_hasher = lambda path: (
            "1" * 64 if Path(path).name == "training.py"
            else original_file_hasher(path))
    elif mutation == "unrelated_hash":
        current["sources"]["experiment.py"] = "2" * 64
    elif mutation == "search_hash":
        current["search_sources"]["optimization\\evolution.py"] = "3" * 64
    elif mutation == "journal_checksum":
        current["checksum"] = "4" * 64
    if mutation != "journal_checksum":
        payload = {key: value for key, value in current.items() if key != "checksum"}
        current["checksum"] = _fingerprint(payload)
    (experiment / "search_checkpoint.json").write_text(
        json.dumps(current), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        validate_recovery_source_compatibility(
            experiment,
            WINDOWS_ATOMIC_REPLACE_POLICY,
            platform_name="nt",
            package_root=package_root,
            file_hasher=file_hasher,
        )


def test_compatibility_policy_is_opt_in_and_windows_only(tmp_path):
    experiment, package_root, _journal, file_hasher = _source_fixture(tmp_path)
    with pytest.raises(ValueError, match="Unknown recovery source compatibility"):
        validate_recovery_source_compatibility(
            experiment, "allow-all", platform_name="nt",
            package_root=package_root, file_hasher=file_hasher)
    with pytest.raises(ValueError, match="supported only on Windows"):
        validate_recovery_source_compatibility(
            experiment, WINDOWS_ATOMIC_REPLACE_POLICY, platform_name="posix",
            package_root=package_root, file_hasher=file_hasher)
    assert set(RECOVERY_SOURCE_COMPATIBILITY_POLICIES) == {
        WINDOWS_ATOMIC_REPLACE_POLICY}


@pytest.mark.skipif(sys.platform != "win32", reason="Uses Windows-specific source hashes")
def test_scoped_hash_adapter_restores_functions_and_audits_experiment_metadata(
        tmp_path):
    import nas.experiment as experiment_module

    package_root = Path(experiment_module.__file__).resolve().parent
    policy_files = _POLICIES[WINDOWS_ATOMIC_REPLACE_POLICY]
    experiment_path = tmp_path / "experiment"
    experiment_path.mkdir()
    payload = {
        "sources": {
            name: hashes["journal_sha256"]
            for name, hashes in policy_files.items()
        },
        "search_sources": {},
        "records": [],
        "pending": None,
    }
    journal = {**payload, "checksum": _fingerprint(payload)}
    journal_path = experiment_path / "search_checkpoint.json"
    journal_path.write_text(json.dumps(journal), encoding="utf-8")
    report = {
        "policy": WINDOWS_ATOMIC_REPLACE_POLICY,
        "applied": True,
        "package_root": str(package_root),
        "experiment_path": str(experiment_path),
        "journal_path": str(journal_path),
        "journal_checksum": journal["checksum"],
        "journal_source_hashes_preserved": True,
        "recovery_tool": {
            "path": str(Path(__file__).resolve().parents[1]
                        / "scripts" / "recovery_compatibility.py"),
            "sha256": _sha256_file(
                Path(__file__).resolve().parents[1]
                / "scripts" / "recovery_compatibility.py"),
        },
        "source_changes": {
            name: dict(hashes)
            for name, hashes in policy_files.items()
        },
    }
    original_hash = experiment_module.file_hash
    original_write_json = experiment_module.write_json
    metadata_path = experiment_path / "experiment.json"
    unrelated_path = package_root / "experiment.py"

    with apply_recovery_source_compatibility(report):
        assert experiment_module.file_hash(package_root / "cache.py") == \
            policy_files["cache.py"]["journal_sha256"]
        assert experiment_module.file_hash(package_root / "training.py") == \
            policy_files["training.py"]["journal_sha256"]
        assert experiment_module.file_hash(unrelated_path) == \
            original_hash(unrelated_path)
        experiment_module.write_json(metadata_path, {"status": "running"})
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["recovery_source_compatibility"]["policy"] == \
            report["policy"]
        assert metadata["recovery_source_compatibility"]["outcome"] == \
            "in_progress"

    assert experiment_module.file_hash is original_hash
    assert experiment_module.write_json is original_write_json


@pytest.mark.skipif(sys.platform != "win32", reason="Uses Windows-specific source hashes")
def test_hash_adapter_refuses_if_allowlisted_file_changes_during_recovery(
        tmp_path, monkeypatch):
    import nas.experiment as experiment_module

    package_root = Path(experiment_module.__file__).resolve().parent
    experiment_path = tmp_path / "experiment"
    experiment_path.mkdir()
    policy_files = _POLICIES[WINDOWS_ATOMIC_REPLACE_POLICY]
    payload = {
        "sources": {
            name: hashes["journal_sha256"]
            for name, hashes in policy_files.items()
        },
        "search_sources": {},
        "records": [],
        "pending": None,
    }
    journal = {**payload, "checksum": _fingerprint(payload)}
    journal_path = experiment_path / "search_checkpoint.json"
    journal_path.write_text(json.dumps(journal), encoding="utf-8")
    report = {
        "policy": WINDOWS_ATOMIC_REPLACE_POLICY,
        "applied": True,
        "package_root": str(package_root),
        "experiment_path": str(experiment_path),
        "journal_path": str(journal_path),
        "journal_checksum": journal["checksum"],
        "journal_source_hashes_preserved": True,
        "recovery_tool": {
            "path": str(Path(__file__).resolve().parents[1]
                        / "scripts" / "recovery_compatibility.py"),
            "sha256": _sha256_file(
                Path(__file__).resolve().parents[1]
                / "scripts" / "recovery_compatibility.py"),
        },
        "source_changes": {
            name: dict(hashes)
            for name, hashes in _POLICIES[WINDOWS_ATOMIC_REPLACE_POLICY].items()
        },
    }
    original_hash = experiment_module.file_hash

    calls = []

    def changed_hash(path):
        if Path(path).resolve() == (package_root / "cache.py").resolve():
            calls.append(True)
            return (policy_files["cache.py"]["active_sha256"]
                    if len(calls) == 1 else "5" * 64)
        return original_hash(path)

    monkeypatch.setattr(experiment_module, "file_hash", changed_hash)
    try:
        with pytest.raises(RuntimeError, match="changed during search"):
            with apply_recovery_source_compatibility(report):
                experiment_module.file_hash(package_root / "cache.py")
    finally:
        monkeypatch.setattr(experiment_module, "file_hash", original_hash)


def _interrupted_pending_experiment(tmp_path, monkeypatch):
    import nas.experiment as experiment_module
    from nas.search_space import Genome

    config = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")
        .read_text(encoding="utf-8"))
    config["search"].update(
        algorithm="evolution", population=1, iterations=1,
        latency_warmup=0, latency_repeats=1, measure_latency=False)
    config["cache"] = {"enabled": False}
    genome = Genome.decode([0] * 5)
    monkeypatch.setattr(
        experiment_module.evolution, "search",
        lambda evaluator, **kwargs: evaluator(genome))
    trained = []
    real_train = experiment_module.train

    def counted_train(*args, **kwargs):
        trained.append(True)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(experiment_module, "train", counted_train)
    real_write_json = experiment_module.write_json
    interrupted = []

    def fail_before_candidate_commit(path, data):
        if (Path(path).name == "search_checkpoint.json"
                and data.get("records") and not interrupted):
            interrupted.append(True)
            raise OSError("simulated journal commit interruption")
        return real_write_json(path, data)

    monkeypatch.setattr(
        experiment_module, "write_json", fail_before_candidate_commit)
    with pytest.raises(OSError, match="simulated journal commit interruption"):
        experiment_module.run_search(config, tmp_path)
    experiment = next(tmp_path.glob("study_*/experiment_*"))
    run = next(experiment.glob("run_*"))
    assert json.loads((run / "run.json").read_text(
        encoding="utf-8"))["status"] == "completed"
    monkeypatch.setattr(experiment_module, "write_json", real_write_json)

    journal_path = experiment / "search_checkpoint.json"
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    journal["sources"]["cache.py"] = _POLICIES[
        WINDOWS_ATOMIC_REPLACE_POLICY]["cache.py"]["journal_sha256"]
    journal["sources"]["training.py"] = _POLICIES[
        WINDOWS_ATOMIC_REPLACE_POLICY]["training.py"]["journal_sha256"]
    payload = {key: value for key, value in journal.items() if key != "checksum"}
    journal["checksum"] = experiment_module.hash_value(payload)
    journal_path.write_text(json.dumps(journal), encoding="utf-8")
    return config, experiment, run, journal_path, trained


def _actual_source_report(experiment):
    from nas import experiment as experiment_module

    journal_path = experiment / "search_checkpoint.json"
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    return {
        "policy": WINDOWS_ATOMIC_REPLACE_POLICY,
        "applied": True,
        "package_root": str(Path(experiment_module.__file__).resolve().parent),
        "experiment_path": str(experiment.resolve()),
        "journal_path": str(journal_path.resolve()),
        "journal_checksum": journal["checksum"],
        "journal_source_hashes_preserved": True,
        "recovery_tool": {
            "path": str(Path(__file__).resolve().parents[1]
                        / "scripts" / "recovery_compatibility.py"),
            "sha256": _sha256_file(
                Path(__file__).resolve().parents[1]
                / "scripts" / "recovery_compatibility.py"),
        },
        "source_changes": {
            name: dict(hashes)
            for name, hashes in _POLICIES[WINDOWS_ATOMIC_REPLACE_POLICY].items()
        },
    }


@pytest.mark.skipif(sys.platform != "win32", reason="Uses Windows-specific source hashes")
def test_compatibility_recovers_completed_pending_run_without_training(
        tmp_path, monkeypatch):
    import nas.experiment as experiment_module

    config, experiment, run, journal_path, trained = \
        _interrupted_pending_experiment(tmp_path, monkeypatch)
    original_checkpoint = (run / "checkpoint.pt").read_bytes()
    report = _actual_source_report(experiment)

    with apply_recovery_source_compatibility(report):
        resumed = experiment_module.run_search(
            config, tmp_path, resume_path=experiment)

    assert resumed == experiment.resolve()
    assert len(trained) == 1
    assert (run / "checkpoint.pt").read_bytes() == original_checkpoint
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    assert len(journal["records"]) == 1
    assert journal["pending"] is None
    state = json.loads((experiment / "experiment.json").read_text(
        encoding="utf-8"))
    assert state["recovery_source_compatibility"]["policy"] == \
        WINDOWS_ATOMIC_REPLACE_POLICY
    assert state["recovery_source_compatibility"]["outcome"] == "completed"
    assert state["status"] == "completed"


@pytest.mark.skipif(sys.platform != "win32", reason="Uses Windows-specific source hashes")
@pytest.mark.parametrize(
    "failure", ["config", "runtime", "dataset", "checkpoint"])
def test_compatibility_keeps_resume_validation_and_journal_on_failure(
        tmp_path, monkeypatch, failure):
    import nas.experiment as experiment_module

    config, experiment, run, journal_path, trained = \
        _interrupted_pending_experiment(tmp_path, monkeypatch)
    report = _actual_source_report(experiment)
    journal_before = journal_path.read_bytes()
    backup_path = journal_path.with_name("search_checkpoint.json.bak")
    backup_before = backup_path.read_bytes() if backup_path.is_file() else None
    if failure == "config":
        config["training"]["epochs"] = 2
    elif failure == "runtime":
        runtime = experiment_module.runtime_environment(
            experiment_module.torch.device(config["device"]))
        monkeypatch.setattr(
            experiment_module, "runtime_environment",
            lambda _device: {**runtime, "python": "incompatible-runtime"})
    elif failure == "dataset":
        monkeypatch.setattr(
            experiment_module, "search_data_fingerprint",
            lambda *_args, **_kwargs: "d" * 64)
    else:
        (run / "checkpoint.pt").write_bytes(b"corrupt checkpoint")
    checkpoint_before = (run / "checkpoint.pt").read_bytes()

    with apply_recovery_source_compatibility(report):
        with pytest.raises((ValueError, RuntimeError), match=(
                "incompatible|configuration|corrupt|artifact|checkpoint|environment")):
            experiment_module.run_search(
                config, tmp_path, resume_path=experiment)

    assert journal_path.read_bytes() == journal_before
    if backup_before is not None:
        assert backup_path.read_bytes() == backup_before
    assert (run / "checkpoint.pt").read_bytes() == checkpoint_before
    assert len(trained) == 1
    state = json.loads((experiment / "experiment.json").read_text(
        encoding="utf-8"))
    if "recovery_source_compatibility" in state:
        assert state["recovery_source_compatibility"]["outcome"] == "failed"
    else:
        assert failure == "config"


def test_historical_source_hashes_remain_strict_without_explicit_policy(
        tmp_path, monkeypatch):
    import nas.experiment as experiment_module

    config, experiment, _run, journal_path, trained = \
        _interrupted_pending_experiment(tmp_path, monkeypatch)
    journal_before = journal_path.read_bytes()

    with pytest.raises(ValueError, match="incompatible with current protocol"):
        experiment_module.run_search(
            config, tmp_path, resume_path=experiment)

    assert journal_path.read_bytes() == journal_before
    assert len(trained) == 1
