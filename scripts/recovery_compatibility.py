"""Explicit, narrowly scoped source compatibility for Windows recovery runs."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from pathlib import PureWindowsPath


WINDOWS_ATOMIC_REPLACE_POLICY = "windows-atomic-replace-v1"
RECOVERY_SOURCE_COMPATIBILITY_POLICIES = {
    WINDOWS_ATOMIC_REPLACE_POLICY: "allow exact Windows atomic-replace I/O-only source pair"
}
_POLICIES = {
    WINDOWS_ATOMIC_REPLACE_POLICY: {
        "cache.py": {
            "journal_sha256": (
                "b5899fcae0011adc9515583414f413fb992713c40f1ebbf2b724df3e474c2d0c"),
            "active_sha256": (
                "38301a8e869caa7eb3d75765dc095a1ab78a4c36f8aa1d0b08c15cd1de58cb14"),
            "reason": "bounded retries for transient Windows atomic replace errors",
        },
        "training.py": {
            "journal_sha256": (
                "3ff75327ce50e259e38c85e29634c4de48008e6bf926d0e4bf1a990e469cdc92"),
            "active_sha256": (
                "4d16a8c55d8ad1272ff5c1f0ea3eb4d0a5a1cf3338aadce321e05d2d85702548"),
            "reason": "uses the cache module's atomic replace retry for torch checkpoints",
        },
    },
}
_SOURCE_FILES = {
    "advanced_blocks.py", "cache.py", "checkpoint.py", "config.py", "data.py",
    "evaluation.py", "experiment.py", "flops.py", "losses.py", "medical.py",
    "models.py", "preprocessing.py", "provenance.py", "search_space.py",
    "training.py",
}


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_journal(path):
    with Path(path).open(encoding="utf-8") as stream:
        journal = json.load(stream)
    if not isinstance(journal, dict):
        raise ValueError("Search journal must be a JSON object")
    checksum = journal.get("checksum")
    payload = {key: value for key, value in journal.items() if key != "checksum"}
    if not isinstance(checksum, str) or checksum != _fingerprint(payload):
        raise ValueError("Search journal checksum is invalid")
    return journal


def _safe_package_path(package_root, relative_path):
    relative = Path(*PureWindowsPath(str(relative_path)).parts)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe journal source path: {relative_path!r}")
    path = (Path(package_root) / relative).resolve()
    try:
        path.relative_to(Path(package_root).resolve())
    except ValueError as exc:
        raise ValueError(f"Journal source escapes package root: {relative_path!r}") from exc
    return path


def validate_recovery_source_compatibility(
        experiment_path, policy, *, platform_name=None, file_hasher=None,
        package_root=None):
    """Validate the one approved I/O-only source-hash compatibility policy."""
    if policy not in _POLICIES:
        raise ValueError(f"Unknown recovery source compatibility policy: {policy!r}")
    platform_name = os.name if platform_name is None else platform_name
    if platform_name != "nt":
        raise ValueError(
            f"{policy} is supported only on Windows, not platform {platform_name!r}")

    experiment_path = Path(experiment_path).resolve()
    journal_path = experiment_path / "search_checkpoint.json"
    journal = _read_journal(journal_path)
    recorded_sources = journal.get("sources")
    recorded_search_sources = journal.get("search_sources")
    if not isinstance(recorded_sources, dict) \
            or not isinstance(recorded_search_sources, dict):
        raise ValueError("Search journal source provenance is incomplete")

    package_root = Path(package_root or Path(__file__).resolve().parents[1] / "nas").resolve()
    file_hasher = file_hasher or _sha256_file
    if set(recorded_sources) != _SOURCE_FILES:
        raise ValueError("Search journal NAS source list is incomplete or unexpected")
    policy_files = _POLICIES[policy]
    mismatches = {}
    verified_source_count = 0
    for relative_path, recorded_hash in recorded_sources.items():
        path = _safe_package_path(package_root, relative_path)
        if not path.is_file():
            raise FileNotFoundError(f"Journal source file is missing: {path}")
        current_hash = file_hasher(path)
        expected_policy = policy_files.get(relative_path)
        if current_hash == recorded_hash:
            verified_source_count += 1
            continue
        if (expected_policy is None
                or recorded_hash != expected_policy["journal_sha256"]
                or current_hash != expected_policy["active_sha256"]):
            raise ValueError(
                f"Recovery source mismatch is outside policy {policy}: "
                f"{relative_path} recorded={recorded_hash} current={current_hash}")
        mismatches[relative_path] = {
            "journal_sha256": recorded_hash,
            "active_sha256": current_hash,
            "reason": expected_policy["reason"],
        }

    if set(mismatches) != set(policy_files):
        raise ValueError(
            f"Policy {policy} requires exactly these source changes: "
            f"{sorted(policy_files)}; found {sorted(mismatches)}")

    recorded_search_paths = {
        PureWindowsPath(str(name)).as_posix(): value
        for name, value in recorded_search_sources.items()
    }
    expected_search_paths = {
        path.relative_to(package_root).as_posix()
        for path in (package_root / "optimization").glob("*.py")
    }
    if set(recorded_search_paths) != expected_search_paths:
        raise ValueError("Search journal optimizer source list is incomplete or unexpected")
    verified_search_source_count = 0
    for relative_path, recorded_hash in recorded_search_paths.items():
        path = _safe_package_path(package_root, relative_path)
        if not path.is_file():
            raise FileNotFoundError(f"Journal optimizer source is missing: {path}")
        current_hash = file_hasher(path)
        if current_hash != recorded_hash:
            raise ValueError(
                f"Optimizer/search source mismatch: {relative_path} "
                f"recorded={recorded_hash} current={current_hash}")
        verified_search_source_count += 1

    return {
        "policy": policy,
        "applied": True,
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_path": str(experiment_path),
        "journal_path": str(journal_path),
        "package_root": str(package_root),
        "journal_checksum": journal["checksum"],
        "journal_source_hashes_preserved": True,
        "recovery_tool": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256_file(__file__),
        },
        "source_changes": mismatches,
        "strict_source_count": verified_source_count,
        "strict_search_source_count": verified_search_source_count,
        "scope": (
            "Only the exact recorded-to-current cache.py/training.py hashes "
            "listed by this policy are compatible; config, runtime, data, "
            "optimizer/search sources and all other source hashes remain strict."),
    }


@contextmanager
def apply_recovery_source_compatibility(report):
    """Temporarily map the approved I/O-only files to their journal identities."""
    if not isinstance(report, dict) or report.get("policy") not in _POLICIES:
        raise ValueError("A validated recovery compatibility report is required")
    if report.get("applied") is not True:
        raise ValueError("Recovery source compatibility was not validated")

    import nas.experiment as experiment_module

    package_root = Path(report.get("package_root") or
                        Path(experiment_module.__file__).resolve().parent).resolve()
    if package_root != Path(experiment_module.__file__).resolve().parent:
        raise ValueError("Recovery source report belongs to a different NAS package root")
    experiment_value = report.get("experiment_path")
    journal_value = report.get("journal_path")
    if not isinstance(experiment_value, str) or not isinstance(journal_value, str):
        raise ValueError("Recovery source report is missing its experiment or journal path")
    experiment_path = Path(experiment_value).resolve()
    journal_path = (experiment_path / "search_checkpoint.json").resolve()
    if Path(journal_value).resolve() != journal_path:
        raise ValueError("Recovery source report belongs to a different search journal")
    journal = _read_journal(journal_path)
    if journal.get("checksum") != report.get("journal_checksum"):
        raise ValueError("Search journal changed after recovery compatibility validation")
    if report.get("journal_source_hashes_preserved") is not True:
        raise ValueError("Recovery source report does not preserve journal provenance")
    tool = report.get("recovery_tool")
    if (not isinstance(tool, dict)
            or Path(tool.get("path", "")).resolve() != Path(__file__).resolve()
            or tool.get("sha256") != _sha256_file(__file__)):
        raise ValueError("Recovery compatibility tool provenance is invalid")
    policy_files = _POLICIES[report["policy"]]
    if set(report.get("source_changes", {})) != set(policy_files):
        raise ValueError("Recovery source report does not include the exact approved source pair")

    original_file_hash = experiment_module.file_hash
    overrides = {}
    for name, hashes in report["source_changes"].items():
        path = (package_root / name).resolve()
        if journal.get("sources", {}).get(name) != hashes.get("journal_sha256"):
            raise ValueError(f"Recovery source report does not match journal provenance: {name}")
        if (hashes.get("journal_sha256")
                != _POLICIES[report["policy"]][name]["journal_sha256"]
                or hashes.get("active_sha256")
                != _POLICIES[report["policy"]][name]["active_sha256"]):
            raise ValueError(f"Recovery compatibility report was altered: {name}")
        if original_file_hash(path) != hashes["active_sha256"]:
            raise RuntimeError(
                f"Recovery-compatible source changed after validation: {path}")
        overrides[path] = hashes

    original_write_json = experiment_module.write_json
    experiment_metadata_path = (experiment_path / "experiment.json").resolve()

    def compatible_file_hash(path):
        resolved = Path(path).resolve()
        hashes = overrides.get(resolved)
        if hashes is None:
            return original_file_hash(path)
        active_hash = original_file_hash(resolved)
        if active_hash != hashes["active_sha256"]:
            raise RuntimeError(
                f"Recovery-compatible source changed during search: {resolved}")
        return hashes["journal_sha256"]

    def write_recovery_metadata(path, value):
        if Path(path).resolve() == experiment_metadata_path:
            value = dict(value)
            audit = dict(report)
            audit["outcome"] = {
                "completed": "completed",
                "failed": "failed",
                "interrupted": "interrupted",
            }.get(value.get("status"), "in_progress")
            value["recovery_source_compatibility"] = audit
        return original_write_json(path, value)

    experiment_module.file_hash = compatible_file_hash
    experiment_module.write_json = write_recovery_metadata
    try:
        yield
    finally:
        experiment_module.file_hash = original_file_hash
        experiment_module.write_json = original_write_json
