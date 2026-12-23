"""Persistent, process-safe cache for completed candidate evaluations."""

from contextlib import contextmanager
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import time


LOG = logging.getLogger(__name__)
SCHEMA_VERSION = 1
_REPLACE_MAX_ATTEMPTS = 8
_REPLACE_INITIAL_DELAY_SECONDS = .025
_REPLACE_MAX_DELAY_SECONDS = .4
_WINDOWS_TRANSIENT_REPLACE_ERRORS = {5, 32, 33}
_thread_locks = {}
_thread_locks_guard = threading.Lock()


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def fingerprint(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def identities(architecture, protocol):
    architecture_id = fingerprint({"schema": SCHEMA_VERSION, "architecture": architecture})
    evaluation_id = fingerprint({"schema": SCHEMA_VERSION, "architecture_id": architecture_id,
                                 "protocol": protocol})
    return architecture_id, evaluation_id


def file_hash(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _atomic_temp(path):
    return tempfile.mkstemp(prefix=".tmp-", suffix=".tmp", dir=Path(path).parent)


def _replace_with_retry(source, destination):
    delay = _REPLACE_INITIAL_DELAY_SECONDS
    for attempt in range(_REPLACE_MAX_ATTEMPTS):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            if (getattr(exc, "winerror", None)
                    not in _WINDOWS_TRANSIENT_REPLACE_ERRORS
                    or attempt + 1 == _REPLACE_MAX_ATTEMPTS):
                raise
            time.sleep(delay)
            delay = min(delay * 2, _REPLACE_MAX_DELAY_SECONDS)


def _atomic_json(path, value):
    path = Path(path)
    fd, temporary = _atomic_temp(path)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(canonical_bytes(value))
            file.flush()
            os.fsync(file.fileno())
        _replace_with_retry(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_copy(source, destination):
    source, destination = Path(source), Path(destination)
    fd, temporary = _atomic_temp(destination)
    try:
        with os.fdopen(fd, "wb") as target, source.open("rb") as input_file:
            shutil.copyfileobj(input_file, target)
            target.flush()
            os.fsync(target.fileno())
        _replace_with_retry(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def backup_file(path):
    path = Path(path)
    if path.exists():
        atomic_copy(path, path.with_name(path.name + ".bak"))


@contextmanager
def _key_lock(path, timeout):
    path = Path(path).resolve()
    with _thread_locks_guard:
        local = _thread_locks.setdefault(str(path), threading.Lock())
    deadline = time.monotonic() + timeout
    if not local.acquire(timeout=timeout):
        raise TimeoutError(f"Timed out waiting for cache lock {path}")
    try:
        with path.open("a+b") as file:
            file.seek(0, os.SEEK_END)
            if file.tell() == 0:
                file.write(b"\0")
                file.flush()
            while True:
                try:
                    file.seek(0)
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for cache lock {path}") from exc
                    time.sleep(.05)
            try:
                yield
            finally:
                file.seek(0)
                if os.name == "nt":
                    msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(file.fileno(), fcntl.LOCK_UN)
    finally:
        local.release()


class EvaluationCache:
    """Local-filesystem cache; locking covers validation, training and publication."""

    def __init__(self, directory, enabled=True, validate=True, lock_timeout=3600):
        self.directory = Path(directory).resolve()
        self.enabled = enabled
        self.validate = validate
        self.lock_timeout = float(lock_timeout)
        if self.lock_timeout <= 0 or not math.isfinite(self.lock_timeout):
            raise ValueError("lock_timeout must be finite and positive")
        if enabled:
            for name in ("locks", "entries", "artifacts"):
                (self.directory / name).mkdir(parents=True, exist_ok=True)
            with self._database() as db:
                db.execute("CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL)")

    def _database(self):
        return sqlite3.connect(self.directory / "statistics.sqlite3", timeout=30)

    def _increment(self, name):
        with self._database() as db:
            db.execute("INSERT INTO counters(name,value) VALUES (?,1) "
                       "ON CONFLICT(name) DO UPDATE SET value=value+1", (name,))

    def statistics(self):
        names = ("hits", "misses", "invalid_entries", "invalidations", "avoided_training")
        if not self.enabled:
            return {name: 0 for name in names}
        with self._database() as db:
            values = dict(db.execute("SELECT name,value FROM counters"))
        return {name: values.get(name, 0) for name in names}

    def _entry_path(self, evaluation_id):
        return self.directory / "entries" / f"{evaluation_id}.json"

    @staticmethod
    def _validate_metrics(metrics):
        for key in ("macro_f1", "loss", "parameters", "flops"):
            value = metrics[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid cached metric {key}")
            if value < 0 or (key == "macro_f1" and value > 1):
                raise ValueError(f"Out-of-range cached metric {key}")

    def _read(self, path, architecture, protocol, architecture_id, evaluation_id, validate_result):
        try:
            with path.open(encoding="utf-8") as file:
                entry = json.load(file)
            if (entry["status"] != "completed" or entry["schema"] != SCHEMA_VERSION
                    or entry["architecture_id"] != architecture_id or entry["evaluation_id"] != evaluation_id
                    or entry["architecture"] != architecture or entry["protocol"] != protocol
                    or entry["configuration_fingerprint"] != fingerprint(protocol)):
                raise ValueError("Cache identity or status mismatch")
            stored_digest = entry.get("record_sha256")
            if stored_digest != fingerprint({key: value for key, value in entry.items()
                                             if key != "record_sha256"}):
                raise ValueError("Cached record checksum mismatch")
            self._validate_metrics(entry["metrics"])
            checksum = entry["checkpoint_sha256"]
            if (not isinstance(checksum, str) or len(checksum) != 64
                    or any(c not in "0123456789abcdef" for c in checksum)):
                raise ValueError("Invalid cached checkpoint checksum")
            checkpoint = self.directory / "artifacts" / (entry["checkpoint_sha256"] + ".pt")
            if not checkpoint.is_file() or file_hash(checkpoint) != entry["checkpoint_sha256"]:
                raise ValueError("Cached checkpoint missing or corrupt")
            if self.validate and (not math.isfinite(float(entry["training_seconds"]))
                                  or entry["training_seconds"] < 0):
                raise ValueError("Invalid cached training duration")
            entry["checkpoint"] = str(checkpoint)
            if validate_result is not None:
                validate_result(entry)
            return entry
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, ValueError, OSError) as exc:
            LOG.warning("Ignoring invalid cache entry %s: %s", path, exc)
            self._increment("invalid_entries")
            return None

    def get_or_evaluate(self, architecture, protocol, compute, validate_result=None):
        architecture = json.loads(canonical_bytes(architecture))
        protocol = json.loads(canonical_bytes(protocol))
        architecture_id, evaluation_id = identities(architecture, protocol)
        if not self.enabled:
            result = compute()
            self._validate_metrics(result["metrics"])
            if validate_result is not None:
                validate_result(result)
            return {**result, "architecture_id": architecture_id,
                    "evaluation_id": evaluation_id,
                    "configuration_fingerprint": fingerprint(protocol), "cache_hit": False}
        lock_path = self.directory / "locks" / f"{evaluation_id}.lock"
        path = self._entry_path(evaluation_id)
        with _key_lock(lock_path, self.lock_timeout):
            if path.exists():
                entry = self._read(path, architecture, protocol, architecture_id, evaluation_id,
                                   validate_result)
                if entry is not None:
                    self._increment("hits")
                    self._increment("avoided_training")
                    return {**entry, "cache_hit": True}
            self._increment("misses")
            base = {"schema": SCHEMA_VERSION, "architecture_id": architecture_id,
                    "evaluation_id": evaluation_id, "architecture": architecture,
                    "protocol": protocol, "configuration_fingerprint": fingerprint(protocol)}
            _atomic_json(path, {**base, "status": "running"})
            try:
                result = compute()
                self._validate_metrics(result["metrics"])
                duration = float(result["training_seconds"])
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError("Invalid training duration")
                if validate_result is not None:
                    validate_result(result)
                source = Path(result["checkpoint"])
                checksum = file_hash(source)
                artifact = self.directory / "artifacts" / f"{checksum}.pt"
                if not artifact.is_file() or file_hash(artifact) != checksum:
                    fd, temporary = _atomic_temp(artifact)
                    try:
                        with os.fdopen(fd, "wb") as output, source.open("rb") as input_file:
                            shutil.copyfileobj(input_file, output)
                            output.flush()
                            os.fsync(output.fileno())
                        if file_hash(temporary) != checksum:
                            raise ValueError("Checkpoint changed while publishing")
                        _replace_with_retry(temporary, artifact)
                    finally:
                        if os.path.exists(temporary):
                            os.unlink(temporary)
                entry = {**base, "status": "completed", "metrics": result["metrics"],
                         "training_seconds": duration, "checkpoint_sha256": checksum,
                         "result": result.get("result", {})}
                entry["record_sha256"] = fingerprint(entry)
                _atomic_json(path, entry)
                return {**entry, "checkpoint": str(artifact), "cache_hit": False}
            except KeyboardInterrupt:
                _atomic_json(path, {**base, "status": "interrupted"})
                raise
            except Exception as exc:
                _atomic_json(path, {**base, "status": "failed",
                                    "error": f"{type(exc).__name__}: {exc}"})
                raise

    def invalidate(self, evaluation_id):
        if not self.enabled:
            raise ValueError("Cannot invalidate a disabled cache")
        if len(evaluation_id) != 64 or any(c not in "0123456789abcdef" for c in evaluation_id):
            raise ValueError("Invalid evaluation ID")
        with _key_lock(self.directory / "locks" / f"{evaluation_id}.lock", self.lock_timeout):
            path = self._entry_path(evaluation_id)
            if not path.exists():
                raise FileNotFoundError(f"No cache entry for {evaluation_id}")
            _atomic_json(path, {"schema": SCHEMA_VERSION, "evaluation_id": evaluation_id,
                                "status": "invalidated"})
            recovery = self.directory / "recovery"
            for suffix in (".pt", ".pt.bak"):
                checkpoint = recovery / f"{evaluation_id}{suffix}"
                if checkpoint.exists():
                    checkpoint.unlink()
            prefix = f"{evaluation_id}.pt.snapshot-"
            for checkpoint in recovery.glob(prefix + "*"):
                if checkpoint.is_file() and checkpoint.name[len(prefix):].isdigit():
                    checkpoint.unlink()
            self._increment("invalidations")
