import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import pytest
import torch

import nas.cache as cache_module
from nas.cache import EvaluationCache, _atomic_json, backup_file
from nas.training import _atomic_torch_save


def _parent_of_length(root, length):
    remaining = length - len(str(root)) - 1
    assert 0 < remaining <= 255
    parent = root / ("p" * remaining)
    parent.mkdir()
    assert len(str(parent)) == length
    return parent


@pytest.mark.parametrize("operation", ["json", "backup", "torch"])
def test_atomic_writes_near_windows_path_limit(tmp_path, operation):
    parent = _parent_of_length(tmp_path, 228)
    destination = parent / "search_checkpoint.json"
    assert len(str(destination)) == 251
    assert len(str(destination)) + 1 + 8 + len(".tmp") > 260

    if operation == "json":
        _atomic_json(destination, {"value": 1})
        assert json.loads(destination.read_text()) == {"value": 1}
    elif operation == "backup":
        destination.write_bytes(b"old")
        backup_file(destination)
        assert destination.with_name(destination.name + ".bak").read_bytes() == b"old"
    else:
        _atomic_torch_save({"value": torch.tensor([1])}, destination)
        assert torch.load(destination, weights_only=True)["value"].tolist() == [1]
    assert not list(parent.glob("*.tmp"))


def test_cache_publishes_artifacts_near_windows_path_limit(tmp_path):
    directory = _parent_of_length(tmp_path, 175)
    cache = EvaluationCache(directory)
    checkpoint = tmp_path / "source.pt"
    checkpoint.write_bytes(b"checkpoint")
    result = {"metrics": {"macro_f1": .5, "loss": 1., "parameters": 10, "flops": 20},
              "checkpoint": str(checkpoint), "training_seconds": .1}
    first = cache.get_or_evaluate({"genome": [1]}, {"seed": 1}, lambda: result)
    assert not first["cache_hit"] and len(first["checkpoint"]) == 253
    assert Path(first["checkpoint"]).read_bytes() == b"checkpoint"
    second = cache.get_or_evaluate({"genome": [1]}, {"seed": 1},
                                   lambda: pytest.fail("trained again"))
    assert second["cache_hit"]
    assert not list((directory / "artifacts").glob("*.tmp"))


def _windows_error(code):
    error = PermissionError(code, f"synthetic WinError {code}")
    error.winerror = code
    return error


@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_atomic_json_retries_transient_windows_replace_errors(
        tmp_path, monkeypatch, winerror):
    destination = tmp_path / "search_checkpoint.json"
    destination.write_bytes(b'{"old":true}')
    original_replace = cache_module.os.replace
    calls = []
    delays = []

    def fail_twice_then_replace(source, target):
        calls.append((Path(source), Path(target)))
        if len(calls) <= 2:
            raise _windows_error(winerror)
        return original_replace(source, target)

    monkeypatch.setattr(cache_module.os, "replace", fail_twice_then_replace)
    monkeypatch.setattr(cache_module.time, "sleep", delays.append)

    _atomic_json(destination, {"new": True})

    assert len(calls) == 3
    assert delays == [.025, .05]
    assert all(source.parent == destination.parent for source, _ in calls)
    assert all(target == destination for _, target in calls)
    assert json.loads(destination.read_text(encoding="utf-8")) == {"new": True}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_json_permanent_replace_error_preserves_destination_and_cleans_temp(
        tmp_path, monkeypatch):
    destination = tmp_path / "search_checkpoint.json"
    original_bytes = b'{"previous":"valid"}'
    destination.write_bytes(original_bytes)
    calls = []
    delays = []

    def always_denied(_source, _target):
        calls.append(1)
        raise _windows_error(5)

    monkeypatch.setattr(cache_module.os, "replace", always_denied)
    monkeypatch.setattr(cache_module.time, "sleep", delays.append)

    with pytest.raises(PermissionError) as error:
        _atomic_json(destination, {"replacement": True})

    assert error.value.winerror == 5
    assert len(calls) == cache_module._REPLACE_MAX_ATTEMPTS
    assert len(delays) == cache_module._REPLACE_MAX_ATTEMPTS - 1
    assert destination.read_bytes() == original_bytes
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_json_does_not_retry_unrecognized_windows_error(
        tmp_path, monkeypatch):
    destination = tmp_path / "search_checkpoint.json"
    original_bytes = b'{"previous":"valid"}'
    destination.write_bytes(original_bytes)
    calls = []

    def fail_with_unrecognized_error(_source, _target):
        calls.append(1)
        raise _windows_error(87)

    monkeypatch.setattr(cache_module.os, "replace",
                        fail_with_unrecognized_error)
    monkeypatch.setattr(cache_module.time, "sleep", lambda _delay: None)

    with pytest.raises(PermissionError) as error:
        _atomic_json(destination, {"replacement": True})

    assert error.value.winerror == 87
    assert calls == [1]
    assert destination.read_bytes() == original_bytes
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("operation", ["copy", "backup"])
def test_atomic_copy_and_backup_retry_transient_replace_errors(
        tmp_path, monkeypatch, operation):
    source = tmp_path / "source.bin"
    destination = tmp_path / "checkpoint.bin"
    source.write_bytes(b"new checkpoint")
    destination.write_bytes(b"previous checkpoint")
    original_replace = cache_module.os.replace
    calls = []
    delays = []

    def fail_once_then_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        if len(calls) == 1:
            raise _windows_error(32)
        return original_replace(src, dst)

    monkeypatch.setattr(cache_module.os, "replace", fail_once_then_replace)
    monkeypatch.setattr(cache_module.time, "sleep", delays.append)

    if operation == "copy":
        cache_module.atomic_copy(source, destination)
        expected = b"new checkpoint"
        published = destination
    else:
        backup_file(destination)
        expected = b"previous checkpoint"
        published = destination.with_name(destination.name + ".bak")

    assert published.read_bytes() == expected
    assert len(calls) == 2
    assert delays == [.025]
    assert all(src.parent == dst.parent for src, dst in calls)
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_copy_permanent_replace_error_preserves_destination_and_cleans_temp(
        tmp_path, monkeypatch):
    source = tmp_path / "source.bin"
    destination = tmp_path / "checkpoint.bin"
    source.write_bytes(b"new checkpoint")
    previous = b"previous checkpoint"
    destination.write_bytes(previous)
    calls = []

    def always_denied(_source, _destination):
        calls.append(1)
        raise _windows_error(32)

    monkeypatch.setattr(cache_module.os, "replace", always_denied)
    monkeypatch.setattr(cache_module.time, "sleep", lambda _delay: None)

    with pytest.raises(PermissionError) as error:
        cache_module.atomic_copy(source, destination)

    assert error.value.winerror == 32
    assert len(calls) == cache_module._REPLACE_MAX_ATTEMPTS
    assert destination.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_cache_artifact_publication_retries_transient_replace_error(
        tmp_path, monkeypatch):
    cache = EvaluationCache(tmp_path / "cache")
    checkpoint = tmp_path / "source.pt"
    checkpoint.write_bytes(b"candidate checkpoint")
    original_replace = cache_module.os.replace
    calls = []
    delays = []

    def fail_once_for_artifact(source, destination):
        destination = Path(destination)
        if destination.parent.name == "artifacts":
            calls.append(destination)
            if len(calls) == 1:
                raise _windows_error(5)
        return original_replace(source, destination)

    monkeypatch.setattr(cache_module.os, "replace", fail_once_for_artifact)
    monkeypatch.setattr(cache_module.time, "sleep", delays.append)

    result = cache.get_or_evaluate(
        {"genome": [1]}, {"seed": 1},
        lambda: {
            "metrics": {"macro_f1": .5, "loss": 1., "parameters": 10, "flops": 20},
            "checkpoint": str(checkpoint),
            "training_seconds": .1,
        })

    assert result["status"] == "completed"
    assert Path(result["checkpoint"]).read_bytes() == checkpoint.read_bytes()
    assert len(calls) == 2
    assert delays == [.025]
    assert not list(cache.directory.rglob("*.tmp"))


def test_training_checkpoint_replace_retries_transient_windows_error(
        tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    original_replace = cache_module.os.replace
    calls = []
    delays = []

    def fail_once_then_replace(source, destination):
        calls.append((Path(source), Path(destination)))
        if len(calls) == 1:
            raise _windows_error(33)
        return original_replace(source, destination)

    monkeypatch.setattr(cache_module.os, "replace", fail_once_then_replace)
    monkeypatch.setattr(cache_module.time, "sleep", delays.append)

    _atomic_torch_save({"value": torch.tensor([7])}, checkpoint)

    assert torch.load(checkpoint, weights_only=True)["value"].tolist() == [7]
    assert len(calls) == 2
    assert delays == [.025]
    assert all(source.parent == destination.parent for source, destination in calls)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.skipif(os.name != "nt", reason="Requires real Windows file-sharing semantics")
def test_windows_reader_handle_lock_allows_atomic_json_retry_after_release(tmp_path):
    destination = tmp_path / "search_checkpoint.json"
    ready = tmp_path / "reader.ready"
    release = tmp_path / "reader.release"
    attempts_path = tmp_path / "replace-attempts.json"
    destination.write_text(
        json.dumps({"state": "old", "sequence": 1}),
        encoding="utf-8")

    reader_script = textwrap.dedent(r"""
        import ctypes
        import sys
        import time
        from pathlib import Path

        target = Path(sys.argv[1])
        ready = Path(sys.argv[2])
        release = Path(sys.argv[3])
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = (
            ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p)
        kernel32.CreateFileW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int
        generic_read = 0x80000000
        share_read_write = 0x00000001 | 0x00000002
        open_existing = 3
        normal_attributes = 0x00000080
        handle = kernel32.CreateFileW(
            str(target), generic_read, share_read_write, None,
            open_existing, normal_attributes, None)
        invalid_handle = ctypes.c_void_p(-1).value
        if handle is None or handle == invalid_handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            ready.write_text("locked", encoding="ascii")
            deadline = time.monotonic() + 15
            while not release.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for release signal")
                time.sleep(.01)
        finally:
            if not kernel32.CloseHandle(handle):
                raise ctypes.WinError(ctypes.get_last_error())
    """)
    writer_script = textwrap.dedent(r"""
        import json
        import sys
        from pathlib import Path

        sys.path.insert(0, sys.argv[1])
        import nas.cache as cache

        target = Path(sys.argv[2])
        attempts_path = Path(sys.argv[3])
        original_replace = cache.os.replace

        def record_real_replace_failure(source, destination):
            try:
                return original_replace(source, destination)
            except OSError as exc:
                if getattr(exc, "winerror", None) in {5, 32, 33}:
                    try:
                        attempts = json.loads(attempts_path.read_text(encoding="utf-8"))
                    except FileNotFoundError:
                        attempts = []
                    attempts.append({
                        "source": str(source),
                        "destination": str(destination),
                        "winerror": exc.winerror,
                    })
                    attempts_path.write_text(
                        json.dumps(attempts), encoding="utf-8")
                raise

        cache.os.replace = record_real_replace_failure
        cache._atomic_json(target, {"state": "updated", "sequence": 2})
        print("replace-completed", flush=True)
    """)
    reader = None
    writer = None

    def wait_for_reader_ready(process, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if ready.is_file():
                return
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                pytest.fail(
                    "Reader subprocess exited before acquiring the handle: "
                    f"exit={process.returncode}, stdout={stdout!r}, stderr={stderr!r}")
            time.sleep(.01)
        pytest.fail("Reader subprocess did not acquire the target handle")

    def wait_for_replace_failures(process, minimum, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if attempts_path.is_file():
                attempts = json.loads(attempts_path.read_text(encoding="utf-8"))
                if len(attempts) >= minimum:
                    return attempts
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                pytest.fail(
                    "Writer exited before the locked replace could be retried: "
                    f"exit={process.returncode}, stdout={stdout!r}, stderr={stderr!r}")
            time.sleep(.01)
        pytest.fail("Writer did not observe the Windows sharing lock")

    try:
        reader = subprocess.Popen(
            [sys.executable, "-c", reader_script, str(destination),
             str(ready), str(release)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        wait_for_reader_ready(reader)

        writer = subprocess.Popen(
            [sys.executable, "-c", writer_script, str(Path(__file__).resolve().parents[1]),
             str(destination), str(attempts_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        failed_attempts = wait_for_replace_failures(writer, minimum=2)
        assert all(
            attempt["winerror"] in {5, 32, 33}
            and Path(attempt["destination"]) == destination
            for attempt in failed_attempts)
        assert len({attempt["source"] for attempt in failed_attempts}) == 1
        assert len(list(tmp_path.glob(".tmp-*.tmp"))) == 1

        release.write_text("release", encoding="ascii")
        writer_stdout, writer_stderr = writer.communicate(timeout=20)
        reader_stdout, reader_stderr = reader.communicate(timeout=10)

        assert writer.returncode == 0, writer_stderr
        assert "replace-completed" in writer_stdout
        assert reader.returncode == 0, reader_stderr
        assert json.loads(destination.read_text(encoding="utf-8")) == {
            "state": "updated", "sequence": 2,
        }
        assert not list(tmp_path.glob(".tmp-*.tmp"))
    finally:
        release.touch(exist_ok=True)
        for process in (writer, reader):
            if process is not None and process.poll() is None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
