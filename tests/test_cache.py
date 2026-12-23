import json
import multiprocessing
import os
import time
from pathlib import Path

import pytest

from nas.cache import EvaluationCache, fingerprint, identities


def _compute(path, marker=None):
    if marker:
        with Path(marker).open("a", encoding="utf-8") as file:
            file.write("trained\n")
        time.sleep(.3)
    Path(path).write_bytes(b"checkpoint")
    return {"metrics": {"macro_f1": .5, "loss": 1., "parameters": 10, "flops": 20},
            "checkpoint": str(path), "training_seconds": .1}


def _worker(directory, marker, checkpoint, output):
    cache = EvaluationCache(directory)
    result = cache.get_or_evaluate({"genome": [1]}, {"seed": 1},
                                   lambda: _compute(checkpoint, marker))
    output.put(result["cache_hit"])


def _crash_worker(directory):
    cache = EvaluationCache(directory)

    def crash():
        os._exit(17)

    cache.get_or_evaluate({"genome": [1]}, {"seed": 1}, crash)


def test_cache_persistence_and_protocol_changes(tmp_path):
    architecture = {"genome": [1], "blocks": ["residual"]}
    protocol = {"seed": 1, "training": {"epochs": 1}, "dataset": "a", "split": "x"}
    cache = EvaluationCache(tmp_path / "cache")
    compute = lambda: _compute(tmp_path / "checkpoint")
    first = cache.get_or_evaluate(architecture, protocol, compute)
    assert not first["cache_hit"]
    cache = EvaluationCache(tmp_path / "cache")
    second = cache.get_or_evaluate(architecture, protocol, lambda: pytest.fail("trained again"))
    assert second["cache_hit"] and second["architecture_id"] == first["architecture_id"]
    for changed in ({**protocol, "seed": 2}, {**protocol, "training": {"epochs": 2}},
                    {**protocol, "dataset": "b"}, {**protocol, "split": "y"}):
        assert not cache.get_or_evaluate(architecture, changed, compute)["cache_hit"]
    assert cache.statistics()["hits"] == 1
    assert cache.statistics()["misses"] == 5


def test_failed_incomplete_and_corrupt_entries_are_not_reused(tmp_path):
    cache = EvaluationCache(tmp_path / "cache")
    arch, protocol = {"genome": [1]}, {"seed": 1}
    def fail():
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        cache.get_or_evaluate(arch, protocol, fail)
    entry_path = cache._entry_path(identities(arch, protocol)[1])
    assert json.loads(entry_path.read_text())["status"] == "failed"
    first = cache.get_or_evaluate(arch, protocol, lambda: _compute(tmp_path / "model"))
    assert not first["cache_hit"]
    Path(first["checkpoint"]).write_bytes(b"bad")
    assert not cache.get_or_evaluate(arch, protocol, lambda: _compute(tmp_path / "model"))["cache_hit"]
    entry_path.write_text('{"status":"running"}')
    assert not cache.get_or_evaluate(arch, protocol, lambda: _compute(tmp_path / "model"))["cache_hit"]
    recovery = cache.directory / "recovery"
    recovery.mkdir()
    progress = recovery / f'{first["evaluation_id"]}.pt'
    progress.write_bytes(b"finished progress")
    backup = recovery / f'{first["evaluation_id"]}.pt.bak'
    backup.write_bytes(b"backup")
    snapshot = recovery / f'{first["evaluation_id"]}.pt.snapshot-00000000000000000001'
    snapshot.write_bytes(b"snapshot")
    cache.invalidate(first["evaluation_id"])
    assert not progress.exists() and not backup.exists() and not snapshot.exists()
    assert not cache.get_or_evaluate(arch, protocol, lambda: _compute(tmp_path / "model"))["cache_hit"]
    assert cache.statistics()["invalid_entries"] == 4
    assert cache.statistics()["invalidations"] == 1


def test_concurrent_processes_train_once(tmp_path):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    marker = tmp_path / "marker"
    processes = [context.Process(target=_worker, args=(str(tmp_path / "cache"), str(marker),
                                                       str(tmp_path / f"model{i}"), queue))
                 for i in range(2)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(20)
        assert process.exitcode == 0
    assert sorted([queue.get(timeout=3), queue.get(timeout=3)]) == [False, True]
    assert marker.read_text().splitlines() == ["trained"]


def test_process_death_releases_lock_and_incomplete_evaluation_is_retrained(tmp_path):
    context = multiprocessing.get_context("spawn")
    cache_dir = tmp_path / "cache"
    process = context.Process(target=_crash_worker, args=(str(cache_dir),))
    process.start()
    process.join(20)
    assert process.exitcode == 17
    cache = EvaluationCache(cache_dir)
    result = cache.get_or_evaluate({"genome": [1]}, {"seed": 1},
                                   lambda: _compute(tmp_path / "model"))
    assert not result["cache_hit"]
    assert result["status"] == "completed"
    assert cache.statistics()["invalid_entries"] == 1
    assert result["configuration_fingerprint"] == fingerprint({"seed": 1})


def test_incomplete_result_is_never_published_or_reused(tmp_path):
    cache = EvaluationCache(tmp_path / "cache")
    arch, protocol = {"genome": [1]}, {"seed": 1}

    def validate(entry):
        if entry.get("result", {}).get("history") != [1]:
            raise ValueError("Incomplete history")

    with pytest.raises(ValueError, match="Incomplete history"):
        cache.get_or_evaluate(arch, protocol, lambda: _compute(tmp_path / "model"), validate)
    def complete():
        return {**_compute(tmp_path / "model"), "result": {"history": [1]}}

    first = cache.get_or_evaluate(arch, protocol, complete, validate)
    path = cache._entry_path(first["evaluation_id"])
    entry = json.loads(path.read_text())
    entry["result"]["history"] = []
    entry["record_sha256"] = fingerprint({key: value for key, value in entry.items() if key != "record_sha256"})
    path.write_text(json.dumps(entry), encoding="utf-8")
    assert not cache.get_or_evaluate(arch, protocol, complete, validate)["cache_hit"]
