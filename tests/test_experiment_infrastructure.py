import json
import os
from datetime import datetime
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PROJECT_ROOT = SCRIPTS.parent
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")

sys.path.insert(0, str(SCRIPTS))
import experiment_runner


class NoopResourceMonitor:
    def __init__(self, _root):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _synthetic_config(path, algorithm="evolution", *, epochs=1):
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    config.update(seed=11, device="cpu", deterministic=True)
    config["dataset"].update(
        name="synthetic", input_size=224, num_classes=2, batch_size=2,
        train_samples=2, val_samples=2)
    config["training"].update(seed=11, epochs=epochs, learning_rate=.001,
                              weight_decay=.0001)
    config["search"].update(
        algorithm=algorithm, seed=11, population=1 if algorithm == "evolution" else 2,
        initial_population=1 if algorithm == "evolution" else 2,
        iterations=1, budget=1 if algorithm == "evolution" else 2,
        measure_latency=False, latency_warmup=0, latency_repeats=1,
        early_stopping={"enabled": False, "min_iterations": 1,
                        "patience": 2, "min_delta": .001})
    config["search_space"] = {
        "stem": ["light"],
        "stage1": ["residual"],
        "stage2": ["residual"],
        "stage3": ["residual"],
        "stage4": ["residual"],
    }
    config["cache"] = {"enabled": False, "validate": True}
    config["fitness"]["mode"] = "weighted" if algorithm == "evolution" else "multiobjective"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_runner_rejects_mismatched_algorithm_and_records_failure(tmp_path, monkeypatch):
    config_path = _synthetic_config(tmp_path / "synthetic.yaml", "evolution")
    monkeypatch.setattr(experiment_runner, "ResourceMonitor", NoopResourceMonitor)
    monkeypatch.setattr(experiment_runner, "_setup_logging", lambda _path: None)

    exit_code = experiment_runner.run_experiment(
        config_path, tmp_path / "output", "nsga2", 11)

    status = json.loads(
        (tmp_path / "output" / "experiment_status.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert status["status"] == "failed"
    assert status["python_pid"] == os.getpid()
    assert "does not match configuration" in status["error_details"]
    assert status["exit_code"] == 1
    assert (tmp_path / "output" / "runner_summary.json").is_file()


def test_runner_refuses_resume_of_unmanaged_running_experiment(tmp_path):
    config_path = _synthetic_config(tmp_path / "synthetic.yaml", "nsga2")
    output = tmp_path / "output"
    experiment = output / "study_old" / "experiment_old"
    experiment.mkdir(parents=True)
    (experiment / "experiment.json").write_text(
        json.dumps({"status": "running"}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="refusing a duplicate resume"):
        experiment_runner.run_experiment(
            config_path, output, "nsga2", 11, resume_experiment=experiment)
    assert not (output / "experiment_status.json").exists()


def test_runner_resume_ignores_only_atomic_status_write_temporaries(tmp_path):
    output = tmp_path / "output"
    (output / "logs").mkdir(parents=True)
    status_path = output / "experiment_status.json"
    status_path.write_text(json.dumps({"status": "planned"}), encoding="utf-8")
    (output / f".experiment_status_{'a' * 32}.tmp").touch()
    (output / ".experiment_status.json.random_123.tmp").touch()

    experiment_runner._validate_output(output, status_path, None)

    (output / "unrecognized.txt").touch()
    with pytest.raises(FileExistsError, match="not isolated"):
        experiment_runner._validate_output(output, status_path, None)


def test_runner_resumes_explicit_failed_checkpoint_without_overriding_config(
        tmp_path, monkeypatch):
    config_path = _synthetic_config(tmp_path / "synthetic.yaml", "nsga2")
    output = tmp_path / "output"
    experiment = output / "study_test" / "experiment_test"
    experiment.mkdir(parents=True)
    (experiment / "experiment.json").write_text(
        json.dumps({"status": "failed"}), encoding="utf-8")
    status_path = output / "experiment_status.json"
    status_path.write_text(json.dumps({
        "experiment_id": "test", "status": "failed", "python_pid": 2_000_000_000,
        "process_start_time": "2000-01-01T00:00:00+00:00",
        "created_at": "2026-01-01T00:00:00+00:00",
    }), encoding="utf-8")
    monkeypatch.setattr(experiment_runner, "ResourceMonitor", NoopResourceMonitor)
    monkeypatch.setattr(experiment_runner, "_setup_logging", lambda _path: None)
    seen = []

    def fake_search(config, output_dir, resume_path=None):
        assert config["search"]["algorithm"] == "nsga2"
        assert config["search"]["seed"] == 11
        assert resume_path == experiment
        seen.append(resume_path)
        (experiment / "experiment.json").write_text(
            json.dumps({"status": "completed"}), encoding="utf-8")
        (experiment / "summary.json").write_text(
            json.dumps({"evaluations": 0}), encoding="utf-8")
        (experiment / "search_checkpoint.json").write_text(
            json.dumps({"completed_iterations": 0, "records": []}), encoding="utf-8")
        return experiment

    monkeypatch.setattr(experiment_runner, "run_search", fake_search)
    exit_code = experiment_runner.run_experiment(
        config_path, output, "nsga2", 11, resume_experiment=experiment)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert seen == [experiment]
    assert status["status"] == "completed"
    assert status["resume_from_status"] == "failed"


def test_runner_recovery_compatibility_is_opt_in_for_evolution_resume(
        tmp_path, monkeypatch):
    config_path = _synthetic_config(tmp_path / "synthetic.yaml", "evolution")
    output = tmp_path / "output"
    experiment = output / "study_test" / "experiment_test"
    experiment.mkdir(parents=True)
    (experiment / "experiment.json").write_text(
        json.dumps({"status": "failed"}), encoding="utf-8")
    (output / "experiment_status.json").write_text(json.dumps({
        "status": "failed",
        "python_pid": 2_000_000_000,
        "process_start_time": "2000-01-01T00:00:00+00:00",
    }), encoding="utf-8")
    report = {
        "policy": "windows-atomic-replace-v1",
        "applied": True,
        "source_changes": {},
    }
    monkeypatch.setattr(experiment_runner, "ResourceMonitor", NoopResourceMonitor)
    monkeypatch.setattr(experiment_runner, "_setup_logging", lambda _path: None)
    monkeypatch.setattr(
        experiment_runner, "validate_recovery_source_compatibility",
        lambda path, policy: report)
    monkeypatch.setattr(
        experiment_runner, "apply_recovery_source_compatibility",
        lambda _report: __import__("contextlib").nullcontext())

    def fake_search(config, output_dir, resume_path=None):
        assert resume_path == experiment
        experiment.mkdir(parents=True, exist_ok=True)
        (experiment / "experiment.json").write_text(
            json.dumps({"status": "completed"}), encoding="utf-8")
        (experiment / "summary.json").write_text(
            json.dumps({"evaluations": 0}), encoding="utf-8")
        (experiment / "search_checkpoint.json").write_text(
            json.dumps({"completed_iterations": 0, "records": []}),
            encoding="utf-8")
        return experiment

    monkeypatch.setattr(experiment_runner, "run_search", fake_search)
    assert experiment_runner.run_experiment(
        config_path, output, "evolution", 11,
        resume_experiment=experiment,
        recovery_source_compatibility="windows-atomic-replace-v1") == 0

    status = json.loads(
        (output / "experiment_status.json").read_text(encoding="utf-8"))
    summary = json.loads(
        (output / "runner_summary.json").read_text(encoding="utf-8"))
    assert status["recovery_source_compatibility"] == report
    assert summary["recovery_source_compatibility"] == report


def test_runner_recovery_compatibility_rejects_non_evolution_before_output(
        tmp_path):
    config_path = _synthetic_config(tmp_path / "synthetic.yaml", "nsga2")
    output = tmp_path / "output"

    with pytest.raises(ValueError, match="only approved for Evolution"):
        experiment_runner.run_experiment(
            config_path, output, "nsga2", 11,
            resume_experiment=output / "experiment",
            recovery_source_compatibility="windows-atomic-replace-v1")

    assert not output.exists()


def test_runner_updates_status_and_progress_from_search_journal(tmp_path, monkeypatch):
    config_path = _synthetic_config(tmp_path / "synthetic.yaml", "evolution")
    monkeypatch.setattr(experiment_runner, "ResourceMonitor", NoopResourceMonitor)
    monkeypatch.setattr(experiment_runner, "_setup_logging", lambda _path: None)
    experiment_path = tmp_path / "output" / "study_test" / "experiment_test"

    def fake_search(config, output_dir, resume_path=None):
        assert config["search"]["algorithm"] == "evolution"
        assert resume_path is None
        experiment_path.mkdir(parents=True)
        (experiment_path / "experiment.json").write_text(
            json.dumps({"status": "completed"}), encoding="utf-8")
        (experiment_path / "summary.json").write_text(
            json.dumps({"evaluations": 2, "training_runs": 1, "cache_hits": 1}),
            encoding="utf-8")
        (experiment_path / "search_checkpoint.json").write_text(json.dumps({
            "completed_iterations": 1,
            "records": [
                {"architecture_id": "arch-a", "cache_hit": False},
                {"architecture_id": "arch-a", "cache_hit": True},
            ],
        }), encoding="utf-8")
        for name, state in (("run_1", "completed"), ("run_2", "completed")):
            run = experiment_path / name
            run.mkdir()
            (run / "run.json").write_text(json.dumps({"status": state}), encoding="utf-8")
        return experiment_path

    monkeypatch.setattr(experiment_runner, "run_search", fake_search)
    registry_path = tmp_path / "registry.json"
    exit_code = experiment_runner.run_experiment(
        config_path, tmp_path / "output", "evolution", 11,
        registry_path=registry_path)

    status = json.loads(
        (tmp_path / "output" / "experiment_status.json").read_text(encoding="utf-8"))
    summary = json.loads(
        (tmp_path / "output" / "runner_summary.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert status["status"] == "completed"
    assert status["current_iteration"] == 1
    assert status["proposal_count"] == 2
    assert status["unique_architecture_count"] == 1
    assert status["cache_hit_count"] == 1
    assert status["completed_run_count"] == 2
    assert status["failed_run_count"] == 0
    assert status["experiment_path"] == str(experiment_path)
    assert summary["search_summary"]["evaluations"] == 2
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert len(registry["experiments"]) == 1
    assert registry["experiments"][0]["monitoring_status"] == "registered"


def test_start_experiment_launches_independent_synthetic_process_and_redirects_logs(
        tmp_path):
    if platform.system() != "Windows" or not POWERSHELL:
        pytest.skip("Windows PowerShell is required for Start-Process integration")
    config_path = _synthetic_config(tmp_path / "synthetic.yaml", "evolution", epochs=1)
    temporary_output = tempfile.TemporaryDirectory(prefix="legonas-run-")
    output_dir = Path(temporary_output.name) / "run"
    python_exe = sys.executable
    command = [
        POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(SCRIPTS / "start_experiment.ps1"),
        "-Config", str(config_path),
        "-OutputDir", str(output_dir),
        "-Algorithm", "evolution",
        "-Seed", "11",
        "-PythonExe", python_exe,
        "-RegistryPath", str(tmp_path / "registry.json"),
        "-RunnerScript", str(SCRIPTS / ".." / "tests" / "fixtures" /
                             "independent_process_worker.py"),
    ]

    launch_started = time.monotonic()
    launched = subprocess.run(command, capture_output=True, text=True, timeout=30)
    launch_seconds = time.monotonic() - launch_started
    assert launched.returncode == 0, launched.stderr
    launch = json.loads(launched.stdout.strip().splitlines()[-1])
    assert launch["StartProcessMilliseconds"] < 1000
    assert launch["ProcessId"] > 0
    launcher_source = (SCRIPTS / "start_experiment.ps1").read_text(encoding="utf-8")
    assert "-Wait" not in launcher_source
    assert "-NoNewWindow" not in launcher_source

    status_path = output_dir / "experiment_status.json"
    deadline = time.monotonic() + 180
    status = json.loads(status_path.read_text(encoding="utf-8"))
    while status["status"] not in ("completed", "failed", "interrupted"):
        if time.monotonic() >= deadline:
            pytest.fail("Synthetic independent experiment did not reach a terminal status")
        time.sleep(.5)
        status = json.loads(status_path.read_text(encoding="utf-8"))

    assert status["python_pid"] == launch["ProcessId"]
    assert status["process_start_time"]
    assert status["status"] == "completed", status.get("error_details")
    started_at = datetime.fromisoformat(status["started_at"]).timestamp()
    start_call_returned = datetime.fromisoformat(launch["StartProcessReturnedAt"]).timestamp()
    assert status["finished_at"] and started_at >= start_call_returned
    assert datetime.fromisoformat(status["finished_at"]).timestamp() > start_call_returned
    assert launch_seconds < 30
    assert status["proposal_count"] == 0
    assert Path(status["log_files"]["stdout"]).is_file()
    assert Path(status["log_files"]["stderr"]).is_file()
    assert "synthetic independent worker completed" in Path(
        status["log_files"]["stdout"]).read_text(encoding="utf-8")
    assert "synthetic worker stderr redirect verified" in Path(
        status["log_files"]["stderr"]).read_text(
        encoding="utf-8")
    temporary_output.cleanup()


def test_start_experiment_failed_runner_is_reported_in_status_and_stderr(tmp_path):
    if platform.system() != "Windows" or not POWERSHELL:
        pytest.skip("Windows PowerShell is required for Start-Process integration")
    config_path = _synthetic_config(tmp_path / "synthetic.yaml", "evolution")
    temporary_output = tempfile.TemporaryDirectory(prefix="legonas-fail-")
    output_dir = Path(temporary_output.name) / "run"
    command = [
        POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(SCRIPTS / "start_experiment.ps1"),
        "-Config", str(config_path),
        "-OutputDir", str(output_dir),
        "-Algorithm", "nsga2",
        "-Seed", "11",
        "-PythonExe", sys.executable,
        "-RegistryPath", str(tmp_path / "registry.json"),
    ]
    launched = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert launched.returncode == 0, launched.stderr
    launch = json.loads(launched.stdout.strip().splitlines()[-1])
    status_path = output_dir / "experiment_status.json"
    deadline = time.monotonic() + 30
    status = json.loads(status_path.read_text(encoding="utf-8"))
    while status["status"] not in ("completed", "failed", "interrupted"):
        if time.monotonic() >= deadline:
            pytest.fail("Mismatched config did not produce a terminal status")
        time.sleep(.25)
        status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["python_pid"] == launch["ProcessId"]
    assert "does not match configuration" in status["error_details"]
    assert "does not match configuration" in Path(
        status["log_files"]["stderr"]).read_text(encoding="utf-8")
    temporary_output.cleanup()


def test_start_campaign_process_reports_invalid_config_without_launching_runs(tmp_path):
    if platform.system() != "Windows" or not POWERSHELL:
        pytest.skip("Windows PowerShell is required for Start-Process integration")
    evolution_config = _synthetic_config(tmp_path / "evolution.yaml", "evolution")
    mismatched_nsga_config = _synthetic_config(
        tmp_path / "mismatched-nsga.yaml", "evolution")
    temporary_output = tempfile.TemporaryDirectory(prefix="legonas-campaign-fail-")
    output_dir = Path(temporary_output.name) / "campaign"
    command = [
        POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(SCRIPTS / "start_campaign.ps1"),
        "-EvolutionConfig", str(evolution_config),
        "-Nsga2Config", str(mismatched_nsga_config),
        "-OutputDir", str(output_dir),
        "-Seed", "11",
        "-PythonExe", sys.executable,
    ]
    launched = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert launched.returncode == 0, launched.stderr
    response = json.loads(launched.stdout.strip().splitlines()[-1])
    assert response["StartProcessMilliseconds"] < 1000
    status_path = output_dir / "campaign_status.json"
    deadline = time.monotonic() + 30
    status = json.loads(status_path.read_text(encoding="utf-8"))
    while status["status"] not in ("completed", "failed", "interrupted"):
        if time.monotonic() >= deadline:
            pytest.fail("Campaign controller did not publish terminal failure status")
        time.sleep(.25)
        status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert "does not match configuration" in status["error_details"]
    assert status["steps"][0]["status"] == "planned"
    temporary_output.cleanup()


def test_start_campaign_launcher_reports_config_validation_failure_without_runs(
        tmp_path):
    if platform.system() != "Windows" or not POWERSHELL:
        pytest.skip("Windows PowerShell is required for Start-Process integration")
    evolution_config = _synthetic_config(tmp_path / "evolution.yaml", "evolution")
    mismatched_nsga_config = _synthetic_config(
        tmp_path / "mismatched-nsga.yaml", "evolution")
    temporary_output = tempfile.TemporaryDirectory(prefix="legonas-campaign-fail-")
    output_dir = Path(temporary_output.name) / "campaign"
    command = [
        POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(SCRIPTS / "start_campaign.ps1"),
        "-EvolutionConfig", str(evolution_config),
        "-Nsga2Config", str(mismatched_nsga_config),
        "-OutputDir", str(output_dir),
        "-Seed", "11",
        "-PythonExe", sys.executable,
    ]
    launched = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert launched.returncode == 0, launched.stderr
    response = json.loads(launched.stdout.strip().splitlines()[-1])
    assert response["StartProcessMilliseconds"] < 1000
    status_path = output_dir / "campaign_status.json"
    deadline = time.monotonic() + 30
    status = json.loads(status_path.read_text(encoding="utf-8"))
    while status["status"] not in ("completed", "failed", "interrupted"):
        if time.monotonic() >= deadline:
            pytest.fail("Campaign controller did not publish terminal failure status")
        time.sleep(.25)
        status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert "does not match configuration" in status["error_details"]
    assert status["steps"][0]["status"] == "planned"
    temporary_output.cleanup()


def test_monitor_distinguishes_completed_failed_interrupted_and_live_processes(
        tmp_path):
    if platform.system() != "Windows" or not POWERSHELL:
        pytest.skip("Windows PowerShell is required for monitor integration")
    import psutil

    cases = (
        ("completed", "completed"),
        ("failed", "failed"),
        ("interrupted", None),
    )
    monitor = SCRIPTS / "monitor_experiment.ps1"
    for label, recorded_experiment_state in cases:
        output = tmp_path / label
        status = output / "experiment_status.json"
        output.mkdir()
        payload = {
            "experiment_id": label, "algorithm": "nsga2", "seed": 11,
            "python_pid": 2_000_000_000,
            "process_start_time": "2000-01-01T00:00:00+00:00",
            "status": "running", "last_status_update": "2000-01-01T00:00:00+00:00",
            "output_directory": str(output), "proposal_count": 0,
            "current_iteration": 0,
        }
        status.write_text(json.dumps(payload), encoding="utf-8")
        if recorded_experiment_state:
            experiment = output / "study_test" / "experiment_test"
            experiment.mkdir(parents=True)
            (experiment / "experiment.json").write_text(
                json.dumps({"status": recorded_experiment_state}), encoding="utf-8")
        checked = subprocess.run(
            [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(monitor), "-OutputDir", str(output)],
            capture_output=True, text=True, timeout=30)
        assert checked.returncode == 0, checked.stderr
        result = json.loads(status.read_text(encoding="utf-8"))
        assert result["status"] == label

    live_output = tmp_path / "live"
    live_output.mkdir()
    live_status = live_output / "experiment_status.json"
    live_status.write_text(json.dumps({
        "experiment_id": "live", "algorithm": "evolution", "seed": 11,
        "python_pid": os.getpid(),
        "process_start_time": time.strftime(
            "%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(psutil.Process().create_time())),
        "status": "running", "last_status_update": "2026-01-01T00:00:00+00:00",
        "output_directory": str(live_output),
    }), encoding="utf-8")
    checked = subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(monitor), "-OutputDir", str(live_output)],
        capture_output=True, text=True, timeout=30)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(live_status.read_text(encoding="utf-8"))["status"] == "running"


def test_sequential_campaign_runner_executes_nsga2_then_evolution_on_synthetic_data(
        tmp_path, monkeypatch):
    import experiment_campaign_runner as campaign_runner
    from nas.cache import fingerprint

    evolution_config = _synthetic_config(
        tmp_path / "evolution.yaml", "evolution", epochs=1)
    nsga2_config = _synthetic_config(
        tmp_path / "nsga2.yaml", "nsga2", epochs=1)
    temporary_output = tempfile.TemporaryDirectory(prefix="legonas-campaign-")
    output_dir = Path(temporary_output.name)
    calls = []

    def write_completed_output(algorithm, output):
        output.mkdir(parents=True, exist_ok=True)
        experiment = output / "study_synthetic" / f"experiment_{algorithm}"
        experiment.mkdir(parents=True)
        (experiment / "experiment.json").write_text(json.dumps({
            "status": "completed", "algorithm": algorithm,
        }), encoding="utf-8")
        summary = {"evaluations": 1, "completed_iterations": 1}
        (experiment / "summary.json").write_text(
            json.dumps(summary), encoding="utf-8")
        journal = {"completed_iterations": 1, "records": [{"run_id": "run_1"}]}
        journal["checksum"] = fingerprint(journal)
        (experiment / "search_checkpoint.json").write_text(
            json.dumps(journal), encoding="utf-8")
        (experiment / "results.csv").write_text("run_id\nrun_1\n", encoding="utf-8")
        (output / "runner_summary.json").write_text(json.dumps({
            "status": "completed", "exit_code": 0, "search_summary": summary,
        }), encoding="utf-8")
        (output / "experiment_status.json").write_text(json.dumps({
            "status": "completed", "algorithm": algorithm, "seed": 11,
            "exit_code": 0, "python_pid": 2_000_000_000,
            "process_start_time": "2000-01-01T00:00:00+00:00",
            "experiment_path": str(experiment),
        }), encoding="utf-8")

    class CompletedChild:
        def __init__(self, command, **_kwargs):
            algorithm = command[command.index("--algorithm") + 1]
            child_output = Path(command[command.index("--output-dir") + 1])
            calls.append(algorithm)
            write_completed_output(algorithm, child_output)
            self.pid = 2_000_000_000

        def wait(self):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(campaign_runner.subprocess, "Popen", CompletedChild)
    monkeypatch.setattr(
        campaign_runner, "process_start_time",
        lambda _pid: "2026-01-01T00:00:00+00:00")
    exit_code = campaign_runner.run_campaign(
        evolution_config, nsga2_config, output_dir, 11, sys.executable,
        registry_path=tmp_path / "registry.json", poll_interval=1)
    assert exit_code == 0
    assert calls == ["nsga2", "evolution"]
    status = json.loads(
        (output_dir / "campaign_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "completed"
    assert status["execution_order"] == ["nsga2", "evolution"]
    assert [step["algorithm"] for step in status["steps"]] == ["nsga2", "evolution"]
    assert [step["status"] for step in status["steps"]] == ["completed", "completed"]
    assert [step["launch_count"] for step in status["steps"]] == [1, 1]
    for algorithm in ("nsga2", "evolution"):
        experiment_status = json.loads((output_dir / algorithm /
                                        "experiment_status.json").read_text(
                                            encoding="utf-8"))
        assert experiment_status["status"] == "completed"
    temporary_output.cleanup()
