import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PROJECT_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import experiment_campaign_runner as campaign_runner
from nas.cache import fingerprint


def _synthetic_config(path, algorithm):
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    config.update(seed=11, device="cpu", deterministic=True)
    config["dataset"].update(
        name="synthetic", input_size=224, num_classes=2, batch_size=2,
        train_samples=2, val_samples=2)
    config["training"].update(seed=11, epochs=1, learning_rate=.001,
                              weight_decay=.0001)
    population = 2 if algorithm == "nsga2" else 1
    config["search"].update(
        algorithm=algorithm, seed=11, population=population,
        initial_population=population,
        iterations=1, budget=population, measure_latency=False, latency_warmup=0,
        latency_repeats=1,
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
    config["fitness"]["mode"] = (
        "weighted" if algorithm == "evolution" else "multiobjective")
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _write_completed_step(output, algorithm):
    output.mkdir(parents=True, exist_ok=True)
    experiment = output / "study_synthetic" / f"experiment_{algorithm}"
    experiment.mkdir(parents=True, exist_ok=True)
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
    (experiment / "results.csv").write_text(
        "run_id\nrun_1\n", encoding="utf-8")
    (output / "runner_summary.json").write_text(json.dumps({
        "status": "completed", "exit_code": 0, "search_summary": summary,
    }), encoding="utf-8")
    (output / "experiment_status.json").write_text(json.dumps({
        "status": "completed",
        "algorithm": algorithm,
        "seed": 11,
        "exit_code": 0,
        "python_pid": 2_000_000_000,
        "process_start_time": "2000-01-01T00:00:00+00:00",
        "experiment_path": str(experiment),
    }), encoding="utf-8")


def _write_interrupted_step(output, algorithm):
    experiment = output / "study_synthetic" / f"experiment_{algorithm}"
    experiment.mkdir(parents=True, exist_ok=True)
    (experiment / "experiment.json").write_text(json.dumps({
        "status": "running", "algorithm": algorithm,
    }), encoding="utf-8")
    (output / "experiment_status.json").write_text(json.dumps({
        "status": "interrupted",
        "algorithm": algorithm,
        "seed": 11,
        "exit_code": 130,
        "python_pid": 2_000_000_000,
        "process_start_time": "2000-01-01T00:00:00+00:00",
        "experiment_path": str(experiment),
    }), encoding="utf-8")


def _configs(tmp_path):
    evolution = _synthetic_config(tmp_path / "evolution.yaml", "evolution")
    nsga2 = _synthetic_config(tmp_path / "nsga2.yaml", "nsga2")
    return evolution, nsga2


def _legacy_campaign_root(tmp_path, nsga2_config):
    output = tmp_path / "legacy-nsga2"
    (output / ".evaluation_cache").mkdir(parents=True)
    (output / "logs").mkdir()
    experiment = (
        output / "study_nsga2-fullscale-seed-11"
        / "experiment_legacy")
    experiment.mkdir(parents=True)
    (experiment / "experiment.json").write_text(json.dumps({
        "id": experiment.name,
        "study_id": experiment.parent.name,
        "algorithm": "nsga2",
        "status": "running",
    }), encoding="utf-8")
    (experiment / "config.yaml").write_text(
        nsga2_config.read_text(encoding="utf-8"), encoding="utf-8")
    (output / "experiment_status.json").write_text(json.dumps({
        "experiment_id": experiment.name,
        "algorithm": "nsga2",
        "seed": 11,
        "status": "running",
        "output_directory": str(output),
        "experiment_path": str(experiment),
        "python_pid": 2_000_000_000,
        "process_start_time": "2000-01-01T00:00:00+00:00",
    }), encoding="utf-8")
    (output / "runner_summary.json").write_text(json.dumps({
        "status": "completed",
        "exit_code": 0,
        "search_summary": {"evaluations": 0},
    }), encoding="utf-8")
    return output, experiment


def _write_completed_legacy_step(output, experiment, algorithm):
    experiment.mkdir(parents=True, exist_ok=True)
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
    (experiment / "results.csv").write_text(
        "run_id\nrun_1\n", encoding="utf-8")
    (output / "runner_summary.json").write_text(json.dumps({
        "status": "completed", "exit_code": 0, "search_summary": summary,
    }), encoding="utf-8")
    (output / "experiment_status.json").write_text(json.dumps({
        "status": "completed", "algorithm": algorithm, "seed": 11,
        "exit_code": 0, "python_pid": 2_000_000_000,
        "process_start_time": "2000-01-01T00:00:00+00:00",
        "experiment_path": str(experiment),
    }), encoding="utf-8")


def _step_snapshot(state, *, runner_status=None, experiment_status=None,
                   process_alive=False):
    return {
        "state": state,
        "runner_status": runner_status,
        "experiment_status": experiment_status,
        "process_alive": process_alive,
        "pid": 2_000_000_000 if process_alive else None,
        "experiment_path": None,
        "issues": [],
    }


class _FakeChildProcess:
    def __init__(self, exit_code, poll_results):
        self.exit_code = exit_code
        self.poll_results = list(poll_results)
        self.pid = 2_000_000_000

    def poll(self):
        if self.poll_results:
            return self.poll_results.pop(0)
        return self.exit_code

    def wait(self):
        return self.exit_code


def _run_step_with_snapshots(tmp_path, monkeypatch, snapshots, process, verify=None):
    values = iter(snapshots)
    monkeypatch.setattr(
        campaign_runner, "_inspect_campaign_step",
        lambda _step: next(values))
    monkeypatch.setattr(campaign_runner.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        campaign_runner.subprocess, "Popen",
        lambda *_args, **_kwargs: process)
    monkeypatch.setattr(
        campaign_runner, "process_start_time",
        lambda _pid: "2026-01-01T00:00:00+00:00")
    if verify is not None:
        monkeypatch.setattr(campaign_runner, "_verify_completed_step", verify)
    step = {
        "algorithm": "nsga2",
        "config": str(tmp_path / "nsga2.yaml"),
        "output_directory": str(tmp_path / "nsga2"),
        "status": "planned",
        "attempt_count": 0,
        "launch_count": 0,
        "resume_count": 0,
    }
    status = {"status": "running", "steps": [step]}
    status_path = tmp_path / "campaign_status.json"
    result = campaign_runner._run_step(
        step, status, status_path, 11, sys.executable,
        tmp_path / "registry.json", 1)
    return result, step, status


def test_campaign_plan_uses_seed_11_nsga2_then_evolution(tmp_path, monkeypatch):
    plan_path = PROJECT_ROOT / "configs" / "cifar10_nsga2_then_evolution_campaign.yaml"
    plan = campaign_runner.load_campaign_plan(plan_path)
    assert plan["seed"] == 11
    assert plan["execution_order"] == ["nsga2", "evolution"]
    assert plan["configs"]["nsga2"].name == "cifar10_nsga2_fullscale.yaml"
    assert plan["configs"]["evolution"].name == "cifar10_evolution_fullscale.yaml"

    calls = []
    monkeypatch.setattr(
        campaign_runner, "run_campaign",
        lambda *args, **kwargs: calls.append((args, kwargs)) or 0)
    result = campaign_runner.main([
        "--campaign-config", str(plan_path),
        "--output-dir", str(tmp_path / "campaign"),
        "--seed", "11",
        "--python-exe", sys.executable,
    ])
    assert result == 0
    assert calls[0][0][0] is None
    assert calls[0][0][1] is None
    assert calls[0][1]["campaign_config"] == plan_path


def test_stale_interrupted_snapshot_then_running_then_success_is_completed(
        tmp_path, monkeypatch):
    verified = []

    def verify(step, seed):
        verified.append((step["algorithm"], seed))
        return Path("experiment"), Path("summary"), {"evaluations": 1}

    process = _FakeChildProcess(0, [None, None, 0])
    result, step, _status = _run_step_with_snapshots(
        tmp_path, monkeypatch,
        [
            _step_snapshot("interrupted", runner_status="interrupted"),
            _step_snapshot("running", runner_status="running", process_alive=True),
            _step_snapshot("running", runner_status="running", process_alive=True),
            _step_snapshot("completed", runner_status="completed",
                           experiment_status="completed"),
        ],
        process, verify)

    assert result is None
    assert step["status"] == "completed"
    assert verified == [("nsga2", 11), ("nsga2", 11)]


def test_stale_interrupted_snapshot_and_zero_exit_reconcile_from_complete_artifacts(
        tmp_path, monkeypatch):
    process = _FakeChildProcess(0, [0])
    result, step, _status = _run_step_with_snapshots(
        tmp_path, monkeypatch,
        [
            _step_snapshot("interrupted", runner_status="interrupted"),
            _step_snapshot("completed", runner_status="completed",
                           experiment_status="completed"),
        ],
        process,
        lambda _step, _seed: (
            Path("experiment"), Path("summary"), {"evaluations": 1}))

    assert result is None
    assert step["status"] == "completed"


def test_nonzero_child_exit_remains_failed_after_refresh(tmp_path, monkeypatch):
    process = _FakeChildProcess(7, [7])
    result, step, status = _run_step_with_snapshots(
        tmp_path, monkeypatch,
        [
            _step_snapshot("running", runner_status="running", process_alive=True),
            _step_snapshot("completed", runner_status="completed",
                           experiment_status="completed"),
        ],
        process,
        lambda *_args: (
            Path("experiment"), Path("summary"), {"evaluations": 1}))

    assert result == 1
    assert step["status"] == "failed"
    assert any("non-zero code 7" in issue for issue in step["error_details"].split("; "))
    assert status["status"] == "failed"


def test_zero_exit_with_missing_completion_artifacts_is_not_success(
        tmp_path, monkeypatch):
    process = _FakeChildProcess(0, [0])

    def missing_artifact(_step, _seed):
        raise FileNotFoundError("results.csv is missing")

    result, step, status = _run_step_with_snapshots(
        tmp_path, monkeypatch,
        [
            _step_snapshot("running", runner_status="running", process_alive=True),
            _step_snapshot("completed", runner_status="completed",
                           experiment_status="completed"),
        ],
        process, missing_artifact)

    assert result == 1
    assert step["status"] == "failed"
    assert "completion validation failed" in step["error_details"]
    assert "results.csv is missing" in step["error_details"]
    assert status["status"] == "failed"


def test_genuine_interrupted_child_with_incomplete_experiment_stays_interrupted(
        tmp_path, monkeypatch):
    process = _FakeChildProcess(130, [130])
    result, step, status = _run_step_with_snapshots(
        tmp_path, monkeypatch,
        [
            _step_snapshot("interrupted", runner_status="interrupted"),
            _step_snapshot("interrupted", runner_status="interrupted",
                           experiment_status="interrupted"),
        ],
        process)

    assert result == 130
    assert step["status"] == "interrupted"
    assert status["status"] == "interrupted"


def test_normal_successful_child_without_race_is_completed(tmp_path, monkeypatch):
    process = _FakeChildProcess(0, [0])
    result, step, _status = _run_step_with_snapshots(
        tmp_path, monkeypatch,
        [
            _step_snapshot("running", runner_status="running", process_alive=True),
            _step_snapshot("completed", runner_status="completed",
                           experiment_status="completed"),
        ],
        process,
        lambda _step, _seed: (
            Path("experiment"), Path("summary"), {"evaluations": 1}))

    assert result is None
    assert step["status"] == "completed"


def test_resume_completed_nsga2_launches_only_planned_evolution(
        tmp_path, monkeypatch):
    evolution, nsga2 = _configs(tmp_path)
    output = tmp_path / "campaign"
    registry = tmp_path / "registry.json"
    spec = campaign_runner._campaign_spec(
        evolution, nsga2, output, 11, sys.executable, registry)
    status = campaign_runner._new_campaign_status(output, 11, spec)
    status["status"] = "interrupted"
    status["steps"][0]["status"] = "interrupted"
    campaign_runner.atomic_write_json(output / "campaign_config.json", spec)
    campaign_runner.atomic_write_json(output / "campaign_status.json", status)
    _write_completed_step(Path(status["steps"][0]["output_directory"]), "nsga2")
    calls = []

    class EvolutionChild:
        def __init__(self, command, **_kwargs):
            algorithm = command[command.index("--algorithm") + 1]
            calls.append(algorithm)
            _write_completed_step(
                Path(command[command.index("--output-dir") + 1]), algorithm)
            self.pid = 2_000_000_000

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(campaign_runner.subprocess, "Popen", EvolutionChild)
    monkeypatch.setattr(
        campaign_runner, "process_start_time",
        lambda _pid: "2026-01-01T00:00:00+00:00")
    result = campaign_runner.run_campaign(
        evolution, nsga2, output, 11, sys.executable,
        resume=True, registry_path=registry, poll_interval=1)

    final = json.loads((output / "campaign_status.json").read_text(
        encoding="utf-8"))
    assert result == 0
    assert calls == ["evolution"]
    assert final["steps"][0]["status"] == "completed"
    assert final["steps"][0]["launch_count"] == 0
    assert final["steps"][1]["status"] == "completed"
    assert final["steps"][1]["launch_count"] == 1


def test_legacy_resume_selects_current_evaluation_recovery_from_same_cache(
        tmp_path):
    initial = tmp_path / "recovery" / "initial-evaluation.pt"
    pending = tmp_path / "recovery" / "pending-evaluation.pt"
    initial.parent.mkdir()
    initial.write_bytes(b"old completed candidate")
    pending.write_bytes(b"pending candidate")

    resolved = campaign_runner._pending_recovery_path(initial, pending)

    assert resolved == pending.resolve()
    with pytest.raises(ValueError, match="recovery directory"):
        campaign_runner._pending_recovery_path(
            initial, tmp_path / "other" / "pending-evaluation.pt")
    with pytest.raises(FileNotFoundError, match="Pending candidate recovery"):
        campaign_runner._pending_recovery_path(
            initial, initial.parent / "missing-evaluation.pt")


def test_campaign_adopts_legacy_nsga2_then_starts_evolution_once(
        tmp_path, monkeypatch):
    evolution, nsga2 = _configs(tmp_path)
    output, legacy_experiment = _legacy_campaign_root(tmp_path, nsga2)
    recovery = output / ".evaluation_cache" / "recovery" / "synthetic.pt"
    recovery.parent.mkdir(parents=True, exist_ok=True)
    recovery.write_bytes(b"synthetic recovery placeholder")
    calls = []
    interrupted_snapshots = []

    def preflight(experiment, config, seed, checkpoint):
        assert experiment == legacy_experiment
        assert config == nsga2
        assert seed == 11
        assert checkpoint == recovery
        return {
            "experiment_path": str(experiment),
            "output_directory": str(output),
            "pending_run_id": "run_pending",
            "completed_iterations": 4,
            "completed_proposals": 39,
            "recovery_checkpoint": str(checkpoint),
            "completed_epochs": 20,
            "next_epoch": 21,
            "journal_checksum": "f" * 64,
        }

    monkeypatch.setattr(campaign_runner, "validate_legacy_resume", preflight)
    monkeypatch.setattr(campaign_runner, "validate_request", lambda *_args: {})
    monkeypatch.setattr(
        campaign_runner, "process_start_time",
        lambda _pid: "2026-01-01T00:00:00+00:00")

    class Child:
        def __init__(self, command, **_kwargs):
            algorithm = command[command.index("--algorithm") + 1]
            output_path = Path(command[command.index("--output-dir") + 1])
            calls.append((algorithm, "--resume-experiment" in command))
            if algorithm == "nsga2":
                assert command[command.index("--resume-experiment") + 1] == str(
                    legacy_experiment)
                interrupted_snapshots.append(json.loads(
                    (output_path / "experiment_status.json").read_text(
                        encoding="utf-8")))
                _write_completed_legacy_step(
                    output_path, legacy_experiment, algorithm)
            else:
                _write_completed_step(
                    output_path, algorithm)
            self.exit_code = 0
            self.pid = 2_000_000_000

        def wait(self):
            return self.exit_code

        def poll(self):
            return self.exit_code

    monkeypatch.setattr(campaign_runner.subprocess, "Popen", Child)
    result = campaign_runner.run_campaign(
        evolution, nsga2, output, 11, sys.executable,
        registry_path=tmp_path / "registry.json", poll_interval=1,
        legacy_nsga2_experiment=legacy_experiment,
        legacy_recovery_checkpoint=recovery)

    assert result == 0
    assert calls == [("nsga2", True), ("evolution", False)]
    assert len(interrupted_snapshots) == 1
    assert interrupted_snapshots[0]["status"] == "interrupted"
    status = json.loads((output / "campaign_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "completed"
    assert status["execution_order"] == ["nsga2", "evolution"]
    assert status["steps"][0]["experiment_path"] == str(legacy_experiment)
    assert status["steps"][0]["resume_count"] == 1
    assert status["steps"][1]["launch_count"] == 1


def test_legacy_preflight_failure_does_not_change_experiment_or_start_child(
        tmp_path, monkeypatch):
    evolution, nsga2 = _configs(tmp_path)
    output, legacy_experiment = _legacy_campaign_root(tmp_path, nsga2)
    recovery = output / ".evaluation_cache" / "recovery" / "synthetic.pt"
    recovery.parent.mkdir(parents=True, exist_ok=True)
    recovery.write_bytes(b"synthetic recovery placeholder")
    before = (legacy_experiment / "experiment.json").read_bytes()
    before_runner_status = (output / "experiment_status.json").read_bytes()
    calls = []

    def failed_preflight(*_args):
        raise ValueError("synthetic checkpoint mismatch")

    monkeypatch.setattr(campaign_runner, "validate_legacy_resume", failed_preflight)
    monkeypatch.setattr(campaign_runner, "validate_request", lambda *_args: {})
    monkeypatch.setattr(
        campaign_runner.subprocess, "Popen",
        lambda *_args, **_kwargs: calls.append("started"))

    with pytest.raises(ValueError, match="synthetic checkpoint mismatch"):
        campaign_runner.run_campaign(
            evolution, nsga2, output, 11, sys.executable,
            registry_path=tmp_path / "registry.json",
            legacy_nsga2_experiment=legacy_experiment,
            legacy_recovery_checkpoint=recovery)

    assert calls == []
    assert (legacy_experiment / "experiment.json").read_bytes() == before
    assert (output / "experiment_status.json").read_bytes() == before_runner_status
    assert not (legacy_experiment / "run_pending").exists()


def test_campaign_does_not_start_evolution_when_nsga2_fails(tmp_path, monkeypatch):
    evolution, nsga2 = _configs(tmp_path)
    output = tmp_path / "campaign"
    calls = []

    class FailedNsgaChild:
        def __init__(self, command, **_kwargs):
            algorithm = command[command.index("--algorithm") + 1]
            calls.append(algorithm)
            step_output = Path(command[command.index("--output-dir") + 1])
            step_output.mkdir(parents=True, exist_ok=True)
            (step_output / "experiment_status.json").write_text(json.dumps({
                "status": "failed", "algorithm": algorithm, "seed": 11,
                "exit_code": 1, "error_details": "synthetic failure",
            }), encoding="utf-8")
            self.pid = 2_000_000_000

        def wait(self):
            return 1

        def poll(self):
            return 1

    monkeypatch.setattr(campaign_runner.subprocess, "Popen", FailedNsgaChild)
    monkeypatch.setattr(
        campaign_runner, "process_start_time",
        lambda _pid: "2000-01-01T00:00:00+00:00")
    result = campaign_runner.run_campaign(
        evolution, nsga2, output, 11, sys.executable,
        registry_path=tmp_path / "registry.json", poll_interval=1)

    assert result == 1
    assert calls == ["nsga2"]
    status = json.loads((output / "campaign_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert [step["status"] for step in status["steps"]] == ["failed", "planned"]


def test_campaign_resumes_interrupted_nsga2_before_starting_evolution(
        tmp_path, monkeypatch):
    evolution, nsga2 = _configs(tmp_path)
    output = tmp_path / "campaign"
    calls = []

    class RestartableChild:
        def __init__(self, command, **_kwargs):
            algorithm = command[command.index("--algorithm") + 1]
            step_output = Path(command[command.index("--output-dir") + 1])
            is_resume = "--resume-experiment" in command
            calls.append((algorithm, is_resume))
            if algorithm == "nsga2" and not is_resume:
                _write_interrupted_step(step_output, algorithm)
                self.exit_code = 130
            else:
                _write_completed_step(step_output, algorithm)
                self.exit_code = 0
            self.pid = 2_000_000_000

        def wait(self):
            return self.exit_code

        def poll(self):
            return self.exit_code

    monkeypatch.setattr(campaign_runner.subprocess, "Popen", RestartableChild)
    monkeypatch.setattr(
        campaign_runner, "process_start_time",
        lambda _pid: "2000-01-01T00:00:00+00:00")
    first_result = campaign_runner.run_campaign(
        evolution, nsga2, output, 11, sys.executable,
        registry_path=tmp_path / "registry.json", poll_interval=1)
    first_status = json.loads(
        (output / "campaign_status.json").read_text(encoding="utf-8"))
    assert first_result == 130
    assert calls == [("nsga2", False)]
    assert [step["status"] for step in first_status["steps"]] == [
        "interrupted", "planned"]

    resumed_result = campaign_runner.run_campaign(
        evolution, nsga2, output, 11, sys.executable, resume=True,
        registry_path=tmp_path / "registry.json", poll_interval=1)
    final_status = json.loads(
        (output / "campaign_status.json").read_text(encoding="utf-8"))

    assert resumed_result == 0
    assert calls == [("nsga2", False), ("nsga2", True), ("evolution", False)]
    assert final_status["status"] == "completed"
    assert [step["algorithm"] for step in final_status["steps"]] == [
        "nsga2", "evolution"]
    assert [step["launch_count"] for step in final_status["steps"]] == [1, 1]
    assert final_status["steps"][0]["resume_count"] == 1


def test_campaign_rejects_unverified_nsga2_outputs_before_evolution(
        tmp_path, monkeypatch):
    evolution, nsga2 = _configs(tmp_path)
    output = tmp_path / "campaign"
    calls = []

    class CorruptNsgaChild:
        def __init__(self, command, **_kwargs):
            algorithm = command[command.index("--algorithm") + 1]
            calls.append(algorithm)
            _write_completed_step(
                Path(command[command.index("--output-dir") + 1]), algorithm)
            experiment = Path(json.loads(
                (Path(command[command.index("--output-dir") + 1])
                 / "experiment_status.json").read_text(
                     encoding="utf-8"))["experiment_path"])
            journal_path = experiment / "search_checkpoint.json"
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            journal["checksum"] = "0" * 64
            journal_path.write_text(json.dumps(journal), encoding="utf-8")
            self.pid = 2_000_000_000

        def wait(self):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(campaign_runner.subprocess, "Popen", CorruptNsgaChild)
    monkeypatch.setattr(
        campaign_runner, "process_start_time",
        lambda _pid: "2000-01-01T00:00:00+00:00")
    result = campaign_runner.run_campaign(
        evolution, nsga2, output, 11, sys.executable,
        registry_path=tmp_path / "registry.json", poll_interval=1)

    assert result == 1
    assert calls == ["nsga2"]
    status = json.loads((output / "campaign_status.json").read_text(encoding="utf-8"))
    assert status["steps"][0]["status"] == "failed"
    assert status["steps"][1]["status"] == "planned"


def test_concurrent_campaign_invocation_does_not_launch_a_duplicate(tmp_path, monkeypatch):
    evolution, nsga2 = _configs(tmp_path)
    output = tmp_path / "campaign"
    output.mkdir()
    lock_path = output / "campaign.lock"
    helper = (
        "import sys,time; "
        f"sys.path.insert(0, {str(SCRIPTS)!r}); "
        "from experiment_monitoring import file_lock; "
        f"lock=file_lock({str(lock_path)!r}); "
        "lock.__enter__(); print('locked', flush=True); time.sleep(2); "
        "lock.__exit__(None,None,None)"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", helper], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)
    calls = []
    monkeypatch.setattr(
        campaign_runner.subprocess, "Popen",
        lambda *_args, **_kwargs: calls.append("unexpected"))
    try:
        assert holder.stdout.readline().strip() == "locked"
        result = campaign_runner.run_campaign(
            evolution, nsga2, output, 11, sys.executable,
            registry_path=tmp_path / "registry.json", poll_interval=1)
        assert result == 0
        assert calls == []
        assert not (output / "campaign_status.json").exists()
    finally:
        holder.wait(timeout=10)


def test_campaign_recovery_policy_is_passed_only_with_evolution_resume(
        tmp_path, monkeypatch):
    output = tmp_path / "campaign"
    output.mkdir()
    step = {
        "algorithm": "evolution",
        "config": str(tmp_path / "evolution.yaml"),
        "output_directory": str(output / "evolution"),
        "status": "failed",
        "attempt_count": 1,
        "resume_count": 0,
    }
    status = {"steps": [step], "status": "failed"}
    status_path = output / "campaign_status.json"
    resume_experiment = output / "evolution" / "study" / "experiment"
    captured = {}

    class Child:
        pid = 123456

    def fake_popen(command, **_kwargs):
        captured["command"] = command
        return Child()

    monkeypatch.setattr(campaign_runner.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        campaign_runner, "process_start_time",
        lambda _pid: "2026-01-01T00:00:00+00:00")
    campaign_runner._launch_step(
        step, status, status_path, 11, sys.executable,
        tmp_path / "registry.json", resume_experiment,
        recovery_source_compatibility="windows-atomic-replace-v1")

    command = captured["command"]
    assert command[command.index("--resume-experiment") + 1] == \
        str(resume_experiment)
    assert command[command.index("--recovery-source-compatibility") + 1] == \
        "windows-atomic-replace-v1"
