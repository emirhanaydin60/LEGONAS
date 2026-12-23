import json
import base64
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import uuid

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
MANAGER = PROJECT_ROOT / "LEGONAS_Manager.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")


pytestmark = pytest.mark.skipif(
    platform.system() != "Windows" or not POWERSHELL,
    reason="Windows PowerShell is required for manager integration tests")


def _run_manager(*arguments):
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(MANAGER), *map(str, arguments)],
        capture_output=True, text=True, timeout=30)


def test_manager_dispatches_help_status_history_and_scheduler_status(tmp_path):
    help_result = _run_manager("help")
    assert help_result.returncode == 0, help_result.stderr
    for command in ("status", "start", "resume", "campaign", "monitor",
                    "history", "register-scheduler", "scheduler-status",
                    "unregister-scheduler"):
        assert command in help_result.stdout

    experiment_output = tmp_path / "synthetic"
    experiment_output.mkdir()
    (experiment_output / "experiment_status.json").write_text(json.dumps({
        "experiment_id": "synthetic", "algorithm": "nsga2",
        "status": "interrupted", "output_directory": str(experiment_output),
    }), encoding="utf-8")
    status_result = _run_manager("status", "-OutputDir", experiment_output)
    assert status_result.returncode == 0, status_result.stderr
    assert "NAS STATUS" in status_result.stdout
    assert "Runner Status: interrupted" in status_result.stdout
    assert "ACTIVE CNN TRAINING" in status_result.stdout
    assert "CNN EARLY STOPPING" in status_result.stdout
    assert "NAS EARLY STOPPING" in status_result.stdout

    json_result = _run_manager(
        "status", "-OutputDir", experiment_output, "-Json")
    assert json_result.returncode == 0, json_result.stderr
    json_text = json_result.stdout.rstrip("\r\n")
    assert len(json_text.splitlines()) == 1
    payload = json.loads(json_text)
    snapshot = payload["experiments"][0]
    assert isinstance(snapshot["process_alive"], bool)
    assert isinstance(snapshot["current_iteration"], int)
    assert snapshot["active_training"] is None
    assert "N/A" not in json_text

    encoded = base64.b64encode(json_text.encode("utf-8")).decode("ascii")
    validation_script = (
        f"$json=[Text.Encoding]::UTF8.GetString("
        f"[Convert]::FromBase64String('{encoded}')); "
        "$data=$json | ConvertFrom-Json -ErrorAction Stop; "
        "$item=$data.experiments[0]; "
        "if ($item.process_alive -isnot [bool] -or "
        "$item.current_iteration -is [string] -or "
        "$null -ne $item.active_training) { exit 1 }; "
        "Write-Output 'ConvertFrom-Json passed.'"
    )
    converted = subprocess.run(
        [POWERSHELL, "-NoProfile", "-Command", validation_script],
        capture_output=True, text=True, timeout=30)
    assert converted.returncode == 0, converted.stderr
    assert converted.stdout.strip() == "ConvertFrom-Json passed."

    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({
        "version": 1,
        "experiments": [{
            "registry_id": os.path.normcase(
                os.path.normpath(str(experiment_output.resolve()))),
            "experiment_id": "synthetic",
            "algorithm": "nsga2",
            "output_directory": str(experiment_output.resolve()),
            "status_file": str(experiment_output / "experiment_status.json"),
            "pid": 2_000_000_000,
            "process_start_time": "2000-01-01T00:00:00+00:00",
        }],
    }), encoding="utf-8")
    registered_status = _run_manager(
        "status", "-RegistryPath", registry,
        "-PythonExe", sys.executable)
    assert registered_status.returncode == 0, registered_status.stderr
    assert "Algorithm: nsga2" in registered_status.stdout
    assert "Process Alive: FALSE" in registered_status.stdout
    assert "Runner Status: interrupted" in registered_status.stdout
    monitor_directory = tmp_path / "monitor"
    monitor_directory.mkdir()
    event = {"checked_at": "2026-01-01T00:00:00+00:00", "experiments": []}
    (monitor_directory / "monitoring.log").write_text(
        json.dumps(event) + "\n", encoding="utf-8")
    history_result = _run_manager(
        "history", "-RegistryPath", registry,
        "-MonitorDirectory", monitor_directory,
        "-PythonExe", sys.executable)
    assert history_result.returncode == 0, history_result.stderr
    assert json.loads(history_result.stdout)["events"] == [event]

    task_result = _run_manager(
        "scheduler-status", "-TaskName", f"LEGONAS-NotFound-{uuid.uuid4().hex}")
    assert task_result.returncode == 0, task_result.stderr
    assert "is not registered" in task_result.stdout

    invalid = _run_manager("not-a-command")
    assert invalid.returncode != 0


def test_manager_side_effect_commands_respect_whatif(tmp_path):
    config = PROJECT_ROOT / "configs" / "cifar10_evolution_fullscale.yaml"
    python_exe = sys.executable
    registry = tmp_path / "registry.json"
    monitor_directory = tmp_path / "monitor"

    start_output = tmp_path / "start"
    start = _run_manager(
        "start", "-Config", config, "-OutputDir", start_output,
        "-Algorithm", "evolution", "-Seed", "11",
        "-PythonExe", python_exe, "-RegistryPath", registry, "-WhatIf")
    assert start.returncode == 0, start.stderr
    assert "What if" in start.stdout
    assert not start_output.exists()

    resume = _run_manager(
        "resume", "-Config", config, "-OutputDir", start_output,
        "-Algorithm", "evolution", "-ExperimentPath", tmp_path / "run",
        "-Seed", "11", "-PythonExe", python_exe,
        "-RegistryPath", registry, "-WhatIf")
    assert resume.returncode == 0, resume.stderr
    assert "What if" in resume.stdout
    assert not start_output.exists()

    campaign_output = tmp_path / "campaign"
    campaign = _run_manager(
        "campaign", "-OutputDir", campaign_output, "-PythonExe", python_exe,
        "-RegistryPath", registry, "-WhatIf")
    assert campaign.returncode == 0, campaign.stderr
    assert "What if" in campaign.stdout
    assert not campaign_output.exists()

    resumed_campaign = _run_manager(
        "campaign", "-OutputDir", campaign_output, "-Resume",
        "-PythonExe", python_exe, "-RegistryPath", registry, "-WhatIf")
    assert resumed_campaign.returncode == 0, resumed_campaign.stderr
    assert "What if" in resumed_campaign.stdout
    assert not campaign_output.exists()

    monitor = _run_manager(
        "monitor", "-RegistryPath", registry,
        "-MonitorDirectory", monitor_directory, "-PythonExe", python_exe,
        "-WhatIf")
    assert monitor.returncode == 0, monitor.stderr
    assert "What if" in monitor.stdout
    assert not monitor_directory.exists()

    register = _run_manager(
        "register-scheduler", "-TaskName", f"LEGONAS-WhatIf-{uuid.uuid4().hex}",
        "-PythonExe", python_exe, "-RegistryPath", registry,
        "-MonitorDirectory", monitor_directory, "-WhatIf")
    assert register.returncode == 0, register.stderr
    assert "What if" in register.stdout
    assert not monitor_directory.exists()

    unregister = _run_manager(
        "unregister-scheduler", "-TaskName", f"LEGONAS-WhatIf-{uuid.uuid4().hex}",
        "-WhatIf")
    assert unregister.returncode == 0, unregister.stderr
    assert "What if" in unregister.stdout


def test_manager_previews_legacy_campaign_without_touching_experiment(tmp_path):
    legacy = tmp_path / "study" / "experiment_legacy"
    recovery = tmp_path / ".evaluation_cache" / "recovery" / "candidate.pt"
    root = legacy.parent.parent
    result = _run_manager(
        "campaign",
        "-LegacyNsga2Experiment", legacy,
        "-LegacyRecoveryCheckpoint", recovery,
        "-PythonExe", sys.executable,
        "-RegistryPath", tmp_path / "registry.json",
        "-WhatIf")

    assert result.returncode == 0, result.stderr
    assert "What if" in result.stdout
    assert str(root) in result.stdout
    assert not legacy.exists()
    assert not (root / "campaign_status.json").exists()


def test_hourly_scheduler_registration_dry_run_and_safe_removal(tmp_path):
    task_name = f"LEGONAS-Hourly-WhatIf-{uuid.uuid4().hex}"
    registry = tmp_path / "registry.json"
    monitor_directory = tmp_path / "monitor"
    registration = subprocess.run(
        [
            POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(SCRIPTS / "register_experiment_monitor.ps1"),
            "-TaskName", task_name,
            "-RegistryPath", str(registry),
            "-MonitorDirectory", str(monitor_directory),
            "-PythonExe", sys.executable,
            "-WhatIf",
        ],
        capture_output=True, text=True, timeout=30)
    assert registration.returncode == 0, registration.stderr
    report = json.loads(registration.stdout.strip().splitlines()[-1])
    assert report["Registered"] is False
    assert report["TriggerCount"] == 24
    assert report["TriggerHours"].split(", ") == [
        f"{hour:02}:00" for hour in range(24)]
    assert report["MultipleInstances"] == 2
    assert not registry.exists()
    assert not monitor_directory.exists()

    removal = subprocess.run(
        [
            POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(SCRIPTS / "unregister_experiment_monitor.ps1"),
            "-TaskName", task_name,
        ],
        capture_output=True, text=True, timeout=30)
    assert removal.returncode == 0, removal.stderr
    assert "is not registered" in removal.stdout
