import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v11_queue  # noqa: E402


def write_queue(tmp_path, steps, output_root):
    queue = {"version": 1, "output_root": str(output_root),
             "defaults": {"base_config": "configs/cifar10_nsga2_fullscale.yaml", "device": "cpu"},
             "phases": {"A": {"enabled": True, "steps": steps}}}
    path = tmp_path / "queue.yaml"
    path.write_text(yaml.safe_dump(queue), encoding="utf-8")
    return path


def test_script_steps_run_once_and_skip_when_done(tmp_path):
    marker = tmp_path / "done.txt"
    counter = tmp_path / "count.txt"
    code = (f"import pathlib; c=pathlib.Path(r'{counter}'); "
            f"c.write_text(str(int(c.read_text()) + 1) if c.exists() else '1'); "
            f"pathlib.Path(r'{marker}').write_text('ok')")
    steps = [{"id": "s1", "kind": "script", "args": ["-c", code], "done_file": str(marker)}]
    queue = write_queue(tmp_path, steps, tmp_path / "out")
    assert v11_queue.main(["--queue", str(queue)]) == 0
    assert v11_queue.main(["--queue", str(queue)]) == 0
    assert counter.read_text() == "1"
    status = json.loads((tmp_path / "out" / "status.json").read_text())
    assert status["state"] == "finished" and status["steps"]["s1"] == "completed"
    assert not (tmp_path / "out" / "queue.lock").exists()


def test_failed_step_is_reported_and_queue_continues(tmp_path):
    marker = tmp_path / "second.txt"
    steps = [{"id": "bad", "kind": "script", "args": ["-c", "raise SystemExit(3)"],
              "done_file": str(tmp_path / "never.txt")},
             {"id": "good", "kind": "script",
              "args": ["-c", f"import pathlib; pathlib.Path(r'{marker}').write_text('x')"],
              "done_file": str(marker)}]
    queue = write_queue(tmp_path, steps, tmp_path / "out")
    assert v11_queue.main(["--queue", str(queue)]) == 1
    status = json.loads((tmp_path / "out" / "status.json").read_text())
    assert status["steps"]["bad"].startswith("failed") and status["steps"]["good"] == "completed"
    assert status["state"] == "failed"


def test_required_step_failure_stops_queue(tmp_path):
    marker = tmp_path / "after.txt"
    steps = [{"id": "smoke", "kind": "script", "required": True, "args": ["-c", "raise SystemExit(1)"],
              "done_file": str(tmp_path / "never.txt")},
             {"id": "after", "kind": "script",
              "args": ["-c", f"import pathlib; pathlib.Path(r'{marker}').write_text('x')"],
              "done_file": str(marker)}]
    queue = write_queue(tmp_path, steps, tmp_path / "out")
    assert v11_queue.main(["--queue", str(queue)]) == 1
    assert not marker.exists()


def test_wait_for_gpu_idle_needs_consecutive_quiet_samples(tmp_path):
    readings = iter([95, 5, 90, 5, None, 4, 3, 2])
    sleeps = []
    v11_queue.wait_for_gpu_idle(tmp_path / "status.json", {}, threshold=10, samples=3,
                                probe=lambda: next(readings), sleep=sleeps.append)
    assert len(sleeps) == 7  # the three quiet readings must be the last three


def test_lock_prevents_second_queue(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "queue.lock").write_text("123")
    queue = write_queue(tmp_path, [], out)
    assert v11_queue.main(["--queue", str(queue)]) == 2


def test_expansion_of_train_fixed_search_and_resume(tmp_path):
    finalists = tmp_path / "finalists.json"
    finalists.write_text(json.dumps({"finalists": [
        {"stem": "light", "stage1": "mbconv", "stage2": "convnext", "stage3": "mixnet", "stage4": "regnet"}]}))
    steps = [{"id": "fin", "kind": "train_fixed", "protocol_config": "p.yaml",
              "models_from": str(finalists), "seeds": [1, 2], "evaluate_test": True, "output": "fin"},
             {"id": "rs", "kind": "search", "config": "c.yaml", "algorithm": "nsga2",
              "search_strategy": "uniform_random", "seed": 11, "output": "rs"}]
    queue = yaml.safe_load(write_queue(tmp_path, steps, tmp_path / "out").read_text())
    jobs = v11_queue.expand(queue, None)
    assert [j["id"] for j in jobs][:2] == ["fin/g_light-mbconv-convnext-mixnet-regnet_s1",
                                         "fin/g_light-mbconv-convnext-mixnet-regnet_s2"]
    assert "--evaluate-test" in jobs[0]["cmd"]
    search = jobs[2]
    cmd = v11_queue.search_command(search)
    assert cmd[cmd.index("--search-strategy") + 1] == "uniform_random"
    assert "--resume-experiment" not in cmd
    experiment = search["output"] / "experiment_x"
    experiment.mkdir(parents=True)
    (experiment / "experiment.json").write_text("{}")
    (search["output"] / "experiment_status.json").write_text(
        json.dumps({"status": "interrupted", "experiment_path": str(experiment)}))
    cmd = v11_queue.search_command(search)
    assert cmd[cmd.index("--resume-experiment") + 1] == str(experiment)
    assert not search["done"]()
