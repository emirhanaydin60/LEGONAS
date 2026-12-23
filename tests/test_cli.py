from pathlib import Path

import main as cli
import pytest


def test_restart_cli_uses_original_configuration(tmp_path, monkeypatch, capsys):
    source = tmp_path / "study_original" / "experiment_original"
    source.mkdir(parents=True)
    (source / "config.yaml").write_text(Path("configs/smoke.yaml").read_text(encoding="utf-8"),
                                       encoding="utf-8")
    calls = []

    def fake_search(config, results, study, resume_path):
        calls.append((config, results, study, resume_path))
        return "new-experiment"

    monkeypatch.setattr(cli, "run_search", fake_search)
    monkeypatch.setattr("sys.argv", ["main.py", "--restart", str(source)])
    cli.main()
    config, results, study, resume = calls[0]
    assert config["checkpoint"] == {"mode": "restart", "experiment_path": str(source)}
    assert results == tmp_path and study is None and resume is None
    assert "new-experiment" in capsys.readouterr().out


def test_search_interrupt_exits_cleanly(monkeypatch, capsys):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(cli, "run_search", interrupt)
    monkeypatch.setattr("sys.argv", ["main.py", "--config", str(Path("configs") / "smoke.yaml")])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 130
    assert "Search interrupted" in capsys.readouterr().err
