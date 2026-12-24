import pytest


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    """Configs expand ${DATA_ROOT} etc.; tests never touch a real data folder or the repo's .env values."""
    monkeypatch.setenv("DATA_ROOT", "/data")
    monkeypatch.setenv("RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("SCHEDULER", "local")
