import pytest
from PIL import Image

from csai import diffbir


def test_wait_ready_accepts_idle_unloaded_worker(monkeypatch) -> None:
    """An idle-unloaded worker is servable: /enhance triggers the reload.

    Waiting for "ready" here deadlocked forever, because nothing loads the
    model but a request — and the request was never sent.
    """
    monkeypatch.setattr(diffbir, "_health", lambda timeout=1.0: {"state": "unloaded"})
    diffbir.DiffBirClient()._wait_ready()  # must return, not poll to timeout


def test_wait_ready_waits_through_loading(monkeypatch) -> None:
    states = iter(["loading", "ready"])
    monkeypatch.setattr(
        diffbir, "_health", lambda timeout=1.0: {"state": next(states)}
    )
    diffbir.DiffBirClient()._wait_ready()  # loading -> ready, then returns


def test_wait_ready_surfaces_error_state(monkeypatch) -> None:
    monkeypatch.setattr(
        diffbir,
        "_health",
        lambda timeout=1.0: {"state": "error", "error": "boom"},
    )
    with pytest.raises(diffbir.DiffBirUnavailable, match="boom"):
        diffbir.DiffBirClient()._wait_ready()


# --- setup errors and worker recovery ---------------------------------------


def test_setup_error_names_the_setup_command(tmp_path, monkeypatch) -> None:
    """The 503 for a missing setup must be actionable, not a README pointer."""
    monkeypatch.setenv("CSAI_DIFFBIR", str(tmp_path))
    with pytest.raises(diffbir.DiffBirUnavailable) as excinfo:
        diffbir.DiffBirClient().enhance(
            Image.new("RGB", (8, 8)),
            steps=15,
            cfg_scale=4.0,
            start_point_type="cond",
            sampler="spaced",
        )
    message = str(excinfo.value)
    assert "setup_diffbir.py" in message
    assert "the DiffBIR repo" in message
    assert str(tmp_path) in message


def test_available_requires_the_weights_too(tmp_path, monkeypatch) -> None:
    """A --no-weights setup is not "available": the load would otherwise fail
    deep inside torch instead of reporting a clean, actionable 503."""
    repo = tmp_path
    (repo / "diffbir").mkdir()
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").touch()
    monkeypatch.setenv("CSAI_DIFFBIR", str(repo))
    assert not diffbir.available()
    for name in diffbir.REQUIRED_WEIGHTS:
        (repo / "weights").mkdir(exist_ok=True)
        (repo / "weights" / name).touch()
    assert diffbir.available()


def test_orphaned_errored_worker_is_retried_not_fatal(monkeypatch) -> None:
    """A worker from an earlier server run stuck in error is not a dead end:
    no manual kill — the request triggers the worker's own load retry."""
    client = diffbir.DiffBirClient()
    monkeypatch.setattr(
        diffbir,
        "_health",
        lambda timeout=1.0: {"state": "error", "error": "CUDA out of memory"},
    )

    def no_spawn(*args, **kwargs):
        raise AssertionError("must not spawn a second worker on a taken port")

    monkeypatch.setattr(diffbir.subprocess, "Popen", no_spawn)
    assert client._ensure_worker() is True  # skip _wait_ready; send the request


def test_own_errored_worker_is_restarted(monkeypatch) -> None:
    client = diffbir.DiffBirClient()
    events: list = []

    class FakeProc:
        def poll(self):
            return None

        def terminate(self):
            events.append("terminated")

        def wait(self, timeout=None):
            events.append("waited")

    client._proc = FakeProc()
    monkeypatch.setattr(
        diffbir, "_health", lambda timeout=1.0: {"state": "error", "error": "boom"}
    )

    def fake_popen(cmd, cwd=None):
        events.append("spawned")
        return FakeProc()

    monkeypatch.setattr(diffbir.subprocess, "Popen", fake_popen)
    assert client._ensure_worker() is False  # fresh process: the normal wait applies
    assert events == ["terminated", "waited", "spawned"]


def test_healthy_worker_is_reused_without_spawning(monkeypatch) -> None:
    client = diffbir.DiffBirClient()
    monkeypatch.setattr(diffbir, "_health", lambda timeout=1.0: {"state": "ready"})

    def no_spawn(*args, **kwargs):
        raise AssertionError("a healthy worker must be reused")

    monkeypatch.setattr(diffbir.subprocess, "Popen", no_spawn)
    assert client._ensure_worker() is False