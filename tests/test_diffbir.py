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
    import pytest

    monkeypatch.setattr(
        diffbir,
        "_health",
        lambda timeout=1.0: {"state": "error", "error": "boom"},
    )
    with pytest.raises(diffbir.DiffBirUnavailable, match="boom"):
        diffbir.DiffBirClient()._wait_ready()