"""Client and lifecycle for the external DiffBIR worker.

The worker (``csai.diffbir_worker``) runs under DiffBIR's own venv and keeps
the model in VRAM; this module spawns it on first use, waits for it, and
sends images to it. Everything is optional: with no DiffBIR setup on the
machine the generative mode reports 503 and the rest of the app is
untouched.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

WORKER_SCRIPT = Path(__file__).resolve().parent / "diffbir_worker.py"
LOAD_TIMEOUT_S = 300.0
REQUEST_TIMEOUT_S = 900.0
SETUP_COMMAND = "uv run python scripts/setup_diffbir.py"

# The weight files the BID v2.1 path loads; scripts/setup_diffbir.py is the
# source of truth for where they come from and how they are verified.
REQUIRED_WEIGHTS = (
    "DiffBIR_v2.1.pt",
    "realesrgan_s4_swinir_100k.pth",
    "sd2.1-base-zsnr-laionaes5.ckpt",
)


class DiffBirUnavailable(RuntimeError):
    """The DiffBIR setup (repo, venv, weights) is not on this machine."""


def diffbir_dir() -> Path:
    value = os.environ.get("CSAI_DIFFBIR", "")
    return Path(value).expanduser() if value else Path.home() / ".local/share/csai/diffbir"


def worker_port() -> int:
    return int(os.environ.get("CSAI_DIFFBIR_WORKER_PORT", 8299))


def available() -> bool:
    repo = diffbir_dir()
    if not (repo / "diffbir").is_dir() or not (repo / ".venv/bin/python").exists():
        return False
    return all((repo / "weights" / name).exists() for name in REQUIRED_WEIGHTS)


def _setup_error() -> DiffBirUnavailable:
    """A 503 worth acting on: name what is missing and the command that fixes it."""
    repo = diffbir_dir()
    missing = []
    if not (repo / "diffbir").is_dir():
        missing.append("the DiffBIR repo")
    if not (repo / ".venv/bin/python").exists():
        missing.append("the DiffBIR venv")
    if not all((repo / "weights" / name).exists() for name in REQUIRED_WEIGHTS):
        missing.append("the model weights")
    what = ", ".join(missing) if missing else "the DiffBIR install"
    return DiffBirUnavailable(
        f"generative mode needs DiffBIR at {repo}, but {what} is missing. "
        f"Set it up with: {SETUP_COMMAND}"
    )


def _health(timeout: float = 1.0) -> dict[str, str] | None:
    url = f"http://127.0.0.1:{worker_port()}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


class DiffBirClient:
    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None

    def state(self) -> str:
        """For /health: disabled, idle (worker not spawned), loading, ready."""
        if not available():
            return "disabled"
        health = _health()
        if health is None:
            return "idle"
        return health["state"]

    def _ensure_worker(self) -> bool:
        """Make sure a worker can serve the next request.

        Returns True when an already-running worker sits in the error state
        and the caller should skip _wait_ready: nothing is loading, and the
        worker retries the load when the request itself arrives.
        """
        health = _health()
        if health is not None:
            if health["state"] != "error":
                return False  # a worker from an earlier server run is already up
            if self._proc is not None and self._proc.poll() is None:
                # Our own worker failed to load. Restart it so a fixed
                # setup (or VRAM freed since the spawn) gets a fresh process.
                self._proc.terminate()
                self._proc.wait(timeout=5)
                self._proc = None
            elif self._proc is None:
                # An orphaned worker (from an earlier server run) stuck in
                # error. Do not spawn a second one — the port is taken —
                # and do not treat it as fatal either: the worker retries
                # the load when the request arrives, so a transient
                # failure (VRAM contention at spawn time) recovers on its
                # own and a persistent one surfaces as the worker's own
                # error instead of a "kill it by hand" dead end.
                return True
            # else: our worker already exited on its own; respawn below.
        if self._proc is not None and self._proc.poll() is None:
            return False
        repo = diffbir_dir()
        python = repo / ".venv/bin/python"
        self._proc = subprocess.Popen(
            [
                str(python), str(WORKER_SCRIPT),
                "--port", str(worker_port()),
            ],
            cwd=repo,
        )
        return False

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise DiffBirUnavailable(
                    f"the DiffBIR worker exited with code {self._proc.returncode} "
                    "(see the server log)"
                )
            health = _health(timeout=2.0)
            if health is not None:
                if health["state"] in ("ready", "unloaded"):
                    # "unloaded" means an existing worker that released its
                    # VRAM after idling: it is still servable, the /enhance
                    # request below triggers the reload (REQUEST_TIMEOUT_S
                    # covers the load). Waiting for "ready" here would hang
                    # forever, since nothing loads it but a request.
                    return
                if health["state"] == "error":
                    raise DiffBirUnavailable(
                        f"the DiffBIR model failed to load: {health.get('error', 'unknown error')}"
                    )
            time.sleep(0.5)
        raise DiffBirUnavailable("the DiffBIR worker did not become ready in time")

    def enhance(
        self,
        image: Image.Image,
        *,
        steps: int,
        cfg_scale: float,
        start_point_type: str,
        sampler: str,
        seed: int | None = None,
        strength: float = 1.0,
        pos_prompt: str | None = None,
    ) -> Image.Image:
        if not available():
            raise _setup_error()
        if not self._ensure_worker():
            self._wait_ready()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = json.dumps(
            {
                "png": base64.b64encode(buffer.getvalue()).decode(),
                "steps": steps,
                "cfg_scale": cfg_scale,
                "start_point_type": start_point_type,
                "sampler": sampler,
                "seed": seed,
                "strength": strength,
                "pos_prompt": pos_prompt,
            }
        ).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{worker_port()}/enhance",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as resp:
                return Image.open(io.BytesIO(resp.read())).convert("RGB")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise DiffBirUnavailable(f"DiffBIR worker failed: {detail}") from exc
        except OSError as exc:
            raise DiffBirUnavailable(
                f"lost contact with the DiffBIR worker ({exc}); see the server log"
            ) from exc
