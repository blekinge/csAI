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


class DiffBirUnavailable(RuntimeError):
    """The DiffBIR setup (repo, venv, weights) is not on this machine."""


def diffbir_dir() -> Path:
    value = os.environ.get("CSAI_DIFFBIR", "")
    return Path(value).expanduser() if value else Path.home() / ".local/share/csai/diffbir"


def worker_port() -> int:
    return int(os.environ.get("CSAI_DIFFBIR_WORKER_PORT", 8299))


def available() -> bool:
    repo = diffbir_dir()
    return (repo / "diffbir").is_dir() and (repo / ".venv/bin/python").exists()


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

    def _ensure_worker(self) -> None:
        health = _health()
        if health is not None:
            if health["state"] != "error":
                return  # a worker from an earlier server run is already up
            # A previous load failed. Restart our own worker so a fixed
            # setup can recover; an orphaned one needs a manual kill.
            if self._proc is not None:
                self._proc.terminate()
                self._proc.wait(timeout=5)
                self._proc = None
            else:
                raise DiffBirUnavailable(
                    f"the DiffBIR worker is in an error state: "
                    f"{health.get('error', 'unknown error')}; kill the stale "
                    "worker process and try again"
                )
        if self._proc is not None and self._proc.poll() is None:
            return
        repo = diffbir_dir()
        python = repo / ".venv/bin/python"
        self._proc = subprocess.Popen(
            [
                str(python), str(WORKER_SCRIPT),
                "--port", str(worker_port()),
            ],
            cwd=repo,
        )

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
            raise DiffBirUnavailable(
                "DiffBIR is not set up: no repo/venv at "
                f"{diffbir_dir()} (see the README postscript)"
            )
        self._ensure_worker()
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
