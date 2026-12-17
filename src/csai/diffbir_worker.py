"""Persistent DiffBIR worker: keeps the model in VRAM and refines in memory.

Runs under DiffBIR's own venv python (spawned by ``csai.diffbir``), imports
the external DiffBIR repo (``CSAI_DIFFBIR``, default ``~/.local/share/csai/
diffbir``), loads the BID v2.1 loop once and answers on 127.0.0.1:

    GET  /health   {"state": "loading"|"ready"|"unloaded"}
    POST /enhance  JSON {"png": <base64>, ...} -> image/png

After ``CSAI_DIFFBIR_IDLE_UNLOAD`` seconds of no requests (default 180, 0
disables) the model is unloaded, so a basalt capped to share the GPU gets
the whole card back while the app is not asking for generative passes.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import sys
import threading
import time
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DEFAULT_POS_PROMPT = (
    "sharp realistic photograph, crisp legible characters, clean painted "
    "sign, fine detail, natural lighting"
)
DEFAULT_NEG_PROMPT = (
    "painting, illustration, cartoon, 3D render, blurry, low quality, "
    "jpeg artifacts, deformed, watermark, signature"
)


def repo_dir() -> Path:
    value = os.environ.get("CSAI_DIFFBIR", "")
    return Path(value).expanduser() if value else Path.home() / ".local/share/csai/diffbir"


class Model:
    """The loaded DiffBIR loop, with an idle timer that lets VRAM go."""

    def __init__(self, idle_unload: float) -> None:
        self.idle_unload = idle_unload
        self.lock = threading.Lock()
        self.loop = None
        self.state = "unloaded"
        self.error: str | None = None
        self.last_used = time.monotonic()
        if idle_unload > 0:
            threading.Thread(target=self._idle_monitor, daemon=True).start()

    def _args(self) -> Namespace:
        return Namespace(
            version="v2.1",
            task="denoise",
            device="cuda" if torch.cuda.is_available() else "cpu",
            precision="fp16",
            guidance=False,
            g_loss="w_mse",
            g_scale=0.0,
            g_start=0.0,
            g_stop=1.0,
            g_space="rgb",
            g_repeat=1,
            captioner="none",
            llava_bit="16",
        )

    def ensure_loaded(self) -> None:
        with self.lock:
            if self.loop is not None:
                self.last_used = time.monotonic()
                return
            self.state = "loading"
            try:
                from diffbir.inference import BIDInferenceLoop

                print("[worker] loading DiffBIR BID v2.1 ...", file=sys.stderr, flush=True)
                self.loop = BIDInferenceLoop(self._args())
            except Exception as exc:
                # Stay diagnosable: /health reports "error" with the reason
                # instead of the client waiting forever for "ready".
                self.state = "error"
                self.error = str(exc)
                print(f"[worker] load failed: {exc}", file=sys.stderr, flush=True)
                raise
            self.state = "ready"
            self.last_used = time.monotonic()
            print("[worker] ready", file=sys.stderr, flush=True)

    def preload(self) -> None:
        """Background entry point: load at spawn so VRAM appears immediately."""
        try:
            self.ensure_loaded()
        except Exception:
            pass  # state/error already recorded; requests surface the failure

    def unload(self) -> None:
        with self.lock:
            if self.loop is None:
                return
            self.loop = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.state = "unloaded"
            self.error = None
            print("[worker] idle: unloaded, VRAM released", file=sys.stderr, flush=True)

    def _idle_monitor(self) -> None:
        while True:
            time.sleep(5)
            if (
                self.state == "ready"
                and time.monotonic() - self.last_used > self.idle_unload
            ):
                self.unload()

    def refine(
        self,
        image: Image.Image,
        steps: int,
        cfg_scale: float,
        start_point_type: str,
        sampler: str,
        seed: int | None,
        pos_prompt: str | None,
        neg_prompt: str | None,
        strength: float,
    ) -> Image.Image:
        self.ensure_loaded()
        with self.lock:
            assert self.loop is not None
            if seed is not None:
                torch.manual_seed(seed)
            lq = np.array(image.convert("RGB"))
            auto_cast = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
                self.loop.args.precision
            ]
            with torch.autocast(self.loop.args.device, auto_cast):
                samples = self.loop.pipeline.run(
                    lq[None],
                    steps,
                    strength,  # controlnet scale: how hard the cleaner anchors sampling
                    True, 512, 256,  # cleaner: tiled, tile size, tile stride
                    True, 256,  # vae encoder: tiled, tile size (no stride)
                    True, 256,  # vae decoder: tiled, tile size (no stride)
                    True, 512, 256,  # cldm: tiled, tile size, tile stride
                    pos_prompt or DEFAULT_POS_PROMPT,
                    neg_prompt or DEFAULT_NEG_PROMPT,
                    cfg_scale,
                    start_point_type,
                    sampler,
                    0,  # noise_aug
                    False,  # rescale_cfg
                    0.0,  # s_churn
                    0.0,  # s_tmin
                    300.0,  # s_tmax
                    1.0,  # s_noise
                    1.0,  # eta
                    1,  # order
                )
            self.last_used = time.monotonic()
            return Image.fromarray(samples[0])


MODEL: Model | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:  # quiet by default
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            payload: dict[str, str] = {"state": MODEL.state if MODEL else "unloaded"}
            if MODEL and MODEL.error:
                payload["error"] = MODEL.error
            self._send(200, json.dumps(payload).encode(), "application/json")
        else:
            self._send(404, b'{"detail": "not found"}', "application/json")

    def do_POST(self) -> None:
        if self.path != "/enhance" or MODEL is None:
            self._send(404, b'{"detail": "not found"}', "application/json")
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(length))
            image = Image.open(io.BytesIO(base64.b64decode(req["png"]))).convert("RGB")
            result = MODEL.refine(
                image,
                steps=int(req.get("steps", 15)),
                cfg_scale=float(req.get("cfg_scale", 4.0)),
                start_point_type=req.get("start_point_type", "cond"),
                sampler=req.get("sampler", "spaced"),
                seed=req.get("seed"),
                pos_prompt=req.get("pos_prompt"),
                neg_prompt=req.get("neg_prompt"),
                strength=float(req.get("strength", 1.0)),
            )
            out = io.BytesIO()
            result.save(out, format="PNG")
            self._send(200, out.getvalue(), "image/png")
        except Exception as exc:  # surface the failure to the caller
            import traceback

            traceback.print_exc()
            self._send(500, json.dumps({"detail": str(exc)}).encode(), "application/json")


def main() -> None:
    global MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("CSAI_DIFFBIR_WORKER_PORT", 8299)),
    )
    parser.add_argument(
        "--idle-unload",
        type=float,
        default=float(os.environ.get("CSAI_DIFFBIR_IDLE_UNLOAD", 180)),
        help="seconds without a request after which VRAM is released (0: never)",
    )
    args = parser.parse_args()

    repo = repo_dir()
    if not (repo / "diffbir").is_dir():
        sys.exit(f"[worker] no DiffBIR repo at {repo}")
    # This script lives inside the csai package directory; its own
    # ``diffbir.py`` would shadow the repo's diffbir package (which has no
    # __init__.py and only imports as a namespace package), so drop the
    # script dir from the path before inserting the repo.
    script_dir = str(Path(__file__).resolve().parent)
    sys.path = [p for p in sys.path if p not in ("", script_dir)]
    sys.path.insert(0, str(repo))
    os.chdir(repo)  # configs/ and weights/ are resolved relative to the repo

    MODEL = Model(args.idle_unload)
    # Load right away (in the background) so the first request is fast and
    # the VRAM claim is visible in nvidia-smi from the moment the worker
    # starts; idle_unload gives it back afterwards.
    threading.Thread(target=MODEL.preload, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[worker] listening on 127.0.0.1:{args.port}", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
