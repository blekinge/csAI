"""Stage 2 of the DiffBIR experiment: run the external DiffBIR repo.

DiffBIR (XPixelGroup, Apache-2.0) lives outside the repo with its own venv
and weights — default ``~/.local/share/csai/diffbir`` (override with
``--diffbir-dir`` or ``CSAI_DIFFBIR``). This script shells out to its
``inference.py`` with the flags csAI needs: captioner off (nothing is
captioned, prompts are fixed), tiled cleaner/VAE/CldM so an 8 GiB budget
holds, and it samples nvidia-smi while the run is in flight so the VRAM
peak next to a capped basalt is visible.

Usage:
    ~/.local/share/csai/diffbir/.venv/bin/python scripts/diffbir_run.py \
        [--input benchmarks/results/diffbir/plate] \
        [--output benchmarks/results/diffbir/plate/diffbir] \
        [--task denoise] [--upscale 1] [--steps 15] [--cfg-scale 7.0]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK = PROJECT_ROOT / "benchmarks" / "results" / "diffbir"
DEFAULT_POS_PROMPT = (
    "sharp realistic photograph, crisp legible characters, clean painted "
    "sign, fine detail, natural lighting"
)
DEFAULT_NEG_PROMPT = (
    "painting, illustration, cartoon, 3D render, blurry, low quality, "
    "jpeg artifacts, deformed, watermark, signature"
)


def diffbir_dir(flag: str) -> Path:
    value = flag or os.environ.get("CSAI_DIFFBIR", "")
    return Path(value).expanduser() if value else Path.home() / ".local/share/csai/diffbir"


def vram_now() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def sample_vram(stop: threading.Event, samples: list[float]) -> None:
    while not stop.is_set():
        value = vram_now()
        if value is not None:
            samples.append(value)
        stop.wait(0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diffbir-dir", type=str, default="")
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_WORK / "plate",
        help="folder of images, or a single image file",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--task", default="denoise", choices=["sr", "denoise"])
    parser.add_argument("--upscale", type=int, default=1)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--cfg-scale", type=float, default=7.0)
    parser.add_argument(
        "--sampler", default="edm_dpm++_3m_sde",
        help="DiffBIR sampler name; 'spaced'/'ddim' are the stable ODE ones",
    )
    parser.add_argument(
        "--start-point-type", default="noise", choices=["noise", "cond"],
        help="'cond' starts from the cleaner's image instead of noise; "
        "much more stable on degenerate inputs",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pos-prompt", default=DEFAULT_POS_PROMPT)
    parser.add_argument("--neg-prompt", default=DEFAULT_NEG_PROMPT)
    parser.add_argument("--no-vram-monitor", action="store_true")
    args = parser.parse_args()

    repo = diffbir_dir(args.diffbir_dir)
    python = repo / ".venv/bin/python"
    if not python.exists():
        sys.exit(f"no DiffBIR venv at {python}")
    args.input = args.input.resolve()
    if args.output:
        out_dir = args.output.resolve()
    else:
        out_dir = (args.input.parent if args.input.is_file() else args.input) / "diffbir"
    out_dir.mkdir(parents=True, exist_ok=True)

    input_dir = args.input
    if args.input.is_file():
        input_dir = out_dir / "_input"
        input_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.input, input_dir / args.input.name)

    cmd = [
        str(python), "-u", "inference.py",
        "--task", args.task,
        "--upscale", str(args.upscale),
        "--version", "v2.1",
        "--captioner", "none",
        "--pos_prompt", args.pos_prompt,
        "--neg_prompt", args.neg_prompt,
        "--cfg_scale", str(args.cfg_scale),
        "--sampler", args.sampler,
        "--start_point_type", args.start_point_type,
        "--steps", str(args.steps),
        "--seed", str(args.seed),
        "--cleaner_tiled", "--vae_encoder_tiled",
        "--vae_decoder_tiled", "--cldm_tiled",
        "--input", str(input_dir),
        "--output", str(out_dir),
        "--device", "cuda",
        "--precision", "fp16",
    ]

    baseline = vram_now()
    samples: list[float] = [baseline] if baseline is not None else []
    stop = threading.Event()
    monitor = None
    if not args.no_vram_monitor:
        monitor = threading.Thread(target=sample_vram, args=(stop, samples), daemon=True)
        monitor.start()

    print("run:", " ".join(cmd))
    started = time.time()
    proc = subprocess.run(cmd, cwd=repo)
    elapsed = time.time() - started
    stop.set()
    if monitor:
        monitor.join(timeout=2)

    if baseline is None:
        baseline = samples[0] if samples else float("nan")
    peak = max(samples) if samples else float("nan")
    print(f"exit {proc.returncode} in {elapsed:.1f}s; vram peak {peak:.0f} MiB "
          f"(baseline {baseline:.0f}, delta {peak - baseline:.0f})")
    if proc.returncode == 0:
        for path in sorted(out_dir.iterdir()):
            print("out:", path)


if __name__ == "__main__":
    main()
