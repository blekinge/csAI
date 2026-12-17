"""Stage 1 of the DiffBIR experiment: Real-ESRGAN pre-upscale of a plate crop.

csAI's own ONNX model, run on CPU by default (a plate crop is tiny; keeping
the GPU free for basalt and DiffBIR matters more than these few seconds).
Reuses the server's preprocess/postprocess so the numbers match the app.

Usage:
    uv run --extra gpu python scripts/diffbir_stage1.py \
        [--src benchmarks/results/diffbir/plate/degraded.jpg] \
        [--dst benchmarks/results/diffbir/plate/pre4x.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from csai.server import MODEL_PATH, postprocess, preprocess

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = PROJECT_ROOT / "benchmarks/results/diffbir/plate/degraded.jpg"
DEFAULT_DST = PROJECT_ROOT / "benchmarks/results/diffbir/plate/pre4x.png"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    parser.add_argument(
        "--gpu", action="store_true", help="use the CUDA provider instead of CPU"
    )
    args = parser.parse_args()

    image = Image.open(args.src).convert("RGB")
    tensor = preprocess(image)

    candidates = (
        ("CUDAExecutionProvider", "CPUExecutionProvider")
        if args.gpu
        else ("CPUExecutionProvider",)
    )
    providers = [p for p in candidates if p in ort.get_available_providers()]
    session = ort.InferenceSession(str(MODEL_PATH), providers=providers)
    out = session.run(None, {session.get_inputs()[0].name: tensor})[0]

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    result = postprocess(out)
    result.save(args.dst)
    print(f"stage1: {args.src} {image.size} -> {args.dst} {result.size}")


if __name__ == "__main__":
    main()
