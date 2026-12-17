"""Download the AI models csAI runs in-project.

Two sets, both stored under ``models/`` (gitignored) and verified by
checksum:

* Real-ESRGAN general x4v3 — the 4x pre-pass of the generative pipeline.
* CLIP ViT-B/32 (quantized ONNX encoders + tokenizer) — the in-project
  scene-hint tagger (``src/csai/scene_hint.py``). The Hugging Face repo
  is pinned to an immutable revision, so the URLs below can never change
  under us.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

# Pinned revision of Xenova/clip-vit-base-patch32 (immutable resolve URLs).
CLIP_REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
CLIP_BASE = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{CLIP_REVISION}"
CLIP_DIR = MODELS_DIR / "clip-vit-base-patch32"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    sha256: str
    output: Path


MODELS = [
    ModelSpec(
        name="Real-ESRGAN general x4v3",
        url="https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx?download=true",
        sha256="1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112",
        output=MODELS_DIR / "realesr-general-x4v3.onnx",
    ),
    ModelSpec(
        name="CLIP vision encoder (int8)",
        url=f"{CLIP_BASE}/onnx/vision_model_quantized.onnx",
        sha256="583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
        output=CLIP_DIR / "vision_model_quantized.onnx",
    ),
    ModelSpec(
        name="CLIP text encoder (int8)",
        url=f"{CLIP_BASE}/onnx/text_model_quantized.onnx",
        sha256="73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
        output=CLIP_DIR / "text_model_quantized.onnx",
    ),
    ModelSpec(
        name="CLIP tokenizer",
        url=f"{CLIP_BASE}/tokenizer.json",
        sha256="f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
        output=CLIP_DIR / "tokenizer.json",
    ),
]


def download(spec: ModelSpec, force: bool = False) -> None:
    output = spec.output
    if output.exists() and not force:
        print(f"{spec.name}: already present at {output}")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".download")
    print(f"{spec.name}: downloading to {output}")
    urllib.request.urlretrieve(spec.url, temporary)

    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    if digest != spec.sha256:
        temporary.unlink(missing_ok=True)
        raise SystemExit(
            f"{spec.name}: checksum mismatch. Expected {spec.sha256}, got {digest}."
        )

    temporary.replace(output)
    print(f"{spec.name}: downloaded and verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the csAI models.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override the output path of the Real-ESRGAN model only.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Download again even if a model already exists."
    )
    args = parser.parse_args()

    for spec in MODELS:
        if args.output is not None and spec.name.startswith("Real-ESRGAN"):
            spec = ModelSpec(spec.name, spec.url, spec.sha256, args.output)
        download(spec, args.force)


if __name__ == "__main__":
    main()
