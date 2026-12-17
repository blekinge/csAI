"""Download the Real-ESRGAN general-purpose ONNX model used by csAI."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

MODEL_URL = "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx?download=true"
EXPECTED_SHA256 = "1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "realesr-general-x4v3.onnx"


def download(output: Path, force: bool = False) -> None:
    if output.exists() and not force:
        print(f"Model already exists: {output}")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".onnx.download")
    print(f"Downloading Real-ESRGAN general x4v3 to {output}")
    urllib.request.urlretrieve(MODEL_URL, temporary)

    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"Model checksum mismatch. Expected {EXPECTED_SHA256}, got {digest}.")

    temporary.replace(output)
    print("Model downloaded and verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the csAI super-resolution model.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Download again even if the model already exists.")
    args = parser.parse_args()
    download(args.output, args.force)


if __name__ == "__main__":
    main()