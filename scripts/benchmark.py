"""Measure how closely the AI model regenerates the full-resolution original.

For every fixture in tests/fixtures/camera and tests/fixtures/online the small
copy is enhanced 4x with the Real-ESRGAN model, once per enhancement mode.
The enhanced result is compared against the original (resized to the enhanced
output size) using PSNR, SSIM and gradient correlation. A plain Lanczos
upscale of the small image is computed as a baseline, so the AI improvement
is visible.

Results are written to benchmarks/results/results.json together with a
three-panel comparison image per fixture and mode (lanczos | AI | reference),
stored under benchmarks/results/<source>/.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from csai.server import enhance_text, get_session, postprocess, preprocess, sharpen_input

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = PROJECT_ROOT / "tests" / "fixtures"
FIXTURE_SOURCES = ("camera", "online")
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"

MODES = ("balanced", "text")
MAX_PANEL_HEIGHT = 480


def to_gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float64)


def psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    mse = float(np.mean((reference - candidate) ** 2))
    if mse == 0:
        return math.inf
    return 10.0 * math.log10(255.0**2 / mse)


def _gaussian_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    offset = np.arange(size) - size // 2
    line = np.exp(-(offset**2) / (2.0 * sigma**2))
    return np.outer(line, line)


def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad = kernel.shape[0] // 2
    padded = np.pad(image, pad, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel.shape[0], kernel.shape[1]))
    return np.einsum("ijkl,kl->ij", windows, kernel)


def ssim(reference: Image.Image, candidate: Image.Image) -> float:
    """Standard 11x11 Gaussian-window SSIM on grayscale images."""
    a = to_gray(reference)
    b = to_gray(candidate)
    kernel = _gaussian_kernel()
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = _convolve(a, kernel)
    mu_b = _convolve(b, kernel)
    mu_aa = _convolve(a * a, kernel)
    mu_bb = _convolve(b * b, kernel)
    mu_ab = _convolve(a * b, kernel)

    var_aa = mu_aa - mu_a * mu_a
    var_bb = mu_bb - mu_b * mu_b
    cov_ab = mu_ab - mu_a * mu_b

    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (var_aa + var_bb + c2)
    return float(np.mean(numerator / denominator))


def gradient_correlation(reference: Image.Image, candidate: Image.Image) -> float:
    """Correlation of Sobel-style gradient vectors; rewards sharp edges."""
    a = to_gray(reference)
    b = to_gray(candidate)
    ax, ay = np.gradient(a)
    bx, by = np.gradient(b)
    dot = float(np.sum(ax * bx + ay * by))
    norm = math.sqrt(float(np.sum(ax * ax + ay * ay)) * float(np.sum(bx * bx + by * by)))
    return dot / norm if norm else 0.0


def enhance_image(small: Image.Image, mode: str) -> Image.Image:
    session = get_session()
    model_input = sharpen_input(small) if mode == "text" else small
    tensor = session.run(None, {"input": preprocess(model_input)})[0]
    enhanced = postprocess(tensor)
    if mode == "text":
        enhanced = enhance_text(enhanced)
    return enhanced


def save_comparison(small: Image.Image, ai: Image.Image, reference: Image.Image, path: Path) -> None:
    panels = []
    for image in (
        small.resize(ai.size, Image.Resampling.LANCZOS),
        ai,
        reference,
    ):
        panel = image.copy()
        panel.thumbnail((int(MAX_PANEL_HEIGHT * image.width / image.height), MAX_PANEL_HEIGHT), Image.Resampling.LANCZOS)
        panels.append(panel)

    gap = 8
    width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    height = max(panel.height for panel in panels)
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0))
        x += panel.width + gap
    sheet.save(path, format="PNG", optimize=True)


def main() -> None:
    sources = [name for name in FIXTURE_SOURCES if (FIXTURE_ROOT / name).exists()]
    if not sources:
        raise SystemExit(
            f"No fixtures found in {FIXTURE_ROOT}. Run scripts/make_fixtures.py first."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    entries = []

    for source in sources:
        out_dir = RESULTS_DIR / source
        out_dir.mkdir(parents=True, exist_ok=True)

        for fixture_dir in sorted((FIXTURE_ROOT / source).iterdir()):
            if not (fixture_dir / "small.jpg").exists():
                continue

            with Image.open(fixture_dir / "original.jpg") as src:
                original = ImageOps.exif_transpose(src).convert("RGB")
            with Image.open(fixture_dir / "small.jpg") as src:
                small = src.convert("RGB")

            entry = {
                "name": fixture_dir.name,
                "source": source,
                "original_size": list(original.size),
                "small_size": list(small.size),
                "modes": {},
            }

            lanczos = small.resize((small.width * 4, small.height * 4), Image.Resampling.LANCZOS)

            for mode in MODES:
                started = time.perf_counter()
                enhanced = enhance_image(small, mode)
                elapsed_ms = round((time.perf_counter() - started) * 1000)

                reference = original.resize(enhanced.size, Image.Resampling.LANCZOS)
                ref_array = np.asarray(reference, dtype=np.float64)
                ai_array = np.asarray(enhanced, dtype=np.float64)
                lanczos_array = np.asarray(lanczos, dtype=np.float64)

                entry["modes"][mode] = {
                    "enhanced_size": list(enhanced.size),
                    "processing_ms": elapsed_ms,
                    "ai": {
                        "psnr_db": round(psnr(ref_array, ai_array), 2),
                        "ssim": round(ssim(reference, enhanced), 4),
                        "gradient_correlation": round(gradient_correlation(reference, enhanced), 4),
                    },
                    "lanczos_baseline": {
                        "psnr_db": round(psnr(ref_array, lanczos_array), 2),
                        "ssim": round(ssim(reference, lanczos), 4),
                        "gradient_correlation": round(gradient_correlation(reference, lanczos), 4),
                    },
                }

                save_comparison(small, enhanced, reference, out_dir / f"{fixture_dir.name}_{mode}_compare.png")
                metrics = entry["modes"][mode]["ai"]
                print(
                    f"{source}/{fixture_dir.name} [{mode}]: {enhanced.size} in {elapsed_ms} ms | "
                    f"psnr={metrics['psnr_db']} dB ssim={metrics['ssim']} grad={metrics['gradient_correlation']}"
                )

            entries.append(entry)

    payload = {"fixtures": entries}
    (RESULTS_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Results written to {RESULTS_DIR / 'results.json'}")


if __name__ == "__main__":
    main()