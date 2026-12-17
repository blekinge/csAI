# csAI

csAI is a local, CSI-inspired web app for enlarging low-resolution images with a real AI super-resolution model. It is designed for photographs, screenshots, faces, and text-heavy scenes, while being explicit about the limits of AI enhancement.

> **Important:** AI upscaling can make an image larger and improve perceived sharpness, but it cannot recover information that was never captured. Treat enhanced images as plausible estimates, not forensic evidence.

## Features

- Local processing: images stay on your computer.
- Drag-and-drop browser interface.
- 2×, 3×, and 4× output scales.
- Two enhancement modes: **Balanced** (faithful upscaling) and **Text / plates (CSI)** — a sharpened, contrast-boosted pass that leans into the model's tendency to invent crisp glyph detail, for license plates and small text.
- Interactive before/after comparison slider.
- Real-ESRGAN general-purpose super-resolution through ONNX Runtime.
- PNG download for every result.
- Optional OCR text readout of the enhanced image (install the `ocr` extra).

## Requirements

- [uv](https://docs.astral.sh/uv/)
- An internet connection for the first model download.

## Setup

Install the Python dependencies:

```bash
uv sync
```

Download and verify the AI model:

```bash
uv run python scripts/download_model.py
```

The model is stored in `models/realesr-general-x4v3.onnx` and is not committed to the repository.

## Run

```bash
uv run csai
```

Then open <http://127.0.0.1:8000>.

To use a different port:

```bash
uv run csai --port 8080
```

## How it works

1. The browser sends the selected image to the local FastAPI server.
2. The server converts the image to an RGB float tensor.
3. ONNX Runtime runs the Real-ESRGAN general x4v3 model.
4. The result is converted back to an image, resized for 2× or 3× output when requested, and returned as a PNG.

The default model is a lightweight general-purpose model. It is a good starting point for photos and screenshots, but it can invent plausible texture where the source image contains no recoverable detail.

### Text / plates (CSI) mode

Text mode deliberately trades accuracy for legibility. It pre-sharpens the
input before the model runs, then applies local contrast enhancement and two
unsharp-mask passes to the output, pushing edges toward reading as crisp
glyphs. This is the "magical CSI enhancement": plates and lettering often look
far more readable than the source supports, and individual characters can be
plausible guesses rather than the truth. Use it for curiosity and triage, not
as evidence.

To also get an OCR readout of what the enhancement resolved, install the
optional extra:

```bash
uv sync --extra ocr
```

When `rapidocr-onnxruntime` is available, text mode returns the recognized
lines in an `X-OCR-Text` response header, shown as a readout under the image.
Without the extra everything still works; the readout is simply skipped.

## Model and license

- Real-ESRGAN weights and architecture: BSD-3-Clause, copyright Xintao Wang and contributors.
- ONNX export used here: `CoderViking/realesr-general-x4v3-onnx`.
- Project license: Apache-2.0, see `LICENSE`.

## Benchmarking

A small benchmark compares the model's 4× reconstruction against full-resolution
originals from two fixture sources:

```bash
uv run python scripts/make_fixtures.py   # build fixtures (camera photos + Wikimedia text/footage images)
uv run python scripts/benchmark.py       # measure how closely the output matches the original
```

Fixture sources under `tests/fixtures/`:

- `camera/` — selected personal photos from a camera folder, each with a small
  downscaled copy. Reviewed by a human before anything is committed.
- `online/` — text-rich images downloaded from Wikimedia Commons (license
  plates, traffic signs) and traffic-camera footage (highway/street CCTV views,
  including a video whose middle frame is extracted with ffmpeg) with
  per-image attribution in `online/sources.json`. Downloads are cached and
  inbound only.

For every fixture it reports PSNR, SSIM and gradient correlation against the
original scaled to the enhanced size for both enhancement modes, plus a plain
Lanczos upscale as a baseline, and writes three-panel comparison images to
`benchmarks/results/<source>/`.

Note: the camera fixtures come from a personal camera directory and the
fixtures plus results directories are gitignored.

To find text-heavy candidates among a large photo library, `scripts/find_text_images.py`
runs RapidOCR over every JPEG in parallel and records the results as JSONL —
entirely on-device, with no network access:

```bash
uv sync --extra ocr
uv run python scripts/find_text_images.py --workers 8   # writes benchmarks/text_scan.jsonl
```

## Project layout

```text
src/csai/server.py          FastAPI server and ONNX inference
static/                     Browser interface
scripts/download_model.py   Model downloader with checksum verification
scripts/make_fixtures.py    Benchmark fixture generator (camera + Wikimedia text images)
scripts/find_text_images.py Local parallel OCR scanner for finding text-heavy photos
scripts/benchmark.py        Regeneration-quality benchmark
models/                     Downloaded model files (ignored by git)
```