# csAI

csAI is a local, CSI-inspired web app for enlarging low-resolution images with a real AI super-resolution model. It is designed for photographs, screenshots, faces, and text-heavy scenes, while being explicit about the limits of AI enhancement.

> **Important:** AI upscaling can make an image larger and improve perceived sharpness, but it cannot recover information that was never captured. Treat enhanced images as plausible estimates, not forensic evidence.

## Features

- Local processing: images stay on your computer.
- Drag-and-drop browser interface.
- 2×, 3×, and 4× output scales.
- Three enhancement modes: **Balanced** (faithful upscaling), **Text / plates (CSI)** — a sharpened, contrast-boosted pass that leans into the model's tendency to invent crisp glyph detail, for license plates and small text — and **Generative (DiffBIR)**, an optional diffusion refinement pass with an **Imagination** select (Faithful: refines what's there; Free: lets the model guess), a **Scene hint** text box that tells the diffusion prior what is actually in the frame (auto-filled from the image by the local vision model when left empty), and an opt-in OCR readout.
- An **Intensity** slider (0–100): higher settings pre-sharpen harder, run extra generative feedback passes through the GAN, and push the post-processing further. At 60+ the model re-interprets its own output; at 90+ the guesswork doubles.
- Interactive before/after comparison slider.
- Real-ESRGAN general-purpose super-resolution through ONNX Runtime.
- PNG download for every result.
- Optional OCR text readout of the enhanced image (install the `ocr` extra): always on in text mode, opt-in for generative mode.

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

Then open <http://127.0.0.1:8300>.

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

### Intensity

Both modes scale with the intensity slider (0–100, UI default 75):

- **0–59** — gentle: the model runs once on the (lightly sharpened, in text
  mode) input; post-processing stays close to the original.
- **60–89** — the GAN self-feedback loop kicks in: the model's own output is
  downscaled and fed back through it for one extra pass, letting it
  re-synthesise detail before the final upscale.
- **90–100** — two feedback passes plus the strongest sharpen/contrast chain.

Because Real-ESRGAN is a GAN, every pass *synthesises* plausible texture rather
than measuring what is there. High intensity therefore amplifies invention as
much as legibility — great for the CSI effect, worse for accuracy. The API
exposes it as `intensity` on `/api/enhance` (0–100) and echoes it back in the
`X-Intensity` response header.

Dark, low-luminance sources (night/IR traffic footage) get a scaled-down
post-processing chain: the contrast/sharpen coefficients are multiplied by a
factor derived from the input's mean luminance (1.0 for well-lit images,
ramping down to 0.45 for very dim ones). Without this guard, running the full
chain at a dark frame crushes it into a high-contrast cutout and feeds the GAN
noise to invent detail on — the car survives but its wheels and windows do
not.

### GPU acceleration

Install the optional extra and the server will prefer `CUDAExecutionProvider`
whenever ONNX Runtime can create a session on it (falling back to CPU when the
GPU is busy or unavailable):

```bash
uv sync --extra gpu
```

The GPU build of ONNX Runtime 1.32 expects the CUDA 13 runtime libraries
(`libcudart`, `libcublas`, `libcublasLt`, `libcurand`) and cuDNN 9 to be
findable. They are not always installed system-wide; on a machine that has
them elsewhere (for example bundled with another CUDA 13 application), put
those directories on the library path before starting the server:

```bash
export LD_LIBRARY_PATH="$HOME/.local/share/strata/components/engine/0.1.83-linux-x86_64-cuda-cuda13:$HOME/.local/share/csai/cuda-libs"
uv run --extra gpu csai
```

The first directory is the CUDA 13 runtime bundled with the local model
server's engine (`libcudart`, `libcublas`, `libcublasLt`; the version in the
name tracks the engine, so glob `*-cuda-cuda13` if it moves). The second is
a local stash holding cuDNN 9 and `libcurand`. Verified working: with both
on the path, ONNX Runtime reports `CUDAExecutionProvider` as active.

The extra can be combined with the OCR extra; the GPU runtime survives the
CPU `onnxruntime` that RapidOCR pulls in.

To also get an OCR readout of what the enhancement resolved, install the
optional extra:

```bash
uv sync --extra ocr
```

When `rapidocr-onnxruntime` is available, text mode returns the recognized
lines in an `X-OCR-Text` response header, shown as a readout under the image.
Generative mode reads out too when the **Read text out (OCR)** box is ticked
(`readout=true` on the API). Without the extra everything still works; the
readout is simply skipped.

## Model and license

- Real-ESRGAN weights and architecture: BSD-3-Clause, copyright Xintao Wang and contributors.
- ONNX export used here: `CoderViking/realesr-general-x4v3-onnx`.
- Project license: Apache-2.0, see `LICENSE`.

## Benchmarking

A small benchmark compares the model's 4× reconstruction against
full-resolution traffic-camera footage frames:

```bash
uv run python scripts/make_fixtures.py   # build fixtures (Wikimedia traffic-camera footage)
uv run python scripts/benchmark.py       # measure how closely the output matches the original
```

Fixture sources under `tests/fixtures/`:

- `online/` — traffic-camera footage frames downloaded from Wikimedia Commons
  (highway/street CCTV views, including a video whose middle frame is
  extracted with ffmpeg) with per-image attribution in `online/sources.json`.
  Downloads are cached and inbound only.

For every fixture it reports PSNR, SSIM and gradient correlation against the
original scaled to the enhanced size for both enhancement modes, plus a plain
Lanczos upscale as a baseline, and writes three-panel comparison images to
`benchmarks/results/<source>/`.

Note: the fixtures plus results directories are gitignored.

To find text-heavy candidates among a large photo library, `scripts/find_text_images.py`
runs RapidOCR over every JPEG in parallel and records the results as JSONL —
entirely on-device, with no network access:

```bash
uv sync --extra ocr
uv run python scripts/find_text_images.py --workers 8   # writes benchmarks/text_scan.jsonl
```

## Post-mortem: why this never became the CSI gag

The original goal was to replicate the TV CSI trick — a blurry traffic-camera
frame "enhanced" until a license plate is suddenly readable — and the honest
verdict is that this codebase cannot deliver it. The gap is architectural, not
something further tuning would fix:

- **Real-ESRGAN restores; it does not fabricate.** It enlarges and sharpens
  what is actually in the pixels, and can only invent texture in the most
  generic sense. The GAN self-feedback loop adds punch and fabricated detail,
  but it fabricates *texture*, not *content* — so results read as
  over-sharpened AI mush rather than a confident guess.
- **The CSI trick is the opposite.** The deblurring sells the illusion; the
  actual reveal — the readable plate — is pure fiction. Replicating the gag
  faithfully requires a model that *guesses content*: it reads a blurry crop,
  decides what it says, and presents that decision as fact. That is a
  generation problem, not a restoration problem, and no amount of post-chain
  tuning on Real-ESRGAN gets there.
- **Generative super-resolution was ruled out early.** Diffusion-based
  restorers need GPU headroom that a machine already running a local LLM
  inference server does not have, so a generative pass at enhancement time was
  never on the table.

### If the gag is ever revisited

The honest implementations are a new direction, not a fix to this pipeline:

1. **VLM guessing:** a vision-language model reads the blurry plate and renders
   its best guess as a clean plate card. A local VLM already sees images, so
   nothing leaves the machine.
2. **Off-peak generation:** run a generative restoration pass when the GPU is
   free, accepting the latency.

What this repository delivers instead is aggressive, honest CSI-style
enhancement: it amplifies invention as much as legibility — great for
curiosity, wrong for evidence.

## Postscript: trying DiffBIR next to basalt

The post-mortem ruled generative super-resolution out on VRAM grounds. That
premise changed: the local model server (basalt) can be capped with a sibling
config (`basalt-config-capped.json`, kept outside this repo, `expert-cache:
1600` ≈ 6.5 GiB), leaving room for DiffBIR (XPixelGroup, Apache-2.0) —
SD2.1-based, with officially tiled sampling for 8 GiB cards — to share the
GPU instead of being switched to and from.

Everything DiffBIR-specific lives outside the repo: the clone, its venv and
~6.3 GB of weights under `~/.local/share/csai/diffbir` (override with
`CSAI_DIFFBIR`). `scripts/setup_diffbir.py` provisions all of it in one
idempotent run — a clone pinned to the commit the patches apply to, a uv
venv (Python 3.12), the slim torch stack the worker imports (no
llava/gradio/training extras, since the captioner is off), the two small
patches for modern torch (`weights_only=False` on checkpoint loads, and one
`torch.Tuple` annotation replaced by `tuple`), and checksum-verified
weights:

```bash
uv run python scripts/setup_diffbir.py
```

The experiment harness is three scripts:

```sh
uv run python scripts/diffbir_fixtures.py        # synthetic plates, drawn not photos
uv run --extra gpu python scripts/diffbir_stage1.py   # Real-ESRGAN 4x pre-upscale
python3 scripts/diffbir_run.py --input .../plate/pre4x.png --task denoise
```

Measured on the 16 GB RTX 5060 Ti with basalt capped: DiffBIR peaks ~8.3 GiB
on top of basalt's ~7 GiB (15.3 of 16.3 GiB), ~45 s per plate crop including
model load.

The faithful/CSI switch fell out of the flags:

- `--start_point_type cond` with low cfg: the cleaner's image seeds sampling;
  characters survive intact and edges get crisper — a faithful refiner.
- `--start_point_type noise` with higher cfg: the diffusion prior takes over
  unconditioned areas; around a plate crop it invents document pages. The
  gag, made real: same input, fabricated content.

### In the app

The same switch is a UI mode: **Generative (DiffBIR)** with an **Imagination**
select — **Faithful — refines what's there** vs **Free — lets it guess** — a
**Scene hint** text box, and a **Read text out (OCR)** checkbox (text mode's
readout, folded in here as an option since a generative pass may resolve a
plate worth reading). Switching to the mode presets **Free at intensity 100**
— the combination that resolved the ama-tornado foliage in testing — so the
only choices left are the image and the hint; the settings you had for
balanced/text are remembered and restored when you leave, and the intensity
hint text adapts to the mode.

The scene hint matters more than it looks: the worker's default positive
prompt is plate-oriented ("crisp legible characters…"), so on a landscape
frame the CLIP prior has nothing to steer toward and foliage stays a blur.
Telling it "trees and foliage, countryside road" gives the prior something
to paint. It no longer has to be typed by hand: with an empty hint box the
app asks the local vision model — the same basalt server the LLM runs on,
OpenAI-compatible, ~1 s per frame — to describe the image in 15 words or
fewer and fills the box with the result before the slow pass commits, still
editable. The server also generates one as a fallback when a generative
request arrives with an empty hint, and reports the hint actually used in
the `X-Scene-Hint` response header. Point it elsewhere with `CSAI_VLM_URL`
(default `http://127.0.0.1:8181/v1`) and `CSAI_VLM_MODEL` (default: the
server's first model); with no VLM reachable the hint stays empty and the
worker's default prompt applies. Measured on the fixtures: the ama-tornado
frame yields *"highway, grassy shoulder, dense green trees, overcast sky"*
(next to the hand-tuned winner), and a plate crop comes back with the plate
number read out. In Free mode the **Intensity** slider also loosens the
ControlNet anchor on the cleaner's image (control scale 1.0 → 0.6 across
the range):
the cleaner still fixes the layout, but high-frequency texture — leaves,
gravel, cloud — is the diffusion prior's to invent rather than the blur's
to sharpen. Faithful mode keeps the anchor at full strength; that is what
"faithful" means.

The server spawns a persistent worker
(`src/csai/diffbir_worker.py`) under DiffBIR's own venv on the first
generative request; it preloads the model in the background (so the VRAM
claim shows up in nvidia-smi immediately), answers on 127.0.0.1, and
releases VRAM after `CSAI_DIFFBIR_IDLE_UNLOAD` seconds of no requests
(default 180, so a capped basalt gets the whole card back while the app is
not asking for generative passes). Without a DiffBIR setup on the machine
the mode reports 503 and everything else is untouched.

Measured through the app on the same machine: ~49 s for the first plate
crop including the model load, ~38 s warm, peak ~15.2 of 16.3 GiB next to
the capped basalt. The faithful style keeps "YZ 78 901" intact and crisp;
the CSI style keeps the characters and fabricates document text around
them — the post-mortem's gag, now a dropdown.

## Project layout

```text
src/csai/server.py          FastAPI server and ONNX inference
src/csai/diffbir.py         Client/lifecycle for the external DiffBIR worker
src/csai/diffbir_worker.py  Persistent DiffBIR worker (runs under its venv)
src/csai/scene_hint.py      VLM scene-hint generation via the local model server
static/                     Browser interface
scripts/download_model.py   Model downloader with checksum verification
scripts/setup_diffbir.py    One-command provisioner for the external DiffBIR install
scripts/make_fixtures.py    Benchmark fixture generator (camera + Wikimedia text images)
scripts/find_text_images.py Local parallel OCR scanner for finding text-heavy photos
scripts/benchmark.py        Regeneration-quality benchmark
scripts/diffbir_fixtures.py Synthetic plate fixtures for the DiffBIR experiment
scripts/diffbir_stage1.py   Real-ESRGAN pre-upscale feeding the DiffBIR pass
scripts/diffbir_run.py      Harness for the external DiffBIR repo (VRAM peak too)
models/                     Downloaded model files (ignored by git)
```

## Current state (handoff — 2026-12-17)

> A point-in-time snapshot for resuming work. A new session should read this
> section and the rest of this README; the **DiffBIR postscript** and its
> **In the app** subsection above explain the generative mode in detail.

### Repo & tests

- `main` is ahead of `origin/main`
  (`git@github.com:blekinge/csAI.git`) and has **never been pushed** — push
  only when explicitly asked.
- **43 tests pass** in ~2.5 s: `uv run --extra gpu --extra ocr pytest tests/ -q`.
  `tests/test_server.py` covers the API, `generative_params` and the
  scene-hint wiring; `tests/test_diffbir.py` covers the worker client
  lifecycle, the idle-unload regression and the recovery paths;
  `tests/test_scene_hint.py` covers the VLM client (canned responses, no
  server needed).

### The generative arc, newest first

- **Worker recovery and actionable 503s**: an orphaned worker
  stuck in `error` (left over from an earlier server run) is no longer a
  dead end — the client sends the request anyway and the worker retries the
  load on demand, so a transient failure (VRAM contention at spawn time)
  self-heals and a persistent one surfaces as the worker's own error
  instead of "kill the stale process by hand". The 503 for a missing setup
  now names what is missing (repo / venv / weights) and prints the fix:
  `uv run python scripts/setup_diffbir.py`. `available()` gained the weights
  check, so a `--no-weights` install reports the clean 503 instead of a
  torch load failure deep in the worker. Five new tests.
- `03ce505` **`scripts/setup_diffbir.py`**: one-command provisioner for
  the external DiffBIR install — pinned clone (5c2d6c1), uv venv (3.12),
  slim torch stack (2.11.0+cu128), both patches, checksum-verified weights.
  Idempotent; `--diffbir-dir` / `--no-weights` supported. Validated both
  against the known-good install and a from-scratch provision (the latter
  caught a missing `pandas`: `diffbir/inference/__init__.py` imports every
  loop eagerly). Weight download path exercised end-to-end on the 86 MB
  cleaner; URLs come from the repo's own `pretrained_models.py`.
- `03ce505` **Auto scene hints**: `src/csai/scene_hint.py` asks the
  local VLM (basalt :8181, OpenAI-compatible) for a ≤15-word description
  when the Scene hint box is empty. The UI pre-fills the box on mode
  switch / file drop; the server falls back at enhance time and reports the
  hint used in `X-Scene-Hint`. `/health` gained a `vlm` key. Override with
  `CSAI_VLM_URL` / `CSAI_VLM_MODEL`; no VLM → default prompt, as before.
- `0ad2c77` switching to Generative presets **Free + intensity 100** (the
  ama-tornado winner); balanced/text settings are remembered and restored on
  leaving; the intensity hint text adapts per mode.
- `61c51bc` **Scene hint** box (replaces the worker's plate-oriented default
  prompt) and an **intensity-loosened ControlNet anchor** in Free mode
  (1.0 → 0.6). Wired worker → client → server → UI.
- `f444b83` fix: a generative request after the worker idle-unloaded hung for
  the full 300 s load timeout and then 503'd, because `"unloaded"` was not
  treated as servable. `_wait_ready` now accepts it; three regression tests.
- `c6a4049` UI: Style renamed to **Imagination** (Faithful / Free — lets it
  guess); the OCR readout folded into generative mode as a checkbox.
- `adc27a8` default port 8000 → **8300** (OpenCode probes :8000 for a local
  vLLM and spammed poll errors).
- Earlier foundation: `6e935ec` DiffBIR mode + persistent worker, `b56786b`
  experiment harness, `2ad2189` post-mortem, `628da5b` LD_LIBRARY_PATH docs.
  Full history in `git log`.

### Runbook (this machine: 16 GB RTX 5060 Ti, basalt + DiffBIR side by side)

1. **basalt** (local model server, :8181) from
   `~/Downloads/basalt-v0.8.0-linux-x64` with `basalt-config-capped.json`
   (`expert-cache: 1600` ≈ 6.5 GiB) so ~8 GiB is left for DiffBIR. The
   original `basalt-config.json` is never touched, and the user starts basalt.
2. **csai server** (:8300):

   ```bash
   export LD_LIBRARY_PATH="$HOME/.local/share/strata/components/engine/0.1.83-linux-x86_64-cuda-cuda13:$HOME/.local/share/csai/cuda-libs"
   uv run --extra gpu --extra ocr csai
   ```

3. **DiffBIR worker** (:8299) is spawned automatically on the first generative
   request and idle-unloads after `CSAI_DIFFBIR_IDLE_UNLOAD` seconds (default
   180). Clone/venv/weights live in `~/.local/share/csai/diffbir` (override
   with `CSAI_DIFFBIR`); on a fresh machine `uv run python
   scripts/setup_diffbir.py` provisions them in one run. An incomplete setup
   makes generative mode answer 503, naming what is missing and quoting that
   command; a worker left in an error state by an earlier server run is
   retried automatically instead of needing a manual kill.

VRAM peaks ~15.2 of 16.3 GiB with both resident. Measured end-to-end: ~49 s
cold (model load included), ~21–42 s warm.

### Pending

- **Validate generative mode on the ama-tornado frame** (blurry foliage).
  The scene-hint + loosened-anchor knobs are implemented but not yet
  exercised by the user; auto scene hints (above) remove the manual hint
  step from this test. Fixture `tests/fixtures/online/footage-ama-tornado/`
  (gitignored): `original.jpg` 651×548, `small.jpg` 160×135 (what was
  uploaded), `csai-enhanced-4x.png` (an earlier 4× result). A hint that
  worked in testing: *"trees and foliage, conifers, countryside road,
  stormy sky."* A prior montage showed Free + hint + loosened anchor
  resolves conifer/treeline texture while the layout stays anchored — but
  the **sign text is fabricated** (plausible, not real). For reading
  plates, Text/faithful mode remains the right tool.

### Gotchas

- **Do not edit `~/.config/opencode/opencode.json`** — its vLLM discovery
  plugin stays enabled; csai sits on port 8300 to stay out of its way.
- **Gitignored, keep out of the repo:** `tests/fixtures/online/`,
  `benchmarks/results/`, personal camera photos. Preserve the Apache LICENSE.
- **The worker's default positive prompt is plate-oriented**; on nature or
  landscape frames a Scene hint is needed, or the CLIP prior has nothing to
  paint and foliage stays a blur. Hints are auto-generated from the image
  by the local VLM (`CSAI_VLM_URL`/`CSAI_VLM_MODEL`); the default prompt
  only applies when no VLM is reachable and the hint box is empty.
- **Traffic-camera fixtures must be camera frames, not photos of cameras.**
- Generative mode fabricates text by design (the CSI gag) — results are
  plausible estimates, never evidence.