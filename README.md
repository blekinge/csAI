# csAI

csAI is a local, CSI-inspired web app that recreates the impossible image
enhancement from television: drop in a low-resolution frame — traffic-camera
footage, a blurry crop, a downscaled screenshot — and a local diffusion model
repaints the missing detail at 4× size. Everything runs on your machine.

> **Important:** generative enhancement can make an image larger, sharper and
> far more legible, but it *fabricates* detail that was never captured. The
> CSI trick works exactly this way on TV — the readable plate is a guess
> presented as fact. Treat every result here as a plausible estimate, never
> as evidence.

## Features

- Local processing: images stay on your computer.
- Drag-and-drop browser interface with an interactive before/after slider.
- 2×, 3×, and 4× output scales.
- **Imagination** select: **Faithful** — the diffusion pass refines what's
  already there — vs **Free** — the diffusion prior repaints texture it
  invents (the CSI effect).
- **Scene hint** text box: tells the diffusion prior what is actually in the
  frame. Auto-filled from the image by an in-project CLIP zero-shot tagger
  when left empty (see [Scene hints](#scene-hints)).
- An **Intensity** slider (0–100): scales the pre-sharpen, the number of
  diffusion steps and — in Free — how far the model's anchor to the cleaner's
  image is loosened. UI default 100 with Free: the combination that resolved
  foliage in testing.
- PNG download for every result.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- An internet connection for the first model download.
- For the generative refinement pass, the external DiffBIR install
  (provisioned in one command, see
  [DiffBIR refinement](#diffbir-refinement)).

## Setup

Install the Python dependencies:

```bash
uv sync
```

On a machine with an NVIDIA GPU you want the `gpu` extra instead —
`uv sync --extra gpu` — and `--extra gpu` on the server run below; the
[GPU acceleration](#gpu-acceleration) section lists the full sequence.

Download and verify the in-project models (checksum-verified, stored under
`models/`, not committed):

```bash
uv run python scripts/download_model.py
```

That fetches two sets:

- `models/realesr-general-x4v3.onnx` — the Real-ESRGAN 4× pre-pass.
- `models/clip-vit-base-patch32/` — the CLIP scene-hint tagger
  (int8 ONNX encoders + tokenizer, ~154 MB).

Then provision the external DiffBIR install (clone, venv, patches, weights —
all outside this repo):

```bash
uv run python scripts/setup_diffbir.py
```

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

One path, start to finish:

1. The browser sends the image to the local FastAPI server.
2. The input is pre-sharpened (scaled by **Intensity**, backed off for dark
   sources — see below).
3. ONNX Runtime runs the Real-ESRGAN general x4v3 model (CUDA when available,
   CPU fallback).
4. The 4× result is resized for 2× or 3× output when requested.
5. The external DiffBIR worker repaints the missing detail: the scene hint
   becomes its positive prompt, **Imagination** and **Intensity** map onto
   its sampling knobs.
6. The result comes back as a PNG, with the sizes, elapsed time and the
   scene hint actually used in response headers.

### Scene hints

The DiffBIR worker's default positive prompt is plate-oriented ("crisp
legible characters…"), so on a landscape frame the diffusion prior has
nothing to steer toward and foliage stays a blur. The scene hint replaces
that default with what is actually in the frame.

It is generated in-project by a CLIP (ViT-B/32) zero-shot tagger
(`src/csai/scene_hint.py`): a fixed vocabulary of 41 traffic-scene tags,
scored against the uploaded image through the same onnxruntime the
Real-ESRGAN pre-pass already uses — no external server, no second venv. The
text embeddings of the vocabulary are computed once when the model first
loads; per image only the vision encoder runs (~10 ms warm, on CPU on
purpose — the GPU is busy with the diffusion pass). Tags clearing a
similarity floor become a comma-joined hint (≤ 8 tags, ≤ 200 chars) that the
UI shows in the hint box before the slow pass commits — still editable, still
clearable.

The pipeline also generates a hint at enhance time when the request arrives
with an empty box, and reports the hint used in the `X-Scene-Hint` response
header. When the model files are missing, inference fails, or nothing clears
the floor, there is simply no hint and the worker's default prompt stands.
Measured on the traffic-camera fixtures:

- ama-tornado (blurry countryside road, funnel cloud):
  *"tornado, storm cloud, gravel road, highway, clouds, rain, dirt road, paved road"*
- manhole-theft (enforcement camera, car and street):
  *"parking lot, car, license plate, pedestrian, truck, daytime, bus, sidewalk"*

### Intensity

The slider (0–100) scales three things along the path:

- the pre-sharpen percent before the ONNX pass,
- the number of diffusion steps (`10 + intensity × 0.15`),
- in **Free**: the cfg scale rises and the ControlNet anchor on the
  cleaner's image loosens (strength 1.0 → 0.6 across the range) — the
  cleaner still fixes the layout, but high-frequency texture (leaves,
  gravel, cloud) becomes the diffusion prior's to invent rather than the
  blur's to sharpen. **Faithful** keeps the anchor at full strength; that is
  what "faithful" means.

Because every generative pass *synthesises* plausible texture rather than
measuring what is there, high intensity amplifies invention as much as
legibility. The API exposes it as `intensity` on `/api/enhance` (0–100) and
echoes it back in the `X-Intensity` response header.

Dark, low-luminance sources (night/IR traffic footage) get a scaled-down
pre-sharpen: the sharpen percent is multiplied by a factor derived from the
input's mean luminance (1.0 for well-lit images, ramping down to 0.45 for
very dim ones). Without this guard, pre-sharpening a dark frame crushes it
into a high-contrast cutout and feeds the diffusion model noise to invent
detail on — the car survives but its wheels and windows do not.

### DiffBIR refinement

DiffBIR (XPixelGroup, Apache-2.0; SD2.1-based, with officially tiled
sampling) runs as a persistent worker outside this repo: the clone, its venv
and ~6.4 GB of weights live under `~/.local/share/csai/diffbir` (override
with `CSAI_DIFFBIR`). `scripts/setup_diffbir.py` provisions all of it in one
idempotent run — a clone checked out at the DiffBIR v2.1.0 release (the
recorded SHA, so a moved tag cannot change what you get), a uv venv
(Python 3.12), the slim torch stack the worker imports, two small patches
for modern torch, and checksum-verified weights. Re-runs are self-healing:
a checkout that drifted from the pin is fetched and moved back in place,
and the verify step labels DiffBIR's expected import notices (its optional
llava/ram captioner deps are absent by design) so they don't read like
failures.

The server spawns the worker (`src/csai/diffbir_worker.py`) under DiffBIR's
own venv on the first enhancement request; it preloads the model in the
background, answers on 127.0.0.1 (`CSAI_DIFFBIR_WORKER_PORT`, default 8299),
and releases VRAM after `CSAI_DIFFBIR_IDLE_UNLOAD` seconds of no requests
(default 180), so anything else sharing the GPU gets the whole card back
while the app is idle. A worker stuck in an error state from an earlier
server run retries its load on demand instead of dead-ending; an incomplete
setup answers 503 naming what is missing and quoting the setup command.

Measured on this machine (16 GB RTX 5060 Ti, shared with the local model
server): ~49 s for the first plate crop including the model load, ~21–42 s
warm, VRAM peak ~15.2 of 16.3 GiB with everything resident.

### GPU acceleration

The [Setup](#setup) steps with `--extra gpu` on the dependency sync and the
server run:

```bash
uv sync --extra gpu
uv run python scripts/download_model.py
uv run python scripts/setup_diffbir.py
uv run --extra gpu csai
```

Pass `--extra gpu` to `uv run` as well, not only to `uv sync`: `uv sync` is
exact, so a later plain `uv sync` (after a pull, say) uninstalls the nvidia
wheels, while `uv run --extra gpu …` reinstalls them on demand — every
command above is self-healing whatever state the venv is in. The two script
steps don't need the extra themselves; a plain `uv run` leaves an installed
extra in place.

That pulls `onnxruntime-gpu` plus the CUDA 13 runtime and cuDNN 9 the GPU
build of ONNX Runtime (1.32 generation) links against — `nvidia-cuda-runtime`,
`nvidia-cublas`, `nvidia-curand` and `nvidia-cudnn-cu13`, all ordinary PyPI
wheels. Their `.so` files land under `site-packages/nvidia/…/lib`, which the
dynamic loader never searches, so `src/csai/cuda_libs.py` preloads them into
the process (`RTLD_GLOBAL`) before ONNX Runtime is imported: every SONAME is
already in the global namespace when the CUDA provider is dlopened. No
`LD_LIBRARY_PATH`, no system CUDA toolkit, no borrowing another application's
libraries, nothing to copy. The wheels occupy ~1.6 GB inside the venv.
The server then prefers `CUDAExecutionProvider`
whenever ONNX Runtime can create a session on it (falling back to CPU when
the GPU is busy or unavailable), exactly as before.

A system-wide CUDA 13 install still works: if the wheels are absent, put the
directories holding `libcudart`, `libcublas`, `libcublasLt`, `libcurand` and
cuDNN 9 on `LD_LIBRARY_PATH` before starting the server and the loader finds
them on its own.

## Model and license

- Real-ESRGAN weights and architecture: BSD-3-Clause, copyright Xintao Wang and contributors.
  ONNX export used here: `CoderViking/realesr-general-x4v3-onnx`.
- CLIP: MIT, copyright OpenAI. ONNX export used here:
  `Xenova/clip-vit-base-patch32`, pinned to an immutable revision in
  `scripts/download_model.py`.
- DiffBIR: Apache-2.0, copyright XPixelGroup contributors (external install).
- Project license: Apache-2.0, see `LICENSE`.

## Fixtures

`scripts/make_fixtures.py` builds the validation fixtures under
`tests/fixtures/online/`: traffic-camera footage frames from
Wikimedia Commons — highway/street CCTV views and enforcement-camera stills,
including a video whose middle frame is extracted with ffmpeg — plus a few
external direct-URL sources (a personal-blog winter-traffic still, a
CC BY-SA Flickr freeway photo) kept as degradation controls. Each fixture
directory carries its own `source.json` (title, URL, license, artist), so
attribution travels with the image. Three public-domain Commons frames with
no people and no readable
plates (`footage-ardot-tornado`, `footage-birmingham-tornado`,
`footage-ama-tornado`) are committed — attribution included — so the
project is accessible out of the box. Every other fixture (CCTV with
identifiable people, unknown- or copyleft-licensed imagery) is local test
material only and must never be redistributed; external licenses are
recorded verbatim, including the unknown ones. Downloads are cached and
inbound only. Each fixture directory holds `original.jpg` (full resolution)
and `small.jpg` (long edge downscaled, JPEG-compressed — what gets uploaded,
so an enhanced result can be compared against the original).

Traffic-camera fixtures must be camera frames, not photos of cameras.

## From restoration to reconstruction: a short history

The project began as a faithful upscaler and ended up where the CSI gag
actually lives. The honest verdict on the early approach: a restoration model
like Real-ESRGAN *restores*, it does not fabricate — it can only invent
generic texture, so results read as over-sharpened AI mush rather than a
confident guess. The CSI trick is the opposite: the readable plate is pure
fiction, a generation problem, not a restoration problem. No amount of
post-chain tuning on a GAN gets there.

Generative super-resolution was ruled out early on VRAM grounds (the machine
already ran a local LLM inference server). That premise changed when the
model server could be capped to leave room for DiffBIR — and the trick
became real: the same input, fabricated content, on demand. What the
repository delivers is aggressive, honest CSI-style enhancement: it
amplifies invention as much as legibility — great for curiosity, wrong for
evidence.

## Project layout

```text
src/csai/server.py          FastAPI server, ONNX pre-pass, pipeline
src/csai/diffbir.py         Client/lifecycle for the external DiffBIR worker
src/csai/diffbir_worker.py  Persistent DiffBIR worker (runs under its venv)
src/csai/scene_hint.py      CLIP zero-shot scene-hint tagger (in-project ONNX)
src/csai/cuda_libs.py       CUDA-runtime preload (GPU extra needs no LD_LIBRARY_PATH)
static/                     Browser interface (index.html, roundtrip.html)
scripts/download_model.py   Model downloader with checksum verification
scripts/setup_diffbir.py    One-command provisioner for the external DiffBIR install
scripts/make_fixtures.py    Traffic-camera fixture generator (Wikimedia + external)
models/                     Downloaded model files (ignored by git)
tests/                      Pytest suite (hermetic; no model files or worker needed)
```

## Current state (handoff — 2026-12-17)

> A point-in-time snapshot for resuming work. A new session should read this
> section and the rest of this README.

### Repo & tests

- `main` is ahead of `origin/main`
  (`git@github.com:blekinge/csAI.git`) and has **never been pushed** — push
  only when explicitly asked.
- **39 tests pass** in ~2 s: `uv run --extra gpu pytest tests/ -q`. The suite
  is hermetic: `tests/test_server.py` covers the API, `generative_params`
  and the scene-hint wiring (worker stubbed); `tests/test_diffbir.py` covers
  the worker client lifecycle, the idle-unload regression and the recovery
  paths; `tests/test_scene_hint.py` covers the tagger's pure logic
  (no model files needed).

### The generative arc, newest first

- **DiffBIR setup self-heals on drift**: `setup_diffbir.py` used to warn
  and continue when it met a checkout that was not at the pin; it now
  fetches and moves such a checkout back to the recorded SHA in place
  (both patched files are identical at the pin and at the old main tip,
  so applied patches carry across), refuses unusable directory states
  with clear guidance instead of warning around them, and labels the
  verify step's expected llava/ram import notices — the slim stack
  omits those captioner deps by design — so they no longer read like
  failures.
- **DiffBIR pinned to the v2.1.0 release**: `setup_diffbir.py` checks out
  the recorded SHA of the `v2.1.0` tag — the release the DiffBIR_v2.1
  weights belong to — instead of a bare `main` tip, so a moved or deleted
  tag cannot change what a fresh install gets. The six commits between the
  tag and the previous pin are README/training/tooling only; both patched
  files are byte-identical at the two revisions.
- **Self-contained GPU install**: the `gpu` extra pulls the CUDA 13 runtime
  and cuDNN 9 from PyPI (`nvidia-cuda-runtime`, `nvidia-cublas`,
  `nvidia-curand`, `nvidia-cudnn-cu13`) and `src/csai/cuda_libs.py`
  preloads them into the process before ONNX Runtime is imported, so a
  clean install runs with plain `uv run --extra gpu csai` — no
  `LD_LIBRARY_PATH`, no borrowing another application's CUDA libraries.
- **Generative-only refactor**:
  - Development leftovers removed: `benchmark.py`, `diffbir_fixtures.py`,
    `diffbir_run.py`, `diffbir_stage1.py`, `find_text_images.py` (and the
    `benchmarks/` output tree). Findings live in `git log` and this README.
  - The app is now one path: sharpen → Real-ESRGAN 4× ONNX → DiffBIR
    refine. The Balanced/Text modes, the GAN feedback passes and the OCR
    readout (`ocr` extra, `X-OCR-Text`, `read_text`) are gone; the UI
    defaults to Free at intensity 100 (the ama-tornado winner).
  - Scene hints moved in-project: `src/csai/scene_hint.py` is a CLIP
    ViT-B/32 zero-shot tagger over int8 ONNX encoders in `models/`
    (checksum-pinned in `download_model.py`), replacing the external
    basalt/VLM integration. `CSAI_VLM_URL`/`CSAI_VLM_MODEL` are obsolete;
    `/health` reports the tagger under the `hint` key.
- `96626ce` **Worker recovery and actionable 503s**: an orphaned worker
  stuck in `error` retries its load on demand instead of dead-ending; the
  503 names what is missing (repo / venv / weights) and prints the fix.
  `available()` gained the weights check. Five new tests.
- `03ce505` **`scripts/setup_diffbir.py`**: one-command provisioner for the
  external DiffBIR install (pinned clone, uv venv, slim torch stack, both
  patches, checksum-verified weights). Validated against the known-good
  install and a from-scratch provision.
- `61c51bc` **Scene hint** box (replaces the worker's plate-oriented default
  prompt) and an **intensity-loosened ControlNet anchor** in Free mode
  (1.0 → 0.6). Wired worker → client → server → UI.
- `f444b83` fix: a generative request after the worker idle-unloaded hung
  for the full 300 s load timeout and then 503'd, because `"unloaded"` was
  not treated as servable. `_wait_ready` now accepts it; three regression
  tests.
- `adc27a8` default port 8000 → **8300** (OpenCode probes :8000 for a local
  vLLM and spammed poll errors).
- Earlier foundation: `6e935ec` DiffBIR mode + persistent worker, `2ad2189`
  post-mortem, `628da5b` LD_LIBRARY_PATH docs. Full history in `git log`.

### Runbook (this machine: 16 GB RTX 5060 Ti, local model server + DiffBIR side by side)

1. **Local model server** (basalt, :8181) from
   `~/Downloads/basalt-v0.8.0-linux-x64` with `basalt-config-capped.json`
   (`expert-cache: 1600` ≈ 6.5 GiB) so ~8 GiB is left for DiffBIR. Unrelated
   to csAI's features — it only shares the GPU. The original
   `basalt-config.json` is never touched, and the user starts it.
2. **csai server** (:8300):

   ```bash
   uv run --extra gpu csai
   ```

   The `gpu` extra is self-contained — CUDA 13 runtime and cuDNN 9 come from
   PyPI and are preloaded in-process (`src/csai/cuda_libs.py`), so there is
   no `LD_LIBRARY_PATH` to set any more.

3. **DiffBIR worker** (:8299) is spawned automatically on the first
   enhancement request and idle-unloads after `CSAI_DIFFBIR_IDLE_UNLOAD`
   seconds (default 180). Clone/venv/weights live in
   `~/.local/share/csai/diffbir` (override with `CSAI_DIFFBIR`); on a fresh
   machine `uv run python scripts/setup_diffbir.py` provisions them in one
   run. An incomplete setup makes every enhancement answer 503, naming what
   is missing and quoting that command; a worker left in an error state by
   an earlier server run is retried automatically instead of needing a
   manual kill.

VRAM peaks ~15.2 of 16.3 GiB with both resident. Measured end-to-end: ~49 s
cold (model load included), ~21–42 s warm.

### Pending

- **User validation of the ama-tornado frame** (blurry foliage). The
  fixtures are in place (`tests/fixtures/online/footage-ama-tornado/`,
  committed: `original.jpg` 651×548, `small.jpg` 160×135 — what was
  uploaded) and the CLIP tagger now auto-fills the hint (*"tornado, storm
  cloud, gravel road, highway, …"*), so the manual hint step is gone. A
  prior montage showed Free + hint + loosened anchor resolves
  conifer/treeline texture while the layout stays anchored — but the **sign
  text is fabricated** (plausible, not real).

### Gotchas

- **Do not edit `~/.config/opencode/opencode.json`** — its vLLM discovery
  plugin stays enabled; csai sits on port 8300 to stay out of its way.
- **Gitignored, keep out of the repo:** `tests/fixtures/camera/`, all but
  the three committed PD frames under `tests/fixtures/online/`, `models/`,
  personal photos. Preserve the Apache LICENSE.
- **The worker's default positive prompt is plate-oriented**; on nature or
  landscape frames a Scene hint is needed, or the diffusion prior has
  nothing to paint and foliage stays a blur. Hints are auto-generated from
  the image by the in-project CLIP tagger; the default prompt only applies
  when the tagger has no model files or no match, and the hint box is empty.
- Generative enhancement fabricates text by design (the CSI gag) — results
  are plausible estimates, never evidence.
