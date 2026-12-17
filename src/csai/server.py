"""Local web server for csAI's generative image enhancer.

One path: sharpen the input, run the Real-ESRGAN 4x ONNX pre-pass, then let
the external DiffBIR worker repaint the missing detail. The scene hint that
steers DiffBIR's CLIP prior is filled in from the image itself (in-project
CLIP zero-shot tagging) when the request arrives without one.
"""

from __future__ import annotations

import argparse
import io
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Annotated

from . import cuda_libs

# Preload before onnxruntime is imported: the CUDA provider's dependencies
# are resolved when its library is dlopened, and preloading puts the SONAMEs
# in the global namespace so no library path is ever searched (cuda_libs).
cuda_libs.preload()

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFilter, ImageOps

from . import scene_hint
from .diffbir import DiffBirClient, DiffBirUnavailable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = PROJECT_ROOT / "static"
MODEL_PATH = PROJECT_ROOT / "models" / "realesr-general-x4v3.onnx"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_INPUT_PIXELS = 12_000_000

app = FastAPI(title="csAI", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_session: ort.InferenceSession | None = None
_session_lock = threading.Lock()
DIFFBIR = DiffBirClient()


def get_session() -> ort.InferenceSession:
    global _session
    if _session is not None:
        return _session

    with _session_lock:
        if _session is None:
            if not MODEL_PATH.exists():
                raise HTTPException(
                    status_code=503,
                    detail="The AI model is not downloaded yet. Run: uv run python scripts/download_model.py",
                )
            # Prefer CUDA when the runtime can actually create a session on it
            # (the GPU may be busy with another model); fall back to CPU.
            candidates = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
            last_error: Exception | None = None
            for provider in candidates or ["CPUExecutionProvider"]:
                try:
                    _session = ort.InferenceSession(str(MODEL_PATH), providers=[provider])
                    break
                except Exception as exc:  # noqa: BLE001 - try the next provider
                    last_error = exc
            if _session is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"Could not start the AI model on any provider: {last_error}",
                )
    return _session


def preprocess(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None, ...]


def postprocess(tensor: np.ndarray) -> Image.Image:
    rgb = np.clip(tensor[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def dark_source_factor(image: Image.Image) -> float:
    """How much enhancement punch a source image can safely absorb.

    Dark, low-luminance sources (night/IR traffic footage) have little
    headroom: running the full contrast/sharpen chain at them crushes the
    scene into a high-contrast cutout and feeds the diffusion model noise
    it invents detail on top of. Well-lit sources score 1.0 and behave
    exactly as before; the factor ramps down for dimmer ones.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    mean = float(gray.mean())
    # Mean luminance of 95+ counts as well-lit; 70 or below gets the floor.
    return float(np.clip((mean - 70.0) / 25.0, 0.45, 1.0))


def sharpen_input(image: Image.Image, intensity: int = 50) -> Image.Image:
    """Give the model crisper edges to work with before upscaling.

    The percent scales with intensity; the default of 50 matches the
    original gentle 120% pre-sharpen. Dark sources get a scaled-down
    percent so pre-sharpening does not amplify their noise first.
    """
    percent = int((80 + 0.8 * intensity) * dark_source_factor(image))
    return image.filter(ImageFilter.UnsharpMask(radius=1, percent=percent, threshold=2))


def run_model(session: ort.InferenceSession, image: Image.Image) -> Image.Image:
    """Run one Real-ESRGAN pass and return the 4x image."""
    tensor = session.run(None, {"input": preprocess(image)})[0]
    return postprocess(tensor)


def generative_params(intensity: int, style: str, hint: str = "") -> dict[str, object]:
    """Map the intensity slider onto DiffBIR's sampling knobs.

    faithful stays on the conditioned start point with a low cfg so the
    cleaner's image seeds sampling and the anchor stays at full strength;
    csi starts from noise with a higher cfg, and loosens the controlnet
    anchor as intensity climbs — the diffusion prior repaints texture
    (foliage, gravel, cloud) instead of sharpening the cleaner's blur.
    A scene hint, when given, replaces the worker's default positive
    prompt so the CLIP prior steers toward what is actually in the frame.
    """
    params: dict[str, object] = {}
    if hint.strip():
        params["pos_prompt"] = hint.strip()
    if style == "csi":
        params.update(
            start_point_type="noise",
            sampler="edm_dpm++_3m_sde",
            cfg_scale=6.0 + intensity * 3 / 100,
            strength=1.0 - intensity * 0.004,
        )
    else:
        params.update(
            start_point_type="cond",
            sampler="spaced",
            cfg_scale=3.5 + intensity * 1.5 / 100,
            strength=1.0,
        )
    return params


def _enhance_pipeline(
    image: Image.Image,
    *,
    scale: int,
    intensity: int,
    style: str,
    hint: str,
) -> tuple[bytes, int, tuple[int, int], str]:
    """The blocking enhancement pipeline: ONNX inference, the DiffBIR pass
    and PNG encoding. Runs in a worker thread so the event loop stays
    responsive while a refinement is in flight.

    Returns the PNG bytes, elapsed ms, output size and the scene hint
    actually used (auto-generated from the image when the request arrived
    without one).
    """
    session = get_session()
    started = time.perf_counter()

    if not hint.strip():
        # An empty hint box means the CLIP prior would get the worker's
        # plate-oriented default; ask the scene tagger what is really in
        # the frame instead. No tagger (or no match) -> keep the default.
        hint = scene_hint.generate(image) or ""

    model_input = sharpen_input(image, intensity)
    try:
        enhanced = run_model(session, model_input)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI enhancement failed: {exc}") from exc

    if scale != 4:
        target_size = (enhanced.width * scale // 4, enhanced.height * scale // 4)
        enhanced = enhanced.resize(target_size, Image.Resampling.LANCZOS)

    params = generative_params(intensity, style, hint)
    try:
        enhanced = DIFFBIR.enhance(
            enhanced,
            steps=10 + int(intensity * 0.15),
            seed=42,
            **params,
        )
    except DiffBirUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    output = io.BytesIO()
    enhanced.save(output, format="PNG", optimize=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    return output.getvalue(), elapsed_ms, (enhanced.width, enhanced.height), hint


def _decode_upload(content: bytes) -> tuple[Image.Image, tuple[int, int]]:
    """Validate an uploaded image payload and return (image, (width, height))."""
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Please upload an image smaller than 20 MB.")

    try:
        with Image.open(io.BytesIO(content)) as source:
            source.load()
            width, height = source.size
            if width * height > MAX_INPUT_PIXELS:
                raise HTTPException(status_code=413, detail="The image is too large. Please use an image smaller than 12 megapixels.")
            image = ImageOps.exif_transpose(source)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read the image: {exc}") from exc
    return image, (width, height)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/roundtrip")
def roundtrip() -> FileResponse:
    """The alternative round-trip fidelity page (downscale → regenerate →
    wipe against the untouched original)."""
    return FileResponse(STATIC_DIR / "roundtrip.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": "ready" if MODEL_PATH.exists() else "missing",
        "diffbir": DIFFBIR.state(),
        "hint": scene_hint.state(),
    }


@app.post("/api/scene-hint")
async def scene_hint_endpoint(file: Annotated[UploadFile, File()]) -> dict[str, str | None]:
    """Generate a scene hint for the uploaded image via CLIP zero-shot tagging.

    Returns {"hint": null} when the model files are missing or nothing in
    the frame clears the similarity floor; the caller (the UI) then leaves
    the Scene hint box empty and the enhancement falls back to the
    worker's default prompt.
    """
    content = await file.read()
    image, _ = _decode_upload(content)
    hint = await run_in_threadpool(scene_hint.generate, image)
    return {"hint": hint}


@app.post("/api/enhance")
async def enhance(
    file: Annotated[UploadFile, File()],
    scale: Annotated[int, Query(ge=2, le=4)] = 4,
    intensity: Annotated[int, Query(ge=0, le=100)] = 75,
    style: Annotated[str, Query(pattern="^(faithful|csi)$")] = "faithful",
    hint: Annotated[str, Query(max_length=200)] = "",
) -> Response:
    if scale not in (2, 3, 4):
        raise HTTPException(status_code=400, detail="Scale must be 2, 3, or 4.")

    content = await file.read()
    image, (width, height) = _decode_upload(content)

    png, elapsed_ms, (out_width, out_height), used_hint = await run_in_threadpool(
        _enhance_pipeline,
        image,
        scale=scale,
        intensity=intensity,
        style=style,
        hint=hint,
    )

    headers = {
        "Content-Disposition": f'attachment; filename="csai-enhanced-{scale}x.png"',
        "X-Processing-Time-Ms": str(elapsed_ms),
        "X-Input-Size": f"{width}x{height}",
        "X-Output-Size": f"{out_width}x{out_height}",
        "X-Style": style,
        "X-Intensity": str(intensity),
    }
    if used_hint:
        headers["X-Scene-Hint"] = urllib.parse.quote(used_hint)
    return Response(content=png, media_type="image/png", headers=headers)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the csAI local web server.")
    parser.add_argument("--host", default="127.0.0.1")
    # Not 8000: OpenCode probes that port for a local vLLM and logs the 404s.
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run("csai.server:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
