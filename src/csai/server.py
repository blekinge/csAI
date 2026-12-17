"""Local web server for the CSI-inspired image upscaler."""

from __future__ import annotations

import argparse
import io
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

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
_session_lock = __import__("threading").Lock()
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
    scene into a high-contrast cutout and feeds the GAN noise it invents
    detail on top of. Well-lit sources score 1.0 and behave exactly as
    before; the factor ramps down for dimmer ones.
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


def gan_feedback_passes(intensity: int) -> int:
    """How many extra generative passes a high intensity earns.

    Real-ESRGAN is a GAN: every pass *synthesises* plausible detail rather
    than measuring what is really there. Feeding the model's own output back
    in (downscaled to the input size) lets it re-interpret and re-invent that
    detail — the generative "guessing" the CSI mode leans on.
    """
    if intensity >= 90:
        return 2
    if intensity >= 60:
        return 1
    return 0


def run_model_with_feedback(
    session: ort.InferenceSession, image: Image.Image, extra_passes: int
) -> Image.Image:
    """Upscale with optional GAN self-feedback passes before the final pass."""
    current = image
    for _ in range(extra_passes):
        current = run_model(session, current).resize(image.size, Image.Resampling.LANCZOS)
    return run_model(session, current)


def enhance_text(image: Image.Image, intensity: int = 50) -> Image.Image:
    """CSI-style text/plate boost.

    Leans into the super-resolution model's habit of inventing plausible
    detail: sharpening plus local-contrast enhancement makes edges read as
    crisp glyphs. The result can look very legible while still being a guess.
    Every coefficient scales with intensity (0-100); the default of 50
    matches the original gentle settings. Dark sources additionally scale
    the whole chain down (see :func:`dark_source_factor`) so dim footage is
    not crushed into a cutout at the same intensity.
    """
    t = intensity / 100.0
    f = dark_source_factor(image)

    # Local contrast: push pixels away from a blurred version of themselves.
    original = np.asarray(image, dtype=np.float32)
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=4)), dtype=np.float32)
    contrast = np.clip(original + (0.4 + 0.8 * t) * f * (original - blurred), 0, 255).astype(np.uint8)
    enhanced = Image.fromarray(contrast)

    # Two sharpening passes with a global contrast lift.
    enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=2, percent=int((80 + 1.6 * intensity) * f), threshold=1))
    enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=1, percent=int((60 + 1.2 * intensity) * f), threshold=1))
    return ImageEnhance.Contrast(enhanced).enhance(1.0 + 0.16 * t * f)


def enhance_balanced(image: Image.Image, intensity: int = 50) -> Image.Image:
    """Mild extra punch for balanced mode; neutral at or below intensity 50."""
    if intensity <= 50:
        return image
    percent = int(1.2 * (intensity - 50))
    return image.filter(ImageFilter.UnsharpMask(radius=1, percent=percent, threshold=1))


_ocr_engine: object | None = None
_ocr_lock = threading.Lock()


def get_ocr_engine() -> object | None:
    """Return a RapidOCR engine when the optional `ocr` extra is installed."""
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine or None

    with _ocr_lock:
        if _ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR

                _ocr_engine = RapidOCR()
            except ImportError:
                _ocr_engine = False
    return _ocr_engine or None


def read_text(image: Image.Image) -> list[str]:
    engine = get_ocr_engine()
    if engine is None:
        return []

    rgb = np.asarray(image.convert("RGB"))
    result, _ = engine(rgb[:, :, ::-1])
    if not result:
        return []
    return [str(item[1]) for item in result]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": "ready" if MODEL_PATH.exists() else "missing",
        "diffbir": DIFFBIR.state(),
        "vlm": scene_hint.state(),
    }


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


def wants_readout(mode: str, readout: bool) -> bool:
    """Text mode always reads the result; generative reads when opted in."""
    return mode == "text" or (mode == "generative" and readout)


def _enhance_pipeline(
    image: Image.Image,
    *,
    scale: int,
    mode: str,
    intensity: int,
    style: str,
    hint: str,
    readout: bool,
) -> tuple[bytes, int, tuple[int, int], list[str], str]:
    """The blocking enhancement pipeline: ONNX inference, the DiffBIR pass
    (when generative), OCR readout and PNG encoding. Runs in a worker thread
    so the event loop stays responsive while a refinement is in flight.

    Returns the PNG bytes, elapsed ms, output size, OCR lines and — for
    generative mode — the scene hint actually used (auto-generated from the
    image when the request arrived without one).
    """
    session = get_session()
    started = time.perf_counter()

    if mode == "generative" and not hint.strip():
        # An empty hint box means the CLIP prior would get the worker's
        # plate-oriented default; ask the local VLM what is really in the
        # frame instead. No VLM (or no description) -> keep the default.
        hint = scene_hint.generate(image) or ""

    model_input = sharpen_input(image, intensity) if mode in ("text", "generative") else image
    try:
        if mode == "generative":
            # The DiffBIR pass below is the generative step; feeding the GAN's
            # own output back in as well would just double the invention.
            enhanced = run_model(session, model_input)
        else:
            # High intensities feed the GAN's own output back in for extra
            # generative passes before the final upscale.
            enhanced = run_model_with_feedback(session, model_input, gan_feedback_passes(intensity))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI enhancement failed: {exc}") from exc

    if scale != 4:
        target_size = (enhanced.width * scale // 4, enhanced.height * scale // 4)
        enhanced = enhanced.resize(target_size, Image.Resampling.LANCZOS)

    if mode == "text":
        enhanced = enhance_text(enhanced, intensity)
    elif mode == "generative":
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
    else:
        enhanced = enhance_balanced(enhanced, intensity)

    text_readout = read_text(enhanced) if wants_readout(mode, readout) else []
    output = io.BytesIO()
    enhanced.save(output, format="PNG", optimize=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    used_hint = hint if mode == "generative" else ""
    return output.getvalue(), elapsed_ms, (enhanced.width, enhanced.height), text_readout, used_hint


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


@app.post("/api/scene-hint")
async def scene_hint_endpoint(file: Annotated[UploadFile, File()]) -> dict[str, str | None]:
    """Generate a scene hint for the uploaded image via the local VLM.

    Returns {"hint": null} when no vision server is reachable; the caller
    (the UI) then leaves the Scene hint box empty and the enhancement falls
    back to the worker's default prompt.
    """
    content = await file.read()
    image, _ = _decode_upload(content)
    hint = await run_in_threadpool(scene_hint.generate, image)
    return {"hint": hint}


@app.post("/api/enhance")
async def enhance(
    file: Annotated[UploadFile, File()],
    scale: Annotated[int, Query(ge=2, le=4)] = 4,
    mode: Annotated[str, Query(pattern="^(balanced|text|generative)$")] = "balanced",
    intensity: Annotated[int, Query(ge=0, le=100)] = 75,
    style: Annotated[str, Query(pattern="^(faithful|csi)$")] = "faithful",
    hint: Annotated[str, Query(max_length=200)] = "",
    readout: Annotated[bool, Query()] = False,
) -> Response:
    if scale not in (2, 3, 4):
        raise HTTPException(status_code=400, detail="Scale must be 2, 3, or 4.")

    content = await file.read()
    image, (width, height) = _decode_upload(content)

    png, elapsed_ms, (out_width, out_height), ocr_lines, used_hint = await run_in_threadpool(
        _enhance_pipeline,
        image,
        scale=scale,
        mode=mode,
        intensity=intensity,
        style=style,
        hint=hint,
        readout=readout,
    )

    headers = {
        "Content-Disposition": f'attachment; filename="csai-enhanced-{scale}x.png"',
        "X-Processing-Time-Ms": str(elapsed_ms),
        "X-Input-Size": f"{width}x{height}",
        "X-Output-Size": f"{out_width}x{out_height}",
        "X-Mode": mode,
        "X-Style": style if mode == "generative" else "",
        "X-Intensity": str(intensity),
    }
    if ocr_lines:
        headers["X-OCR-Text"] = urllib.parse.quote(" | ".join(ocr_lines))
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