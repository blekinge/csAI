"""Local web server for the CSI-inspired image upscaler."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = PROJECT_ROOT / "static"
MODEL_PATH = PROJECT_ROOT / "models" / "realesr-general-x4v3.onnx"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_INPUT_PIXELS = 12_000_000

app = FastAPI(title="csAI", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_session: ort.InferenceSession | None = None
_session_lock = __import__("threading").Lock()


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
            providers = ort.get_available_providers()
            preferred = [provider for provider in ("CUDAExecutionProvider", "CPUExecutionProvider") if provider in providers]
            _session = ort.InferenceSession(str(MODEL_PATH), providers=preferred or ["CPUExecutionProvider"])
    return _session


def preprocess(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None, ...]


def postprocess(tensor: np.ndarray) -> Image.Image:
    rgb = np.clip(tensor[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": "ready" if MODEL_PATH.exists() else "missing",
    }


@app.post("/api/enhance")
async def enhance(
    file: Annotated[UploadFile, File()],
    scale: Annotated[int, Query(ge=2, le=4)] = 4,
) -> Response:
    if scale not in (2, 3, 4):
        raise HTTPException(status_code=400, detail="Scale must be 2, 3, or 4.")

    content = await file.read()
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

    session = get_session()
    started = time.perf_counter()
    try:
        tensor = session.run(None, {"input": preprocess(image)})[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI enhancement failed: {exc}") from exc

    if scale != 4:
        enhanced = postprocess(tensor)
        target_size = (enhanced.width * scale // 4, enhanced.height * scale // 4)
        enhanced = enhanced.resize(target_size, Image.Resampling.LANCZOS)
    else:
        enhanced = postprocess(tensor)

    output = io.BytesIO()
    enhanced.save(output, format="PNG", optimize=True)
    elapsed_ms = round((time.perf_counter() - started) * 1000)

    return Response(
        content=output.getvalue(),
        media_type="image/png",
        headers={
            "Content-Disposition": f'attachment; filename="csai-enhanced-{scale}x.png"',
            "X-Processing-Time-Ms": str(elapsed_ms),
            "X-Input-Size": f"{width}x{height}",
            "X-Output-Size": f"{enhanced.width}x{enhanced.height}",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the csAI local web server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run("csai.server:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()