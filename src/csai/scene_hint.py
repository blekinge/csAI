"""Scene-hint generation via the local vision-language model.

The DiffBIR worker's default positive prompt is plate-oriented; on a
landscape frame the CLIP prior has nothing to steer toward and foliage
stays a blur. A scene hint replaces that default with what is actually in
the frame. This module generates the hint from the uploaded image itself,
through the local model server's (basalt) OpenAI-style chat endpoint —
nothing leaves the machine. When no server is reachable, or it cannot
describe the image, the result is None and the caller falls back to the
worker's default prompt.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request

from PIL import Image

DEFAULT_BASE_URL = "http://127.0.0.1:8181/v1"
HINT_TIMEOUT_S = 30.0
MAX_HINT_CHARS = 200  # matches the /api/enhance hint limit

PROMPT_TEMPLATE = (
    "Describe this scene for an image-enhancement prompt: a short "
    "comma-separated list of the concrete things in frame, the setting, "
    "lighting and weather. 15 words or fewer. No preamble, just the "
    "description."
)


def base_url() -> str:
    return os.environ.get("CSAI_VLM_URL", DEFAULT_BASE_URL).rstrip("/")


def _get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def model_name() -> str | None:
    """The explicit CSAI_VLM_MODEL, else the first model the server offers."""
    explicit = os.environ.get("CSAI_VLM_MODEL", "").strip()
    if explicit:
        return explicit
    try:
        data = _get_json(f"{base_url()}/models", timeout=2.0)
        models = data.get("data") or []
        return str(models[0]["id"]) if models else None
    except Exception:
        return None


def state() -> str:
    """For /health: whether a vision-capable model server answers."""
    return "ready" if model_name() else "unavailable"


def _image_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _clean(text: str) -> str:
    """One line, no runaway length: the hint rides along in a response header."""
    return " ".join(text.split())[:MAX_HINT_CHARS]


def generate(image: Image.Image, timeout: float = HINT_TIMEOUT_S) -> str | None:
    """Ask the local VLM for a short scene description of the image.

    Returns None when no server is reachable, the call fails or times out,
    or the model says nothing usable — the caller then keeps the worker's
    default prompt.
    """
    model = model_name()
    if model is None:
        return None
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT_TEMPLATE},
                    {"type": "image_url", "image_url": {"url": _image_data_url(image)}},
                ],
            }
        ],
        "max_tokens": 120,
        "temperature": 0.2,
    }
    request = urllib.request.Request(
        f"{base_url()}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            data = json.loads(resp.read())
        content = data["choices"][0]["message"].get("content") or ""
    except Exception:  # noqa: BLE001 - any VLM failure means "no hint"
        return None
    return _clean(content) or None