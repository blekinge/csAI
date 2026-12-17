"""Scene-hint generation via in-project CLIP zero-shot tagging.

The DiffBIR worker's default positive prompt is plate-oriented; on a
landscape frame the CLIP prior has nothing to steer toward and foliage
stays a blur. A scene hint replaces that default with what is actually in
the frame. This module derives the hint from the uploaded image itself:
CLIP (ViT-B/32) scores a fixed vocabulary of traffic-scene tags against
the image and the best-matching tags become the hint.

Everything runs in-project: the ONNX encoders live under ``models/``
(fetched by ``scripts/download_model.py``) and ride the same onnxruntime
the Real-ESRGAN pre-pass already uses — no external server, no second
venv. The text side of the vocabulary is fixed, so its embeddings are
computed once when the model first loads; per image only the vision
encoder runs (CPU on purpose: the GPU is shared with the DiffBIR worker
and the Real-ESRGAN pre-pass, and a 224 px ViT-B/32 pass is fractions of
a second).

When the model files are missing, inference fails, or nothing in the
frame clears the similarity floor, the result is None and the caller
falls back to the worker's default prompt.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLIP_DIR = PROJECT_ROOT / "models" / "clip-vit-base-patch32"
VISION_MODEL_PATH = CLIP_DIR / "vision_model_quantized.onnx"
TEXT_MODEL_PATH = CLIP_DIR / "text_model_quantized.onnx"
TOKENIZER_PATH = CLIP_DIR / "tokenizer.json"

MAX_SEQ_LEN = 77  # CLIP's context length; shorter prompts are EOS-padded
EOS_ID = 49407  # <|endoftext|> — CLIP's pad token
IMAGE_SIZE = 224
IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# The fixed zero-shot vocabulary: concrete, noun-phrase traffic-scene tags
# that read naturally in both prompt templates below.
TAGS = (
    # road & surface
    "paved road",
    "dirt road",
    "gravel road",
    "highway",
    "country road",
    "city street",
    "parking lot",
    "bridge",
    "grass",
    "sidewalk",
    # nature & sky
    "trees",
    "forest",
    "bushes",
    "field",
    "sky",
    "clouds",
    "mountains",
    "water",
    "snow",
    # weather & light
    "sunny day",
    "overcast day",
    "rain",
    "fog",
    "night",
    "daytime",
    "tornado",
    "storm cloud",
    # people & traffic
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic light",
    "road sign",
    "license plate",
    # built environment
    "building",
    "house",
    "fence",
    "power lines",
)

TEMPLATES = (
    "a traffic camera photo of {}",
    "a photo of {}",
)

# Cosine similarity a tag must reach to make the hint (CLIP matches typically
# land in the 0.25-0.33 range; unrelated text sits near 0.2). Below the floor
# the frame gets no hint and the worker's default prompt stands.
MIN_SIMILARITY = 0.22
MAX_TAGS = 8
MAX_HINT_CHARS = 200  # matches the /api/enhance hint limit; the hint rides
# along in a response header

_lock = threading.Lock()
_tokenizer = None
_vision_session = None
_text_session = None
_tag_embeddings: np.ndarray | None = None  # [len(TAGS), dim], L2-normalized


def state() -> str:
    """For /health: whether the CLIP model files are in place."""
    return "ready" if _files_present() else "missing"


def _files_present() -> bool:
    return all(p.exists() for p in (VISION_MODEL_PATH, TEXT_MODEL_PATH, TOKENIZER_PATH))


def _preprocess(image: Image.Image) -> np.ndarray:
    """CLIP's image transform: bicubic shortest-edge 224, center crop, normalize."""
    rgb = image.convert("RGB")
    scale = IMAGE_SIZE / min(rgb.size)
    resized = rgb.resize(
        (max(IMAGE_SIZE, round(rgb.width * scale)), max(IMAGE_SIZE, round(rgb.height * scale))),
        Image.Resampling.BICUBIC,
    )
    left = (resized.width - IMAGE_SIZE) // 2
    top = (resized.height - IMAGE_SIZE) // 2
    cropped = resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    array = np.asarray(cropped, dtype=np.float32) / 255.0
    array = (array - IMAGE_MEAN) / IMAGE_STD
    return array.transpose(2, 0, 1)[None, ...].astype(np.float32)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _load() -> None:
    """Create the ONNX sessions and precompute the tag embeddings (once).

    Everything is built into locals first: a failure must not leave the
    module half-initialized (the next caller would see sessions without
    embeddings).
    """
    global _tokenizer, _vision_session, _text_session, _tag_embeddings
    import onnxruntime as ort
    from tokenizers import Tokenizer

    with _lock:
        if _vision_session is not None:
            return
        tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH)).compile()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        vision = ort.InferenceSession(
            str(VISION_MODEL_PATH), providers=["CPUExecutionProvider"], sess_options=options
        )
        text = ort.InferenceSession(
            str(TEXT_MODEL_PATH), providers=["CPUExecutionProvider"], sess_options=options
        )
        prompts = [template.format(tag) for template in TEMPLATES for tag in TAGS]
        ids = np.asarray(
            [
                _pad_ids(tokenizer.encode(prompt).ids)
                for prompt in prompts
            ],
            dtype=np.int64,
        )
        embeddings = text.run(None, {"input_ids": ids})[0]
        embeddings = _l2_normalize(embeddings)
        per_tag = embeddings.reshape(len(TEMPLATES), len(TAGS), -1).mean(axis=0)
        _tokenizer = tokenizer
        _vision_session = vision
        _text_session = text
        _tag_embeddings = _l2_normalize(per_tag)


def _pad_ids(ids: list[int]) -> list[int]:
    """Truncate to the context length and EOS-pad: [SOS] ... [EOS] padding."""
    if len(ids) > MAX_SEQ_LEN:  # never happens with these short tags
        ids = ids[: MAX_SEQ_LEN - 1] + [EOS_ID]
    return ids + [EOS_ID] * (MAX_SEQ_LEN - len(ids))


def _select_tags(similarities: np.ndarray) -> list[str]:
    """Tags clearing the similarity floor, best first, capped at MAX_TAGS."""
    order = np.argsort(similarities)[::-1]
    selected = [TAGS[i] for i in order if similarities[i] >= MIN_SIMILARITY]
    return selected[:MAX_TAGS]


def _clean(text: str) -> str:
    """One line, no runaway length: the hint rides along in a response header."""
    return " ".join(text.split())[:MAX_HINT_CHARS]


def generate(image: Image.Image) -> str | None:
    """Score the scene tags against the image and join the best ones.

    Returns None when the model files are missing, inference fails, or no
    tag clears the similarity floor — the caller then keeps the worker's
    default prompt.
    """
    if not _files_present():
        return None
    try:
        _load()
        assert _vision_session is not None and _text_session is not None
        assert _tag_embeddings is not None
        image_embeds = _vision_session.run(None, {"pixel_values": _preprocess(image)})[0]
        similarities = (_l2_normalize(image_embeds) @ _tag_embeddings.T)[0]
    except Exception:  # noqa: BLE001 - any failure means "no hint"
        return None
    tags = _select_tags(similarities)
    return _clean(", ".join(tags)) or None
