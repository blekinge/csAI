import io
import urllib.parse

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from csai import scene_hint, server
from csai.server import app, generative_params, sharpen_input

client = TestClient(app)


@pytest.fixture(autouse=True)
def _no_real_tagger(monkeypatch):
    """Keep tests hermetic: /health must not depend on the local model files."""
    monkeypatch.setattr(scene_hint, "state", lambda: "missing")


def make_image() -> bytes:
    image = Image.new("RGB", (32, 24), color=(20, 100, 180))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_health_reports_model() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["hint"] == "missing"


def test_health_reports_diffbir_state(monkeypatch) -> None:
    monkeypatch.setenv("CSAI_DIFFBIR", "/nonexistent-diffbir")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["diffbir"] == "disabled"


def test_generative_params_switch_styles() -> None:
    faithful = generative_params(50, "faithful")
    csi = generative_params(50, "csi")
    assert faithful["start_point_type"] == "cond"
    assert csi["start_point_type"] == "noise"
    assert faithful["cfg_scale"] < csi["cfg_scale"]


def test_generative_intensity_loosens_the_anchor() -> None:
    # faithful stays anchored at full controlnet strength; csi loosens it
    # as intensity climbs, letting the prior repaint texture.
    assert generative_params(0, "faithful")["strength"] == 1.0
    assert generative_params(100, "faithful")["strength"] == 1.0
    assert generative_params(0, "csi")["strength"] == 1.0
    assert generative_params(100, "csi")["strength"] < 1.0


def test_generative_scene_hint_becomes_positive_prompt() -> None:
    assert generative_params(50, "csi", "trees and foliage")["pos_prompt"] == "trees and foliage"
    assert "pos_prompt" not in generative_params(50, "csi", "   ")
    assert "pos_prompt" not in generative_params(50, "faithful")


def test_rejects_overlong_hint() -> None:
    response = client.post(
        f"/api/enhance?hint={'x' * 201}",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 422


def test_enhance_without_diffbir_returns_503(monkeypatch) -> None:
    monkeypatch.setenv("CSAI_DIFFBIR", "/nonexistent-diffbir")
    response = client.post(
        "/api/enhance?scale=4",
        files={"file": ("plate.png", make_image(), "image/png")},
    )
    assert response.status_code == 503
    assert "DiffBIR" in response.json()["detail"]


def test_index_is_served() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "csAI" in response.text


def test_roundtrip_page_is_served() -> None:
    response = client.get("/roundtrip")
    assert response.status_code == 200
    assert "round-trip" in response.text.lower()
    assert "/static/roundtrip.js" in response.text


def test_enhance_returns_png(monkeypatch) -> None:
    # The generative pass always goes through DiffBIR; stub the worker so
    # the test stays hermetic (no live worker needed) while the ONNX
    # pre-pass, rescale and PNG encoding still run for real.
    monkeypatch.setattr(server.DIFFBIR, "enhance", lambda image, **params: image)
    response = client.post(
        "/api/enhance?scale=2",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["X-Output-Size"] == "64x48"

    with Image.open(io.BytesIO(response.content)) as result:
        assert result.size == (64, 48)


def test_rejects_invalid_scale() -> None:
    response = client.post(
        "/api/enhance?scale=5",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 422


def test_rejects_non_image() -> None:
    response = client.post(
        "/api/enhance",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_rejects_invalid_intensity() -> None:
    response = client.post(
        "/api/enhance?intensity=150",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 422


def test_rejects_invalid_style() -> None:
    response = client.post(
        "/api/enhance?style=wild",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 422


def test_intensity_changes_the_sharpening() -> None:
    image = Image.new("RGB", (64, 48), color=(100, 100, 100))
    ImageDraw.Draw(image).rectangle((16, 12, 47, 35), fill=(220, 220, 220))
    # sharpen_input scales with intensity: percent 80 vs 160 shifts edge pixels.
    assert sharpen_input(image, 0).tobytes() != sharpen_input(image, 100).tobytes()


# --- scene hints -----------------------------------------------------------


def test_scene_hint_endpoint_returns_hint(monkeypatch) -> None:
    monkeypatch.setattr(scene_hint, "generate", lambda image: "trees and foliage")
    response = client.post(
        "/api/scene-hint", files={"file": ("test.png", make_image(), "image/png")}
    )
    assert response.status_code == 200
    assert response.json() == {"hint": "trees and foliage"}


def test_scene_hint_endpoint_null_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(scene_hint, "generate", lambda image: None)
    response = client.post(
        "/api/scene-hint", files={"file": ("test.png", make_image(), "image/png")}
    )
    assert response.status_code == 200
    assert response.json() == {"hint": None}


def test_scene_hint_rejects_non_image() -> None:
    response = client.post(
        "/api/scene-hint", files={"file": ("test.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 400


def test_empty_hint_is_generated_from_image(monkeypatch) -> None:
    # An empty hint box must not leave the CLIP prior with the plate-oriented
    # default: the pipeline asks the tagger what is in the frame and reports it.
    monkeypatch.setattr(scene_hint, "generate", lambda image: "trees and foliage")
    captured: dict = {}

    def fake_enhance(image, **params):
        captured.update(params)
        return image

    monkeypatch.setattr(server.DIFFBIR, "enhance", fake_enhance)
    response = client.post(
        "/api/enhance?scale=2",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert captured["pos_prompt"] == "trees and foliage"
    assert response.headers["x-scene-hint"] == urllib.parse.quote("trees and foliage")


def test_explicit_hint_skips_the_tagger(monkeypatch) -> None:
    def boom(image):
        raise AssertionError("the tagger must not run when a hint was given")

    monkeypatch.setattr(scene_hint, "generate", boom)
    monkeypatch.setattr(server.DIFFBIR, "enhance", lambda image, **params: image)
    response = client.post(
        "/api/enhance?scale=2&hint=stormy%20sky",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["x-scene-hint"] == urllib.parse.quote("stormy sky")


def test_without_tagger_the_default_prompt_stands(monkeypatch) -> None:
    # No tagger match and no hint: the worker's default prompt stands.
    monkeypatch.setattr(scene_hint, "generate", lambda image: None)
    captured: dict = {}

    def fake_enhance(image, **params):
        captured.update(params)
        return image

    monkeypatch.setattr(server.DIFFBIR, "enhance", fake_enhance)
    response = client.post(
        "/api/enhance?scale=2",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert "pos_prompt" not in captured
    assert "x-scene-hint" not in response.headers
