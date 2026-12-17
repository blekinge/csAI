import io
import urllib.parse

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from csai import scene_hint, server
from csai.server import (
    app,
    enhance_text,
    gan_feedback_passes,
    generative_params,
    sharpen_input,
    wants_readout,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def _no_real_vlm(monkeypatch):
    """Keep tests hermetic: /health must not probe a real model server."""
    monkeypatch.setattr(scene_hint, "state", lambda: "unavailable")


def make_image() -> bytes:
    image = Image.new("RGB", (32, 24), color=(20, 100, 180))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_health_reports_model() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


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
        f"/api/enhance?mode=generative&hint={'x' * 201}",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 422


def test_wants_readout_modes() -> None:
    # Text mode always reads; generative only when opted in; balanced never.
    assert wants_readout("text", False) is True
    assert wants_readout("generative", True) is True
    assert wants_readout("generative", False) is False
    assert wants_readout("balanced", True) is False


def test_generative_readout_flag_accepted() -> None:
    # The flag is validated even though generative itself needs DiffBIR.
    response = client.post(
        "/api/enhance?scale=2&mode=generative&readout=maybe",
        files={"file": ("plate.png", make_image(), "image/png")},
    )
    assert response.status_code == 422


def test_generative_mode_without_diffbir_returns_503(monkeypatch) -> None:
    monkeypatch.setenv("CSAI_DIFFBIR", "/nonexistent-diffbir")
    response = client.post(
        "/api/enhance?scale=4&mode=generative",
        files={"file": ("plate.png", make_image(), "image/png")},
    )
    assert response.status_code == 503
    assert "DiffBIR" in response.json()["detail"]


def test_index_is_served() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "csAI" in response.text


def test_enhance_returns_png() -> None:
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


def test_text_mode_returns_png() -> None:
    response = client.post(
        "/api/enhance?scale=4&mode=text",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-mode"] == "text"

    with Image.open(io.BytesIO(response.content)) as result:
        assert result.size == (128, 96)


def test_rejects_unknown_mode() -> None:
    response = client.post(
        "/api/enhance?mode=magic",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 422


def test_rejects_invalid_intensity() -> None:
    response = client.post(
        "/api/enhance?intensity=150",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 422


def test_extreme_intensity_returns_png_and_reports_headers() -> None:
    response = client.post(
        "/api/enhance?scale=4&mode=text&intensity=100",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["x-mode"] == "text"
    assert response.headers["x-intensity"] == "100"

    with Image.open(io.BytesIO(response.content)) as result:
        assert result.size == (128, 96)


def test_gan_feedback_passes_thresholds() -> None:
    assert gan_feedback_passes(0) == 0
    assert gan_feedback_passes(59) == 0
    assert gan_feedback_passes(60) == 1
    assert gan_feedback_passes(89) == 1
    assert gan_feedback_passes(90) == 2
    assert gan_feedback_passes(100) == 2


def test_intensity_changes_the_enhancement() -> None:
    image = Image.new("RGB", (64, 48), color=(100, 100, 100))
    ImageDraw.Draw(image).rectangle((16, 12, 47, 35), fill=(220, 220, 220))

    gentle = enhance_text(image, 10)
    extreme = enhance_text(image, 100)
    assert gentle.tobytes() != extreme.tobytes()

    # sharpen_input scales too: percent 80 vs 160 shifts edge pixels differently.
    assert sharpen_input(image, 0).tobytes() != sharpen_input(image, 100).tobytes()


# --- scene hints -----------------------------------------------------------


def test_health_reports_vlm_state() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["vlm"] == "unavailable"


def test_scene_hint_endpoint_returns_hint(monkeypatch) -> None:
    monkeypatch.setattr(
        scene_hint, "generate", lambda image, timeout=scene_hint.HINT_TIMEOUT_S: "trees and foliage"
    )
    response = client.post(
        "/api/scene-hint", files={"file": ("test.png", make_image(), "image/png")}
    )
    assert response.status_code == 200
    assert response.json() == {"hint": "trees and foliage"}


def test_scene_hint_endpoint_null_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(scene_hint, "generate", lambda image, timeout=scene_hint.HINT_TIMEOUT_S: None)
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


def test_generative_empty_hint_is_generated_from_image(monkeypatch) -> None:
    # An empty hint box must not leave the CLIP prior with the plate-oriented
    # default: the pipeline asks the VLM what is in the frame and reports it.
    monkeypatch.setattr(
        scene_hint, "generate", lambda image, timeout=scene_hint.HINT_TIMEOUT_S: "trees and foliage"
    )
    captured: dict = {}

    def fake_enhance(image, **params):
        captured.update(params)
        return image

    monkeypatch.setattr(server.DIFFBIR, "enhance", fake_enhance)
    response = client.post(
        "/api/enhance?scale=2&mode=generative",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert captured["pos_prompt"] == "trees and foliage"
    assert response.headers["x-scene-hint"] == urllib.parse.quote("trees and foliage")


def test_generative_explicit_hint_skips_the_vlm(monkeypatch) -> None:
    def boom(image, timeout=scene_hint.HINT_TIMEOUT_S):
        raise AssertionError("the VLM must not run when a hint was given")

    monkeypatch.setattr(scene_hint, "generate", boom)
    monkeypatch.setattr(server.DIFFBIR, "enhance", lambda image, **params: image)
    response = client.post(
        "/api/enhance?scale=2&mode=generative&hint=stormy%20sky",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["x-scene-hint"] == urllib.parse.quote("stormy sky")


def test_generative_without_vlm_keeps_default_prompt(monkeypatch) -> None:
    # No VLM and no hint: the worker's default prompt stands (no pos_prompt).
    monkeypatch.setattr(scene_hint, "generate", lambda image, timeout=scene_hint.HINT_TIMEOUT_S: None)
    captured: dict = {}

    def fake_enhance(image, **params):
        captured.update(params)
        return image

    monkeypatch.setattr(server.DIFFBIR, "enhance", fake_enhance)
    response = client.post(
        "/api/enhance?scale=2&mode=generative",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200
    assert "pos_prompt" not in captured
    assert "x-scene-hint" not in response.headers


def test_balanced_mode_never_calls_the_vlm(monkeypatch) -> None:
    def boom(image, timeout=scene_hint.HINT_TIMEOUT_S):
        raise AssertionError("the VLM must not run outside generative mode")

    monkeypatch.setattr(scene_hint, "generate", boom)
    response = client.post(
        "/api/enhance?scale=2&mode=balanced",
        files={"file": ("test.png", make_image(), "image/png")},
    )
    assert response.status_code == 200