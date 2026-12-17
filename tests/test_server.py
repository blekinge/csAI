import io

from fastapi.testclient import TestClient
from PIL import Image

from csai.server import app

client = TestClient(app)


def make_image() -> bytes:
    image = Image.new("RGB", (32, 24), color=(20, 100, 180))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_health_reports_model() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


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