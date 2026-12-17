"""Unit tests for the VLM scene-hint generator (no real server needed)."""

import json
import urllib.request

import pytest
from PIL import Image

from csai import scene_hint


class FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        pass


def make_fake_urlopen(calls: list, chat_content: str | None = "...", chat_error: Exception | None = None):
    """Route /models and /chat/completions to canned answers; record URLs."""

    def fake_urlopen(target, timeout=None):
        url = target if isinstance(target, str) else target.full_url
        calls.append(url)
        if "/models" in url:
            return FakeResponse(json.dumps({"data": [{"id": "qwen4"}]}).encode())
        if chat_error is not None:
            raise chat_error
        return FakeResponse(
            json.dumps({"choices": [{"message": {"content": chat_content}}]}).encode()
        )

    return fake_urlopen


def test_generate_returns_cleaned_hint(monkeypatch) -> None:
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", make_fake_urlopen(calls, chat_content="  trees  and\nfoliage, road  "))
    result = scene_hint.generate(Image.new("RGB", (8, 8)))
    assert result == "trees and foliage, road"
    assert any("/models" in url for url in calls)
    assert any("/chat/completions" in url for url in calls)


def test_explicit_model_skips_the_probe(monkeypatch) -> None:
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", make_fake_urlopen(calls))
    monkeypatch.setenv("CSAI_VLM_MODEL", "my-vlm")
    assert scene_hint.generate(Image.new("RGB", (8, 8))) == "..."
    assert calls and all("/models" not in url for url in calls)


def test_generate_none_when_server_unreachable(monkeypatch) -> None:
    def refuse(target, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert scene_hint.generate(Image.new("RGB", (8, 8))) is None


def test_generate_none_when_chat_fails(monkeypatch) -> None:
    calls: list = []
    monkeypatch.setattr(
        urllib.request, "urlopen", make_fake_urlopen(calls, chat_error=OSError("boom"))
    )
    assert scene_hint.generate(Image.new("RGB", (8, 8))) is None


def test_generate_none_when_model_says_nothing(monkeypatch) -> None:
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", make_fake_urlopen(calls, chat_content="   \n "))
    assert scene_hint.generate(Image.new("RGB", (8, 8))) is None


def test_clean_truncates_to_header_safe_length() -> None:
    assert len(scene_hint._clean("word " * 100)) == scene_hint.MAX_HINT_CHARS


def test_state_reflects_the_server(monkeypatch) -> None:
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", make_fake_urlopen(calls))
    assert scene_hint.state() == "ready"

    def refuse(target, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert scene_hint.state() == "unavailable"


def test_base_url_env_override(monkeypatch) -> None:
    monkeypatch.setenv("CSAI_VLM_URL", "http://example:1234/v1/")
    assert scene_hint.base_url() == "http://example:1234/v1"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))