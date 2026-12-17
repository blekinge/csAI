"""Unit tests for the CLIP zero-shot scene-hint tagger (no model files needed)."""

import numpy as np
import pytest
from PIL import Image

from csai import scene_hint


@pytest.fixture(autouse=True)
def _no_model(tmp_path, monkeypatch):
    """Point every model path at an empty directory: the tagger must stay
    hermetic (state/generate see "missing", nothing loads)."""
    monkeypatch.setattr(
        scene_hint, "VISION_MODEL_PATH", tmp_path / "vision_model_quantized.onnx"
    )
    monkeypatch.setattr(scene_hint, "TEXT_MODEL_PATH", tmp_path / "text_model_quantized.onnx")
    monkeypatch.setattr(scene_hint, "TOKENIZER_PATH", tmp_path / "tokenizer.json")
    monkeypatch.setattr(scene_hint, "_vision_session", None)
    monkeypatch.setattr(scene_hint, "_text_session", None)
    monkeypatch.setattr(scene_hint, "_tag_embeddings", None)
    monkeypatch.setattr(scene_hint, "_tokenizer", None)


def present_files(tmp_path) -> None:
    for name in ("vision_model_quantized.onnx", "text_model_quantized.onnx", "tokenizer.json"):
        (tmp_path / name).write_bytes(b"x")


def test_state_missing_without_files() -> None:
    assert scene_hint.state() == "missing"


def test_state_ready_with_files(tmp_path) -> None:
    present_files(tmp_path)
    assert scene_hint.state() == "ready"


def test_generate_none_without_files() -> None:
    assert scene_hint.generate(Image.new("RGB", (8, 8))) is None


def test_generate_none_when_loading_fails(monkeypatch, tmp_path) -> None:
    present_files(tmp_path)

    def boom() -> None:
        raise OSError("corrupt model file")

    monkeypatch.setattr(scene_hint, "_load", boom)
    assert scene_hint.generate(Image.new("RGB", (8, 8))) is None


def test_select_tags_orders_floors_and_caps() -> None:
    similarities = np.zeros(len(scene_hint.TAGS))
    # Three tags clear the floor, one sits just below it.
    similarities[scene_hint.TAGS.index("trees")] = 0.30
    similarities[scene_hint.TAGS.index("highway")] = 0.26
    similarities[scene_hint.TAGS.index("car")] = 0.24
    similarities[scene_hint.TAGS.index("night")] = scene_hint.MIN_SIMILARITY - 0.01
    assert scene_hint._select_tags(similarities) == ["trees", "highway", "car"]

    # Everything above the floor: capped at MAX_TAGS, best first.
    similarities[:] = scene_hint.MIN_SIMILARITY + 0.1
    selected = scene_hint._select_tags(similarities)
    assert len(selected) == scene_hint.MAX_TAGS


def test_pad_ids_truncates_and_pads() -> None:
    short = scene_hint._pad_ids([49406, 100, 49407])
    assert len(short) == scene_hint.MAX_SEQ_LEN
    assert short[0] == 49406 and short[-1] == scene_hint.EOS_ID
    assert short[1:3] == [100, 49407]

    long = scene_hint._pad_ids(list(range(200)))
    assert len(long) == scene_hint.MAX_SEQ_LEN
    assert long[-1] == scene_hint.EOS_ID


def test_tags_are_unique_and_fit_the_templates() -> None:
    assert len(set(scene_hint.TAGS)) == len(scene_hint.TAGS)
    for template in scene_hint.TEMPLATES:
        for tag in scene_hint.TAGS:
            assert template.format(tag).endswith(tag)


def test_clean_truncates_to_header_safe_length() -> None:
    assert len(scene_hint._clean("word " * 100)) == scene_hint.MAX_HINT_CHARS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
