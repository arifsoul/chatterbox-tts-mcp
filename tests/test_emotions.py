"""Unit tests for Chatterbox emotion presets & inline tag parsing."""

from __future__ import annotations

import pytest

from app.core.emotions import (
    list_emotions,
    parse_emotions,
    parse_tagged_segments,
    resolve_emotion_params,
)


def test_emotion_aliases_en_and_id():
    assert parse_emotions("senang")[0].id == "happy"
    assert parse_emotions("sedih")[0].id == "sad"
    assert parse_emotions("marah")[0].id == "angry"
    assert parse_emotions("bercerita")[0].id == "storytelling"
    assert [e.id for e in parse_emotions("sedih+berharap")] == ["sad", "hopeful"]
    assert len(list_emotions()) >= 30


def test_intensity_scaling():
    ex_low, _, _, _, lbl_low = resolve_emotion_params("angry", "low")
    ex_med, _, _, _, lbl_med = resolve_emotion_params("angry", "medium")
    ex_high, _, _, _, lbl_high = resolve_emotion_params("angry", "high")
    assert ex_low < ex_med < ex_high
    assert lbl_low == "angry:low"
    assert lbl_med == "angry"
    assert lbl_high == "angry:high"


def test_inline_tagged_segments():
    segs = parse_tagged_segments(
        "[sedih:high] Aku kecewa. [antusias] Tapi kita coba lagi! [/] Normal [bukan_tag] selesai."
    )
    assert len(segs) == 3
    assert segs[0].emotion == "sedih"
    assert segs[0].intensity == "high"
    assert segs[1].emotion == "antusias"
    assert segs[2].emotion is None
    assert "[bukan_tag]" in segs[2].text


def test_unknown_emotion_raises():
    with pytest.raises(ValueError):
        parse_emotions("emosi_tidak_dikenal_xyz")
