"""Tests for hybrid Chatterbox-Turbo paralinguistic sound events & vocal effects."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.audio import (
    apply_vocal_expression_effect,
    match_rms_loudness,
    trim_and_clean_event_audio,
)
from app.core.paralinguistics import (
    list_paralinguistic_events,
    lookup_paralinguistic_event,
    split_paralinguistic_events,
)
from app.main import create_app


def test_paralinguistic_aliases_and_splitting():
    assert lookup_paralinguistic_event("tawa").turbo_token == "[laugh]"
    assert lookup_paralinguistic_event("terkekeh").turbo_token == "[chuckle]"
    assert lookup_paralinguistic_event("hela_napas").turbo_token == "[sigh]"
    assert lookup_paralinguistic_event("terkesiap").turbo_token == "[gasp]"
    assert lookup_paralinguistic_event("isak").turbo_token == "[sniff]"
    assert lookup_paralinguistic_event("batuk").turbo_token == "[cough]"
    assert lookup_paralinguistic_event("mengerang").turbo_token == "[groan]"
    assert lookup_paralinguistic_event("ssst").turbo_token == "[shush]"
    assert lookup_paralinguistic_event("berdehem").turbo_token == "[clear throat]"
    assert lookup_paralinguistic_event("sedih") is None
    assert len(list_paralinguistic_events()) == 9

    pieces = split_paralinguistic_events(
        "Aduh lucu banget [tawa] masa bisa begitu sih! [hela_napas] Ya sudah deh."
    )
    assert [(p.kind, p.text) for p in pieces] == [
        ("text", "Aduh lucu banget"),
        ("event", "[laugh]"),
        ("text", "masa bisa begitu sih!"),
        ("event", "[sigh]"),
        ("text", "Ya sudah deh."),
    ]


def test_audio_helpers_trim_rms_and_vocal_effects():
    sr = 24000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    padded = np.concatenate([np.zeros(sr, dtype=np.float32), tone, np.zeros(sr, dtype=np.float32)])

    trimmed = trim_and_clean_event_audio(padded, sr, max_duration_sec=1.5)
    assert len(trimmed) < len(padded)
    assert len(trimmed) >= len(tone)

    matched = match_rms_loudness(tone * 0.25, target_rms=float(np.sqrt(np.mean(tone ** 2))))
    assert float(np.sqrt(np.mean(matched ** 2))) > float(np.sqrt(np.mean((tone * 0.25) ** 2)))

    shouted = apply_vocal_expression_effect(tone, sr, "shouting")
    whispered = apply_vocal_expression_effect(tone, sr, "whisper")
    assert float(np.sqrt(np.mean(shouted ** 2))) > float(np.sqrt(np.mean(tone ** 2)))
    assert float(np.sqrt(np.mean(whispered ** 2))) < float(np.sqrt(np.mean(tone ** 2)))


def test_api_paralinguistics_end_to_end(tmp_path: Path):
    settings = Settings(
        TTS_ENGINE_BACKEND="mock",
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_MODELS_DIR=str(tmp_path / "models"),
        HF_HOME=str(tmp_path / "hf_cache"),
        TTS_PRELOAD_MODELS="none",
        TTS_API_KEY="cbtts_live_para_key",
        TTS_ADMIN_API_KEY="cbtts_admin_para_key",
    )
    app = create_app(settings)
    headers = {"Authorization": "Bearer cbtts_live_para_key"}

    with TestClient(app) as client:
        # 1. GET /v1/emotions lists paralinguistic events
        r_em = client.get("/v1/emotions", headers=headers)
        assert r_em.status_code == 200
        body = r_em.json()
        assert body["paralinguistic_total"] == 9
        assert any(ev["id"] == "laugh" for ev in body["paralinguistic_events"])

        # 2. Preview normalization detects paralinguistic events
        r_prev = client.post(
            "/v1/text/normalize",
            headers=headers,
            json={"text": "Lucu banget [tawa] harganya Rp 50rb! [isak] Sedih deh."},
        )
        assert r_prev.status_code == 200
        prev = r_prev.json()
        assert [ev["id"] for ev in prev["paralinguistic_events"]] == ["laugh", "sniff"]

        # 3. Synthesis routes speech -> indonesian and events -> turbo
        r_tts = client.post(
            "/v1/tts/indonesian",
            headers=headers,
            json={
                "text": "Lucu banget [tawa] masa sih! [berteriak] Awas di belakangmu! [/] [isak] Aku sedih.",
                "response_format": "wav",
            },
        )
        assert r_tts.status_code == 200
        models_used = set((r_tts.headers.get("X-TTS-Models-Used") or "").split(","))
        assert {"indonesian", "turbo", "humaneness_vc"}.issubset(models_used)
        assert "laugh" in (r_tts.headers.get("X-TTS-Emotion") or "")
        assert "sniff" in (r_tts.headers.get("X-TTS-Emotion") or "")
        assert len(r_tts.content) > 2000
