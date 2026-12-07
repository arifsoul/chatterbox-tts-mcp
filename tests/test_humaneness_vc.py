"""Unit & integration tests for LAION Humaneness Voice Converter integration."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.emotions import list_emotions
from app.core.humaneness_vc import (
    EMOTION_TO_HVC_SCORES,
    TARGET_STATIC_SCORES,
    apply_emotion_steering_to_scores,
)
from app.main import create_app


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 24000, freq: float = 310.0) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    wav = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_all_emotions_mapped_and_preserve_target_static_scores():
    # Every canonical emotion in list_emotions() should have an HVC score mapping
    missing = [item["id"] for item in list_emotions() if item["id"] not in EMOTION_TO_HVC_SCORES]
    assert missing == []

    score_names = [
        "Sadness",
        "Anger",
        "Elation",
        "Amusement",
        "S_WHIS",
        "VOLT",
        "AROU",
        "VULN",
        "genuineness_0_6",
        "blend_0_10",
        "WARM",
        "GEND",
        "AGEV",
    ]
    base = np.full(len(score_names), 0.30, dtype=np.float32)
    # Set static target timbre dimensions to distinctive values
    for sname in ("WARM", "GEND", "AGEV"):
        assert sname in TARGET_STATIC_SCORES
        base[score_names.index(sname)] = 0.77

    steered_sad = apply_emotion_steering_to_scores(base, score_names, "sad:high")
    assert steered_sad[score_names.index("Sadness")] > 0.70
    assert steered_sad[score_names.index("genuineness_0_6")] >= 0.85
    # Static target speaker timbre must never be overwritten
    for sname in ("WARM", "GEND", "AGEV"):
        assert steered_sad[score_names.index(sname)] == pytest.approx(0.77, abs=1e-5)

    steered_whis = apply_emotion_steering_to_scores(base, score_names, "whisper:high")
    assert steered_whis[score_names.index("S_WHIS")] > 0.80
    assert steered_whis[score_names.index("VOLT")] < 0.25


def test_tts_auto_expressive_vc_and_vc_endpoints(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        TTS_ENGINE_BACKEND="mock",
        TTS_PRELOAD_MODELS="indonesian",
        TTS_MODELS_DIR=str(tmp_path / "models"),
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_SECRETS_DIR=str(tmp_path / "data" / "secrets"),
        TTS_VOICES_DIR=str(tmp_path / "data" / "voices"),
        TTS_AUTH_ENABLED=True,
        TTS_EXPRESSIVE_VC_MODE="auto",
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        creds = json.loads(
            (settings.resolved_secrets_dir / "bootstrap_credentials.json").read_text(encoding="utf-8")
        )
        headers = {"Authorization": f"Bearer {creds['api_key']}"}

        # 1. Neutral TTS in auto mode should NOT invoke humaneness_vc
        r_neutral = client.post(
            "/v1/tts/indonesian",
            headers=headers,
            json={"text": "Halo, ini suara netral biasa.", "response_format": "wav"},
        )
        assert r_neutral.status_code == 200
        assert "humaneness_vc" not in (r_neutral.headers.get("X-TTS-Models-Used") or "")

        # 2. Emotional TTS in auto mode SHOULD automatically invoke humaneness_vc
        r_emo = client.post(
            "/v1/tts/indonesian",
            headers=headers,
            json={"text": "[sedih:high] Aku sangat merindukanmu.", "response_format": "wav"},
        )
        assert r_emo.status_code == 200
        assert "humaneness_vc" in (r_emo.headers.get("X-TTS-Models-Used") or "")

        # 3. Explicit expressive_vc=False disables refinement even on emotional segments
        r_off = client.post(
            "/v1/tts/indonesian",
            headers=headers,
            json={
                "text": "[marah:high] Jangan lakukan itu!",
                "expressive_vc": False,
                "response_format": "wav",
            },
        )
        assert r_off.status_code == 200
        assert "humaneness_vc" not in (r_off.headers.get("X-TTS-Models-Used") or "")

        # 4. Explicit expressive_vc=True forces refinement even on neutral text
        r_on = client.post(
            "/v1/tts/indonesian",
            headers=headers,
            json={
                "text": "Halo semua, semoga harimu menyenangkan.",
                "expressive_vc": True,
                "vc_candidates": 4,
                "response_format": "wav",
            },
        )
        assert r_on.status_code == 200
        assert "humaneness_vc" in (r_on.headers.get("X-TTS-Models-Used") or "")

        # 5. Direct Voice Conversion upload endpoint (one-shot target)
        src_bytes = _make_wav_bytes(2.0, freq=260.0)
        tgt_bytes = _make_wav_bytes(2.5, freq=420.0)
        r_vc_up = client.post(
            "/v1/vc/convert/upload",
            headers=headers,
            data={"candidates": "4", "emotion": "berbisik", "intensity": "high", "response_format": "wav"},
            files={
                "source_audio": ("src.wav", src_bytes, "audio/wav"),
                "target_audio": ("tgt.wav", tgt_bytes, "audio/wav"),
            },
        )
        assert r_vc_up.status_code == 200
        assert r_vc_up.headers["X-TTS-Model"] == "humaneness_vc"
        assert r_vc_up.headers["X-VC-Candidates"] == "4"
        assert r_vc_up.headers["X-TTS-Emotion"] == "whisper:high"
        assert len(r_vc_up.content) > 1000

        # 6. Direct Voice Conversion JSON endpoint with registered voice profile
        r_reg = client.post(
            "/v1/voices",
            headers=headers,
            data={"name": "Bram Test", "language": "id"},
            files={"ref_audio": ("bram.wav", tgt_bytes, "audio/wav")},
        )
        assert r_reg.status_code == 201
        vid = r_reg.json()["voice_id"]

        r_vc_json = client.post(
            "/v1/vc/convert",
            headers=headers,
            json={
                "source_audio_base64": base64.b64encode(src_bytes).decode("ascii"),
                "target_voice_id": vid,
                "candidates": 4,
                "response_format": "wav",
            },
        )
        assert r_vc_json.status_code == 200
        assert r_vc_json.headers["X-TTS-Voice"] == vid
        assert r_vc_json.headers["X-VC-Candidates"] == "4"
