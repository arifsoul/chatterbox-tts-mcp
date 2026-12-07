"""Tests for `.wav` voice registration, auto-character profiling, description updates, and bilingual MCP character search."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import mcp_server.server as mcp_mod
from app.config import Settings
from app.core.voice_analyzer import describe_voice_acoustics
from app.main import create_app


def _write_voiced_wav(path: Path, freq_hz: float = 115.0, duration_sec: float = 2.0, sr: int = 24000) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    # Rich harmonic signal so autocorrelation detects F0 cleanly
    wav = (
        0.22 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.10 * np.sin(2.0 * np.pi * 2 * freq_hz * t)
        + 0.05 * np.sin(2.0 * np.pi * 3 * freq_hz * t)
    ).astype(np.float32)
    sf.write(path, wav, sr, format="WAV", subtype="PCM_16")
    return path


def test_describe_voice_acoustics_detects_pitch_and_timbre(tmp_path: Path):
    low_wav_path = _write_voiced_wav(tmp_path / "deep.wav", freq_hz=110.0)
    wav_low, sr = sf.read(low_wav_path, dtype="float32")
    desc_low = describe_voice_acoustics(wav_low, sr)
    assert "deep" in desc_low.lower()
    assert "hz" in desc_low.lower()

    high_wav_path = _write_voiced_wav(tmp_path / "bright.wav", freq_hz=260.0)
    wav_high, sr = sf.read(high_wav_path, dtype="float32")
    desc_high = describe_voice_acoustics(wav_high, sr)
    assert "bright" in desc_high.lower() or "higher-pitched" in desc_high.lower()


def test_mcp_register_wav_and_character_discovery_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        _env_file=None,
        TTS_ENGINE_BACKEND="mock",
        TTS_PRELOAD_MODELS="none",
        TTS_MODELS_DIR=str(tmp_path / "models"),
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_SECRETS_DIR=str(tmp_path / "data" / "secrets"),
        TTS_VOICES_DIR=str(tmp_path / "data" / "voices"),
        TTS_AUTH_ENABLED=True,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as test_client:
        creds = json.loads(
            (settings.resolved_secrets_dir / "bootstrap_credentials.json").read_text(encoding="utf-8")
        )
        api_key = creds["api_key"]
        monkeypatch.setenv("TTS_BASE_URL", "http://testserver")
        monkeypatch.setenv("TTS_API_KEY", api_key)
        monkeypatch.setattr(
            mcp_mod,
            "_build_client",
            lambda client_override=None, base_url_override=None, api_key_override=None: (
                test_client,
                False,
                {"Authorization": f"Bearer {api_key}"},
            ),
        )

        # 1. Register .wav WITH explicit character description
        wav_narator = _write_voiced_wav(tmp_path / "mizan_sample.wav", freq_hz=115.0)
        v1 = mcp_mod.tts_register_voice(
            name="MizanSample",
            ref_audio_path=str(wav_narator),
            language="id",
            description="deep, soothing and calm male narrator",
        )
        assert v1["voice_id"].startswith("voice_")
        assert v1["description"] == "deep, soothing and calm male narrator"

        # 2. Register .wav WITHOUT description -> auto_describe profiles acoustic timbre
        wav_cheerful = _write_voiced_wav(tmp_path / "safura_sample.wav", freq_hz=255.0)
        v2 = mcp_mod.tts_register_voice(
            name="SafuraSample",
            ref_audio_path=str(wav_cheerful),
            language="id",
        )
        assert v2["description"] is not None and len(v2["description"]) > 5

        # 3. Update character description via tts_update_voice (by voice name!)
        v2_upd = mcp_mod.tts_update_voice(
            voice_id="SafuraSample",
            description="bright, cheerful and youthful female voice",
        )
        assert v2_upd["voice_id"] == v2["voice_id"]
        assert v2_upd["description"] == "bright, cheerful and youthful female voice"

        # 4. Bilingual Indonesian character search via tts_list_voices
        res_calm_deep = mcp_mod.tts_list_voices(query="suara berat tenang")
        assert res_calm_deep["total"] >= 1
        assert res_calm_deep["voices"][0]["name"] == "MizanSample"
        assert res_calm_deep["voices"][0]["match_score"] > 0
        assert "MizanSample" in res_calm_deep["character_summary"]

        res_ceria = mcp_mod.tts_list_voices(query="ceria muda")
        assert res_ceria["total"] >= 1
        assert res_ceria["voices"][0]["name"] == "SafuraSample"

        # 5. Full catalog listing & MCP resource voices://catalog
        catalog_json = json.loads(mcp_mod.resource_voices_catalog())
        assert catalog_json["total"] == 2
        assert "character_summary" in catalog_json
        assert "deep, soothing and calm male narrator" in catalog_json["character_summary"]
        assert "bright, cheerful and youthful female voice" in catalog_json["character_summary"]
