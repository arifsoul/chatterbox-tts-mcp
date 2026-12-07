"""End-to-end tests for the thin Chatterbox-TTS MCP Server wrapper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import mcp_server.server as mcp_mod
from app.config import Settings
from app.main import create_app


def _write_sample_wav(path: Path, duration_sec: float = 2.0, sr: int = 24000) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    wav = (0.25 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    sf.write(path, wav, sr, format="WAV", subtype="PCM_16")
    return path


@pytest.fixture()
def mcp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        _env_file=None,
        TTS_ENGINE_BACKEND="mock",
        TTS_PRELOAD_MODELS="indonesian",
        TTS_MODELS_DIR=str(tmp_path / "models"),
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_SECRETS_DIR=str(tmp_path / "data" / "secrets"),
        TTS_VOICES_DIR=str(tmp_path / "data" / "voices"),
        TTS_AUTH_ENABLED=True,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as test_client:
        creds_path = settings.resolved_secrets_dir / "bootstrap_credentials.json"
        creds = json.loads(creds_path.read_text(encoding="utf-8"))
        api_key = creds["api_key"]

        monkeypatch.setenv("TTS_BASE_URL", "http://testserver")
        monkeypatch.setenv("TTS_API_KEY", api_key)
        monkeypatch.setenv("TTS_OUTPUT_DIR", str(tmp_path / "mcp_out"))

        monkeypatch.setattr(
            mcp_mod,
            "_build_client",
            lambda client_override=None, base_url_override=None, api_key_override=None: (
                test_client,
                False,
                {"Authorization": f"Bearer {api_key}"},
            ),
        )
        yield tmp_path


def test_mcp_tools_end_to_end(mcp_env: Path):
    health = mcp_mod.tts_health()
    assert health["status"] == "ok"
    assert health["backend"] == "mock"

    catalog = mcp_mod.tts_list_models_and_speakers()
    assert len(catalog["models"]) == 5
    assert any(m["id"] == "chatterbox-turbo" for m in catalog["models"])
    assert any(m["id"] == "laion-humaneness-vc" for m in catalog["models"])
    assert "indonesian_speaker" in catalog["speakers"]["builtin"]

    emotions = mcp_mod.tts_list_emotions()
    assert emotions["total"] >= 30

    out_id = mcp_mod.tts_indonesian(
        text="Halo, ini pengujian MCP Chatterbox Bahasa Indonesia.",
        exaggeration=0.65,
        response_format="wav",
    )
    assert Path(out_id["saved_path"]).exists()
    assert out_id["model"] == "indonesian"
    assert out_id["bytes"] > 1000

    out_en = mcp_mod.tts_synthesize(
        text="Hello from Chatterbox English via MCP!",
        language="en",
        response_format="mp3",
    )
    assert Path(out_en["saved_path"]).exists()
    assert out_en["model"] == "english"
    assert out_en["format"] == "mp3"

    ref_wav = _write_sample_wav(mcp_env / "ref.wav")
    voice = mcp_mod.tts_register_voice(
        name="MCP Cloned ID",
        ref_audio_path=str(ref_wav),
        language="id",
    )
    voice_id = voice["voice_id"]
    assert voice_id.startswith("voice_")

    out_clone_id = mcp_mod.tts_voice_clone(
        text="Suara ini dihasilkan memakai voice_id melalui MCP Chatterbox.",
        voice_id=voice_id,
        language="id",
        response_format="wav",
    )
    assert Path(out_clone_id["saved_path"]).exists()
    assert out_clone_id["model"] == "indonesian"
    assert out_clone_id["voice"] == voice_id

    out_clone_oneshot = mcp_mod.tts_voice_clone(
        text="One-shot cloning via MCP.",
        ref_audio_path=str(ref_wav),
        language="id",
        response_format="wav",
    )
    assert Path(out_clone_oneshot["saved_path"]).exists()
    assert out_clone_oneshot["voice"] == "oneshot_clone"

    out_vc = mcp_mod.tts_voice_convert(
        source_audio_path=str(ref_wav),
        target_voice_id=voice_id,
        emotion="sedih",
        intensity="high",
        candidates=4,
        response_format="wav",
    )
    assert Path(out_vc["saved_path"]).exists()
    assert out_vc["model"] == "humaneness_vc"
    assert out_vc["voice"] == voice_id
    assert out_vc["vc_candidates"] == "4"
    assert out_vc["emotion"] == "sad:high"

    deleted = mcp_mod.tts_delete_voice(voice_id)
    assert deleted["deleted"] is True


def test_mcp_dynamic_configure_and_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_file = tmp_path / "connection.json"
    monkeypatch.setenv("TTS_LOCAL_CONFIG_PATH", str(cfg_file))
    monkeypatch.delenv("TTS_BASE_URL", raising=False)
    monkeypatch.delenv("TTS_API_KEY", raising=False)
    monkeypatch.setattr(mcp_mod, "DEFAULT_CONN_FILE", tmp_path / "missing_conn.json")
    mcp_mod._RUNTIME_CONFIG.clear()

    assert mcp_mod.tts_get_config()["configured"] is False

    res1 = mcp_mod.tts_configure(
        base_url="https://abc-123.ngrok-free.app/docs",
        api_key="cbtts_live_secret_token_1234",
        save=True,
        verify=False,
    )
    assert res1["configured"] is True
    assert res1["base_url"] == "https://abc-123.ngrok-free.app"
    assert cfg_file.exists()

    mcp_mod._RUNTIME_CONFIG.clear()
    res2 = mcp_mod.tts_configure(
        base_url="https://new-999.ngrok-free.app/",
        save=True,
        verify=False,
    )
    assert res2["base_url"] == "https://new-999.ngrok-free.app"
    resolved_url, resolved_key, _ = mcp_mod._resolve_connection()
    assert resolved_url == "https://new-999.ngrok-free.app"
    assert resolved_key == "cbtts_live_secret_token_1234"
    mcp_mod._RUNTIME_CONFIG.clear()
