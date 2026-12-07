"""Comprehensive pytest suite for Chatterbox-TTS Indonesian Production Runtime (uses mock backend)."""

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
from app.core.text_chunker import split_text_chunks
from app.main import create_app


def _make_sample_wav_bytes(duration_sec: float = 2.0, sr: int = 24000) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    wav = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture()
def client_and_keys(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        TTS_ENGINE_BACKEND="mock",
        TTS_PRELOAD_MODELS="indonesian",
        TTS_MODELS_DIR=str(tmp_path / "models"),
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_SECRETS_DIR=str(tmp_path / "data" / "secrets"),
        TTS_VOICES_DIR=str(tmp_path / "data" / "voices"),
        TTS_AUTH_ENABLED=True,
        TTS_RATE_LIMIT_RPM=120,
        TTS_RATE_LIMIT_BURST=30,
        TTS_CHUNK_MAX_CHARS=100,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        creds_path = settings.resolved_secrets_dir / "bootstrap_credentials.json"
        creds = json.loads(creds_path.read_text(encoding="utf-8"))
        yield client, creds["api_key"], creds["admin_api_key"]


def test_health_and_ready_public(client_and_keys):
    client, _, _ = client_and_keys
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] == "mock"
    assert body["loaded_models"] == ["indonesian"]
    assert "models_dir" in body

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True


def test_auth_enforcement(client_and_keys):
    client, api_key, _ = client_and_keys

    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer cbtts_invalid"}).status_code == 401

    r = client.get("/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    assert r.status_code == 200
    model_ids = [m["id"] for m in r.json()["models"]]
    assert "chatterbox-indonesian" in model_ids
    assert "chatterbox-english" in model_ids
    assert "chatterbox-multilingual" in model_ids

    r_sp = client.get("/v1/speakers", headers={"X-API-Key": api_key})
    assert r_sp.status_code == 200
    assert "indonesian_speaker" in r_sp.json()["builtin"]


def test_indonesian_tts_and_exaggeration(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}

    r = client.post(
        "/v1/tts/indonesian",
        headers=headers,
        json={
            "text": "Bahwa sesungguhnya kemerdekaan itu ialah hak segala bangsa.",
            "exaggeration": 0.75,
            "cfg_weight": 0.4,
            "response_format": "wav",
        },
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["X-TTS-Model"] == "indonesian"
    assert r.headers["X-TTS-Model-Repo"] == "grandhigh/Chatterbox-TTS-Indonesian"
    assert r.headers["X-TTS-Language"] == "id"
    assert r.headers["X-TTS-Exaggeration"] == "0.75"
    assert r.headers["X-TTS-CFG-Weight"] == "0.4"
    assert len(r.content) > 1000


def test_multilingual_routing_and_multiformat_and_chunking(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}

    long_text = (
        "Kalimat pertama ini cukup panjang untuk menguji pemecahan otomatis pada Chatterbox TTS. "
        "Kalimat kedua melanjutkan paragraf dengan jeda alami antar kalimat. "
        "Kalimat ketiga memastikan chunker membagi teks secara rapi."
    )
    for fmt, expected_mime in [
        ("wav", "audio/wav"),
        ("mp3", "audio/mpeg"),
        ("flac", "audio/flac"),
        ("ogg", "audio/ogg"),
        ("pcm", "audio/pcm"),
    ]:
        r = client.post(
            "/v1/tts/synthesize",
            headers=headers,
            json={
                "text": long_text,
                "language": "id",
                "response_format": fmt,
                "speed": 1.05,
            },
        )
        assert r.status_code == 200, f"Format {fmt} failed: {r.text}"
        assert r.headers["content-type"] == expected_mime
        assert r.headers["X-TTS-Model"] == "indonesian"
        assert int(r.headers["X-TTS-Chunks"]) >= 2
        assert len(r.content) > 500

    # Japanese -> multilingual
    r_ja = client.post(
        "/v1/tts/synthesize",
        headers=headers,
        json={"text": "こんにちは、世界。", "language": "ja", "response_format": "wav"},
    )
    assert r_ja.status_code == 200
    assert r_ja.headers["X-TTS-Model"] == "multilingual"
    assert r_ja.headers["X-TTS-Language"] == "ja"

    # English -> english
    r_en = client.post(
        "/v1/tts/synthesize",
        headers=headers,
        json={"text": "Hello from Chatterbox English.", "language": "en", "response_format": "wav"},
    )
    assert r_en.status_code == 200
    assert r_en.headers["X-TTS-Model"] == "english"


def test_voice_clone_oneshot_and_profiles_and_openai_compat(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}
    wav_bytes = _make_sample_wav_bytes(duration_sec=2.5)

    # 1. One-shot upload (Indonesian, no ref_text needed!)
    r_up = client.post(
        "/v1/tts/voice-clone/upload",
        headers=headers,
        data={
            "text": "Halo, ini kloning suara sekali pakai Bahasa Indonesia.",
            "language": "id",
            "exaggeration": "0.65",
            "response_format": "wav",
        },
        files={"ref_audio": ("ref.wav", wav_bytes, "audio/wav")},
    )
    assert r_up.status_code == 200
    assert r_up.headers["X-TTS-Model"] == "indonesian"
    assert r_up.headers["X-TTS-Voice"] == "oneshot_clone"
    assert len(r_up.content) > 1000

    # 2. One-shot JSON base64
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    r_b64 = client.post(
        "/v1/tts/voice-clone",
        headers=headers,
        json={
            "text": "Kloning suara menggunakan base64.",
            "ref_audio_base64": b64,
            "language": "id",
            "response_format": "wav",
        },
    )
    assert r_b64.status_code == 200
    assert r_b64.headers["X-TTS-Model"] == "indonesian"

    # 3. Persistent voice profile CRUD
    create = client.post(
        "/v1/voices",
        headers=headers,
        data={
            "name": "Suara Narator ID",
            "description": "Profil suara Bahasa Indonesia",
            "language": "id",
            "default_exaggeration": "0.6",
        },
        files={"ref_audio": ("narrator.wav", wav_bytes, "audio/wav")},
    )
    assert create.status_code == 201
    voice = create.json()
    voice_id = voice["voice_id"]
    assert voice["name"] == "Suara Narator ID"

    listing = client.get("/v1/voices", headers=headers)
    assert listing.status_code == 200
    assert listing.json()["total"] == 1

    # Synthesize by voice_id
    r_clone = client.post(
        "/v1/tts/voice-clone",
        headers=headers,
        json={
            "text": "Halo semuanya, ini suara dari profil tersimpan.",
            "voice_id": voice_id,
            "language": "id",
            "response_format": "wav",
        },
    )
    assert r_clone.status_code == 200
    assert r_clone.headers["X-TTS-Voice"] == voice_id
    assert r_clone.headers["X-TTS-Model"] == "indonesian"

    # OpenAI /v1/audio/speech with cloned voice_id
    r_oai = client.post(
        "/v1/audio/speech",
        headers=headers,
        json={
            "model": "chatterbox-indonesian",
            "voice": voice_id,
            "input": "Tes OpenAI SDK drop-in dengan voice clone Bahasa Indonesia.",
            "response_format": "mp3",
        },
    )
    assert r_oai.status_code == 200
    assert r_oai.headers["content-type"] == "audio/mpeg"
    assert r_oai.headers["X-TTS-Voice"] == voice_id

    # Delete voice
    deleted = client.delete(f"/v1/voices/{voice_id}", headers=headers)
    assert deleted.status_code == 200
    assert client.get(f"/v1/voices/{voice_id}", headers=headers).status_code == 404


def test_emotions_and_inline_tags(client_and_keys):
    client, api_key, _ = client_and_keys
    headers = {"Authorization": f"Bearer {api_key}"}

    r_list = client.get("/v1/emotions", headers=headers)
    assert r_list.status_code == 200
    assert r_list.json()["total"] >= 30

    r_tag = client.post(
        "/v1/tts/indonesian",
        headers=headers,
        json={
            "text": "[sedih:high] Aku sangat kecewa hari ini. [antusias] Tapi besok kita bangkit! [/] Normal kembali.",
            "response_format": "wav",
        },
    )
    assert r_tag.status_code == 200
    assert "sad:high" in r_tag.headers["X-TTS-Emotion"]
    assert "excited" in r_tag.headers["X-TTS-Emotion"]


def test_admin_key_lifecycle(client_and_keys):
    client, api_key, admin_key = client_and_keys

    assert client.get("/v1/admin/keys", headers={"Authorization": f"Bearer {api_key}"}).status_code == 403

    admin_headers = {"Authorization": f"Bearer {admin_key}"}
    r_new = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={"name": "whatsapp-bot", "role": "client", "rate_limit_rpm": 30},
    )
    assert r_new.status_code == 201
    new_key = r_new.json()["api_key"]
    new_key_id = r_new.json()["key_id"]

    assert client.get("/v1/models", headers={"Authorization": f"Bearer {new_key}"}).status_code == 200
    assert client.delete(f"/v1/admin/keys/{new_key_id}", headers=admin_headers).status_code == 200
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {new_key}"}).status_code == 401


def test_text_chunker_boundaries():
    text = "Kalimat pertama selesai. Kalimat kedua juga cukup panjang untuk dipecah! Kalimat ketiga pendek."
    chunks = split_text_chunks(text, max_chars=55)
    assert len(chunks) >= 2
    assert all(len(c) <= 55 for c in chunks)


def test_clone_non_leaf_conditionals_safe():
    from dataclasses import dataclass
    import torch
    from app.core.model_manager import ModelManager

    @dataclass
    class _FakeT3Cond:
        speaker_emb: torch.Tensor
        emotion_adv: torch.Tensor

    @dataclass
    class _FakeConds:
        t3: _FakeT3Cond
        gen: dict

    base = torch.randn(1, 8, requires_grad=True)
    non_leaf = base * 2.0  # non-leaf tensor that breaks copy.deepcopy()
    conds = _FakeConds(
        t3=_FakeT3Cond(speaker_emb=non_leaf, emotion_adv=torch.ones(1, 1, 1) * 0.5),
        gen={"embedding": non_leaf + 1.0, "meta": "ok"},
    )
    cloned = ModelManager._clone_conds_to_device(ModelManager, conds, device="cpu")
    assert torch.allclose(cloned.t3.speaker_emb, non_leaf.detach())
    assert torch.allclose(cloned.gen["embedding"], (non_leaf + 1.0).detach())
    assert cloned.gen["meta"] == "ok"

