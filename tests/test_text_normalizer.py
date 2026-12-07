"""Comprehensive tests for Indonesian number/currency normalization, loanword phoneticization, and hybrid code-switching."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.core.text_normalizer import (
    CustomPronunciationDict,
    int_to_indonesian,
    normalize_for_tts,
    normalize_foreign_loanwords_id,
    normalize_numbers_and_symbols_id,
    split_language_segments,
)
from app.main import create_app


def test_indonesian_integers_and_grammar():
    assert int_to_indonesian(0) == "nol"
    assert int_to_indonesian(11) == "sebelas"
    assert int_to_indonesian(100) == "seratus"
    assert int_to_indonesian(1000) == "seribu"
    assert int_to_indonesian(1150) == "seribu seratus lima puluh"
    assert int_to_indonesian(150000) == "seratus lima puluh ribu"
    assert int_to_indonesian(2026) == "dua ribu dua puluh enam"
    assert int_to_indonesian(1250000) == "satu juta dua ratus lima puluh ribu"
    assert int_to_indonesian(-42) == "minus empat puluh dua"


def test_currencies_percentages_units_and_numbers():
    s1 = normalize_numbers_and_symbols_id(
        "Harga paket ini Rp. 150.000 atau $10, diskon 25% di tahun 2026."
    )
    assert "seratus lima puluh ribu rupiah" in s1
    assert "sepuluh dolar," in s1
    assert "dua puluh lima persen" in s1
    assert "dua ribu dua puluh enam." in s1

    s2 = normalize_numbers_and_symbols_id(
        "Total Rp 1.250.000,00 setara US$79.99, €72,50, £20, ¥1000, dan RM 100."
    )
    assert "satu juta dua ratus lima puluh ribu rupiah" in s2
    assert "tujuh puluh sembilan dolar Amerika sembilan puluh sembilan sen" in s2
    assert "tujuh puluh dua euro lima puluh sen" in s2
    assert "dua puluh poundsterling" in s2
    assert "seribu yen" in s2
    assert "seratus ringgit" in s2

    s3 = normalize_numbers_and_symbols_id("Promo Rp 50rb, Rp 1,5jt, Rp 2M, dan $2.5M atau 500 USD.")
    assert "lima puluh ribu rupiah" in s3
    assert "satu koma lima juta rupiah" in s3
    assert "dua miliar rupiah" in s3
    assert "dua koma lima juta dolar" in s3
    assert "lima ratus dolar Amerika" in s3

    s4 = normalize_numbers_and_symbols_id("Suhu 36,5°C pukul 08:30 WIB, file 2,5 GB v3.13.")
    assert "tiga puluh enam koma lima derajat celsius" in s4
    assert "pukul delapan lewat tiga puluh we i be" in s4
    assert "dua koma lima gigabait" in s4
    assert "versi tiga titik tiga belas" in s4


def test_foreign_loanwords_acronyms_and_zero_indonesian_false_positives():
    # Loanwords + acronyms
    s1 = normalize_foreign_loanwords_id(
        "Ini hasil kloning suara one-shot lewat MCP dari file audio referensi."
    )
    assert "wan syot" in s1
    assert "em si pi" in s1
    assert "fail" in s1
    assert "kloning suara" in s1
    assert "referensi" in s1

    # Case-sensitive acronym: 'API' -> 'e pi ai', lowercase 'api' stays 'api'
    s2 = normalize_foreign_loanwords_id("Awas api unggun di halaman, bukan API server!")
    assert "Awas api unggun" in s2
    assert "bukan e pi ai server!" in s2

    # Pure Indonesian sentence must remain 100% untouched
    pure_id = "Saya makan nasi di warung dekat rumah bersama teman-teman hari ini."
    assert normalize_for_tts(pure_id, language="id") == pure_id


def test_custom_pronunciation_dict_override(tmp_path: Path):
    dict_file = tmp_path / "pronunciation_dict.json"
    dict_file.write_text(
        json.dumps({"_comment": "ignored", "Verihubs": "veri habs", "OpenClaw": "open klo"}),
        encoding="utf-8",
    )
    loader = CustomPronunciationDict(dict_file)
    res = normalize_for_tts("Demo Verihubs dan OpenClaw.", language="id", custom_dict=loader.get())
    assert "veri habs" in res
    assert "open klo" in res


def test_hybrid_code_switching_explicit_and_auto():
    # Explicit inline tags
    segs1 = split_language_segments(
        "Halo Indonesia. [en] Welcome to our server. [/en] Terima kasih.",
        default_language="id",
        auto_code_switch=True,
    )
    assert [(s.language, s.explicit) for s in segs1] == [("id", False), ("en", True), ("id", False)]
    assert segs1[1].text == "Welcome to our server."

    # Auto-detect full English sentence vs short loanword insertion
    segs2 = split_language_segments(
        "Halo semuanya, kirim file one-shot ini lewat MCP. Today we are testing seamless bilingual voice cloning in English.",
        default_language="id",
        auto_code_switch=True,
    )
    assert len(segs2) == 2
    assert segs2[0].language == "id"
    assert segs2[1].language == "en"


def test_api_normalize_endpoint_and_multimodel_synthesis(tmp_path: Path):
    settings = Settings(
        TTS_ENGINE_BACKEND="mock",
        TTS_DATA_DIR=str(tmp_path / "data"),
        TTS_MODELS_DIR=str(tmp_path / "models"),
        HF_HOME=str(tmp_path / "hf_cache"),
        TTS_PRELOAD_MODELS="none",
        TTS_API_KEY="cbtts_live_norm_test_key",
        TTS_ADMIN_API_KEY="cbtts_admin_norm_test_key",
    )
    app = create_app(settings)
    headers = {"Authorization": "Bearer cbtts_live_norm_test_key"}

    with TestClient(app) as client:
        # 1. Preview normalization endpoint
        r = client.post(
            "/v1/text/normalize",
            headers=headers,
            json={
                "text": "Harga Rp. 150.000 atau $10 untuk file one-shot. Today we are testing our English voice server.",
                "language": "id",
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "seratus lima puluh ribu rupiah" in data["normalized_text"]
        assert "sepuluh dolar" in data["normalized_text"]
        assert "fail" in data["normalized_text"]
        assert "wan syot" in data["normalized_text"]
        assert [s["model"] for s in data["segments"]] == ["indonesian", "english"]

        # 2. Live synthesis triggers hybrid multi-model execution & reports headers
        r2 = client.post(
            "/v1/tts/indonesian",
            headers=headers,
            json={
                "text": "Halo, harganya Rp. 50.000. [en] Welcome to our bilingual voice server. [/en]",
                "response_format": "wav",
            },
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-TTS-Normalized") == "true"
        assert r2.headers.get("X-TTS-Models-Used") == "indonesian,english"
        assert len(r2.content) > 1000
