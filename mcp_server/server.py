#!/usr/bin/env python3
"""
Thin MCP Server wrapper for Chatterbox-TTS Indonesian Production Runtime.

Connects AI Agents (Antigravity, Claude Desktop, Cursor, etc.) to your remote
Colab / GPU Chatterbox-TTS HTTP API using `TTS_BASE_URL` and `TTS_API_KEY`.

Supports:
  - Bahasa Indonesia (`grandhigh/Chatterbox-TTS-Indonesian`)
  - English (`ResembleAI/chatterbox`) & 23-Language Multilingual (`ChatterboxMultilingualTTS`)
  - Zero-Shot & Persistent Voice Cloning (NO reference transcript required!)
  - Direct Chatterbox `exaggeration` & `cfg_weight` + 40+ Emotion Presets & Inline `[emotion]` Tags
  - Dynamic BASE_URL / API_KEY updates at runtime via `tts_configure`

Run:
  python3 mcp_server/server.py
  python3 mcp_server/server.py --transport streamable-http --host 127.0.0.1 --port 8001
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import httpx

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONN_FILE = PROJECT_ROOT / "data" / "secrets" / "runtime_connection.json"

_RUNTIME_CONFIG: Dict[str, str] = {}


def _local_config_path() -> Path:
    custom = os.getenv("TTS_LOCAL_CONFIG_PATH", "").strip()
    if custom:
        return Path(custom).expanduser().resolve()
    return (Path.home() / ".config" / "chatterbox-tts-mcp" / "connection.json").resolve()


def _is_placeholder(value: str) -> bool:
    v = value.strip()
    if not v:
        return True
    upper = v.upper()
    return any(
        marker in upper
        for marker in ("GANTI-DENGAN", "GANTI_DENGAN", "REPLACE_WITH", "<YOUR-", "<BASE_URL>", "<API_KEY>")
    )


def _normalize_base_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    for suffix in ("/docs", "/health", "/v1"):
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)].rstrip("/")
    return clean


def _mask_api_key(api_key: str) -> str:
    if not api_key:
        return ""
    if len(api_key) <= 12:
        return "***"
    return f"{api_key[:10]}...{api_key[-4:]}"


def _read_json_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_local_config(base_url: str, api_key: str) -> Path:
    cfg_path = _local_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_url": base_url,
        "api_key": api_key,
        "updated_at": int(time.time()),
    }
    cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        cfg_path.chmod(0o600)
    except OSError:
        pass
    return cfg_path


def _resolve_connection(
    base_url_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> tuple[str, str, float]:
    """
    Load (base_url, api_key, timeout) with dynamic priority:
      1. Explicit per-call override (base_url / api_key argument)
      2. Active runtime override set via `tts_configure`
      3. Saved local config (~/.config/chatterbox-tts-mcp/connection.json)
      4. Optional synced connection file (TTS_CONNECTION_FILE)
      5. Environment variables (TTS_BASE_URL / TTS_API_KEY)
      6. Project runtime_connection.json fallback
    """
    timeout = float(os.getenv("TTS_TIMEOUT", "240"))
    saved = _read_json_file(_local_config_path())

    synced_path_raw = os.getenv("TTS_CONNECTION_FILE", "").strip()
    synced = _read_json_file(Path(synced_path_raw).expanduser()) if synced_path_raw else {}
    default_conn = _read_json_file(DEFAULT_CONN_FILE)

    base_candidates = [
        base_url_override or "",
        _RUNTIME_CONFIG.get("base_url", ""),
        str(saved.get("base_url") or ""),
        str(synced.get("api_url") or synced.get("base_url") or ""),
        os.getenv("TTS_BASE_URL", ""),
        str(default_conn.get("api_url") or default_conn.get("local_url") or ""),
    ]
    key_candidates = [
        api_key_override or "",
        _RUNTIME_CONFIG.get("api_key", ""),
        str(saved.get("api_key") or ""),
        str(synced.get("api_key") or ""),
        os.getenv("TTS_API_KEY", ""),
        str(default_conn.get("api_key") or ""),
    ]

    base_url = next((_normalize_base_url(c) for c in base_candidates if not _is_placeholder(c)), "")
    api_key = next((c.strip() for c in key_candidates if not _is_placeholder(c)), "")

    if not base_url:
        raise RuntimeError(
            "TTS_BASE_URL belum dikonfigurasi. Panggil tool `tts_configure(base_url=..., api_key=...)` "
            "dengan URL ngrok & API Key terbaru dari Colab, atau kirim langsung parameter `base_url` dan `api_key`."
        )
    return base_url, api_key, timeout


def _build_client(
    client_override: Optional[httpx.Client] = None,
    base_url_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> tuple[httpx.Client, bool, Dict[str, str]]:
    if client_override is not None:
        _, api_key, _ = _resolve_connection(base_url_override, api_key_override)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        return client_override, False, headers

    base_url, api_key, timeout = _resolve_connection(base_url_override, api_key_override)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    client = httpx.Client(
        base_url=base_url,
        headers={"ngrok-skip-browser-warning": "true"},
        timeout=timeout,
        follow_redirects=True,
    )
    return client, True, headers


def _get_client(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[httpx.Client, bool, Dict[str, str]]:
    if base_url is None and api_key is None:
        return _build_client()
    return _build_client(base_url_override=base_url, api_key_override=api_key)


def _resolve_output_path(output_path: Optional[str], prefix: str, fmt: str) -> Path:
    if output_path and output_path.strip():
        target = Path(output_path).expanduser().resolve()
    else:
        out_dir = Path(
            os.getenv("TTS_OUTPUT_DIR", str(PROJECT_ROOT / "data" / "tmp" / "mcp_outputs"))
        ).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        target = out_dir / f"{prefix}_{ts}.{fmt}"
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _save_audio_result(
    resp: httpx.Response,
    output_path: Optional[str],
    prefix: str,
    fmt: str,
    return_base64: bool = False,
) -> Dict[str, Any]:
    resp.raise_for_status()
    target = _resolve_output_path(output_path, prefix=prefix, fmt=fmt)
    target.write_bytes(resp.content)
    result: Dict[str, Any] = {
        "saved_path": str(target),
        "bytes": len(resp.content),
        "format": fmt,
        "content_type": resp.headers.get("content-type"),
        "model": resp.headers.get("X-TTS-Model"),
        "model_repo": resp.headers.get("X-TTS-Model-Repo"),
        "voice": resp.headers.get("X-TTS-Voice"),
        "language": resp.headers.get("X-TTS-Language"),
        "sample_rate": resp.headers.get("X-TTS-Sample-Rate"),
        "chunks": resp.headers.get("X-TTS-Chunks"),
        "latency_ms": resp.headers.get("X-TTS-Latency-Ms"),
        "exaggeration": resp.headers.get("X-TTS-Exaggeration"),
        "cfg_weight": resp.headers.get("X-TTS-CFG-Weight"),
        "emotion": resp.headers.get("X-TTS-Emotion"),
        "normalized": resp.headers.get("X-TTS-Normalized"),
        "models_used": resp.headers.get("X-TTS-Models-Used"),
    }
    if return_base64:
        result["audio_base64"] = base64.b64encode(resp.content).decode("ascii")
    return result


mcp = _MCPServer(
    name="chatterbox-tts-runtime",
    instructions=(
        "MCP wrapper for Chatterbox-TTS Indonesian Production API "
        "(`grandhigh/Chatterbox-TTS-Indonesian`, English `ResembleAI/chatterbox`, 23-Language Multilingual, "
        "`ResembleAI/chatterbox-turbo` native paralinguistics, and Zero-Shot/Profile Voice Cloning without needing transcripts).\n"
        "KEY CAPABILITIES:\n"
        "1. Dynamic Connection: Call `tts_configure(base_url, api_key)` anytime to update Colab ngrok URL/key without restarting.\n"
        "2. Automatic Indonesian Text Normalization (ON by default — pass raw text directly, do NOT spell out numbers manually!): "
        "auto-normalizes numbers (`2026`, `150.000`, `3,14`, `5-10`, `ke-2`, `v3.13`), currencies (`Rp.`, `IDR`, `$`, `US$`, `€`, `£`, `¥`, `₩`, `RM`, `Rp 50rb`, `Rp 1,5jt`, `$2.5M`), "
        "percentages (`25%`), temperatures (`36,5°C`), times (`08:30 WIB`), units (`GB`, `Mbps`, `km/jam`), symbols, "
        "and embedded English/foreign loanwords & case-sensitive acronyms (`file`, `one-shot`, `MCP`, `API` vs lowercase `api`, plus 126k+ CMUdict G2P & custom `data/pronunciation_dict.json`). "
        "Use `tts_preview_normalize` to inspect normalization/segmentation before synthesis, or override per call via `normalize_text`/`pronounce_foreign`/`code_switch`.\n"
        "3. Hybrid Multi-Model Code-Switching: 1-3 word loanwords stay smooth on the Indonesian model via phonetic respelling; "
        "full English sentences (>=4 words) or explicit inline tags (`[en]...[/en]`, `[ja]...[/ja]`, `[ar]...[/ar]`, `[lang:fr]...[/lang]`) "
        "automatically switch to the native language model using the SAME cloned voice.\n"
        "4. 40+ Emotion Modifiers & Native Paralinguistic Sound Events (`ChatterboxTurboTTS`): "
        "Embed real vocal sound events rendered in the exact cloned voice: `[tawa]`/`[laugh]`, `[terkekeh]`/`[chuckle]`, "
        "`[hela_napas]`/`[sigh]`, `[terkesiap]`/`[gasp]`, `[isak]`/`[sesenggukan]`/`[sniff]`, `[batuk]`/`[cough]`, "
        "`[mengerang]`/`[groan]`, `[ssst]`/`[shush]`, `[berdehem]`/`[clear throat]`. "
        "Combine with speech emotion/style modifiers (`[senang]`, `[sedih:high]`, `[marah]`, `[berteriak]`, `[menangis]`, `[berbisik]`, `[ramah]`, `[/]` to reset) "
        "or direct `exaggeration` (0.0-2.0) & `cfg_weight` (0.0-1.0). Call `tts_list_emotions` to see the full catalog.\n"
        "5. Voice Cloning: Pass `voice_id` (or voice name like `'bram'`, `'cahaya'`) OR one-shot `ref_audio_path` to `tts_voice_clone`."
    ),
)


@mcp.tool()
def tts_configure(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    save: bool = True,
    verify: bool = True,
) -> Dict[str, Any]:
    """
    Dynamically set or update the Chatterbox-TTS server `base_url` and/or `api_key` at runtime
    without restarting Antigravity or editing `mcp_config.json`.
    """
    if not base_url and not api_key:
        raise ValueError("Provide at least one of 'base_url' or 'api_key'.")

    if base_url is not None:
        cleaned_url = _normalize_base_url(base_url)
        if not cleaned_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        _RUNTIME_CONFIG["base_url"] = cleaned_url

    if api_key is not None and api_key.strip():
        _RUNTIME_CONFIG["api_key"] = api_key.strip()

    resolved_url, resolved_key, _ = _resolve_connection()

    saved_path: Optional[str] = None
    if save:
        saved_path = str(_save_local_config(resolved_url, resolved_key))

    result: Dict[str, Any] = {
        "configured": True,
        "base_url": resolved_url,
        "api_key_set": bool(resolved_key),
        "api_key_masked": _mask_api_key(resolved_key),
        "saved_to": saved_path,
    }

    if verify:
        client, should_close, _ = _get_client(resolved_url, resolved_key or None)
        try:
            resp = client.get("/health")
            resp.raise_for_status()
            result["health"] = resp.json()
        finally:
            if should_close:
                client.close()

    return result


@mcp.tool()
def tts_get_config() -> Dict[str, Any]:
    """Show the currently active Chatterbox-TTS `base_url` and masked `api_key` configuration."""
    cfg_path = _local_config_path()
    try:
        resolved_url, resolved_key, timeout = _resolve_connection()
        return {
            "configured": True,
            "base_url": resolved_url,
            "api_key_set": bool(resolved_key),
            "api_key_masked": _mask_api_key(resolved_key),
            "timeout_seconds": timeout,
            "local_config_path": str(cfg_path),
            "local_config_exists": cfg_path.exists(),
        }
    except RuntimeError as exc:
        return {
            "configured": False,
            "error": str(exc),
            "local_config_path": str(cfg_path),
            "local_config_exists": cfg_path.exists(),
        }


@mcp.tool()
def tts_health(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Check health, GPU status, Drive models directory, loaded models, and queue depth."""
    client, should_close, _ = _get_client(base_url, api_key)
    try:
        resp = client.get("/health")
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_list_models_and_speakers(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """List available Chatterbox-TTS models, built-in speakers, supported languages, and cloned voice profiles."""
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        r_models = client.get("/v1/models", headers=headers)
        r_models.raise_for_status()
        r_speakers = client.get("/v1/speakers", headers=headers)
        r_speakers.raise_for_status()
        return {
            "models": r_models.json().get("models", []),
            "speakers": r_speakers.json(),
        }
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_list_emotions(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    List all 40+ supported speech emotion presets (EN + Bahasa Indonesia aliases),
    all 9 native Chatterbox-Turbo paralinguistic sound events (`[tawa]`/`[laugh]`, `[terkekeh]`/`[chuckle]`,
    `[hela_napas]`/`[sigh]`, `[terkesiap]`/`[gasp]`, `[isak]`/`[sniff]`, `[batuk]`/`[cough]`,
    `[mengerang]`/`[groan]`, `[ssst]`/`[shush]`, `[berdehem]`/`[clear throat]`), and native controls.
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        resp = client.get("/v1/emotions", headers=headers)
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_preview_normalize(
    text: str,
    language: str = "id",
    normalize_text: Optional[bool] = None,
    pronounce_foreign: Optional[bool] = None,
    code_switch: Optional[bool] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Preview automatic number/currency normalization, loanword phoneticization, and language code-switching."""
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        payload: Dict[str, Any] = {"text": text, "language": language}
        if normalize_text is not None:
            payload["normalize_text"] = normalize_text
        if pronounce_foreign is not None:
            payload["pronounce_foreign"] = pronounce_foreign
        if code_switch is not None:
            payload["code_switch"] = code_switch
        resp = client.post("/v1/text/normalize", headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_indonesian(
    text: str,
    voice_id: Optional[str] = None,
    exaggeration: Optional[float] = None,
    cfg_weight: Optional[float] = None,
    emotion: Optional[str] = None,
    intensity: Optional[Literal["low", "medium", "high"]] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    normalize_text: Optional[bool] = None,
    pronounce_foreign: Optional[bool] = None,
    code_switch: Optional[bool] = None,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize natural Bahasa Indonesia speech using `grandhigh/Chatterbox-TTS-Indonesian`.
    Pass raw text directly (no manual number/currency spelling needed): auto-normalizes numbers,
    currencies (Rp./$/€/etc.), percentages, units, and English loanwords/acronyms.
    Supports `voice_id`/name, `exaggeration`/`cfg_weight`, `emotion`/`intensity`, inline `[emotion]` tags
    (e.g. `[berteriak]`, `[menangis]`, `[berbisik]`, `[/]`), native paralinguistic sound events
    (`[tawa]`, `[terkekeh]`, `[hela_napas]`, `[terkesiap]`, `[isak]`, `[batuk]`, `[mengerang]`, `[ssst]`, `[berdehem]`),
    and hybrid bilingual `[en]...[/en]` / auto code-switching.
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        payload: Dict[str, Any] = {
            "text": text,
            "model": "chatterbox-indonesian",
            "language": "id",
            "response_format": response_format,
            "speed": speed,
        }
        if voice_id:
            payload["voice"] = voice_id
        if exaggeration is not None:
            payload["exaggeration"] = exaggeration
        if cfg_weight is not None:
            payload["cfg_weight"] = cfg_weight
        if emotion:
            payload["emotion"] = emotion
        if intensity:
            payload["intensity"] = intensity
        if normalize_text is not None:
            payload["normalize_text"] = normalize_text
        if pronounce_foreign is not None:
            payload["pronounce_foreign"] = pronounce_foreign
        if code_switch is not None:
            payload["code_switch"] = code_switch

        resp = client.post("/v1/tts/indonesian", headers=headers, json=payload)
        return _save_audio_result(
            resp, output_path=output_path, prefix="chatterbox_id", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_synthesize(
    text: str,
    language: str = "id",
    model: str = "auto",
    voice: Optional[str] = None,
    exaggeration: Optional[float] = None,
    cfg_weight: Optional[float] = None,
    emotion: Optional[str] = None,
    intensity: Optional[Literal["low", "medium", "high"]] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    normalize_text: Optional[bool] = None,
    pronounce_foreign: Optional[bool] = None,
    code_switch: Optional[bool] = None,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize speech in Bahasa Indonesia (`id`), English (`en`), or 23 Multilingual languages
    (`ar`, `de`, `es`, `fr`, `hi`, `it`, `ja`, `ko`, `ms`, `pt`, `ru`, `zh`, etc.) with optional
    registered `voice` profile, `exaggeration`, `cfg_weight`, and `emotion` presets.
    """
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        payload: Dict[str, Any] = {
            "text": text,
            "model": model,
            "language": language,
            "response_format": response_format,
            "speed": speed,
        }
        if voice:
            payload["voice"] = voice
        if exaggeration is not None:
            payload["exaggeration"] = exaggeration
        if cfg_weight is not None:
            payload["cfg_weight"] = cfg_weight
        if emotion:
            payload["emotion"] = emotion
        if intensity:
            payload["intensity"] = intensity
        if normalize_text is not None:
            payload["normalize_text"] = normalize_text
        if pronounce_foreign is not None:
            payload["pronounce_foreign"] = pronounce_foreign
        if code_switch is not None:
            payload["code_switch"] = code_switch

        resp = client.post("/v1/tts/synthesize", headers=headers, json=payload)
        return _save_audio_result(
            resp, output_path=output_path, prefix="chatterbox_tts", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_register_voice(
    name: str,
    ref_audio_path: str,
    language: str = "id",
    description: Optional[str] = None,
    default_exaggeration: float = 0.5,
    default_cfg_weight: float = 0.5,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Register a reusable cloned voice profile from a local 5-15s audio file (WAV/MP3/OGG/FLAC/M4A).
    Chatterbox-TTS performs zero-shot cloning directly from audio (no transcript needed!).
    Returns `voice_id` which can be reused across `tts_voice_clone`, `tts_indonesian`, and `tts_synthesize`.
    """
    audio_file = Path(ref_audio_path).expanduser().resolve()
    if not audio_file.exists():
        raise FileNotFoundError(f"Reference audio file not found: {audio_file}")

    client, should_close, headers = _get_client(base_url, api_key)
    try:
        data: Dict[str, str] = {
            "name": name,
            "language": language,
            "default_exaggeration": str(default_exaggeration),
            "default_cfg_weight": str(default_cfg_weight),
        }
        if description:
            data["description"] = description
        with open(audio_file, "rb") as fh:
            resp = client.post(
                "/v1/voices",
                headers=headers,
                data=data,
                files={"ref_audio": (audio_file.name, fh, "application/octet-stream")},
            )
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_voice_clone(
    text: str,
    voice_id: Optional[str] = None,
    ref_audio_path: Optional[str] = None,
    language: str = "id",
    model: str = "auto",
    exaggeration: Optional[float] = None,
    cfg_weight: Optional[float] = None,
    emotion: Optional[str] = None,
    intensity: Optional[Literal["low", "medium", "high"]] = None,
    response_format: Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"] = "wav",
    speed: float = 1.0,
    normalize_text: Optional[bool] = None,
    pronounce_foreign: Optional[bool] = None,
    code_switch: Optional[bool] = None,
    output_path: Optional[str] = None,
    return_base64: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize speech using Chatterbox Zero-Shot or Profile Voice Cloning (default Bahasa Indonesia).
    Provide EITHER `voice_id` (registered ID or voice name e.g. 'bram', 'cahaya') OR `ref_audio_path` (one-shot local audio file).
    Supports raw numbers/currencies (`Rp. 150.000`, `$10`, `25%`), auto foreign loanword pronunciation,
    hybrid bilingual `[en]...[/en]` / auto code-switching, inline `[emotion]` modifiers (`[berteriak]`, `[menangis]`, `[berbisik]`),
    and real cloned-voice paralinguistic sound events (`[tawa]`, `[terkekeh]`, `[hela_napas]`, `[terkesiap]`, `[isak]`, `[batuk]`, `[mengerang]`, `[ssst]`, `[berdehem]`).
    """
    if bool(voice_id) == bool(ref_audio_path):
        raise ValueError("Provide exactly one of 'voice_id' or 'ref_audio_path'.")

    client, should_close, headers = _get_client(base_url, api_key)
    try:
        if voice_id:
            payload: Dict[str, Any] = {
                "text": text,
                "voice_id": voice_id,
                "model": model,
                "language": language,
                "response_format": response_format,
                "speed": speed,
            }
            if exaggeration is not None:
                payload["exaggeration"] = exaggeration
            if cfg_weight is not None:
                payload["cfg_weight"] = cfg_weight
            if emotion:
                payload["emotion"] = emotion
            if intensity:
                payload["intensity"] = intensity
            if normalize_text is not None:
                payload["normalize_text"] = normalize_text
            if pronounce_foreign is not None:
                payload["pronounce_foreign"] = pronounce_foreign
            if code_switch is not None:
                payload["code_switch"] = code_switch
            resp = client.post("/v1/tts/voice-clone", headers=headers, json=payload)
        else:
            assert ref_audio_path is not None
            audio_file = Path(ref_audio_path).expanduser().resolve()
            if not audio_file.exists():
                raise FileNotFoundError(f"Reference audio file not found: {audio_file}")
            form: Dict[str, str] = {
                "text": text,
                "model": model,
                "language": language,
                "response_format": response_format,
                "speed": str(speed),
            }
            if exaggeration is not None:
                form["exaggeration"] = str(exaggeration)
            if cfg_weight is not None:
                form["cfg_weight"] = str(cfg_weight)
            if emotion:
                form["emotion"] = emotion
            if intensity:
                form["intensity"] = intensity
            if normalize_text is not None:
                form["normalize_text"] = "true" if normalize_text else "false"
            if pronounce_foreign is not None:
                form["pronounce_foreign"] = "true" if pronounce_foreign else "false"
            if code_switch is not None:
                form["code_switch"] = "true" if code_switch else "false"
            with open(audio_file, "rb") as fh:
                resp = client.post(
                    "/v1/tts/voice-clone/upload",
                    headers=headers,
                    data=form,
                    files={"ref_audio": (audio_file.name, fh, "application/octet-stream")},
                )
        return _save_audio_result(
            resp, output_path=output_path, prefix="chatterbox_clone", fmt=response_format, return_base64=return_base64
        )
    finally:
        if should_close:
            client.close()


@mcp.tool()
def tts_delete_voice(
    voice_id: str,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete a registered cloned voice profile by its `voice_id`."""
    client, should_close, headers = _get_client(base_url, api_key)
    try:
        resp = client.delete(f"/v1/voices/{voice_id}", headers=headers)
        resp.raise_for_status()
        return resp.json()
    finally:
        if should_close:
            client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Chatterbox-TTS Indonesian MCP Server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
