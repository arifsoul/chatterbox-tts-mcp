"""Audio decoding, validation, normalization, stitching, and multi-format encoding."""

from __future__ import annotations

import base64
import io
import ipaddress
import logging
import shutil
import socket
import subprocess
import tempfile
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

TARGET_REF_SAMPLE_RATE = 24000

MIME_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
}


class AudioProcessingError(ValueError):
    """Raised when input audio is invalid, unsupported, or violates limits."""


def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise AudioProcessingError("Reference audio URL must be a valid http(s) URL.")
    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        raise AudioProcessingError("Localhost URLs are not permitted for reference audio.")
    try:
        infos = socket.getaddrinfo(hostname, None)
        for info in infos:
            ip_str = info[4][0]
            ip = ipaddress.ip_address(ip_str)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
            ):
                raise AudioProcessingError(
                    "Private or internal network URLs are not permitted for reference audio."
                )
    except socket.gaierror as exc:
        raise AudioProcessingError(f"Could not resolve URL host '{hostname}': {exc}") from exc


def decode_base64_audio(b64_data: str, max_bytes: int) -> bytes:
    raw_str = b64_data.strip()
    if raw_str.startswith("data:") and "," in raw_str:
        raw_str = raw_str.split(",", 1)[1]
    try:
        raw = base64.b64decode(raw_str, validate=True)
    except Exception as exc:
        raise AudioProcessingError(f"Invalid base64 reference audio: {exc}") from exc
    if not raw:
        raise AudioProcessingError("Decoded base64 audio is empty.")
    if len(raw) > max_bytes:
        raise AudioProcessingError(
            f"Reference audio exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )
    return raw


async def fetch_url_audio(url: str, max_bytes: int, timeout: float = 20.0) -> bytes:
    _validate_public_url(url)
    chunks: List[bytes] = []
    total = 0
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            async with client.stream("GET", url) as resp:
                resp.raise_for_status()
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise AudioProcessingError(
                            f"Downloaded reference audio exceeds {max_bytes // (1024 * 1024)} MB."
                        )
                    chunks.append(chunk)
    except AudioProcessingError:
        raise
    except Exception as exc:
        raise AudioProcessingError(f"Failed to download reference audio URL: {exc}") from exc

    data = b"".join(chunks)
    if not data:
        raise AudioProcessingError("Downloaded reference audio is empty.")
    return data


def load_and_normalize_reference_audio(
    raw_bytes: bytes,
    min_seconds: float = 1.0,
    max_seconds: float = 60.0,
    target_sr: int = TARGET_REF_SAMPLE_RATE,
) -> Tuple[np.ndarray, int, float]:
    """
    Decode arbitrary audio bytes (WAV, MP3, OGG, FLAC, M4A, WebM) into a clean
    mono float32 waveform at `target_sr` Hz and validate its duration.
    """
    if not raw_bytes:
        raise AudioProcessingError("Reference audio payload is empty.")

    wav: np.ndarray | None = None
    sr: int = target_sr

    try:
        data, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        wav = np.asarray(data, dtype=np.float32)
        sr = int(orig_sr)
    except Exception:
        wav = None

    if wav is None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise AudioProcessingError(
                "Unsupported audio container and ffmpeg is not installed on the server."
            )
        with tempfile.NamedTemporaryFile(suffix=".input", delete=True) as in_tmp, tempfile.NamedTemporaryFile(
            suffix=".wav", delete=True
        ) as out_tmp:
            in_tmp.write(raw_bytes)
            in_tmp.flush()
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                in_tmp.name,
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-f",
                "wav",
                out_tmp.name,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise AudioProcessingError(
                    f"Unable to decode reference audio with ffmpeg: {proc.stderr[-300:]}"
                )
            data, orig_sr = sf.read(out_tmp.name, dtype="float32", always_2d=False)
            wav = np.asarray(data, dtype=np.float32)
            sr = int(orig_sr)

    if wav.ndim > 1:
        wav = np.mean(wav, axis=1, dtype=np.float32)

    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr

    duration = float(len(wav)) / float(sr) if sr > 0 else 0.0
    if duration < min_seconds:
        raise AudioProcessingError(
            f"Reference audio is too short ({duration:.2f}s). Minimum is {min_seconds:.1f}s (5-15s recommended)."
        )
    if duration > max_seconds:
        raise AudioProcessingError(
            f"Reference audio is too long ({duration:.2f}s). Maximum allowed is {max_seconds:.1f}s."
        )

    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak < 1e-5:
        raise AudioProcessingError("Reference audio appears to be completely silent.")
    if peak > 0.98:
        wav = (wav / peak) * 0.95

    return wav, sr, round(duration, 3)


def trim_speech_chunk_edges(
    wav: np.ndarray,
    sample_rate: int,
    *,
    top_db: float = 36.0,
    pad_ms: int = 28,
) -> np.ndarray:
    """Trim excessive dead silence at speech chunk edges while keeping a soft natural breath cushion."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(arr) < int(sample_rate * 0.15):
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.max(np.abs(arr))) < 1e-5:
        return arr
    trimmed, idx = librosa.effects.trim(arr, top_db=top_db)
    if len(trimmed) < int(sample_rate * 0.08):
        return arr
    pad = int(sample_rate * (pad_ms / 1000.0))
    start = max(0, int(idx[0]) - pad)
    end = min(len(arr), int(idx[1]) + pad)
    return arr[start:end].copy().astype(np.float32)


def stitch_audio_chunks(
    chunks: List[np.ndarray],
    sample_rate: int,
    pause_ms: int = 180,
    fade_ms: int = 12,
    pause_ms_list: Optional[List[int]] = None,
) -> np.ndarray:
    """Concatenate synthesized waveforms with smooth edge fades, natural pauses, and peak protection."""
    clean_chunks: List[np.ndarray] = []
    fade_samples = min(int(sample_rate * (fade_ms / 1000.0)), 1024) if fade_ms > 0 else 0
    for chunk in chunks:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.squeeze(arr)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=0, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).copy()
        if len(arr) > 0:
            if fade_samples > 0 and len(arr) > fade_samples * 2:
                fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)))
                fade_out = fade_in[::-1]
                arr[:fade_samples] *= fade_in
                arr[-fade_samples:] *= fade_out
            clean_chunks.append(arr)

    if not clean_chunks:
        return np.zeros(int(sample_rate * 0.1), dtype=np.float32)

    if len(clean_chunks) == 1:
        combined = clean_chunks[0]
    else:
        pieces: List[np.ndarray] = []
        for idx, arr in enumerate(clean_chunks):
            pieces.append(arr)
            if idx < len(clean_chunks) - 1:
                cur_pause = (
                    int(pause_ms_list[idx])
                    if (pause_ms_list is not None and idx < len(pause_ms_list))
                    else int(pause_ms)
                )
                if cur_pause > 0:
                    pieces.append(np.zeros(int(sample_rate * (cur_pause / 1000.0)), dtype=np.float32))
        combined = np.concatenate(pieces, axis=0)

    peak = float(np.max(np.abs(combined))) if len(combined) else 0.0
    if peak > 0.99:
        combined = (combined / peak) * 0.98
    return combined.astype(np.float32)


def adjust_speed(wav: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    """Pitch-preserving time stretch when speed != 1.0."""
    if abs(speed - 1.0) < 1e-3:
        return wav
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            in_buf = io.BytesIO()
            sf.write(in_buf, wav, sample_rate, format="WAV", subtype="PCM_16")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "wav",
                "-i",
                "pipe:0",
                "-filter:a",
                f"atempo={speed:.4f}",
                "-f",
                "wav",
                "pipe:1",
            ]
            proc = subprocess.run(
                cmd, input=in_buf.getvalue(), capture_output=True, check=False
            )
            if proc.returncode == 0 and proc.stdout:
                out_wav, _ = sf.read(
                    io.BytesIO(proc.stdout), dtype="float32", always_2d=False
                )
                return np.asarray(out_wav, dtype=np.float32)
        except Exception as exc:
            logger.warning("ffmpeg atempo failed, falling back to librosa: %s", exc)

    return librosa.effects.time_stretch(wav.astype(np.float32), rate=speed).astype(
        np.float32
    )


def trim_and_clean_event_audio(
    wav: np.ndarray,
    sample_rate: int,
    *,
    max_duration_sec: float = 2.0,
    top_db: float = 30.0,
    pad_ms: int = 35,
) -> np.ndarray:
    """
    Trim silence from a generated paralinguistic event, isolate the primary non-verbal
    burst (stripping trailing hallucinated English filler after a pause), and cap length cleanly.
    """
    arr = np.asarray(wav, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = np.mean(arr, axis=0, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) == 0:
        return arr

    # Isolate first contiguous sound-event burst(s); drop trailing speech after a >=110ms pause
    # once at least 180ms of active sound-event audio has been captured.
    intervals = librosa.effects.split(arr, top_db=top_db)
    if len(intervals) > 0:
        pad = int(sample_rate * (pad_ms / 1000.0))
        min_burst_samples = int(sample_rate * 0.18)
        max_gap_samples = int(sample_rate * 0.11)
        start = max(0, int(intervals[0][0]) - pad)
        end = min(len(arr), int(intervals[0][1]) + pad)
        active = int(intervals[0][1] - intervals[0][0])
        for seg_start, seg_end in intervals[1:]:
            gap = int(seg_start) - int(end - pad)
            if active >= min_burst_samples and gap >= max_gap_samples:
                break
            end = min(len(arr), int(seg_end) + pad)
            active += int(seg_end - seg_start)
        if end - start > int(sample_rate * 0.08):
            arr = arr[start:end].copy()
    else:
        trimmed, idx = librosa.effects.trim(arr, top_db=top_db)
        if len(trimmed) > int(sample_rate * 0.08):
            pad = int(sample_rate * (pad_ms / 1000.0))
            start = max(0, int(idx[0]) - pad)
            end = min(len(arr), int(idx[1]) + pad)
            arr = arr[start:end].copy()

    max_samples = int(sample_rate * max_duration_sec)
    if max_samples > 0 and len(arr) > max_samples:
        arr = arr[:max_samples].copy()
        fade = min(int(sample_rate * 0.04), len(arr) // 4)
        if fade > 0:
            arr[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return arr.astype(np.float32)


def _active_speech_rms(wav: np.ndarray) -> float:
    """Compute RMS over active non-silent frames (ignores pauses so speech loudness is accurate)."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return 0.0
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-6:
        return 0.0
    active = arr[np.abs(arr) > peak * 0.08]
    if len(active) < 64:
        return float(np.sqrt(np.mean(arr ** 2)))
    return float(np.sqrt(np.mean(active ** 2)))


def match_rms_loudness(
    wav: np.ndarray,
    target_rms: float,
    *,
    max_gain: float = 2.2,
    min_gain: float = 0.45,
) -> np.ndarray:
    """Gently match active-speech RMS loudness of a chunk/event to surrounding speech."""
    arr = np.asarray(wav, dtype=np.float32)
    if len(arr) == 0 or target_rms <= 1e-5:
        return arr
    rms = _active_speech_rms(arr)
    if rms <= 1e-5:
        return arr
    gain = max(min_gain, min(max_gain, target_rms / rms))
    out = arr * gain
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = (out / peak) * 0.94
    return out.astype(np.float32)


def master_voice_audio(
    wav: np.ndarray,
    sample_rate: int,
    *,
    enabled: bool = True,
    target_active_db: float = -14.5,
    is_whisper: bool = False,
) -> np.ndarray:
    """
    Studio broadcast warm voice mastering chain (100% server-side):
    1. Cleans sub-65Hz rumble & adds warm low-mid body (+2.4 dB @ 160 Hz, -1.0 dB @ 450 Hz).
    2. Tames neural vocoder harshness & ear-fatigue zone (-2.8 dB @ 3.2 kHz, -2.5 dB shelf @ 6.2 kHz, 10.5 kHz LPF).
    3. Stabilizes volume smoothly with a soft-knee vocal compressor (3.2:1) + gentle lookahead limiter.
    4. Normalizes active speech RMS to consistent broadcast loudness with a tape-like soft ceiling at -1.5 dBFS.
    """
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if not enabled or len(arr) < int(sample_rate * 0.12):
        return arr
    peak_in = float(np.max(np.abs(arr)))
    if peak_in < 1e-5:
        return arr

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    processed = arr

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            in_buf = io.BytesIO()
            sf.write(in_buf, np.clip(arr, -1.0, 1.0), sample_rate, format="WAV", subtype="PCM_16")
            af = ",".join(
                [
                    "highpass=f=65:p=2",
                    "equalizer=f=160:t=q:w=1.0:g=2.4",
                    "equalizer=f=450:t=q:w=1.2:g=-1.0",
                    "equalizer=f=3200:t=q:w=1.1:g=-2.8",
                    "highshelf=f=6200:t=q:w=0.7:g=-2.5",
                    "lowpass=f=10500:p=2",
                    "acompressor=threshold=-22dB:ratio=3.2:attack=8:release=150:knee=6:makeup=3dB",
                    "alimiter=level_in=1:level_out=0.88:limit=0.88:attack=5:release=60:asc=1",
                ]
            )
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "wav",
                "-i",
                "pipe:0",
                "-af",
                af,
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-f",
                "wav",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, input=in_buf.getvalue(), capture_output=True, check=False)
            if proc.returncode == 0 and proc.stdout:
                out_data, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
                out_arr = np.asarray(out_data, dtype=np.float32).reshape(-1)
                if len(out_arr) > 0:
                    processed = np.nan_to_num(out_arr, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            processed = arr

    # Final active-speech loudness leveling + tape-like soft ceiling at -1.5 dBFS (0.84)
    eff_target_db = (target_active_db - 4.0) if is_whisper else target_active_db
    target_rms = float(10.0 ** (eff_target_db / 20.0))
    act_rms = _active_speech_rms(processed)
    if act_rms > 1e-5:
        gain = max(0.40, min(2.60, target_rms / act_rms))
        processed = processed * gain

    knee_start = 0.65
    ceiling = 0.84
    abs_p = np.abs(processed)
    over = abs_p > knee_start
    if np.any(over):
        s = np.sign(processed[over])
        excess = (abs_p[over] - knee_start) / (ceiling - knee_start)
        processed = processed.copy()
        processed[over] = s * (knee_start + (ceiling - knee_start) * np.tanh(excess))

    return np.clip(processed, -0.95, 0.95).astype(np.float32)


def apply_vocal_expression_effect(
    wav: np.ndarray,
    sample_rate: int,
    emotion_label: Optional[str],
) -> np.ndarray:
    """Apply subtle acoustic dynamics for shouting (stronger presence) or whispering (softer/intimate)."""
    if not emotion_label:
        return wav
    base = emotion_label.split(":", 1)[0].lower()
    arr = np.asarray(wav, dtype=np.float32)
    if len(arr) == 0:
        return arr

    if "shouting" in base:
        # +3.5 dB vocal presence with smooth tanh soft-limiter (no harsh clipping)
        boosted = arr * 1.5
        out = np.tanh(boosted * 1.15) / np.tanh(1.15)
        peak = float(np.max(np.abs(out)))
        if peak > 0.97:
            out = (out / peak) * 0.97
        return out.astype(np.float32)

    if "whisper" in base:
        # Intimate softer volume (-5 dB)
        return (arr * 0.56).astype(np.float32)

    return arr


def encode_audio(
    wav: np.ndarray,
    sample_rate: int,
    fmt: str = "wav",
) -> Tuple[bytes, str]:
    """Encode float32 waveform into the requested output format and return (bytes, mime_type)."""
    fmt_norm = fmt.lower().strip()
    if fmt_norm not in MIME_TYPES:
        raise AudioProcessingError(f"Unsupported output format '{fmt}'.")

    clipped = np.clip(wav.astype(np.float32), -1.0, 1.0)

    if fmt_norm == "pcm":
        pcm16 = (clipped * 32767.0).astype("<i2")
        return pcm16.tobytes(), MIME_TYPES["pcm"]

    if fmt_norm == "wav":
        buf = io.BytesIO()
        sf.write(buf, clipped, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), MIME_TYPES["wav"]

    if fmt_norm == "flac":
        buf = io.BytesIO()
        sf.write(buf, clipped, sample_rate, format="FLAC", subtype="PCM_16")
        return buf.getvalue(), MIME_TYPES["flac"]

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        if fmt_norm == "ogg":
            buf = io.BytesIO()
            sf.write(buf, clipped, sample_rate, format="OGG", subtype="VORBIS")
            return buf.getvalue(), MIME_TYPES["ogg"]
        raise AudioProcessingError(
            f"Format '{fmt_norm}' requires ffmpeg, which was not found on PATH."
        )

    wav_buf = io.BytesIO()
    sf.write(wav_buf, clipped, sample_rate, format="WAV", subtype="PCM_16")

    if fmt_norm == "mp3":
        out_args = ["-codec:a", "libmp3lame", "-b:a", "192k", "-f", "mp3"]
    elif fmt_norm in {"ogg", "opus"}:
        out_args = ["-codec:a", "libopus", "-b:a", "96k", "-f", "ogg"]
    else:
        raise AudioProcessingError(f"Unsupported format '{fmt_norm}'.")

    cmd = [ffmpeg_bin, "-y", "-f", "wav", "-i", "pipe:0", *out_args, "pipe:1"]
    proc = subprocess.run(
        cmd, input=wav_buf.getvalue(), capture_output=True, check=False
    )
    if proc.returncode != 0 or not proc.stdout:
        raise AudioProcessingError(
            f"ffmpeg encoding to {fmt_norm} failed: {proc.stderr.decode('utf-8', 'ignore')[-300:]}"
        )
    return proc.stdout, MIME_TYPES[fmt_norm]
