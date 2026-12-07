"""Unit tests for server-side warm broadcast audio mastering & volume leveling."""

from __future__ import annotations

import numpy as np

from app.core.audio import _active_speech_rms, master_voice_audio, match_rms_loudness


def test_master_voice_audio_tames_peaks_and_stabilizes_volume():
    sr = 24000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    # Build an uneven signal: quiet first half + loud spiky harsh second half
    quiet = 0.08 * np.sin(2.0 * np.pi * 220.0 * t[:sr])
    loud = (
        0.55 * np.sin(2.0 * np.pi * 220.0 * t[sr:])
        + 0.35 * np.sin(2.0 * np.pi * 3400.0 * t[sr:])  # harsh 3.4 kHz spike
    )
    raw = np.clip(np.concatenate([quiet, loud]), -0.99, 0.99).astype(np.float32)

    mastered = master_voice_audio(raw, sr, enabled=True, target_active_db=-14.5)
    assert len(mastered) > 0
    # Soft-knee ceiling keeps peak comfortably below digital clipping
    assert float(np.max(np.abs(mastered))) <= 0.86

    # Dynamic swing between quiet first half and loud second half is significantly compressed
    raw_ratio = _active_speech_rms(raw[sr:]) / max(_active_speech_rms(raw[:sr]), 1e-6)
    mas_ratio = _active_speech_rms(mastered[sr:]) / max(_active_speech_rms(mastered[:sr]), 1e-6)
    assert mas_ratio < raw_ratio

    # Whisper mode remains noticeably softer than normal speech
    whisper_mastered = master_voice_audio(raw, sr, enabled=True, target_active_db=-14.5, is_whisper=True)
    assert _active_speech_rms(whisper_mastered) < _active_speech_rms(mastered) * 0.85


def test_match_rms_loudness_levels_uneven_chunks():
    sr = 24000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    soft_chunk = (0.09 * np.sin(2.0 * np.pi * 250.0 * t)).astype(np.float32)
    target_rms = 0.15
    leveled = match_rms_loudness(soft_chunk, target_rms, max_gain=2.5)
    assert abs(_active_speech_rms(leveled) - target_rms) < 0.02
