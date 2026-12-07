"""Lightweight acoustic voice profiler & bilingual (ID/EN) voice character matcher."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Bilingual Indonesian <-> English character trait synonym groups
CHARACTER_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("hangat", "warm", "welcoming", "inviting", "friendly", "akrab"),
    ("ramah", "friendly", "welcoming", "inviting", "relatable", "sopan"),
    ("tenang", "calm", "soothing", "gentle", "measured", "chill", "adem", "damai"),
    ("lembut", "gentle", "soothing", "smooth", "soft", "calm", "halus"),
    ("berat", "rendah", "bass", "dalam", "deep", "low", "bariton", "gravelly"),
    ("serak", "kasar", "gravelly", "hoarse", "rough", "husky"),
    ("seram", "galak", "menakutkan", "tegas", "intimidating", "hoarse", "intense", "authoritative"),
    ("ceria", "cerah", "semangat", "hidup", "cheerful", "bright", "lively", "energetic", "upbeat"),
    ("muda", "remaja", "youthful", "young", "fresh", "lively"),
    ("profesional", "formal", "resmi", "berita", "professional", "clear", "confident", "anchor"),
    ("jernih", "jelas", "bersih", "clear", "clean", "crisp", "smooth"),
    ("ekspresif", "dinamis", "expressive", "lively", "engaging", "dynamic", "catchy"),
    ("narator", "cerita", "dongeng", "bercerita", "storyteller", "narrator", "engaging", "catchy"),
    ("santai", "kasual", "natural", "alami", "casual", "chill", "natural", "relatable"),
    ("percaya diri", "berwibawa", "berkelas", "confident", "high class", "authoritative", "professional"),
    ("lucu", "jenaka", "cerdas", "witty", "playful", "catchy", "cheerful"),
    ("netral", "biasa", "seimbang", "neutral", "measured", "natural"),
    ("menarik", "memikat", "engaging", "catchy", "inviting", "charismatic"),
    ("tinggi", "melengking", "bright", "higher-pitched", "high-pitched"),
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _expand_query_terms(query: str) -> Dict[str, float]:
    """Expand Indonesian/English character query tokens into weighted match terms."""
    q_low = (query or "").strip().lower()
    if not q_low:
        return {}

    weights: Dict[str, float] = {}
    raw_tokens = [t for t in _tokenize(q_low) if len(t) >= 2]
    for tok in raw_tokens:
        weights[tok] = max(weights.get(tok, 0.0), 1.0)

    # Check both multi-word phrases and single tokens against synonym groups
    for group in CHARACTER_SYNONYM_GROUPS:
        hit = False
        for term in group:
            if " " in term:
                if term in q_low:
                    hit = True
                    weights[term] = max(weights.get(term, 0.0), 1.2)
            elif term in raw_tokens:
                hit = True
        if hit:
            for syn in group:
                weights[syn] = max(weights.get(syn, 0.0), 0.75)

    return weights


def _estimate_pitch_hz(wav: np.ndarray, sr: int) -> Tuple[Optional[float], float]:
    """Estimate median voiced F0 (Hz) and relative pitch variability via frame autocorrelation."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(x) < int(sr * 0.2):
        return None, 0.0

    x = x - float(np.mean(x))
    frame_len = max(256, int(sr * 0.04))
    hop = max(128, int(sr * 0.02))
    min_lag = max(1, int(sr / 380.0))
    max_lag = min(frame_len - 1, int(sr / 75.0))
    if max_lag <= min_lag:
        return None, 0.0

    rms_global = float(np.sqrt(np.mean(x * x)) + 1e-8)
    f0s: List[float] = []
    window = np.hanning(frame_len).astype(np.float32)

    for start in range(0, len(x) - frame_len + 1, hop):
        frame = x[start : start + frame_len]
        frame_rms = float(np.sqrt(np.mean(frame * frame)))
        if frame_rms < rms_global * 0.35:
            continue
        w = frame * window
        spec = np.fft.rfft(w, n=2 * frame_len)
        acf = np.fft.irfft(spec * np.conj(spec))[:frame_len]
        if acf[0] <= 1e-8:
            continue
        acf = acf / acf[0]
        region = acf[min_lag : max_lag + 1]
        peak_idx = int(np.argmax(region))
        if float(region[peak_idx]) >= 0.35:
            lag = min_lag + peak_idx
            f0s.append(float(sr) / float(lag))

    if len(f0s) < 3:
        return None, 0.0

    arr = np.asarray(f0s, dtype=np.float32)
    med = float(np.median(arr))
    cv = float(np.std(arr) / max(med, 1.0))
    return med, cv


def describe_voice_acoustics(wav: np.ndarray, sr: int) -> str:
    """
    Generate a clean starter character description from a reference WAV's acoustics
    when the caller omits a manual `description` during voice registration.
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(x) == 0:
        return "natural voice"

    traits: List[str] = []
    f0_med, f0_cv = _estimate_pitch_hz(x, sr)
    if f0_med is not None:
        if f0_med < 130.0:
            traits.append("deep low-pitched")
        elif f0_med < 175.0:
            traits.append("warm baritone")
        elif f0_med < 225.0:
            traits.append("mid-range clear")
        else:
            traits.append("bright higher-pitched")

    # Spectral centroid for warmth vs brightness
    n_fft = min(len(x), 65536)
    mag = np.abs(np.fft.rfft(x[:n_fft]))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    mag_sum = float(np.sum(mag)) + 1e-8
    centroid = float(np.sum(freqs * mag) / mag_sum)
    if centroid < 1450.0:
        traits.append("warm")
    elif centroid > 2400.0:
        traits.append("crisp and bright")
    else:
        traits.append("balanced and clear")

    # Pitch & energy dynamics for calm vs expressive
    if f0_med is not None:
        if f0_cv < 0.14:
            traits.append("calm and measured")
        elif f0_cv > 0.26:
            traits.append("expressive and lively")
        else:
            traits.append("natural and engaging")
    else:
        traits.append("natural")

    # Deduplicate while preserving order
    deduped = list(dict.fromkeys(traits))
    if f0_med is not None:
        return f"{', '.join(deduped)} voice (~{round(f0_med)} Hz)"
    return f"{', '.join(deduped)} voice"


def match_voices_by_query(
    profiles: Sequence[Any],
    query: Optional[str] = None,
    language: Optional[str] = None,
) -> List[Tuple[Any, float, List[str]]]:
    """
    Filter and rank VoiceProfile objects by optional `language` and bilingual ID/EN
    character `query` against `name`, `description`, and `language`.
    Returns `(profile, score, matched_terms)` sorted best-first.
    """
    lang_filter = (language or "").strip().lower()
    lang_aliases = {
        "id": {"id", "indonesian", "bahasa", "bahasa indonesia", "indo"},
        "en": {"en", "english", "inggris"},
    }

    filtered = []
    for p in profiles:
        if lang_filter:
            p_lang = (getattr(p, "language", "") or "").strip().lower()
            allowed = lang_aliases.get(lang_filter, {lang_filter})
            if p_lang not in allowed and lang_filter not in p_lang:
                continue
        filtered.append(p)

    if not query or not query.strip():
        return [(p, 1.0, []) for p in filtered]

    term_weights = _expand_query_terms(query)
    if not term_weights:
        return [(p, 1.0, []) for p in filtered]

    q_low = query.strip().lower()
    scored: List[Tuple[Any, float, List[str]]] = []
    for p in filtered:
        name_low = (getattr(p, "name", "") or "").lower()
        desc_low = (getattr(p, "description", "") or "").lower()
        haystack = f"{name_low} {desc_low}"
        hay_tokens = set(_tokenize(haystack))

        score = 0.0
        matched: List[str] = []
        if q_low in name_low:
            score += 3.0
            matched.append(name_low)
        if q_low in desc_low:
            score += 2.0

        for term, w in term_weights.items():
            if " " in term:
                if term in haystack:
                    score += w * 1.4
                    matched.append(term)
            elif term in hay_tokens:
                # Extra boost if matched directly on voice name
                boost = 1.3 if term in _tokenize(name_low) else 1.0
                score += w * boost
                matched.append(term)
            elif len(term) >= 4 and any(ht.startswith(term) for ht in hay_tokens):
                score += w * 0.6
                matched.append(term)

        if score > 0.0:
            scored.append((p, round(score, 3), list(dict.fromkeys(matched))))

    scored.sort(key=lambda item: (-item[1], getattr(item[0], "name", "").lower()))
    return scored
