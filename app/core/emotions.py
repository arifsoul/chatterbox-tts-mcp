"""Emotion & expression presets for Chatterbox-TTS (EN + Bahasa Indonesia aliases + inline tags).

Chatterbox-TTS natively controls expressiveness and pacing via `exaggeration`,
`cfg_weight`, and `temperature`. This module maps friendly emotion names and
inline `[emotion]` tags (e.g. `[sedih:high] ... [antusias] ... [/]`) to
calibrated Chatterbox generation parameters + subtle speed adjustments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

INTENSITIES = ("low", "medium", "high")
_INTENSITY_ALIASES = {
    "low": "low", "rendah": "low", "soft": "low", "ringan": "low", "subtle": "low",
    "medium": "medium", "sedang": "medium", "normal": "medium", "mid": "medium",
    "high": "high", "tinggi": "high", "strong": "high", "kuat": "high", "intense": "high",
}
_INTENSITY_SCALE = {"low": 0.65, "medium": 1.0, "high": 1.35}

_TAG_RE = re.compile(r"\[([^\[\]]+)\]")


@dataclass(frozen=True)
class EmotionPreset:
    id: str
    category: str
    label_id: str
    exaggeration: float  # Chatterbox exaggeration (0.0 - 2.0, neutral=0.5)
    cfg_weight: float    # Chatterbox cfg_weight (0.0 - 1.0, neutral=0.5)
    temperature: float   # Chatterbox sampling temperature (neutral=0.8)
    speed: float = 1.0
    aliases: Tuple[str, ...] = ()


def _e(
    id: str,
    cat: str,
    label_id: str,
    exag: float,
    cfg: float,
    temp: float,
    speed: float,
    *aliases: str,
) -> EmotionPreset:
    return EmotionPreset(
        id=id,
        category=cat,
        label_id=label_id,
        exaggeration=exag,
        cfg_weight=cfg,
        temperature=temp,
        speed=speed,
        aliases=tuple(aliases),
    )


_CATALOG: List[EmotionPreset] = [
    # Positive
    _e("happy", "positive", "senang", 0.72, 0.45, 0.85, 1.04, "bahagia", "gembira", "ceria", "cheerful"),
    _e("excited", "positive", "antusias", 0.90, 0.35, 0.90, 1.08, "bersemangat", "semangat", "enthusiastic"),
    _e("joyful", "positive", "riang", 0.82, 0.40, 0.88, 1.06, "suka cita", "girang"),
    _e("laughing", "positive", "tertawa", 0.95, 0.35, 0.92, 1.02, "ketawa"),
    _e("amused", "positive", "geli", 0.68, 0.45, 0.85, 1.02, "terhibur", "playful", "jenaka"),
    _e("proud", "positive", "bangga", 0.65, 0.50, 0.80, 0.98, "percaya diri"),
    _e("grateful", "positive", "bersyukur", 0.58, 0.55, 0.78, 0.96, "terima kasih", "thankful", "terharu"),
    _e("loving", "positive", "penuh kasih", 0.55, 0.58, 0.75, 0.94, "sayang", "romantic", "romantis", "affectionate"),
    _e("hopeful", "positive", "berharap", 0.62, 0.48, 0.82, 1.00, "optimis", "optimistic"),
    _e("relieved", "positive", "lega", 0.45, 0.55, 0.76, 0.96),
    _e("surprised", "positive", "terkejut", 0.88, 0.38, 0.90, 1.06, "kaget", "takjub", "amazed", "wow"),
    # Negative
    _e("sad", "negative", "sedih", 0.40, 0.52, 0.74, 0.94, "duka", "pilu", "sorrowful"),
    _e("crying", "negative", "menangis", 0.58, 0.52, 0.76, 0.93, "tangis", "sobbing", "sedih_menangis"),
    _e("angry", "negative", "marah", 1.05, 0.32, 0.88, 1.05, "murka", "kesal", "furious"),
    _e("annoyed", "negative", "jengkel", 0.78, 0.42, 0.84, 1.03, "kesel", "irritated", "sebal", "gemas"),
    _e("frustrated", "negative", "frustrasi", 0.82, 0.40, 0.85, 1.02, "putus asa", "exasperated"),
    _e("disappointed", "negative", "kecewa", 0.42, 0.52, 0.74, 0.95, "let down"),
    _e("scared", "negative", "takut", 0.85, 0.35, 0.92, 1.06, "ketakutan", "afraid", "terrified", "ngeri"),
    _e("nervous", "negative", "gugup", 0.68, 0.42, 0.88, 1.04, "cemas", "anxious", "khawatir", "worried"),
    _e("lonely", "negative", "kesepian", 0.38, 0.52, 0.74, 0.94, "melankolis", "melancholic", "sepi"),
    _e("guilty", "negative", "bersalah", 0.40, 0.52, 0.74, 0.94, "menyesal", "apologetic", "remorseful"),
    _e("sarcastic", "negative", "sarkastik", 0.70, 0.45, 0.84, 0.97, "menyindir", "sinis", "mocking", "cynical"),
    # Calm / Neutral (keep cfg_weight <= 0.54 & exaggeration >= 0.32 to preserve native Bahasa Indonesia phonetics)
    _e("neutral", "calm", "netral", 0.50, 0.50, 0.80, 1.00, "normal", "biasa", "datar"),
    _e("calm", "calm", "tenang", 0.38, 0.50, 0.74, 0.97, "santai", "relaxed", "kalem"),
    _e("soothing", "calm", "menenangkan", 0.36, 0.50, 0.74, 0.95, "lembut", "gentle", "comforting"),
    _e("whisper", "calm", "berbisik", 0.34, 0.48, 0.72, 0.95, "bisik", "whispering", "hushed"),
    _e("sleepy", "calm", "mengantuk", 0.35, 0.46, 0.74, 0.94, "ngantuk", "drowsy", "tired", "lelah", "capek"),
    _e("serious", "calm", "serius", 0.44, 0.52, 0.76, 0.98, "tegas", "stern", "firm"),
    _e("thoughtful", "calm", "merenung", 0.40, 0.52, 0.76, 0.95, "berpikir", "reflective", "pensive"),
    # Communication Styles
    _e("professional", "style", "profesional", 0.44, 0.52, 0.76, 1.00, "formal", "corporate"),
    _e("friendly", "style", "ramah", 0.62, 0.48, 0.82, 1.02, "hangat", "warm", "welcoming"),
    _e("confident", "style", "yakin", 0.64, 0.48, 0.78, 1.00, "assertive"),
    _e("storytelling", "style", "bercerita", 0.75, 0.42, 0.85, 0.97, "dongeng", "narrator", "narrative", "storyteller"),
    _e("dramatic", "style", "dramatis", 1.10, 0.30, 0.90, 0.96, "teatrikal", "theatrical"),
    _e("news_anchor", "style", "penyiar berita", 0.46, 0.52, 0.74, 1.02, "berita", "news", "anchor", "reporter"),
    _e("commanding", "style", "berwibawa", 0.78, 0.45, 0.78, 0.98, "memerintah", "authoritative", "komando"),
    _e("urgent", "style", "mendesak", 0.92, 0.32, 0.88, 1.08, "darurat", "panik", "panicked", "panic"),
    _e("shouting", "style", "berteriak", 1.38, 0.25, 0.90, 1.02, "teriak", "yelling", "menjerit"),
    _e("mysterious", "style", "misterius", 0.42, 0.52, 0.76, 0.94, "seram", "spooky", "creepy"),
    _e("motivational", "style", "motivasi", 0.85, 0.38, 0.84, 1.02, "inspiratif", "inspiring", "memotivasi"),
    _e("empathetic", "style", "empati", 0.46, 0.52, 0.76, 0.96, "peduli", "compassionate", "simpatik", "sympathetic"),
]


def _norm(key: str) -> str:
    return re.sub(r"[\s\-]+", "_", key.strip().lower())


_INDEX: Dict[str, EmotionPreset] = {}
for _em in _CATALOG:
    for _k in (_em.id, _em.label_id, *_em.aliases):
        if _k:
            _INDEX.setdefault(_norm(_k), _em)


def list_emotions() -> List[Dict[str, object]]:
    return [
        {
            "id": e.id,
            "category": e.category,
            "label_id": e.label_id,
            "aliases": list(e.aliases),
            "exaggeration": e.exaggeration,
            "cfg_weight": e.cfg_weight,
            "temperature": e.temperature,
            "speed": e.speed,
        }
        for e in _CATALOG
    ]


def get_emotion(name: str) -> EmotionPreset:
    em = _INDEX.get(_norm(name))
    if em is None:
        raise ValueError(
            f"Unknown emotion '{name}'. Use GET /v1/emotions for the supported list "
            f"(e.g. {', '.join(e.id for e in _CATALOG[:8])}, ...)."
        )
    return em


def resolve_intensity(value: Optional[str]) -> str:
    if not value:
        return "medium"
    key = value.strip().lower()
    if key not in _INTENSITY_ALIASES:
        raise ValueError(f"Unknown intensity '{value}'. Use one of: low, medium, high.")
    return _INTENSITY_ALIASES[key]


def parse_emotions(spec: str) -> List[EmotionPreset]:
    """Parse 'sad' or blends like 'sad+hopeful' / 'sedih dan berharap' (max 3)."""
    parts = [p for p in re.split(r"[+,/&]|\s+dan\s+|\s+and\s+", spec) if p.strip()]
    if not parts:
        raise ValueError("Emotion must not be empty.")
    return [get_emotion(p) for p in parts[:3]]


def resolve_emotion_params(
    emotion: Optional[str],
    intensity: Optional[str] = None,
    *,
    base_exaggeration: float = 0.5,
    base_cfg_weight: float = 0.5,
    base_temperature: float = 0.8,
) -> Tuple[float, float, float, float, Optional[str]]:
    """
    Resolve an emotion name/blend + intensity into Chatterbox parameters:
    (exaggeration, cfg_weight, temperature, speed_multiplier, canonical_label).
    """
    if not emotion or not emotion.strip():
        return base_exaggeration, base_cfg_weight, base_temperature, 1.0, None

    presets = parse_emotions(emotion)
    level = resolve_intensity(intensity)
    scale = _INTENSITY_SCALE[level]

    avg_exag = sum(p.exaggeration for p in presets) / len(presets)
    avg_cfg = sum(p.cfg_weight for p in presets) / len(presets)
    avg_temp = sum(p.temperature for p in presets) / len(presets)
    avg_speed = sum(p.speed for p in presets) / len(presets)

    # Scale deviation from neutral baseline by intensity (clamp cfg <= 0.56 to avoid English-accent drift on Indonesian T3)
    exag = max(0.25, min(1.8, 0.5 + (avg_exag - 0.5) * scale))
    cfg = max(0.22, min(0.56, 0.5 + (avg_cfg - 0.5) * scale))
    temp = max(0.55, min(1.3, 0.8 + (avg_temp - 0.8) * scale))
    spd = max(0.90, min(1.15, 1.0 + (avg_speed - 1.0) * scale))

    label = "+".join(p.id for p in presets)
    if level != "medium":
        label = f"{label}:{level}"
    return round(exag, 3), round(cfg, 3), round(temp, 3), round(spd, 3), label


@dataclass
class TextSegment:
    text: str
    emotion: Optional[str] = None
    intensity: Optional[str] = None


def parse_tagged_segments(
    text: str,
    default_emotion: Optional[str] = None,
    default_intensity: Optional[str] = None,
) -> List[TextSegment]:
    """
    Parse inline emotion tags like:
      "[sedih:high] Aku kecewa. [antusias] Tapi kita coba lagi! [/] Normal."
    Unknown bracketed text is preserved literally in the spoken output.
    """
    segments: List[TextSegment] = []
    cur_emotion = default_emotion
    cur_intensity = default_intensity
    pos = 0

    for match in _TAG_RE.finditer(text):
        raw_tag = match.group(1).strip()
        start, end = match.span()

        is_reset = raw_tag in {"/", "/emotion", "reset", "normal", "netral"}
        parsed_em: Optional[str] = None
        parsed_int: Optional[str] = None
        valid_tag = False

        if is_reset:
            valid_tag = True
        else:
            if ":" in raw_tag:
                em_part, int_part = raw_tag.rsplit(":", 1)
                try:
                    parse_emotions(em_part)
                    parsed_int = resolve_intensity(int_part)
                    parsed_em = em_part.strip()
                    valid_tag = True
                except ValueError:
                    valid_tag = False
            else:
                try:
                    parse_emotions(raw_tag)
                    parsed_em = raw_tag
                    valid_tag = True
                except ValueError:
                    valid_tag = False

        if not valid_tag:
            continue

        chunk = text[pos:start].strip()
        if chunk:
            segments.append(TextSegment(text=chunk, emotion=cur_emotion, intensity=cur_intensity))

        if is_reset:
            cur_emotion = None
            cur_intensity = None
        else:
            cur_emotion = parsed_em
            cur_intensity = parsed_int
        pos = end

    tail = text[pos:].strip()
    if tail:
        segments.append(TextSegment(text=tail, emotion=cur_emotion, intensity=cur_intensity))

    if not segments and text.strip():
        segments.append(TextSegment(text=text.strip(), emotion=default_emotion, intensity=default_intensity))
    return segments
