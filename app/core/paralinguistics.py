"""Native Paralinguistic Sound Event Parser (Chatterbox-Turbo Hybrid Integration).

Maps Indonesian & English inline sound-event tags such as:
  [tawa] / [laugh], [terkekeh] / [chuckle], [hela_napas] / [sigh],
  [terkesiap] / [gasp], [isak] / [sesenggukan] / [sniff], [batuk] / [cough],
  [mengerang] / [groan], [ssst] / [shush], [berdehem] / [clear throat]
to native `ResembleAI/chatterbox-turbo` paralinguistic tokens so the sound event
is synthesized in the exact same cloned speaker voice and stitched seamlessly
into Bahasa Indonesia (or multilingual) speech.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")


@dataclass(frozen=True)
class ParalinguisticEvent:
    id: str
    turbo_token: str
    label_id: str
    description: str
    aliases: Tuple[str, ...]
    max_duration_sec: float = 1.8


PARALINGUISTIC_CATALOG: Tuple[ParalinguisticEvent, ...] = (
    ParalinguisticEvent(
        id="laugh",
        turbo_token="[laugh]",
        label_id="tawa",
        description="Tertawa lepas / suara tawa nyata dalam warna suara speaker.",
        aliases=("tawa", "ngakak", "haha", "hahaha", "laugh", "tertawa_sfx", "ketawa_sfx"),
        max_duration_sec=2.4,
    ),
    ParalinguisticEvent(
        id="chuckle",
        turbo_token="[chuckle]",
        label_id="terkekeh",
        description="Terkekeh pelan / tawa kecil.",
        aliases=("terkekeh", "kekeh", "kikik", "chuckle", "giggle"),
        max_duration_sec=1.6,
    ),
    ParalinguisticEvent(
        id="sigh",
        turbo_token="[sigh]",
        label_id="hela_napas",
        description="Menghela napas panjang / lega / lelah.",
        aliases=("hela_napas", "hela napas", "menghela_napas", "menghela napas", "desah", "sigh"),
        max_duration_sec=0.95,
    ),
    ParalinguisticEvent(
        id="gasp",
        turbo_token="[gasp]",
        label_id="terkesiap",
        description="Terkesiap / menarik napas kaget.",
        aliases=("terkesiap", "kaget_sfx", "gasp"),
        max_duration_sec=0.80,
    ),
    ParalinguisticEvent(
        id="sniff",
        turbo_token="[sniff]",
        label_id="isak",
        description="Sesenggukan / isak tangis.",
        aliases=("isak", "sesenggukan", "terisak", "hiks", "tangis_sfx", "sniff"),
        max_duration_sec=0.85,
    ),
    ParalinguisticEvent(
        id="cough",
        turbo_token="[cough]",
        label_id="batuk",
        description="Suara batuk singkat.",
        aliases=("batuk", "uhuk", "cough"),
        max_duration_sec=0.90,
    ),
    ParalinguisticEvent(
        id="groan",
        turbo_token="[groan]",
        label_id="mengerang",
        description="Mengerang / keluhan berat.",
        aliases=("mengerang", "erang", "groan"),
        max_duration_sec=1.10,
    ),
    ParalinguisticEvent(
        id="shush",
        turbo_token="[shush]",
        label_id="ssst",
        description="Menyuruh diam ('ssst').",
        aliases=("ssst", "sst", "shush"),
        max_duration_sec=0.90,
    ),
    ParalinguisticEvent(
        id="clear_throat",
        turbo_token="[clear throat]",
        label_id="berdehem",
        description="Berdehem ('ehem').",
        aliases=("berdehem", "dehem", "ehem", "clear throat", "clear_throat"),
        max_duration_sec=0.90,
    ),
)


def _norm_key(raw: str) -> str:
    return re.sub(r"[\s\-]+", "_", raw.strip().lower())


_EVENT_INDEX: Dict[str, ParalinguisticEvent] = {}
for _ev in PARALINGUISTIC_CATALOG:
    for _alias in (_ev.id, _ev.label_id, *_ev.aliases):
        _EVENT_INDEX.setdefault(_norm_key(_alias), _ev)


def lookup_paralinguistic_event(tag_text: str) -> Optional[ParalinguisticEvent]:
    """Return matching ParalinguisticEvent if `tag_text` (without brackets) is a known sound event."""
    return _EVENT_INDEX.get(_norm_key(tag_text))


def list_paralinguistic_events() -> List[Dict[str, object]]:
    return [
        {
            "id": ev.id,
            "turbo_token": ev.turbo_token,
            "label_id": ev.label_id,
            "description": ev.description,
            "aliases": list(ev.aliases),
        }
        for ev in PARALINGUISTIC_CATALOG
    ]


@dataclass
class SpeechOrEventPiece:
    kind: Literal["text", "event"]
    text: str
    event: Optional[ParalinguisticEvent] = None


def split_paralinguistic_events(text: str) -> List[SpeechOrEventPiece]:
    """
    Split `text` into alternating spoken-text pieces and non-verbal paralinguistic events.
    Unknown brackets (e.g. `[en]`, `[/en]`, `[sedih]`) are left intact inside spoken text.
    """
    pieces: List[SpeechOrEventPiece] = []
    pos = 0

    for match in _BRACKET_RE.finditer(text):
        raw_tag = match.group(1).strip()
        ev = lookup_paralinguistic_event(raw_tag)
        if ev is None:
            continue

        start, end = match.span()
        before = text[pos:start].strip()
        if before:
            pieces.append(SpeechOrEventPiece(kind="text", text=before))
        pieces.append(SpeechOrEventPiece(kind="event", text=ev.turbo_token, event=ev))
        pos = end

    tail = text[pos:].strip()
    if tail:
        pieces.append(SpeechOrEventPiece(kind="text", text=tail))

    if not pieces and text.strip():
        pieces.append(SpeechOrEventPiece(kind="text", text=text.strip()))
    return pieces
