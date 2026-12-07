"""Indonesian-aware prosodic sentence & phrase chunker for natural Chatterbox TTS.

Splits long text into chunks <= `max_chars` while respecting:
1. Paragraph and sentence boundaries (`.`, `!`, `?`).
2. Punctuated clauses (`,`, `;`, `:`, `—`, `–`, ` - `).
3. Natural Bahasa Indonesia breath-point conjunctions (splits BEFORE `tapi`, `karena`,
   `padahal`, `sambil`, `ketika`, `kalau`, `dan`, `atau`, `sehingga`, `kok`, etc.).
4. Indonesian glue-word protection: never cuts right after prepositions/auxiliaries/numbers
   (`di`, `ke`, `dari`, `yang`, `untuk`, `dengan`, `sudah`, `udah`, `tiga`, `seratus`, ...)
   or right before particles/units/currencies (`ya`, `kan`, `sih`, `banget`, `jam`, `rupiah`, ...).
5. Anti-orphan balancing + continuing-intonation comma on mid-sentence splits so Chatterbox's
   `punc_norm()` never drops pitch mid-sentence by inserting a hard period.
"""

from __future__ import annotations

import re
from typing import List

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:—–])\s+|\s+-\s+")
_SENTENCE_END_CHARS = frozenset(".!?。！？")
_CLAUSE_END_CHARS = frozenset(",;:—–")

# Natural Bahasa Indonesia breath points: prefer splitting RIGHT BEFORE these conjunctions
_ID_BREATH_BEFORE = frozenset(
    {
        "tetapi", "tapi", "namun", "sedangkan", "melainkan", "padahal",
        "karena", "sebab", "soalnya", "walaupun", "meskipun", "biarpun",
        "kalau", "jika", "apabila", "bila", "ketika", "saat", "sewaktu",
        "sebelum", "sesudah", "setelah", "sambil", "sementara", "selama",
        "sehingga", "sampai", "hingga", "agar", "supaya", "biar",
        "makanya", "jadi", "lalu", "kemudian", "terus", "kok",
        "dan", "atau", "serta", "maupun",
    }
)

# Glue words that MUST stay attached to the FOLLOWING word (never end a chunk on these)
_NO_BREAK_AFTER = frozenset(
    {
        # Prepositions
        "di", "ke", "dari", "pada", "untuk", "buat", "dengan", "sama", "oleh",
        "tentang", "tanpa", "seperti", "bagai", "sebagai", "antara", "menuju",
        "lewat", "melalui", "dalam", "atas", "bawah", "depan", "belakang",
        # Relative, negations, auxiliaries & intensifiers
        "yang", "tidak", "tak", "nggak", "gak", "ga", "bukan", "belum", "jangan",
        "sudah", "udah", "telah", "sedang", "lagi", "akan", "bakal", "mau", "ingin",
        "bisa", "dapat", "boleh", "harus", "mesti", "perlu", "masih", "baru",
        "makin", "semakin", "sangat", "paling", "terlalu", "cukup", "agak", "hampir",
        "cuma", "hanya", "malah", "justru", "para", "sang", "si", "sebuah", "seorang",
        # Conjunctions (don't leave a conjunction dangling at end of previous chunk!)
        "dan", "atau", "tapi", "tetapi", "namun", "karena", "padahal", "sambil",
        "kalau", "jika", "ketika", "saat", "agar", "supaya", "sehingga", "kok",
        # Number & multiplier words (keep number phrases like "tiga jam" / "seratus ribu rupiah" intact)
        "nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan",
        "sembilan", "sepuluh", "sebelas", "belas", "puluh", "ratus", "seratus",
        "ribu", "seribu", "juta", "miliar", "triliun", "koma", "minus", "setengah",
        "seperempat", "rp", "idr", "usd",
    }
)

# Post-modifiers, particles, currencies & units that MUST stay attached to the PRECEDING word
_NO_BREAK_BEFORE = frozenset(
    {
        "nya", "lah", "kah", "pun", "ya", "yah", "kan", "sih", "deh", "dong",
        "nih", "tuh", "lho", "lo", "banget", "sekali", "aja", "saja", "juga",
        "pula", "lagi", "terus", "kok",
        "rupiah", "dolar", "euro", "poundsterling", "yen", "won", "ringgit",
        "rupee", "baht", "riyal", "dirham", "bitcoin", "persen", "sen",
        "jam", "menit", "detik", "hari", "minggu", "bulan", "tahun", "kali",
        "orang", "buah", "meter", "kilometer", "sentimeter", "milimeter",
        "kilo", "kilogram", "gram", "miligram", "liter", "mililiter",
        "derajat", "celsius", "fahrenheit", "kelvin", "gigabait", "megabait",
    }
)


def _clean_word(word: str) -> str:
    return re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", word).lower()


def normalize_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned


def _ensure_continuing_comma(chunk: str, max_chars: int) -> str:
    """Append a soft comma to a mid-sentence split chunk so Chatterbox keeps continuing intonation."""
    s = chunk.rstrip()
    if not s:
        return s
    if s[-1] in _SENTENCE_END_CHARS or s[-1] in _CLAUSE_END_CHARS:
        return s
    if len(s) + 1 <= max_chars:
        return s + ","
    return s


def split_text_chunks(text: str, max_chars: int = 280) -> List[str]:
    """
    Split long text into natural Bahasa Indonesia prosodic chunks <= `max_chars`.
    Preserves sentence boundaries first, then clauses, then Indonesian breath points,
    avoiding splits inside prepositional/number phrases or orphan tail fragments.
    """
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(cleaned) if p.strip()]

    for para in paragraphs:
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(para) if s.strip()]
        current = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_split_long_sentence(sent, max_chars))
                continue

            candidate = f"{current} {sent}".strip() if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sent

        if current:
            chunks.append(current)

    return _merge_tiny_orphans(chunks, max_chars)


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    # Reserve 1 char for continuing comma when splitting mid-sentence
    eff_max = max(12, max_chars - 1)
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(sentence) if p.strip()]
    raw_chunks: List[str] = []
    current = ""

    for part in parts:
        if len(part) > max_chars:
            if current:
                raw_chunks.append(current)
                current = ""
            raw_chunks.extend(_prosodic_split_words(part, max_chars))
            continue

        candidate = f"{current} {part}".strip() if current else part
        if len(candidate) <= eff_max:
            current = candidate
        else:
            if current:
                raw_chunks.append(current)
            current = part

    if current:
        raw_chunks.append(current)

    # Ensure non-final chunks of a split sentence end with continuing punctuation (',')
    # so Chatterbox punc_norm() does not insert a hard falling-pitch period mid-sentence.
    if len(raw_chunks) > 1:
        for i in range(len(raw_chunks) - 1):
            raw_chunks[i] = _ensure_continuing_comma(raw_chunks[i], max_chars)
    return raw_chunks


def _prosodic_split_words(text: str, max_chars: int) -> List[str]:
    """
    Split a long unpunctuated clause into natural Indonesian breath groups <= `max_chars`
    using boundary scoring (preferring splits before conjunctions and forbidding splits
    after glue words or before particles/units).
    """
    words = text.split()
    if not words:
        return []

    out: List[str] = []
    idx = 0
    n = len(words)

    while idx < n:
        # Handle single pathological word longer than max_chars
        if len(words[idx]) > max_chars:
            w = words[idx]
            for pos in range(0, len(w), max_chars):
                out.append(w[pos : pos + max_chars])
            idx += 1
            continue

        # Find farthest word index `max_end` that still fits within max_chars (leave 1 char for comma if not final)
        length = 0
        max_end = idx
        while max_end < n:
            add = len(words[max_end]) + (1 if max_end > idx else 0)
            limit = max_chars if max_end == n - 1 else max(10, max_chars - 1)
            if length + add > limit:
                break
            length += add
            max_end += 1

        if max_end >= n:
            out.append(" ".join(words[idx:n]))
            break

        # Score candidate split positions `cut` in (idx+1 .. max_end)
        # Prefer cuts in the second half of the window (45%..100%) to keep balanced phrases
        best_cut = max_end
        best_score = -1e9
        min_cut = max(idx + 1, idx + max(1, (max_end - idx) // 3))

        for cut in range(min_cut, max_end + 1):
            prev_raw = words[cut - 1]
            next_raw = words[cut]
            prev_w = _clean_word(prev_raw)
            next_w = _clean_word(next_raw)

            # Mild preference for fuller chunks (avoid overly tiny chunks)
            fill_ratio = sum(len(w) for w in words[idx:cut]) / max(max_chars, 1)
            score = fill_ratio * 2.0

            # Avoid leaving a tiny 1-2 word orphan at the very end of the clause
            remaining_words = n - cut
            if 0 < remaining_words <= 2:
                score -= 6.0

            # Strong bonus for existing punctuation at prev_raw
            if prev_raw and prev_raw[-1] in ",;:—–":
                score += 8.0

            # Strong bonus for splitting BEFORE an Indonesian breath conjunction
            if next_w in _ID_BREATH_BEFORE:
                score += 5.5

            # Strong penalty for breaking right AFTER an Indonesian glue/preposition/number word
            if prev_w in _NO_BREAK_AFTER:
                score -= 7.5

            # Strong penalty for breaking right BEFORE a particle/unit/currency word
            if next_w in _NO_BREAK_BEFORE:
                score -= 7.5

            if score > best_score:
                best_score = score
                best_cut = cut

        chunk_str = " ".join(words[idx:best_cut])
        out.append(_ensure_continuing_comma(chunk_str, max_chars))
        idx = best_cut

    return out


def _merge_tiny_orphans(chunks: List[str], max_chars: int) -> List[str]:
    """Merge tiny trailing fragments into the preceding chunk whenever max_chars permits."""
    if len(chunks) <= 1:
        return chunks
    merged: List[str] = [chunks[0]]
    for ch in chunks[1:]:
        words = ch.split()
        prev = merged[-1]
        if len(words) <= 2 or len(ch) < 18:
            # Strip artificial continuing comma if merging back
            prev_clean = prev
            candidate = f"{prev_clean} {ch}".strip()
            if len(candidate) <= max_chars:
                merged[-1] = candidate
                continue
        merged.append(ch)
    return merged
