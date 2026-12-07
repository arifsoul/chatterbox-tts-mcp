"""
Indonesian-first TTS Text Normalizer, Automatic Foreign/Loanword Phoneticizer,
and Hybrid Multilingual Code-Switching Segmenter for Chatterbox-TTS.

Capabilities:
1. Numbers & Symbols (Bahasa Indonesia):
   - Currencies: Rp / Rp. / IDR, $ / US$ / USD, € / EUR, £ / GBP, ¥ / JPY / CNY,
     ₩ / KRW, ₹ / INR, ฿ / THB, RM / MYR, S$ / SGD, A$ / AUD, SAR, AED, ₿ / BTC
     (including shorthand multipliers like Rp 50rb, Rp 1,5jt, $2.5M, and cents).
   - Percentages (25%, 12,5%), temperatures (36,5°C), times (08:30 WIB),
     units (km/jam, kg, ml, GB, MB, kHz, ms, etc.), ordinals (ke-1, ke-25),
     numeric ranges (5-10, 2020-2026), versions (v2.1, 0.1.7), decimals, and
     plain integers (2026 -> "dua ribu dua puluh enam", 150.000 -> "seratus lima puluh ribu").
2. Foreign / English Loanword Pronunciation inside Indonesian text:
   - Tier 0: Hot-reloaded custom JSON dictionary (`data/pronunciation_dict.json`).
   - Tier 1: Curated tech/AI/business loanwords, multi-word phrases, and
     case-sensitive acronyms (e.g. "file" -> "fail", "one-shot" -> "wan syot",
     "MCP" -> "em si pi", "API" -> "e pi ai" while lowercase "api" stays "api").
   - Tier 2: Automatic detection of unknown English words via CMUdict (126k+ words)
     + orthography heuristics + ARPAbet -> Indonesian phonetic respelling,
     guarded by an Indonesian lexicon & morphology filter to prevent false positives.
3. Hybrid Multi-Model Code-Switching:
   - Explicit inline language tags: `[en]...[/en]`, `[ja]...[/ja]`, `[lang:fr]...[/lang]`.
   - Automatic routing of full English sentences/clauses (>= 4 consecutive English
     words) to `english` model while keeping 1-3 word loanword insertions smoothly
     spoken on the `indonesian` model via phonetic respelling.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional CMUdict (126,000+ English word ARPAbet pronunciations)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_cmudict() -> Dict[str, List[List[str]]]:
    try:
        import cmudict  # type: ignore

        return cmudict.dict()
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Indonesian number-to-words converter
# ---------------------------------------------------------------------------
_ID_UNITS = (
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
    "sepuluh",
    "sebelas",
)


def int_to_indonesian(n: int) -> str:
    """Convert an integer into natural Bahasa Indonesia words."""
    if n < 0:
        return f"minus {int_to_indonesian(-n)}"
    if n < 12:
        return _ID_UNITS[n]
    if n < 20:
        return f"{_ID_UNITS[n - 10]} belas"
    if n < 100:
        tens, rem = divmod(n, 10)
        base = f"{_ID_UNITS[tens]} puluh"
        return f"{base} {_ID_UNITS[rem]}" if rem else base
    if n < 200:
        rem = n - 100
        return f"seratus {int_to_indonesian(rem)}" if rem else "seratus"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_ID_UNITS[hundreds]} ratus"
        return f"{base} {int_to_indonesian(rem)}" if rem else base
    if n < 2000:
        rem = n - 1000
        return f"seribu {int_to_indonesian(rem)}" if rem else "seribu"

    scales = (
        (10**15, "kuadriliun"),
        (10**12, "triliun"),
        (10**9, "miliar"),
        (10**6, "juta"),
        (10**3, "ribu"),
    )
    for divisor, name in scales:
        if n >= divisor:
            lead, rem = divmod(n, divisor)
            lead_str = "se" if (divisor == 1000 and lead == 1) else f"{int_to_indonesian(lead)} "
            prefix = f"{lead_str}{name}" if lead_str == "se" else f"{lead_str}{name}"
            return f"{prefix} {int_to_indonesian(rem)}" if rem else prefix
    return str(n)


def digits_to_indonesian(digit_str: str) -> str:
    """Read decimal digits individually (e.g. '05' -> 'nol lima', '14' -> 'satu empat')."""
    return " ".join(_ID_UNITS[int(ch)] for ch in digit_str if ch.isdigit())


def parse_number_parts(raw: str, *, prefer_en_format: bool = False) -> Tuple[Optional[int], Optional[str]]:
    """
    Parse a formatted numeric string into `(integer_value, decimal_digit_str_or_None)`.

    Handles Indonesian style (`150.000`, `1.250.000,50`, `3,14`) and English style
    (`1,500`, `19.99`, `1,250.50`) cleanly.
    """
    s = raw.strip().replace(" ", "")
    if not s:
        return None, None

    sign = -1 if s.startswith("-") else 1
    if s[0] in "+-":
        s = s[1:]
    if not s or not any(ch.isdigit() for ch in s):
        return None, None

    int_part = s
    dec_part: Optional[str] = None

    has_dot = "." in s
    has_comma = "," in s

    if has_dot and has_comma:
        # Whichever appears last is the decimal separator.
        if s.rfind(",") > s.rfind("."):
            int_raw, dec_part = s.rsplit(",", 1)
            int_part = int_raw.replace(".", "")
        else:
            int_raw, dec_part = s.rsplit(".", 1)
            int_part = int_raw.replace(",", "")
    elif has_dot:
        parts = s.split(".")
        if len(parts) > 2:
            # Multiple dots: thousands separator if all trailing groups have 3 digits
            if all(len(p) == 3 and p.isdigit() for p in parts[1:]):
                int_part = "".join(parts)
            else:
                return None, None
        else:
            left, right = parts
            if not prefer_en_format and len(right) == 3 and left.isdigit() and left != "0":
                # Indonesian thousands separator (e.g. 150.000, 1.000)
                int_part = left + right
            else:
                # Decimal point (e.g. 3.5, 19.99, 0.500)
                int_part, dec_part = left, right
    elif has_comma:
        parts = s.split(",")
        if len(parts) > 2:
            if all(len(p) == 3 and p.isdigit() for p in parts[1:]):
                int_part = "".join(parts)
            else:
                return None, None
        else:
            left, right = parts
            if prefer_en_format and len(right) == 3 and left.isdigit() and left != "0":
                # English thousands separator (e.g. $1,500)
                int_part = left + right
            else:
                # Indonesian decimal comma (e.g. 3,5, 12,50)
                int_part, dec_part = left, right

    if not int_part.isdigit():
        return None, None
    if dec_part is not None and not dec_part.isdigit():
        return None, None

    val = sign * int(int_part)
    return val, dec_part


def number_str_to_indonesian(raw: str, *, prefer_en_format: bool = False) -> str:
    int_val, dec_part = parse_number_parts(raw, prefer_en_format=prefer_en_format)
    if int_val is None:
        return raw
    base = int_to_indonesian(int_val)
    if dec_part:
        if len(dec_part) == 1:
            return f"{base} koma {_ID_UNITS[int(dec_part)]}"
        return f"{base} koma {digits_to_indonesian(dec_part)}"
    return base


# ---------------------------------------------------------------------------
# Currency normalization (Rp, $, €, £, ¥, ₩, ₹, ฿, RM, S$, A$, SAR, AED, BTC, ...)
# ---------------------------------------------------------------------------
_CURRENCY_SPECS: Dict[str, Tuple[str, Optional[str], bool]] = {
    # symbol_key: (indonesian_name, subunit_name_or_None, prefer_en_number_format)
    "rp": ("rupiah", None, False),
    "idr": ("rupiah", None, False),
    "us$": ("dolar Amerika", "sen", True),
    "usd": ("dolar Amerika", "sen", True),
    "s$": ("dolar Singapura", "sen", True),
    "sgd": ("dolar Singapura", "sen", True),
    "a$": ("dolar Australia", "sen", True),
    "aud": ("dolar Australia", "sen", True),
    "hk$": ("dolar Hong Kong", "sen", True),
    "hkd": ("dolar Hong Kong", "sen", True),
    "$": ("dolar", "sen", True),
    "€": ("euro", "sen", True),
    "eur": ("euro", "sen", True),
    "£": ("poundsterling", "pens", True),
    "gbp": ("poundsterling", "pens", True),
    "¥": ("yen", None, True),
    "jpy": ("yen", None, True),
    "cny": ("yuan", None, True),
    "rmb": ("yuan", None, True),
    "₩": ("won", None, True),
    "krw": ("won", None, True),
    "₹": ("rupee", None, True),
    "inr": ("rupee", None, True),
    "฿": ("baht", None, True),
    "thb": ("baht", None, True),
    "rm": ("ringgit", "sen", False),
    "myr": ("ringgit", "sen", False),
    "sar": ("riyal", None, True),
    "aed": ("dirham", None, True),
    "chf": ("franc Swiss", None, True),
    "₿": ("bitkoin", None, True),
    "btc": ("bitkoin", None, True),
}

_SCALE_SUFFIX_MAP: Dict[str, str] = {
    "rb": "ribu",
    "ribu": "ribu",
    "k": "ribu",
    "jt": "juta",
    "juta": "juta",
    "m": "juta",       # handled contextually (M in Rp often means miliar; see below)
    "miliar": "miliar",
    "milyar": "miliar",
    "b": "miliar",
    "bn": "miliar",
    "t": "triliun",
    "triliun": "triliun",
}

_NUM_TOKEN = r"\d(?:[\d.,]*\d)?"

_CURRENCY_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(Rp\.?|IDR|US\$|USD|S\$|SGD|A\$|AUD|HK\$|HKD|EUR|GBP|JPY|CNY|RMB|KRW|INR|THB|MYR|SAR|AED|CHF|BTC|RM|\$|€|£|¥|₩|₹|฿|₿)"
    r"\s*"
    rf"({_NUM_TOKEN})"
    r"(?:\s*(rb|ribu|jt|juta|miliar|milyar|triliun|bn|k|K|m|M|b|B|t|T)\b)?",
    re.IGNORECASE,
)

# Suffix currency (e.g. "100 USD", "50 EUR", "150.000 IDR", "500€")
_CURRENCY_SUFFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    rf"({_NUM_TOKEN})"
    r"(?:\s*(rb|ribu|jt|juta|miliar|milyar|triliun|bn|k|K|m|M|b|B|t|T))?"
    r"\s*"
    r"(IDR|USD|SGD|AUD|HKD|EUR|GBP|JPY|CNY|RMB|KRW|INR|THB|MYR|SAR|AED|CHF|BTC|€|£|¥|₩|₹|฿|₿)"
    r"(?![A-Za-z0-9])",
)


def _format_currency(sym_raw: str, num_raw: str, scale_raw: Optional[str]) -> str:
    sym_key = sym_raw.rstrip(".").lower()
    spec = _CURRENCY_SPECS.get(sym_key)
    if spec is None:
        return f"{sym_raw} {num_raw}"
    curr_name, subunit, prefer_en = spec

    # Disambiguate 'M' / 'm': in Indonesian Rp/IDR, "Rp 2M" means "2 miliar"; in USD/$, "$2M" means "2 juta".
    scale_word = ""
    if scale_raw:
        sl = scale_raw.lower()
        if sl == "m":
            scale_word = "miliar" if sym_key in {"rp", "idr"} else "juta"
        else:
            scale_word = _SCALE_SUFFIX_MAP.get(sl, "")

    int_val, dec_part = parse_number_parts(num_raw, prefer_en_format=prefer_en)
    if int_val is None:
        return f"{sym_raw} {num_raw}"

    if scale_word:
        if dec_part and set(dec_part) != {"0"}:
            dec_clean = dec_part.rstrip("0")
            num_words = (
                f"{int_to_indonesian(int_val)} koma "
                f"{_ID_UNITS[int(dec_clean)] if len(dec_clean) == 1 else digits_to_indonesian(dec_clean)}"
            )
        else:
            num_words = int_to_indonesian(int_val)
        return f"{num_words} {scale_word} {curr_name}"

    # No explicit scale word
    if dec_part is not None:
        # Ignore trailing ",00" / ".00" (e.g. Rp 150.000,00 -> seratus lima puluh ribu rupiah)
        if set(dec_part) == {"0"}:
            return f"{int_to_indonesian(int_val)} {curr_name}"
        # For currencies with cents and exact 2 decimal digits (e.g. $19.99 -> sembilan belas dolar sembilan puluh sembilan sen)
        if subunit and len(dec_part) == 2:
            cents = int(dec_part)
            return f"{int_to_indonesian(int_val)} {curr_name} {int_to_indonesian(cents)} {subunit}"
        dec_words = _ID_UNITS[int(dec_part)] if len(dec_part) == 1 else digits_to_indonesian(dec_part)
        return f"{int_to_indonesian(int_val)} koma {dec_words} {curr_name}"

    return f"{int_to_indonesian(int_val)} {curr_name}"


# ---------------------------------------------------------------------------
# Percentages, temperatures, time, units, versions, ranges, ordinals, symbols
# ---------------------------------------------------------------------------
_PERCENT_RE = re.compile(rf"(?<![A-Za-z0-9])(-?{_NUM_TOKEN})\s*%")
_TEMP_RE = re.compile(rf"(?<![A-Za-z0-9])(-?{_NUM_TOKEN})\s*°\s*([CcFfKk])(?![A-Za-z])")
_TIME_RE = re.compile(
    r"(?:(?P<prefix>\b(?:pukul|jam))\s+)?(?<!\d)(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?:\s*(?P<tz>WIB|WITA|WIT|AM|PM))?\b",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"\b([vV])(\d+(?:\.\d+)+)\b")
_SEMVER_RE = re.compile(r"(?<!\d)(\d+\.\d+\.\d+(?:\.\d+)*)(?!\d)")
_ORDINAL_ID_RE = re.compile(r"\bke-(\d+)\b", re.IGNORECASE)
_NUM_RANGE_RE = re.compile(rf"(?<![A-Za-z0-9.,])({_NUM_TOKEN})\s*[–—-]\s*({_NUM_TOKEN})(?![A-Za-z0-9.,])")
_APPROX_NUM_RE = re.compile(rf"~\s*({_NUM_TOKEN})")

_UNIT_MAP: Dict[str, str] = {
    "km/jam": "kilometer per jam",
    "km/h": "kilometer per jam",
    "m/s": "meter per detik",
    "mbps": "megabit per detik",
    "kbps": "kilobit per detik",
    "gbps": "gigabit per detik",
    "khz": "kilohertz",
    "mhz": "megahertz",
    "ghz": "gigahertz",
    "hz": "hertz",
    "tb": "terabait",
    "gb": "gigabait",
    "mb": "megabait",
    "kb": "kilobait",
    "ms": "milidetik",
    "kg": "kilogram",
    "mg": "miligram",
    "gr": "gram",
    "km": "kilometer",
    "cm": "sentimeter",
    "mm": "milimeter",
    "ml": "mililiter",
    "dl": "desiliter",
    "mah": "miliamper jam",
    "kwh": "kilowat jam",
    "kw": "kilowat",
    "mw": "megawat",
    "fps": "frem per detik",
    "rpm": "ar pi em",
    "px": "piksel",
}

_UNIT_KEYS_SORTED = sorted(_UNIT_MAP.keys(), key=len, reverse=True)
_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(-?{_NUM_TOKEN})\s*(" + "|".join(re.escape(k) for k in _UNIT_KEYS_SORTED) + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Standalone bare number (after currencies/percentages/units/versions/ranges/times)
_BARE_NUMBER_RE = re.compile(rf"(?<![A-Za-z0-9])(-?{_NUM_TOKEN})(?![A-Za-z0-9])")


def normalize_numbers_and_symbols_id(text: str) -> str:
    """Normalize currencies, numbers, percentages, times, units, and symbols into spoken Bahasa Indonesia."""
    out = text

    # 1. Currency prefix (Rp. 150.000, $10, US$19.99, €25, Rp 1,5jt, ...)
    def _sub_curr_prefix(m: re.Match[str]) -> str:
        sym, num, scale = m.group(1), m.group(2), m.group(3)
        # Avoid matching ordinary words like "rm" unless uppercase "RM"
        if sym.lower() == "rm" and sym != "RM":
            return m.group(0)
        return _format_currency(sym, num, scale)

    out = _CURRENCY_PREFIX_RE.sub(_sub_curr_prefix, out)

    # 2. Currency suffix (100 USD, 150.000 IDR, 25€)
    def _sub_curr_suffix(m: re.Match[str]) -> str:
        return _format_currency(m.group(3), m.group(1), m.group(2))

    out = _CURRENCY_SUFFIX_RE.sub(_sub_curr_suffix, out)

    # 3. Temperatures (36,5°C)
    def _sub_temp(m: re.Match[str]) -> str:
        val = number_str_to_indonesian(m.group(1))
        unit = {"c": "derajat celsius", "f": "derajat fahrenheit", "k": "kelvin"}[m.group(2).lower()]
        return f"{val} {unit}"

    out = _TEMP_RE.sub(_sub_temp, out)

    # 4. Percentages (25%, 12,5%)
    out = _PERCENT_RE.sub(lambda m: f"{number_str_to_indonesian(m.group(1))} persen", out)

    # 5. Times (08:30 WIB, pukul 14:00)
    def _sub_time(m: re.Match[str]) -> str:
        prefix = (m.group("prefix") or "").strip()
        hour = int(m.group("h"))
        minute = int(m.group("m"))
        tz = (m.group("tz") or "").strip()
        tz_map = {"wib": "we i be", "wita": "wita", "wit": "we i te", "am": "e em", "pm": "pi em"}
        tz_spoken = tz_map.get(tz.lower(), tz) if tz else ""
        if minute == 0:
            time_spoken = f"{int_to_indonesian(hour)} tepat" if prefix else int_to_indonesian(hour)
        else:
            time_spoken = f"{int_to_indonesian(hour)} lewat {int_to_indonesian(minute)}"
        parts = [p for p in (prefix, time_spoken, tz_spoken) if p]
        return " ".join(parts)

    out = _TIME_RE.sub(_sub_time, out)

    # 6. Version strings (v2.1, 0.1.7)
    def _sub_version(m: re.Match[str]) -> str:
        nums = " titik ".join(int_to_indonesian(int(p)) for p in m.group(2).split("."))
        return f"versi {nums}"

    out = _VERSION_RE.sub(_sub_version, out)
    out = _SEMVER_RE.sub(
        lambda m: " titik ".join(int_to_indonesian(int(p)) for p in m.group(1).split(".")),
        out,
    )

    # 7. Ordinals (ke-1, ke-25)
    out = _ORDINAL_ID_RE.sub(lambda m: f"ke {int_to_indonesian(int(m.group(1)))}", out)

    # 8. Units (100 km/jam, 16 GB, 24 kHz, 150 ms)
    def _sub_unit(m: re.Match[str]) -> str:
        num_spoken = number_str_to_indonesian(m.group(1))
        unit_spoken = _UNIT_MAP[m.group(2).lower()]
        return f"{num_spoken} {unit_spoken}"

    out = _UNIT_RE.sub(_sub_unit, out)

    # 9. Approximate tilde (~10 -> sekitar sepuluh)
    out = _APPROX_NUM_RE.sub(lambda m: f"sekitar {number_str_to_indonesian(m.group(1))}", out)

    # 10. Numeric ranges (5-10, 2020-2026)
    out = _NUM_RANGE_RE.sub(
        lambda m: f"{number_str_to_indonesian(m.group(1))} sampai {number_str_to_indonesian(m.group(2))}",
        out,
    )

    # 11. Bare numbers (2026, 150.000, 3,14, -5)
    def _sub_bare_number(m: re.Match[str]) -> str:
        token = m.group(1)
        # Preserve trailing sentence period/comma!
        trailing = ""
        while token and token[-1] in ".,":
            trailing = token[-1] + trailing
            token = token[:-1]
        if not token:
            return m.group(0)
        return number_str_to_indonesian(token) + trailing

    out = _BARE_NUMBER_RE.sub(_sub_bare_number, out)

    # 12. Common inline symbols
    out = re.sub(r"\s+&\s+", " dan ", out)
    out = re.sub(r"\s+\+\s+", " plus ", out)
    out = re.sub(r"\s+=\s+", " sama dengan ", out)
    out = re.sub(r"\s+×\s+", " kali ", out)
    out = re.sub(r"\s+÷\s+", " bagi ", out)
    out = re.sub(r"\s+/\s+", " atau ", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out


# ---------------------------------------------------------------------------
# Curated Indonesian-context Foreign Loanwords, Phrases & Acronyms
# ---------------------------------------------------------------------------
# Multi-word phrases (case-insensitive, matched longest-first before single words)
CURATED_PHRASES_ID: Dict[str, str] = {
    "text-to-speech": "teks tu spic",
    "text to speech": "teks tu spic",
    "speech-to-text": "spic tu teks",
    "speech to text": "spic tu teks",
    "artificial intelligence": "artifisyel intelijens",
    "machine learning": "mesin lerning",
    "deep learning": "dip lerning",
    "voice cloning": "vois kloning",
    "voice clone": "vois klon",
    "one-shot": "wan syot",
    "one shot": "wan syot",
    "zero-shot": "ziro syot",
    "zero shot": "ziro syot",
    "few-shot": "fyu syot",
    "few shot": "fyu syot",
    "open-source": "open sors",
    "open source": "open sors",
    "real-time": "ril taim",
    "real time": "ril taim",
    "fine-tuning": "fain tuning",
    "fine-tuned": "fain tun",
    "fine tuning": "fain tuning",
    "end-to-end": "en tu en",
    "plug-and-play": "plag en plei",
    "cloud computing": "klaud kompyuting",
    "user interface": "yuser interfeis",
    "pull request": "pul rikwes",
    "use case": "yus keis",
    "best practice": "bes prektis",
    "step by step": "step bai step",
    "up to date": "ap tu det",
    "by the way": "bai de wei",
    "check out": "cek aut",
    "sign up": "sain ap",
    "sign in": "sain in",
    "log in": "log in",
    "log out": "log aut",
    "stand by": "sten bai",
    "google colab": "gugel koleb",
    "google drive": "gugel draif",
    "hugging face": "haging-feis",
    "huggingface": "haging-feis",
}

# Case-sensitive UPPERCASE acronyms (so 'API' != Indonesian 'api', 'ID' != 'id')
CURATED_ACRONYMS_UPPER: Dict[str, str] = {
    "AI": "e ai",
    "API": "e pi ai",
    "ASR": "e es ar",
    "AWS": "e dabel yu es",
    "B2B": "bi tu bi",
    "B2C": "bi tu si",
    "CEO": "si i o",
    "CFO": "si ef o",
    "CLI": "si el ai",
    "CPU": "si pi yu",
    "CSS": "si es es",
    "CSV": "si es vi",
    "CTO": "si ti o",
    "DNS": "di en es",
    "FAQ": "ef e kyu",
    "GPU": "ji pi yu",
    "GUI": "ji yu ai",
    "HDD": "ha de de",
    "HRD": "ha er de",
    "HTML": "ha te em el",
    "HTTP": "ha te te pe",
    "HTTPS": "ha te te pe es",
    "ID": "ai di",
    "IDE": "ai di i",
    "IP": "ai pi",
    "IT": "ai ti",
    "JSON": "jeison",
    "JWT": "je we te",
    "KPI": "kei pi ai",
    "KTP": "ka te pe",
    "LLM": "el el em",
    "MCP": "em si pi",
    "ML": "em el",
    "MP3": "em pi tri",
    "NLP": "en el pi",
    "NPWP": "en pe we pe",
    "OCR": "o si ar",
    "OS": "o es",
    "PDF": "pi di ef",
    "PNG": "pi en ji",
    "PPN": "pe pe en",
    "QR": "kyu ar",
    "RAG": "reg",
    "RAM": "rem",
    "REST": "res",
    "ROI": "ar o ai",
    "SDK": "es di kei",
    "SDM": "es de em",
    "SEO": "es i o",
    "SLA": "es el e",
    "SQL": "es kyu el",
    "SSD": "es es di",
    "SSH": "es es ha",
    "SSL": "es es el",
    "STT": "es ti ti",
    "TTS": "ti ti es",
    "UI": "yu ai",
    "UMKM": "u em ka em",
    "URL": "yu ar el",
    "USB": "yu es bi",
    "UX": "yu eks",
    "VPN": "vi pi en",
    "VRAM": "vi rem",
    "WAV": "wef",
    "WIB": "we i be",
    "WIT": "we i te",
    "YAML": "yamel",
}

# Curated single English/foreign loanwords commonly used inside Indonesian speech
CURATED_LOANWORDS_ID: Dict[str, str] = {
    "account": "akaun",
    "antigravity": "antigreviti",
    "auth": "ot",
    "backend": "beken",
    "backup": "bekap",
    "baseline": "beislain",
    "batch": "bec",
    "benchmark": "bencmark",
    "bluetooth": "blutut",
    "boost": "bus",
    "branch": "brenc",
    "browser": "brauser",
    "bug": "bag",
    "bugs": "bags",
    "build": "bild",
    "cache": "kes",
    "cached": "kes",
    "channel": "cenel",
    "chat": "cet",
    "chatgpt": "cet ji pi ti",
    "chatterbox": "caterboks",
    "check": "cek",
    "checkout": "cekaut",
    "checkpoint": "cekpoin",
    "chunk": "cang",
    "chunks": "cangs",
    "claude": "klod",
    "clean": "klin",
    "clear": "klir",
    "click": "klik",
    "client": "klaien",
    "clone": "klon",
    "cloud": "klaud",
    "cloudflare": "klaudfler",
    "code": "kod",
    "coding": "koding",
    "colab": "koleb",
    "commit": "komit",
    "cursor": "kersor",
    "custom": "kastem",
    "dashboard": "desbord",
    "database": "databeis",
    "deadline": "dedlain",
    "debug": "dibag",
    "default": "difolt",
    "deploy": "diploi",
    "design": "disain",
    "device": "divais",
    "display": "displei",
    "docker": "doker",
    "domain": "domein",
    "downgrade": "daungred",
    "download": "daunlod",
    "drive": "draif",
    "email": "imel",
    "endpoint": "enpoin",
    "engine": "enjin",
    "fast": "fas",
    "fastapi": "fas e pi ai",
    "feature": "ficer",
    "feedback": "fidbek",
    "file": "fail",
    "files": "fails",
    "firmware": "fermwer",
    "fix": "fiks",
    "follow": "folo",
    "frame": "frem",
    "framework": "fremwerk",
    "frontend": "fronen",
    "gemini": "jeminai",
    "github": "githab",
    "google": "gugel",
    "guideline": "gaidlain",
    "hardware": "hardwer",
    "header": "heder",
    "headline": "hedlain",
    "home": "hom",
    "host": "hos",
    "image": "imej",
    "inference": "inferens",
    "iphone": "aifon",
    "issue": "isyu",
    "json": "jeison",
    "key": "ki",
    "keys": "kis",
    "latency": "letensi",
    "layout": "leiaut",
    "library": "laibreri",
    "like": "laik",
    "link": "ling",
    "linux": "linuks",
    "live": "laif",
    "load": "lod",
    "localhost": "lokalhos",
    "login": "login",
    "logout": "logaut",
    "meeting": "miting",
    "merge": "merj",
    "message": "mesej",
    "middleware": "midelwer",
    "ngrok": "engrok",
    "noise": "nois",
    "offline": "oflain",
    "online": "onlain",
    "openai": "open e ai",
    "outline": "autlain",
    "package": "pekej",
    "page": "peij",
    "password": "paswerd",
    "patch": "pec",
    "path": "pet",
    "payload": "peilod",
    "pipeline": "paiplain",
    "plugin": "plagin",
    "popup": "popap",
    "power": "pauer",
    "preload": "prilod",
    "preview": "privyu",
    "private": "praivet",
    "profile": "profail",
    "prompt": "prom",
    "proxy": "proksi",
    "public": "pablik",
    "pull": "pul",
    "push": "pus",
    "python": "paiton",
    "pytorch": "paitorc",
    "query": "kweri",
    "queue": "kyu",
    "rate": "reit",
    "realtime": "riltaim",
    "release": "rilis",
    "reload": "rilod",
    "request": "rikwes",
    "research": "riserc",
    "review": "rivyu",
    "router": "rauter",
    "runtime": "rantaim",
    "saas": "sas",
    "scale": "skeil",
    "schedule": "skejul",
    "score": "skor",
    "screen": "skrin",
    "script": "skrip",
    "scroll": "skrol",
    "scrolling": "skroling",
    "hape": "ha-pe",
    "hp": "ha-pe",
    "handphone": "henfon",
    "smartphone": "smartfon",
    "podcast": "podkes",
    "reels": "rils",
    "healing": "hiling",
    "burnout": "bernaut",
    "overthinking": "overtingking",
    "search": "serc",
    "secret": "sikret",
    "secrets": "sikrets",
    "secure": "sekyur",
    "security": "sekyuriti",
    "settings": "setings",
    "setup": "setap",
    "share": "syer",
    "smooth": "smut",
    "software": "sofwer",
    "sound": "saun",
    "speech": "spic",
    "speed": "spid",
    "startup": "startap",
    "storage": "storej",
    "stream": "strim",
    "streaming": "striming",
    "style": "stail",
    "subscribe": "sabskraib",
    "swipe": "swaip",
    "theme": "tim",
    "throughput": "truput",
    "timeline": "taimlain",
    "timeout": "taimaut",
    "tool": "tul",
    "tools": "tuls",
    "touch": "tac",
    "training": "treining",
    "tunnel": "tanel",
    "update": "apdet",
    "upgrade": "apgred",
    "upload": "aplod",
    "username": "yusernem",
    "view": "vyu",
    "voice": "vois",
    "voucher": "vaucer",
    "website": "websait",
    "weight": "weit",
    "weights": "weits",
    "whatsapp": "wotsap",
    "wifi": "waifai",
    "windows": "windous",
    "workflow": "werkflo",
    "wrapper": "reper",
    "youtube": "yutub",
}

# Common Indonesian words that also exist in CMUdict or look ambiguous — NEVER auto-respell!
_INDONESIAN_SAFE_WORDS = frozenset(
    {
        "acara", "ada", "adalah", "adik", "agar", "ahmad", "air", "akan", "akhir",
        "aktif", "aktual", "aku", "alam", "alamat", "alat", "ambil", "anak", "analisis",
        "anda", "andi", "antara", "apa", "apakah", "api", "aplikasi", "area", "arus",
        "asal", "asli", "atau", "atas", "audio", "awal", "ayo",
        "bagian", "bagus", "bahagia", "bahan", "bahasa", "bahwa", "baik", "baju",
        "bali", "bandung", "bangga", "bangsa", "bantu", "banyak", "bapak", "barang",
        "baris", "baru", "basis", "batas", "bawa", "bawah", "bayar", "bebas", "beda",
        "begini", "begitu", "belajar", "belas", "beli", "belum", "benar", "bentuk",
        "berapa", "berat", "berhasil", "berita", "bersama", "besar", "besok", "biasa",
        "bicara", "bidang", "bila", "bilang", "bintang", "bisa", "bisnis", "boleh",
        "bonus", "bram", "buah", "buat", "buka", "bukan", "buku", "bulan", "bunga",
        "butuh", "cahaya", "cara", "cari", "cepat", "cerita", "cinta", "coba", "contoh",
        "cukup", "dalam", "dan", "dana", "dapat", "dari", "dasar", "data", "datang",
        "dekat", "delapan", "demi", "demikian", "demo", "dengan", "dengar", "depan",
        "desa", "detail", "di", "dia", "dialog", "digital", "dinamis", "diri", "diskon",
        "dolar", "dua", "duduk", "dulu", "dunia",
        "ekonomi", "empat", "enak", "enam", "energi", "era", "euro",
        "faktor", "fakta", "final", "fokus", "formal", "format", "foto", "fungsi",
        "galeri", "gambar", "ganti", "garis", "gaya", "gelap", "generasi", "global",
        "gratis", "guna", "guru",
        "habis", "hadir", "hak", "hal", "halaman", "halo", "hampir", "hanya", "harga",
        "hari", "harus", "hasil", "hati", "hebat", "hidup", "hilang", "hingga", "hitam",
        "hujan", "hukum",
        "ibu", "ide", "ideal", "ikut", "ilmu", "indah", "indonesia", "industri", "info",
        "informasi", "ingat", "ingin", "ini", "instan", "integrasi", "internet", "inti",
        "isi", "istilah", "itu",
        "jadi", "jaga", "jakarta", "jalan", "jam", "jangan", "jarak", "jarang", "jasa",
        "jatuh", "jauh", "jawa", "jawab", "jelas", "jenis", "jika", "jiwa", "jual",
        "juga", "jumlah", "juta",
        "kabar", "kado", "kaki", "kalau", "kali", "kalimat", "kamera", "kami", "kamis",
        "kamu", "kanan", "kantor", "kapan", "karakter", "karena", "karya", "kasih",
        "kasus", "kata", "katalog", "kategori", "kau", "kawan", "ke", "kecil", "kedua",
        "kelas", "keluar", "keluarga", "kembali", "kemerdekaan", "kemudian", "kenal",
        "kenapa", "kepada", "kepala", "kerja", "kertas", "ketika", "khusus", "kini",
        "kiri", "kirim", "kita", "klasik", "kloning", "kolam", "koma", "komputer",
        "komunikasi", "kondisi", "konfigurasi", "kontak", "konteks", "konten", "kontrol",
        "kota", "kualitas", "kuat", "kunci", "kurang", "kursus",
        "lagi", "lagu", "lahir", "lain", "lakukan", "lalu", "lama", "langkah", "langsung",
        "lantai", "laporan", "latihan", "laut", "layanan", "lebih", "legal", "lewat",
        "lihat", "lima", "lingkungan", "listrik", "logika", "logo", "lokal", "lokasi",
        "luas", "lulus", "lupa", "lurus",
        "maaf", "macam", "mahal", "main", "maka", "makan", "makin", "makna", "malam",
        "mampu", "mana", "manfaat", "manis", "manual", "manusia", "marah", "mari",
        "masa", "masalah", "masih", "masing", "masuk", "mata", "materi", "mau", "media",
        "medis", "melalui", "melihat", "memang", "membaca", "membuat", "memiliki",
        "memori", "menang", "menjadi", "menteri", "menu", "merah", "mereka", "merasa",
        "mesin", "meski", "metode", "miliar", "milik", "minggu", "minimal", "minta",
        "minum", "mirip", "modal", "mode", "model", "modern", "mohon", "momen", "monitor",
        "moral", "motor", "muda", "mudah", "mulai", "mulus", "muncul", "mungkin", "murah",
        "musik",
        "naik", "nama", "namun", "nanti", "nara", "nasi", "nasional", "natural", "negara",
        "negeri", "netral", "nilai", "nol", "nomor", "normal", "nyaman", "nyata",
        "objek", "oke", "oleh", "operasi", "operator", "optimis", "orang", "otomatis",
        "pada", "pagi", "paham", "pakai", "paket", "paling", "panas", "panjang", "pantai",
        "para", "parameter", "pasar", "pasti", "peduli", "pelajar", "pelatihan", "peluang",
        "pembayaran", "pemerintah", "pendek", "pengalaman", "pengguna", "pengujian",
        "penting", "penuh", "peran", "perang", "percaya", "perempuan", "pergi", "periksa",
        "perlu", "pernah", "persen", "persis", "pertama", "pesan", "peserta", "pihak",
        "pikir", "pilih", "pilihan", "pindah", "pintar", "pintu", "poin", "pola", "politik",
        "posisi", "positif", "potensi", "praktis", "pria", "pribadi", "prinsip", "produk",
        "produksi", "profesional", "profil", "program", "proyek", "publik", "pukul",
        "pula", "pulang", "pulau", "puluh", "punya", "pusat", "putih", "putra", "putri",
        "putus",
        "rabu", "radio", "ragu", "rakyat", "ramah", "ramai", "rasa", "rata", "ratus",
        "referensi", "regional", "rencana", "rendah", "resmi", "respon", "respons",
        "ribu", "ringan", "ringgit", "riyal", "romantis", "ruang", "rumah", "rumus",
        "rupiah", "rusak",
        "saat", "sabar", "sabtu", "sadar", "saja", "sakit", "salah", "salam", "saldo",
        "sama", "sambil", "sampai", "sana", "sangat", "santai", "saran", "sarana", "satu",
        "saudara", "saya", "sebab", "sebagai", "sebelas", "sebelum", "sebenarnya",
        "sebut", "secara", "sedang", "sederhana", "sedih", "sedikit", "segala", "segera",
        "sehat", "sehingga", "sejak", "sejarah", "sekali", "sekarang", "sekitar",
        "sekolah", "sektor", "selain", "selalu", "selama", "selamat", "selasa", "selatan",
        "selesai", "seluruh", "semangat", "semakin", "sembilan", "sementara", "semoga",
        "semua", "semuanya", "senang", "sendiri", "seni", "senin", "sentral", "seorang",
        "sepuluh", "seratus", "seribu", "sering", "serius", "serta", "sesuai", "sesuatu",
        "setelah", "setiap", "setuju", "siang", "siap", "siapa", "sifat", "sikap",
        "silakan", "simbol", "simpan", "sinergi", "singkat", "sini", "sintesis", "sinyal",
        "sisa", "sisi", "sistem", "siti", "situasi", "skala", "skema", "skenario", "soal",
        "solo", "solusi", "sore", "sosial", "spesial", "stabil", "standar", "statis",
        "status", "strategi", "struktur", "studio", "suami", "suara", "suasana", "suatu",
        "sudah", "suka", "sukses", "sulit", "sumber", "sungguh", "supaya", "surat",
        "syarat",
        "tabel", "tadi", "tahan", "tahu", "tahun", "tajam", "tak", "takut", "tambah",
        "tampak", "tampil", "tamu", "tanah", "tanda", "tangan", "tanggal", "tanggung",
        "tanpa", "tanya", "tapi", "target", "tarif", "tata", "tegas", "teknik", "teknis",
        "teknologi", "teks", "telah", "teman", "tempat", "tempo", "temu", "tenaga",
        "tenang", "tengah", "tentang", "tentu", "teori", "tepat", "terang", "terbaik",
        "terbaru", "terbuka", "terdiri", "terhadap", "terima", "terjadi", "terkait",
        "terkenal", "terlalu", "terlihat", "termasuk", "ternyata", "tersebut", "tersedia",
        "tertentu", "terus", "terutama", "tetap", "tetapi", "tiap", "tiba", "tidak",
        "tidur", "tiga", "tim", "timur", "tindakan", "tinggal", "tinggi", "tingkat",
        "tipe", "tipis", "titik", "toko", "tokoh", "tolong", "topik", "total", "tradisi",
        "transaksi", "triliun", "tua", "tugas", "tuhan", "tujuan", "tujuh", "tulis",
        "tumbuh", "tunggu", "turun", "tutup",
        "uang", "ubah", "udara", "ujian", "ukur", "ukuran", "ulang", "umum", "umur",
        "undang", "unik", "unit", "untuk", "untung", "upaya", "urutan", "usaha", "usia",
        "utama", "utara",
        "valid", "variasi", "versi", "video", "virtual", "visi", "visual", "vital",
        "volume",
        "wajah", "wajar", "wajib", "waktu", "walau", "walaupun", "wanita", "warga",
        "warna", "warung", "wilayah", "wisata", "wujud",
        "ya", "yaitu", "yakin", "yakni", "yang", "yen", "yuan",
        "zaman", "zona",
    }
)

# Indonesian derivational affixes — words with these + Indonesian vowels are Indonesian
_ID_MORPH_RE = re.compile(
    r"^(?:me(?:ng|ny|m|n)?|be(?:r)?|te(?:r)?|pe(?:ng|ny|m|n|r)?|di|ke|se)[a-z]{3,}(?:kan|nya|lah|kah|pun|an|i)?$"
    r"|^[a-z]{3,}(?:nya|lah|kah|pun)$",
    re.IGNORECASE,
)

# Orthographic cues strongly indicative of English words (rare/non-phonetic in Bahasa Indonesia)
_ENGLISH_ORTHO_RE = re.compile(
    r"(?:sh|ch|th|ph|wh|ck|qu|ght|tion|sion|cious|tious|ough|augh|eigh|dge|tch|"
    r"ee|oo|ea|oa|ou|ow|aw|ew|ay|ey|oy|igh|kn|wr|"
    r"ble$|ple$|tle$|dle$|gle$|kle$|zle$|ture$|sure$|ious$|eous$|"
    r"ment$|ness$|less$|ful$|ship$|hood$|ward$|wise$|ize$|ify$|ive$|ous$|"
    r"ing$|ied$|ies$|ed$|ll|ss|tt|pp|ff|zz|cc|dd|bb|gg|"
    r"[bcdfghjklmnpqrstvwxyz]e$)",
    re.IGNORECASE,
)

# ARPAbet -> Bahasa Indonesia phonetic spelling table
_ARPABET_TO_ID: Dict[str, str] = {
    "AA": "a",
    "AE": "e",
    "AH": "a",    # stressed AH1/AH2 -> 'a', unstressed AH0 -> 'e' (handled in function)
    "AO": "o",
    "AW": "au",
    "AY": "ai",
    "B": "b",
    "CH": "c",
    "D": "d",
    "DH": "d",
    "EH": "e",
    "ER": "er",
    "EY": "ei",
    "F": "f",
    "G": "g",
    "HH": "h",
    "IH": "i",
    "IY": "i",
    "JH": "j",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ng",
    "OW": "o",
    "OY": "oi",
    "P": "p",
    "R": "r",
    "S": "s",
    "SH": "sy",
    "T": "t",
    "TH": "t",
    "UH": "u",
    "UW": "u",
    "V": "v",
    "W": "w",
    "Y": "y",
    "Z": "z",
    "ZH": "zy",
}


def arpabet_to_indonesian(phonemes: Sequence[str]) -> str:
    """Convert a CMUdict ARPAbet phoneme sequence into clean Indonesian phonetic spelling."""
    out: List[str] = []
    for idx, ph in enumerate(phonemes):
        stress = ph[-1] if ph and ph[-1].isdigit() else ""
        base = ph[:-1] if stress else ph

        if base == "AH":
            # Unstressed schwa -> 'e' (or 'a' at end of word like 'sofa'/'data')
            if stress == "0":
                out.append("a" if idx == len(phonemes) - 1 else "e")
            else:
                out.append("a")
        else:
            out.append(_ARPABET_TO_ID.get(base, base.lower()))

    joined = "".join(out)
    # Collapse awkward double letters (e.g. 'ii' -> 'i', 'uu' -> 'u', 'ss' -> 's')
    joined = re.sub(r"([a-z])\1+", r"\1", joined)
    return joined


def _looks_indonesian(word_low: str) -> bool:
    if word_low in _INDONESIAN_SAFE_WORDS:
        return True
    if len(word_low) <= 2:
        return True
    # Indonesian affix morphology check (exclude common English words ending in -ed/-ing/-tion)
    if _ID_MORPH_RE.match(word_low) and not re.search(r"(?:sh|ch|th|ph|wh|ck|qu|ght|tion|sion|oo|ee|ea|ou|ow|ing$|ed$)", word_low):
        return True
    return False


def _respell_single_word(
    word: str,
    custom_dict: Dict[str, str],
    cmu: Dict[str, List[List[str]]],
) -> str:
    """Respell an English/foreign word into Indonesian phonetics if appropriate."""
    low = word.lower()

    # Tier 0: Custom user dictionary (case-sensitive match first, then lowercase)
    if word in custom_dict:
        return custom_dict[word]
    if low in custom_dict:
        return custom_dict[low]

    # Tier 1a: Exact uppercase acronyms (API, MCP, GPU, TTS, etc.)
    if word.isupper() and word in CURATED_ACRONYMS_UPPER:
        return CURATED_ACRONYMS_UPPER[word]

    # Tier 1b: Curated loanwords
    if low in CURATED_LOANWORDS_ID:
        return CURATED_LOANWORDS_ID[low]

    # Skip Indonesian words & short words
    if _looks_indonesian(low):
        return word

    # Tier 2: Unknown English word in CMUdict with English orthographic signature
    if cmu and low in cmu and _ENGLISH_ORTHO_RE.search(low):
        phonetic = arpabet_to_indonesian(cmu[low][0])
        if phonetic and phonetic != low:
            return phonetic

    return word


class CustomPronunciationDict:
    """Hot-reloading JSON pronunciation dictionary (`{"word": "spoken form"}`)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._mtime: float = -1.0
        self._data: Dict[str, str] = {}

    def get(self) -> Dict[str, str]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            mtime = self.path.stat().st_mtime
            if mtime != self._mtime:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = {
                        str(k).strip(): str(v).strip()
                        for k, v in raw.items()
                        if str(k).strip() and str(v).strip() and not str(k).startswith("_")
                    }
                self._mtime = mtime
        except Exception as exc:
            logger.warning("Failed to load pronunciation dict %s: %s", self.path, exc)
        return self._data


# Precompiled multi-word phrase regex
_CURATED_PHRASE_KEYS = sorted(CURATED_PHRASES_ID.keys(), key=len, reverse=True)
_CURATED_PHRASE_RE = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(re.escape(k) for k in _CURATED_PHRASE_KEYS) + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Token regex matching hyphenated words or plain words (preserving punctuation & whitespace)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def normalize_foreign_loanwords_id(
    text: str,
    *,
    custom_dict: Optional[Dict[str, str]] = None,
) -> str:
    """
    Detect English/foreign loanwords and acronyms embedded inside Bahasa Indonesia
    text and convert them to Indonesian phonetic spelling for smooth single-model TTS.
    """
    cdict = custom_dict or {}
    cmu = _load_cmudict()

    out = text

    # 1. Custom multi-word phrases first (if any contain spaces or hyphens)
    custom_multi = {k: v for k, v in cdict.items() if " " in k or "-" in k}
    if custom_multi:
        keys = sorted(custom_multi.keys(), key=len, reverse=True)
        pat = re.compile(
            r"(?<![A-Za-z0-9])(" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        lut = {k.lower(): v for k, v in custom_multi.items()}
        out = pat.sub(lambda m: lut[m.group(1).lower()], out)

    # 2. Curated multi-word phrases
    out = _CURATED_PHRASE_RE.sub(lambda m: CURATED_PHRASES_ID[m.group(1).lower()], out)

    # 3. Single words and hyphenated compounds
    def _sub_token(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in cdict:
            return cdict[tok]
        if tok.lower() in cdict:
            return cdict[tok.lower()]
        if "-" in tok:
            parts = tok.split("-")
            # Avoid mangling Indonesian reduplication (e.g. "orang-orang", "rata-rata")
            if len(parts) == 2 and parts[0].lower() == parts[1].lower():
                return tok
            if parts[0].lower() == "ke":
                return tok
            respelled = [_respell_single_word(p, cdict, cmu) for p in parts]
            if respelled != parts:
                return " ".join(respelled)
            return tok
        return _respell_single_word(tok, cdict, cmu)

    out = _WORD_TOKEN_RE.sub(_sub_token, out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out


# ---------------------------------------------------------------------------
# Hybrid Multilingual Code-Switching (Explicit [en]...[/en] + Auto-Detect)
# ---------------------------------------------------------------------------
SUPPORTED_LANG_TAGS = frozenset(
    {
        "id", "en", "ar", "da", "de", "el", "es", "fi", "fr", "he", "hi",
        "it", "ja", "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw",
        "tr", "zh",
    }
)

_LANG_TAG_RE = re.compile(
    r"\[(?:lang:)?(?P<close>/)?(?P<code>[a-z]{2}|lang)\]",
    re.IGNORECASE,
)

# High-confidence English function words that almost never appear in Bahasa Indonesia
_EN_FUNCTION_WORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "be", "been", "being", "am",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "can", "could", "may", "might", "must",
        "this", "that", "these", "those", "here", "there", "where", "when",
        "what", "which", "who", "whom", "whose", "why", "how",
        "we", "you", "they", "he", "she", "it", "our", "your", "their", "his", "her", "its",
        "with", "from", "about", "into", "through", "during", "before", "after",
        "between", "without", "because", "while", "although", "however",
        "and", "but", "or", "not", "very", "just", "now", "today", "tomorrow",
        "welcome", "please", "thank", "thanks", "hello", "good", "morning", "everyone",
        "testing", "using", "new", "for", "of", "to", "in", "on", "at", "by", "as",
    }
)

_ID_FUNCTION_WORDS = frozenset(
    {
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
        "adalah", "tidak", "bisa", "akan", "sudah", "telah", "juga", "atau", "karena",
        "tetapi", "tapi", "namun", "jika", "kalau", "agar", "supaya", "bahwa", "saya",
        "aku", "kami", "kita", "anda", "kamu", "mereka", "nya", "sangat", "lebih",
        "paling", "semua", "semuanya", "selamat", "halo", "terima", "kasih", "hasil",
        "suara", "bahasa", "indonesia", "menggunakan", "lewat", "sebagai", "seperti",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class LanguageSegment:
    text: str
    language: str  # e.g. 'id', 'en', 'ja', ...
    explicit: bool = False


def _is_english_sentence(sentence: str, min_words: int = 4) -> bool:
    """Detect whether a sentence/clause is predominantly English (>= min_words)."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", sentence)]
    if len(words) < min_words:
        return False

    id_hits = sum(1 for w in words if w in _ID_FUNCTION_WORDS or w in _INDONESIAN_SAFE_WORDS)
    en_func_hits = sum(1 for w in words if w in _EN_FUNCTION_WORDS)

    if en_func_hits == 0:
        return False
    if id_hits >= en_func_hits and id_hits >= 2:
        return False

    cmu = _load_cmudict()
    if cmu:
        en_dict_hits = sum(1 for w in words if w in cmu and w not in _ID_FUNCTION_WORDS)
        en_ratio = en_dict_hits / len(words)
        return en_func_hits >= 2 and en_ratio >= 0.72 and (id_hits / len(words)) < 0.25

    return en_func_hits >= 3 and (id_hits / len(words)) < 0.2


def split_language_segments(
    text: str,
    *,
    default_language: str = "id",
    auto_code_switch: bool = True,
) -> List[LanguageSegment]:
    """
    Parse explicit inline language tags (`[en]...[/en]`, `[lang:ja]...[/lang]`)
    and optionally auto-detect long English sentences (>= 4 words) inside
    Indonesian text for hybrid multi-model synthesis.
    """
    segments: List[LanguageSegment] = []
    cur_lang = default_language
    explicit = False
    pos = 0

    for m in _LANG_TAG_RE.finditer(text):
        is_close = bool(m.group("close"))
        code = m.group("code").lower()
        if not is_close and code not in SUPPORTED_LANG_TAGS:
            continue
        if is_close and code not in SUPPORTED_LANG_TAGS and code != "lang":
            continue

        start, end = m.span()
        chunk = text[pos:start].strip()
        if chunk:
            segments.append(LanguageSegment(text=chunk, language=cur_lang, explicit=explicit))

        if is_close:
            cur_lang = default_language
            explicit = False
        else:
            cur_lang = code
            explicit = True
        pos = end

    tail = text[pos:].strip()
    if tail:
        segments.append(LanguageSegment(text=tail, language=cur_lang, explicit=explicit))

    if not segments and text.strip():
        segments.append(LanguageSegment(text=text.strip(), language=default_language, explicit=False))

    if not auto_code_switch or default_language != "id":
        return segments

    # Auto-detect full English sentences inside non-explicit Indonesian segments
    refined: List[LanguageSegment] = []
    for seg in segments:
        if seg.explicit or seg.language != "id":
            refined.append(seg)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(seg.text) if s.strip()]
        for sent in sentences:
            detected_lang = "en" if _is_english_sentence(sent) else "id"
            if refined and refined[-1].language == detected_lang and not refined[-1].explicit:
                refined[-1] = LanguageSegment(
                    text=f"{refined[-1].text} {sent}",
                    language=detected_lang,
                    explicit=False,
                )
            else:
                refined.append(LanguageSegment(text=sent, language=detected_lang, explicit=False))

    return refined or segments


def normalize_for_tts(
    text: str,
    *,
    language: str = "id",
    normalize_numbers: bool = True,
    pronounce_foreign: bool = True,
    custom_dict: Optional[Dict[str, str]] = None,
) -> str:
    """
    Full text normalization pipeline for a single-language segment before Chatterbox synthesis.
    For Bahasa Indonesia (`id`), normalizes numbers/currencies/symbols and respells
    embedded English/foreign loanwords so they sound natural on the Indonesian model.
    """
    out = text.strip()
    if not out:
        return out

    if language == "id":
        if normalize_numbers:
            out = normalize_numbers_and_symbols_id(out)
        if pronounce_foreign:
            out = normalize_foreign_loanwords_id(out, custom_dict=custom_dict)
    return out
