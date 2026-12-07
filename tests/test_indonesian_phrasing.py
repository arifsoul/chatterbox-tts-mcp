"""Unit tests for natural Bahasa Indonesia prosodic chunking & single-breath word respelling."""

from __future__ import annotations

from app.core.text_chunker import split_text_chunks
from app.core.text_normalizer import normalize_for_tts


def test_chunker_breaks_before_indonesian_conjunctions_and_preserves_phrases():
    # Long conversational Indonesian sentence with no commas
    text = (
        "Padahal aku sudah rebahan tiga jam di kamar sambil melihat layar hape "
        "karena badan terasa sangat capek tapi malah makin lemas dan kepala terasa berat banget ya"
    )
    chunks = split_text_chunks(text, max_chars=75)
    assert len(chunks) >= 2
    assert all(len(c) <= 75 for c in chunks)

    # Never leave a preposition, auxiliary, or number dangling at the end of a chunk
    forbidden_endings = {"di", "ke", "dari", "untuk", "dengan", "yang", "tiga", "sangat", "makin", "karena", "tapi"}
    for ch in chunks[:-1]:
        last_word = ch.rstrip(",.;:!?").split()[-1].lower()
        assert last_word not in forbidden_endings, f"Awkward split ending on '{last_word}': {ch!r}"
        # Mid-sentence non-final chunks should carry continuing comma so pitch does not drop
        assert ch.endswith((",", ".", "!", "?", ";", ":")), f"Missing continuing punctuation: {ch!r}"

    # Never split a number+unit pair ("tiga jam") across chunk boundaries
    joined_boundary_check = " | ".join(chunks)
    assert "tiga, | jam" not in joined_boundary_check
    assert "tiga | jam" not in joined_boundary_check


def test_single_breath_indonesian_loanword_normalization():
    s = "Aduh, padahal udah rebahan 3 jam sambil skrol hape dan cek github lewat ngrok."
    out = normalize_for_tts(s, language="id")
    assert "ha-pe" in out
    assert "ha pe" not in out
    assert "githab" in out
    assert "engrok" in out
    assert "tiga jam" in out
