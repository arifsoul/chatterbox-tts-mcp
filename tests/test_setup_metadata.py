"""Unit tests for scripts/relax_chatterbox_metadata.py."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

from scripts.relax_chatterbox_metadata import relax_dist_info, relax_metadata_text

SAMPLE_METADATA = """Metadata-Version: 2.4
Name: chatterbox-tts
Version: 0.1.7
Requires-Dist: numpy>=2.0.0; python_version >= "3.13"
Requires-Dist: librosa==0.11.0
Requires-Dist: torch==2.6.0; python_version < "3.14"
Requires-Dist: torchaudio==2.6.0; python_version < "3.14"
Requires-Dist: transformers==5.2.0
Requires-Dist: diffusers==0.29.0
Requires-Dist: safetensors==0.5.3
Requires-Dist: gradio==6.8.0

# Readme Body
Keep example == untouched: torch==2.6.0
"""


def test_relax_metadata_keeps_gradio_when_installed_and_preserves_body() -> None:
    relaxed, changes = relax_metadata_text(SAMPLE_METADATA, gradio_installed=True)
    assert changes == 7
    assert 'Requires-Dist: librosa>=0.11.0' in relaxed
    assert 'Requires-Dist: torch>=2.6.0; python_version < "3.14"' in relaxed
    assert 'Requires-Dist: torchaudio>=2.6.0; python_version < "3.14"' in relaxed
    assert 'Requires-Dist: transformers>=5.2.0' in relaxed
    assert 'Requires-Dist: diffusers>=0.29.0' in relaxed
    assert 'Requires-Dist: safetensors>=0.5.3' in relaxed
    assert 'Requires-Dist: gradio>=6.8.0' in relaxed
    # Environment marker and README body must remain untouched
    assert 'Keep example == untouched: torch==2.6.0' in relaxed

    # Idempotent on second run
    relaxed2, changes2 = relax_metadata_text(relaxed, gradio_installed=True)
    assert changes2 == 0
    assert relaxed2 == relaxed


def test_relax_metadata_drops_gradio_when_not_installed() -> None:
    relaxed, changes = relax_metadata_text(SAMPLE_METADATA, gradio_installed=False)
    assert changes == 7
    assert "Requires-Dist: gradio" not in relaxed
    assert 'Requires-Dist: transformers>=5.2.0' in relaxed


def test_relax_dist_info_updates_record_sha256_and_size(tmp_path: Path) -> None:
    dist_info = tmp_path / "chatterbox_tts-0.1.7.dist-info"
    dist_info.mkdir()
    meta_path = dist_info / "METADATA"
    meta_path.write_text(SAMPLE_METADATA, encoding="utf-8")

    record_path = dist_info / "RECORD"
    record_path.write_text(
        "chatterbox/__init__.py,sha256=abc,10\n"
        "chatterbox_tts-0.1.7.dist-info/METADATA,sha256=old,1\n"
        "chatterbox_tts-0.1.7.dist-info/RECORD,,\n",
        encoding="utf-8",
    )

    changes = relax_dist_info(dist_info, gradio_installed=True)
    assert changes == 7

    new_bytes = meta_path.read_bytes()
    expected_b64 = base64.urlsafe_b64encode(hashlib.sha256(new_bytes).digest()).rstrip(b"=").decode("ascii")
    record_text = record_path.read_text(encoding="utf-8")
    assert f"chatterbox_tts-0.1.7.dist-info/METADATA,sha256={expected_b64},{len(new_bytes)}" in record_text
