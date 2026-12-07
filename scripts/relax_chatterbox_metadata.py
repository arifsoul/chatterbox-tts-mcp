#!/usr/bin/env python3
"""
Relax overly strict exact version pins (`==`) in the installed `chatterbox-tts`
package METADATA so pip's dependency resolver and `pip check` remain clean on
Google Colab and modern CUDA/PyTorch environments.

Why this is needed:
  Upstream `chatterbox-tts==0.1.7` hard-pins exact versions such as:
    torch==2.6.0, torchaudio==2.6.0, transformers==5.2.0,
    diffusers==0.29.0, safetensors==0.5.3, gradio==6.8.0
  Even when installed with `pip install --no-deps chatterbox-tts`, any later
  `pip install` command checks installed dist-info METADATA and emits red
  dependency conflict errors against Colab's pre-installed CUDA PyTorch stack.

This helper converts those exact `==` pins in `Requires-Dist:` headers to `>=`
(and drops the unused `gradio` demo dependency when Gradio is not installed),
then updates the PEP 376 `RECORD` hash/size entry accordingly.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import io
import re
from pathlib import Path
from typing import Optional, Tuple

DIST_NAME = "chatterbox-tts"
REQUIRES_DIST_RE = re.compile(r"^(Requires-Dist:\s*([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?\s*)(.*)$")
EXACT_PIN_RE = re.compile(r"==(?!=)")


def find_dist_info_dir(dist_name: str = DIST_NAME) -> Optional[Path]:
    """Locate the `.dist-info` directory for an installed distribution."""
    try:
        dist = importlib_metadata.distribution(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    dist_path = getattr(dist, "_path", None)
    if dist_path is not None:
        p = Path(dist_path)
        if p.is_dir():
            return p
    return None


def relax_metadata_text(
    metadata_text: str,
    *,
    drop_missing_gradio: bool = True,
    gradio_installed: Optional[bool] = None,
) -> Tuple[str, int]:
    """
    Relax `==` pins to `>=` inside `Requires-Dist:` lines of the RFC-822 header block.
    Returns `(new_text, num_lines_changed)`.
    """
    newline = "\r\n" if "\r\n" in metadata_text else "\n"
    sep = newline + newline
    if sep in metadata_text:
        header_block, body = metadata_text.split(sep, 1)
        has_body = True
    else:
        header_block, body = metadata_text, ""
        has_body = False

    if gradio_installed is None:
        gradio_installed = importlib.util.find_spec("gradio") is not None

    new_lines = []
    changes = 0
    for line in header_block.split(newline):
        match = REQUIRES_DIST_RE.match(line)
        if not match:
            new_lines.append(line)
            continue

        prefix, pkg_name, spec_part = match.groups()
        norm_pkg = pkg_name.lower().replace("_", "-")

        # Chatterbox library runtime never imports gradio (only its standalone demo script does).
        if norm_pkg == "gradio" and drop_missing_gradio and not gradio_installed:
            changes += 1
            continue

        # Split environment marker (e.g. '; python_version < "3.14"') so markers stay untouched.
        if ";" in spec_part:
            version_spec, marker = spec_part.split(";", 1)
            relaxed_spec = EXACT_PIN_RE.sub(">=", version_spec)
            new_line = f"{prefix}{relaxed_spec};{marker}"
        else:
            relaxed_spec = EXACT_PIN_RE.sub(">=", spec_part)
            new_line = f"{prefix}{relaxed_spec}"

        if new_line != line:
            changes += 1
        new_lines.append(new_line)

    new_header = newline.join(new_lines)
    new_text = f"{new_header}{sep}{body}" if has_body else new_header
    return new_text, changes


def _pep376_hash(data: bytes) -> Tuple[str, str]:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}", str(len(data))


def update_record_entry(dist_info_dir: Path, metadata_bytes: bytes) -> None:
    """Update the METADATA sha256 digest and byte size inside dist-info/RECORD."""
    record_path = dist_info_dir / "RECORD"
    if not record_path.exists():
        return

    raw = record_path.read_text(encoding="utf-8")
    rows = list(csv.reader(io.StringIO(raw)))
    digest_str, size_str = _pep376_hash(metadata_bytes)
    target_suffix = f"{dist_info_dir.name}/METADATA"

    updated = False
    for row in rows:
        if not row:
            continue
        if row[0] == target_suffix or row[0].endswith("/METADATA"):
            while len(row) < 3:
                row.append("")
            row[1] = digest_str
            row[2] = size_str
            updated = True
            break

    if updated:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerows(rows)
        record_path.write_text(buf.getvalue(), encoding="utf-8")


def relax_dist_info(
    dist_info_dir: Path,
    *,
    drop_missing_gradio: bool = True,
    gradio_installed: Optional[bool] = None,
) -> int:
    """Patch METADATA and RECORD inside a `.dist-info` directory. Returns count of changed pins."""
    metadata_path = dist_info_dir / "METADATA"
    if not metadata_path.exists():
        return 0

    original_text = metadata_path.read_text(encoding="utf-8")
    new_text, changes = relax_metadata_text(
        original_text,
        drop_missing_gradio=drop_missing_gradio,
        gradio_installed=gradio_installed,
    )
    if changes > 0 and new_text != original_text:
        new_bytes = new_text.encode("utf-8")
        metadata_path.write_bytes(new_bytes)
        update_record_entry(dist_info_dir, new_bytes)
    return changes


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Relax exact == pins in installed chatterbox-tts dist-info METADATA."
    )
    parser.add_argument("--dist", default=DIST_NAME, help="Distribution name (default: chatterbox-tts).")
    parser.add_argument("--quiet", action="store_true", help="Suppress informational output.")
    args = parser.parse_args()

    dist_info_dir = find_dist_info_dir(args.dist)
    if dist_info_dir is None:
        if not args.quiet:
            print(f"[deps] {args.dist} is not installed yet; skipping metadata relaxation.")
        return 0

    changes = relax_dist_info(dist_info_dir)
    if not args.quiet:
        if changes > 0:
            print(
                f"[deps] Relaxed {changes} strict pin(s) in {dist_info_dir.name}/METADATA "
                f"for Colab/CUDA compatibility."
            )
        else:
            print(f"[deps] {dist_info_dir.name}/METADATA pins are already relaxed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
