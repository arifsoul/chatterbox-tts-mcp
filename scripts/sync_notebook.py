#!/usr/bin/env python3
"""
Keep `chatterbox-tts-mcp/colab_launcher.ipynb` synced to
`/content/drive/MyDrive/Colab Notebooks/chatterbox-tts-runtime.ipynb`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "colab_launcher.ipynb"
DEFAULT_TARGET = Path("/content/drive/MyDrive/Colab Notebooks/chatterbox-tts-runtime.ipynb")


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_once(source: Path, target: Path, quiet: bool = False) -> bool:
    if not source.exists():
        raise FileNotFoundError(f"Source notebook not found: {source}")

    raw_bytes = source.read_bytes()
    json.loads(raw_bytes.decode("utf-8"))

    src_hash = hashlib.sha256(raw_bytes).hexdigest()
    dst_hash = sha256_file(target)
    if src_hash == dst_hash:
        if not quiet:
            print(f"[sync] Already in sync (sha256={src_hash[:12]}).")
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as fh:
        fh.write(raw_bytes)
        fh.flush()
        os.fsync(fh.fileno())

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if not quiet:
        print(
            f"[sync] {ts} | Synced {source.name} -> {target} "
            f"({len(raw_bytes)} bytes, sha256={src_hash[:12]})",
            flush=True,
        )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync chatterbox-tts-mcp/colab_launcher.ipynb -> Colab Notebooks/chatterbox-tts-runtime.ipynb."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--once", action="store_true", help="Run a single sync and exit.")
    args = parser.parse_args()
    sync_once(args.source, args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
