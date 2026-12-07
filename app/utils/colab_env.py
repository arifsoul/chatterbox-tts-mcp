"""Load Colab Secrets (GITHUB_AUTHTOKEN, HF_TOKEN, NGROK_AUTHTOKEN, NGROK_DOMAIN) into environment."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Optional

logger = logging.getLogger(__name__)

COLAB_SECRET_KEYS = (
    "GITHUB_AUTHTOKEN",
    "HF_TOKEN",
    "NGROK_AUTHTOKEN",
    "NGROK_DOMAIN",
)


def load_colab_secrets(
    keys: Iterable[str] = COLAB_SECRET_KEYS,
    *,
    override_existing: bool = False,
) -> Dict[str, bool]:
    """
    Attempt to load the specified keys from Google Colab Secrets (`google.colab.userdata`)
    into `os.environ`. Never prints or returns raw secret values.
    Returns a dict of `{key: is_set}`.
    """
    userdata = None
    try:
        from google.colab import userdata as _ud  # type: ignore

        userdata = _ud
    except Exception:
        userdata = None

    status: Dict[str, bool] = {}
    for key in keys:
        existing = os.environ.get(key, "").strip()
        if existing and not override_existing:
            status[key] = True
            continue
        if userdata is not None:
            try:
                val = userdata.get(key)
                if val and str(val).strip():
                    os.environ[key] = str(val).strip()
                    status[key] = True
                    continue
            except Exception:
                pass
        status[key] = bool(os.environ.get(key, "").strip())

    # Propagate HF_TOKEN aliases for huggingface_hub compatibility
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if hf_tok:
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", hf_tok)

    return status


def configure_github_auth(token: Optional[str] = None) -> bool:
    """
    Configure git credential helper using GITHUB_AUTHTOKEN (without storing plaintext in repo).
    Returns True if configured.
    """
    tok = (token or os.environ.get("GITHUB_AUTHTOKEN", "")).strip()
    if not tok:
        return False
    try:
        cred_file = Path.home() / ".git-credentials"
        cred_line = f"https://x-access-token:{tok}@github.com\n"
        existing_lines = []
        if cred_file.exists():
            existing_lines = [
                ln for ln in cred_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                if "github.com" not in ln
            ]
        existing_lines.append(cred_line.strip())
        cred_file.write_text("\n".join(existing_lines) + "\n", encoding="utf-8")
        try:
            cred_file.chmod(0o600)
        except OSError:
            pass
        subprocess.run(
            ["git", "config", "--global", "credential.helper", "store"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception as exc:
        logger.warning("Failed to configure git credentials: %s", exc)
        return False


def write_runtime_env_file(
    env_path: Path,
    template_path: Optional[Path] = None,
    overrides: Optional[Dict[str, str]] = None,
) -> Path:
    """
    Ensure `.env` exists (copying from `.env.example` if needed) and safely apply
    key=value updates with chmod 0o600 permissions.
    """
    if not env_path.exists() and template_path and template_path.exists():
        env_path.write_text(template_path.read_text(encoding="utf-8"), encoding="utf-8")

    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    updates = {k: v for k, v in (overrides or {}).items() if v is not None}
    seen = set()
    new_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        k, _ = stripped.split("=", 1)
        k = k.strip()
        if k in updates:
            new_lines.append(f"{k}={updates[k]}")
            seen.add(k)
        else:
            new_lines.append(line)

    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    try:
        env_path.chmod(0o600)
    except OSError:
        pass
    return env_path
