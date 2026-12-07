#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "============================================================"
echo "  Chatterbox-TTS Indonesian Runtime - Colab & Linux Setup"
echo "  Project: ${PROJECT_DIR}"
echo "============================================================"

# 1. System audio & runtime dependencies
if command -v apt-get >/dev/null 2>&1; then
  echo "[1/4] Installing system dependencies (sox, ffmpeg, libsndfile1)..."
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq sox libsox-fmt-all ffmpeg libsndfile1 curl >/dev/null
else
  echo "[1/4] Skipping apt-get (non-Debian environment)."
fi

# 2. Install cloudflared as backup tunnel option
echo "[2/4] Checking cloudflared binary..."
if ! command -v cloudflared >/dev/null 2>&1; then
  ARCH="$(uname -m)"
  case "${ARCH}" in
    x86_64|amd64) CF_BIN="cloudflared-linux-amd64" ;;
    aarch64|arm64) CF_BIN="cloudflared-linux-arm64" ;;
    *) CF_BIN="cloudflared-linux-amd64" ;;
  esac
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/${CF_BIN}" -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
  echo "      Installed cloudflared: $(cloudflared --version | head -n 1)"
else
  echo "      cloudflared already installed: $(cloudflared --version | head -n 1)"
fi

# 3. Install runtime dependencies FIRST, then chatterbox-tts (--no-deps) WITHOUT
#    downgrading Colab's pre-installed CUDA PyTorch/torchaudio/transformers/diffusers,
#    and relax chatterbox-tts's overly strict == pins in dist-info/METADATA so pip stays clean.
echo "[3/4] Installing runtime dependencies and chatterbox-tts (--no-deps)..."
if [[ -f "${PROJECT_DIR}/scripts/relax_chatterbox_metadata.py" ]]; then
  python3 "${PROJECT_DIR}/scripts/relax_chatterbox_metadata.py" --quiet || true
fi
python3 -m pip install -q -r "${PROJECT_DIR}/requirements.txt"
python3 -m pip install -q --no-deps chatterbox-tts
if [[ -f "${PROJECT_DIR}/scripts/relax_chatterbox_metadata.py" ]]; then
  python3 "${PROJECT_DIR}/scripts/relax_chatterbox_metadata.py"
fi

# 4. Verify imports and create default .env if missing
echo "[4/4] Verifying Chatterbox-TTS & FastAPI imports..."
python3 - <<'PY'
import torch, fastapi, chatterbox
from chatterbox.tts import ChatterboxTTS
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
print(f"      PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"      GPU: {torch.cuda.get_device_name(0)}")
print("      ChatterboxTTS & ChatterboxMultilingualTTS imported successfully!")
PY

if [[ ! -f "${PROJECT_DIR}/.env" && -f "${PROJECT_DIR}/.env.example" ]]; then
  cp "${PROJECT_DIR}/.env.example" "${PROJECT_DIR}/.env"
  chmod 600 "${PROJECT_DIR}/.env" || true
  echo "      Created default ${PROJECT_DIR}/.env"
fi

if [[ -f "${PROJECT_DIR}/scripts/sync_notebook.py" ]]; then
  python3 "${PROJECT_DIR}/scripts/sync_notebook.py" --once || true
fi

echo ""
echo "Setup complete! Launch server + public API URL with:"
echo "  python3 ${PROJECT_DIR}/scripts/colab_launch.py --tunnel ngrok"
