# Chatterbox-TTS Indonesian Production Runtime (`chatterbox-tts-mcp`)

Production-ready **Chatterbox-TTS** HTTP API & **MCP Server** dengan dukungan penuh **Bahasa Indonesia** dari [`grandhigh/Chatterbox-TTS-Indonesian`](https://huggingface.co/grandhigh/Chatterbox-TTS-Indonesian), didesain khusus agar mudah dijalankan di **Google Colab** (langsung menghasilkan **Public HTTPS `API_URL`** + **`API_KEY`** + **MCP Config**) dengan **penyimpanan model permanen di Google Drive** (`/content/drive/MyDrive/chatterbox-tts-mcp/models/`).

---

## Arsitektur Multi-Model

| Alias API | Hugging Face Repo | Fungsi Utama | Catatan Teknis |
|---|---|---|---|
| `chatterbox-indonesian` *(default)* | [`grandhigh/Chatterbox-TTS-Indonesian`](https://huggingface.co/grandhigh/Chatterbox-TTS-Indonesian) (`t3_cfg.safetensors`) + [`ResembleAI/chatterbox`](https://huggingface.co/ResembleAI/chatterbox) | TTS **Bahasa Indonesia** natural + **Voice Cloning Bahasa Indonesia** | Mengikuti arsitektur resmi `demo.ipynb`: base `ChatterboxTTS` dengan checkpoint fine-tuned `t3_cfg.safetensors` Bahasa Indonesia |
| `chatterbox-english` | [`ResembleAI/chatterbox`](https://huggingface.co/ResembleAI/chatterbox) | TTS Bahasa Inggris natural + Voice Cloning | Otomatis dipilih saat `language="en"` |
| `chatterbox-multilingual` | [`ResembleAI/chatterbox`](https://huggingface.co/ResembleAI/chatterbox) (`ChatterboxMultilingualTTS`) | TTS **23 Bahasa** (`ar`, `da`, `de`, `el`, `en`, `es`, `fi`, `fr`, `he`, `hi`, `it`, `ja`, `ko`, `ms`, `nl`, `no`, `pl`, `pt`, `ru`, `sv`, `sw`, `tr`, `zh`) + Voice Cloning | Lazy-loaded otomatis saat bahasa multilingual diminta |
| `chatterbox-turbo` | [`ResembleAI/chatterbox-turbo`](https://huggingface.co/ResembleAI/chatterbox-turbo) | 9 **Event Paralinguistik Nyata** (`[tawa]`, `[terkekeh]`, `[hela_napas]`, `[terkesiap]`, `[isak]`, `[batuk]`, `[mengerang]`, `[ssst]`, `[berdehem]`) dalam warna suara kloning yang sama | Lazy-loaded otomatis saat tag event digunakan |
| `laion-humaneness-vc` | [`laion/Humaneness-Voice-Converter`](https://huggingface.co/laion/Humaneness-Voice-Converter) ([`LAION-AI/chatterbox-voice-conversion`](https://github.com/LAION-AI/chatterbox-voice-conversion)) | **Seamless Emotion Refinement** (40k-RL score-conditioned S3Gen + Ears Medium 99-atribut) & **Expressive Speech-to-Speech Voice Conversion** + Best-of-N (`1/4/8/16`) | Otomatis menyempurnakan segmen emosi TTS (`TTS_EXPRESSIVE_VC_MODE=auto`) & langsung tersedia di `POST /v1/vc/convert*` |

### Fitur Production-Ready
- **Penyimpanan Model Permanen di Google Drive (`models/`)**: Semua file bobot (`ve.safetensors`, `s3gen.safetensors`, `t3_cfg.safetensors`, `tokenizer.json`, `conds.pt`, dan `t3_cfg.safetensors` Bahasa Indonesia) disimpan langsung sebagai file nyata di `models/` dengan `HF_HUB_DISABLE_XET=1` (aman dari bug symlink Google Drive FUSE, tidak perlu download ulang saat runtime Colab restart!).
- **Integrasi Otomatis Colab Secrets**: Memuat `GITHUB_AUTHTOKEN`, `HF_TOKEN`, `NGROK_AUTHTOKEN`, dan `NGROK_DOMAIN` langsung dari Colab Secrets (`google.colab.userdata`).
- **Zero-Shot & Persistent Voice Cloning Tanpa Transkrip**: Berbeda dari model yang mewajibkan `ref_text`/Whisper, Chatterbox-TTS mengkloning suara langsung dari audio referensi 5–15 detik (baik Bahasa Indonesia maupun 23 bahasa lain). `Conditionals` otomatis di-cache per `voice_id` agar pemanggilan berikutnya jauh lebih cepat, dan state `model.conds` selalu diisolasi per request.
- **Ekspresi Emosi Natural & Seamless (`LAION-AI/chatterbox-voice-conversion`) + Paralinguistik Nyata (`ChatterboxTurboTTS`)**:
  - Kontrol langsung parameter native Chatterbox: `exaggeration` (`0.0–2.0`, default `0.5`) & `cfg_weight` (`0.0–1.0`, default `0.5`).
  - Segmen emosi TTS (`[sedih:high]`, `[marah]`, `[berteriak]`, `[menangis]`, `[berbisik]`, `[senang]`, ...) secara **otomatis** disempurnakan melalui **LAION Humaneness Voice Converter** (40k-RL S3Gen + Humaneness Ears Medium 99-skor) untuk ekspresi emosi & humaneness yang lebih natural sambil mempertahankan 14 atribut timbre statis pembicara target (`expressive_vc=True/False`, `vc_candidates=1|4|8|16`).
  - Mendukung **Expressive Speech-to-Speech Voice Conversion** langsung (`POST /v1/vc/convert`, `POST /v1/vc/convert/upload`, MCP tool `tts_voice_convert`) — ubah rekaman suara ekspresif (tawa, tangis, bisik, teriak, akting) ke warna suara profil mana saja secara seamless.
  - 9 tag suara non-verbal nyata berbasis `ResembleAI/chatterbox-turbo` dalam warna suara kloning yang sama: `[tawa]`/`[laugh]`, `[terkekeh]`/`[chuckle]`, `[hela_napas]`/`[sigh]`, `[terkesiap]`/`[gasp]`, `[isak]`/`[sniff]`, `[batuk]`/`[cough]`, `[mengerang]`/`[groan]`, `[ssst]`/`[shush]`, `[berdehem]` (`GET /v1/emotions`).
- **Normalisasi Otomatis Angka, Mata Uang, Kata Serapan & Hybrid Code-Switching**:
  - Otomatis mengubah angka, mata uang (`Rp.`, `$`, `US$`, `€`, `£`, `¥`, `₩`, `RM`, dll.), persen (`25%`), suhu (`36,5°C`), waktu (`08:30 WIB`), satuan (`GB`, `Mbps`, `km/jam`), dan simbol menjadi pelafalan Bahasa Indonesia natural tanpa perlu menormalisasi manual.
  - Otomatis mendeteksi kata serapan/Inggris & akronim (`file`, `one-shot`, `upload`, `cloud`, `MCP`, `API`, ditambah 126k+ kata CMUdict + kamus kustom `data/pronunciation_dict.json`) agar dilafalkan sesuai bahasa aslinya.
  - Mendukung *Hybrid Multi-Model Code-Switching*: kalimat Inggris panjang (≥ 4 kata) atau tag inline `[en]...[/en]` / `[ja]...[/ja]` otomatis diarahkan ke model bahasa aslinya dengan suara kloning yang sama (`POST /v1/text/normalize` untuk pratinjau).
- **OpenAI SDK Drop-in Compatible**: Endpoint `POST /v1/audio/speech` langsung kompatibel dengan library Python `openai`.
- **Keamanan API Key & Rate Limiting**: Hash SHA-256 + constant-time verification (`cbtts_live_...` & `cbtts_admin_...`), per-key token-bucket rate limiter, antrean inferensi aman, long-text auto chunker, dan output multi-format (`wav`, `mp3`, `ogg`, `opus`, `flac`, `pcm`).

---

## Cara Cepat Menjalankan di Google Colab

### Opsi A — Menggunakan Notebook `colab_launcher.ipynb`
1. Buka `colab_launcher.ipynb` (atau `/content/drive/MyDrive/Colab Notebooks/chatterbox-tts-runtime.ipynb`) di Google Colab.
2. Pilih **Runtime -> Change runtime type -> GPU (T4 / L4 / A100)** untuk inferensi cepat (1–3 detik/kalimat; CPU juga didukung untuk testing).
3. Pastikan Colab Secrets sudah diisi & diaktifkan akses notebook-nya:
   - `HF_TOKEN` (opsional, disarankan agar download HuggingFace lebih cepat)
   - `GITHUB_AUTHTOKEN` (opsional, untuk git/repo private)
   - `NGROK_AUTHTOKEN` (untuk tunnel publik ngrok)
   - `NGROK_DOMAIN` (opsional, static domain ngrok agar `BASE_URL` permanen!)
4. Jalankan cell secara berurutan (**Runtime -> Run all**).
5. Salin **`PUBLIC API URL`** dan **`API KEY`** dari output launcher.

### Opsi B — Via Terminal Colab
```bash
cd /content/drive/MyDrive/chatterbox-tts-mcp
bash scripts/setup_colab.sh
python3 scripts/colab_launch.py --tunnel ngrok
```

---

## Contoh Pemakaian API

### 1. TTS Bahasa Indonesia (`grandhigh/Chatterbox-TTS-Indonesian`)
```bash
curl -X POST "${API_URL}/v1/tts/indonesian" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Bahwa sesungguhnya kemerdekaan itu ialah hak segala bangsa.",
    "exaggeration": 0.55,
    "cfg_weight": 0.5,
    "response_format": "wav"
  }' \
  --output indonesia.wav
```

### 2. TTS Bahasa Indonesia dengan Inline Emotion Tags
```bash
curl -X POST "${API_URL}/v1/tts/indonesian" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "[sedih:high] Hari ini terasa sangat berat. [antusias] Tapi besok kita pasti berhasil! [/] Tetap semangat.",
    "response_format": "mp3"
  }' \
  --output indonesia_emosi.mp3
```

### 3. Voice Cloning Bahasa Indonesia — One-Shot (Tanpa Transkrip!)
```bash
curl -X POST "${API_URL}/v1/tts/voice-clone/upload" \
  -H "Authorization: Bearer ${API_KEY}" \
  -F "text=Halo semuanya, ini adalah contoh suara hasil kloning Chatterbox Bahasa Indonesia." \
  -F "language=id" \
  -F "exaggeration=0.55" \
  -F "ref_audio=@suara_referensi.wav" \
  -F "response_format=wav" \
  --output clone_id.wav
```

### 4. Voice Cloning — Simpan Profil Suara & Pakai Berulang (Conditionals Di-Cache!)
```bash
# Langkah 1: Daftarkan suara sekali
VOICE_ID=$(curl -s -X POST "${API_URL}/v1/voices" \
  -H "Authorization: Bearer ${API_KEY}" \
  -F "name=Suara Narator" \
  -F "language=id" \
  -F "ref_audio=@suara_referensi.wav" | python3 -c "import sys,json; print(json.load(sys.stdin)['voice_id'])")

# Langkah 2: Sintesis berkali-kali pakai voice_id
curl -X POST "${API_URL}/v1/tts/voice-clone" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d "{
    \"text\": \"Selamat datang! Suara ini dihasilkan dari profil kloning tersimpan.\",
    \"voice_id\": \"${VOICE_ID}\",
    \"language\": \"id\",
    \"response_format\": \"mp3\"
  }" \
  --output clone_profile.mp3
```

### 5. Kompatibel dengan OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(base_url=f"{API_URL}/v1", api_key=API_KEY)

with client.audio.speech.with_streaming_response.create(
    model="chatterbox-indonesian",
    voice="indonesian_speaker",
    input="Halo dunia, ini Chatterbox TTS Bahasa Indonesia lewat OpenAI SDK!",
    response_format="mp3",
) as resp:
    resp.stream_to_file("chatterbox_openai.mp3")
```

---

## Integrasi MCP Server (Antigravity / Claude Desktop / Cursor)

`mcp_server/server.py` adalah wrapper MCP ringan (hanya butuh `mcp` + `httpx`, tanpa PyTorch/GPU di laptop).

```bash
pip install -r mcp_server/requirements.txt
```

Gunakan bundel siap pakai di `antigravity-plugin/chatterbox-tts/` atau salin `data/secrets/mcp_client_config.json`.

Tools MCP tersedia:
- `tts_configure`, `tts_get_config` — update dinamis `BASE_URL` & `API_KEY` tanpa restart IDE
- `tts_health`, `tts_list_models_and_speakers`, `tts_list_emotions`, `tts_preview_normalize`
- `tts_indonesian` — sintesis Bahasa Indonesia (`grandhigh/Chatterbox-TTS-Indonesian`) + auto normalisasi + paralinguistik + auto LAION Humaneness-VC
- `tts_synthesize` — sintesis Bahasa Indonesia, Inggris, atau 23 bahasa multilingual
- `tts_register_voice`, `tts_list_voices`, `tts_update_voice`, `tts_voice_clone`, `tts_delete_voice` — registrasi sample `.wav` (auto-profile deskripsi karakter jika kosong), pencarian karakter suara bilingual ID/EN (`query`), pembaruan deskripsi karakter, & voice cloning zero-shot/profil tersimpan (plus MCP resource `voices://catalog`)
- `tts_voice_convert` — expressive Speech-to-Speech Voice Conversion (LAION Humaneness-VC + Best-of-N)

---

## Testing & Docker

```bash
# Unit & integration tests (mock backend, < 3 detik)
pytest -v tests/

# Live smoke test ke server aktif
python3 scripts/smoke_test.py

# Docker GPU deployment
docker build -t chatterbox-tts-indonesian .
docker run --gpus all -p 8000:8000 --env-file .env \
  -v $(pwd)/models:/app/models -v $(pwd)/data:/app/data chatterbox-tts-indonesian
```
