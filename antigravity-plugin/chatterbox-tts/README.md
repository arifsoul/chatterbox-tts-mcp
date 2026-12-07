# Antigravity Local Plugin: `chatterbox-tts`

Bundel lengkap **MCP Server + Skill** untuk menghubungkan Antigravity lokal di laptop Anda ke server GPU **Chatterbox-TTS Bahasa Indonesia** (`grandhigh/Chatterbox-TTS-Indonesian`) di Google Colab — mendukung `BASE_URL` (ngrok) & `API_KEY` dinamis langsung dari chat tanpa restart Antigravity, normalisasi otomatis angka/mata uang (`Rp.`, `$`, `%`, dll.) & kata serapan Inggris, *hybrid bilingual code-switching* (`[en]...[/en]`), registrasi sample `.wav` + pencarian karakter suara otomatis dari deskripsinya (`tts_register_voice`, `tts_list_voices`, `tts_update_voice`, resource `voices://catalog`), voice cloning zero-shot/profile, 40+ emosi & suara paralinguistik nyata (`[tawa]`, `[isak]`, `[hela_napas]`, `[terkesiap]`, `[batuk]`, `[berteriak]`, `[berbisik]`), serta **LAION Humaneness Voice Converter** (`laion/Humaneness-Voice-Converter`) untuk penyempurnaan emosi seamless dan *Expressive Speech-to-Speech Voice Conversion* (`tts_voice_convert` + Best-of-N).

## Cara Pasang di Laptop Lokal (3 Langkah)

1. **Salin folder `chatterbox-tts` ini** ke direktori plugin global Antigravity:
   - **macOS / Linux**: `~/.gemini/config/plugins/chatterbox-tts/`
   - **Windows**: `%USERPROFILE%\.gemini\config\plugins\chatterbox-tts\`

2. **Install dependensi ringan MCP** (tanpa PyTorch/GPU):
   ```bash
   pip install -r mcp_server/requirements.txt
   ```

3. **Atur path `server.py` di `mcp_config.json`**:
   - Ganti `args[0]` dengan path absolut ke `mcp_server/server.py` di laptop Anda.
   - `TTS_BASE_URL` dan `TTS_API_KEY` boleh dibiarkan kosong `""` lalu di-set dinamis lewat chat menggunakan `tts_configure`!
   - Reload/restart Antigravity sekali saja agar plugin terdeteksi.

## Cara Update `BASE_URL` & `API_KEY` dari Chat

> *"Set Chatterbox TTS ke `https://xxxx.ngrok-free.app` dengan API key `cbtts_live_...`, lalu buatkan audio bahasa Indonesia: Selamat pagi Indonesia!"*

Agent otomatis memanggil `tts_configure`, memverifikasi `/health`, dan menyimpan konfigurasi ke `~/.config/chatterbox-tts-mcp/connection.json`.
