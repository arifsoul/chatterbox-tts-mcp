---
name: chatterbox-tts
description: >-
  Generate natural Bahasa Indonesia speech (`grandhigh/Chatterbox-TTS-Indonesian`),
  English or 23-language multilingual speech, zero-shot or profile-based voice cloning
  (without needing reference transcripts), automatic number/currency/loanword normalization,
  hybrid bilingual code-switching, real cloned-voice paralinguistic sound events
  (`[tawa]`, `[isak]`, `[hela_napas]`, `[terkesiap]`, `[batuk]`, etc. via `ChatterboxTurboTTS`),
  and seamless emotion refinement + expressive speech-to-speech voice conversion powered by
  LAION Humaneness Voice Converter (`laion/Humaneness-Voice-Converter`). Supports dynamic
  ngrok `BASE_URL` and `API_KEY` updates at runtime without restarting Antigravity.
---

# Chatterbox-TTS Indonesian Audio Generation, Voice Cloning, Paralinguistics & LAION Humaneness-VC Workflow

Use the `chatterbox-tts` MCP tools to synthesize natural Bahasa Indonesia speech, bilingual speech, expressive sound events, or cloned voices on the remote Colab GPU server while saving output audio locally.

## Dynamic Connection (ngrok & Ephemeral Colab Runtime)

1. **When the user provides a `BASE_URL` and/or `API_KEY` in chat**:
   - Call `tts_configure(base_url=..., api_key=...)` **first** before running synthesis tools.
   - `tts_configure` normalizes the URL, saves it to `~/.config/chatterbox-tts-mcp/connection.json`, preserves existing `api_key` if omitted, and verifies `/health`.
2. **When a tool fails due to Colab sleep / new ngrok URL / missing config**:
   - Do **NOT** ask the user to edit `mcp_config.json` or restart Antigravity.
   - Ask the user for the latest `BASE_URL` (and `API_KEY` if rotated) from `colab_launcher.ipynb`, call `tts_configure(...)`, and retry immediately.

## Tool Selection

| Need | MCP Tool | Key Arguments |
|---|---|---|
| Set / update dynamic URL & key | `tts_configure` | `base_url`, `api_key` *(optional if unchanged)* |
| Inspect active URL & key | `tts_get_config` | *(none)* |
| Check server / GPU / Drive models | `tts_health` | *(optional `base_url`, `api_key`)* |
| List models & built-in speakers | `tts_list_models_and_speakers` | *(optional `base_url`, `api_key`)* |
| List / search voices by character | `tts_list_voices` | `query` *(optional bilingual ID/EN trait search e.g. `'hangat tenang'`, `'berat'`, `'ceria muda'`, `'storyteller'`)*, `language` *(optional)* |
| List 40+ emotions & 9 sound events | `tts_list_emotions` | *(optional `base_url`, `api_key`)* |
| Preview normalization & code-switching | `tts_preview_normalize` | `text`, `language="id"`, `normalize_text`, `pronounce_foreign`, `code_switch` |
| Bahasa Indonesia TTS | `tts_indonesian` | `text`, `voice_id` *(optional)*, `exaggeration`, `cfg_weight`, `emotion`, `intensity`, `expressive_vc`, `vc_candidates`, `normalize_text`, `pronounce_foreign`, `code_switch`, `response_format`, `speed`, `output_path` |
| Indonesian / English / 23-lang TTS | `tts_synthesize` | `text`, `language` (`id`/`en`/`ja`/`zh`/etc.), `voice`, `exaggeration`, `cfg_weight`, `emotion`, `expressive_vc`, `vc_candidates`, `normalize_text`, `pronounce_foreign`, `code_switch`, `response_format` |
| Register reusable `.wav` sample voice | `tts_register_voice` | `name`, `ref_audio_path` *(5-15s `.wav`/`.mp3`/`.ogg`/`.flac`/`.m4a`)* or `ref_audio_url`, `description` *(voice character traits; auto-profiled if omitted)*, `language`, `auto_describe=True` |
| Update voice character description | `tts_update_voice` | `voice_id` *(ID or name)*, `description`, `name`, `language`, `default_exaggeration`, `default_cfg_weight` |
| Voice cloning (one-shot or profile) | `tts_voice_clone` | `text` + **either** `voice_id` *(ID or voice name like `'bram'`)* **or** `ref_audio_path`, `language="id"`, `exaggeration`, `cfg_weight`, `emotion`, `expressive_vc`, `vc_candidates`, `normalize_text`, `pronounce_foreign`, `code_switch` |
| Expressive Speech-to-Speech VC | `tts_voice_convert` | `source_audio_path` + **either** `target_voice_id` **or** `target_audio_path`, `emotion` *(optional)*, `intensity`, `candidates` (`1`/`4`/`8`/`16`), `flow_steps` |
| Delete saved voice profile | `tts_delete_voice` | `voice_id` |

## Voice Registration & Character Discovery Workflow

1. **Before picking a voice**, ALWAYS call `tts_list_voices(query=...)` (or inspect resource `voices://catalog`) to read every voice's `description` and match the user's desired character (e.g. `"suara pria berat tenang"`, `"suara ceria anak muda"`, `"narator berkelas"`, `"suara seram serak"`). Never guess voice names blindly.
2. **When registering a `.wav` sample**, call `tts_register_voice(name=..., ref_audio_path=..., description=...)` and include a clear character `description` (gender, age, tone, speaking style, ideal use case). If the user doesn't provide a description, `auto_describe=True` automatically profiles pitch/warmth/dynamics from the `.wav`, and you can refine it anytime with `tts_update_voice`.

## Automatic Text Normalization & Hybrid Code-Switching (ON by default)

- **Do NOT manually spell out numbers, currencies, or foreign words** — pass natural raw text directly!
- **Numbers, currencies & symbols**: automatically normalized into natural Bahasa Indonesia speech:
  - Currencies: `Rp. 150.000`, `Rp 50rb`, `Rp 1,5jt`, `Rp 2M`, `IDR`, `$10`, `$19.99`, `$2.5M`, `US$`, `€`, `£`, `¥`, `₩`, `₹`, `฿`, `RM`, `S$`, `A$`, `SAR`, `AED`, `₿`.
  - Numbers/units: integers & decimals (`2026`, `150.000`, `3,14`, `-5`), percentages (`25%`), temperatures (`36,5°C`), times (`08:30 WIB`), versions (`v3.13`), ordinals (`ke-2`), ranges (`5-10`), units (`GB`, `Mbps`, `km/jam`, `kHz`, `ms`, `kg`), symbols (`&`, `+`, `=`).
- **Loanwords & acronyms**: 1–3 word English/tech terms (`file`, `one-shot`, `upload`, `cloud`, `MCP`, `API` vs lowercase `api`, plus 126k+ CMUdict G2P & hot-reloaded `data/pronunciation_dict.json`) are automatically phoneticized so they flow smoothly in one breath on the Indonesian model.
- **Hybrid Multi-Model Code-Switching**: full English sentences (≥ 4 words) or explicit inline tags (`[en]...[/en]`, `[ja]...[/ja]`, `[ar]...[/ar]`, `[lang:fr]...[/lang]`) automatically switch to the native language model using the **same cloned voice**.
- Call `tts_preview_normalize(text=...)` to inspect exact normalization and model routing before synthesizing, or pass `normalize_text=False` / `code_switch=False` to override.

## Native Paralinguistic Sound Events & Expressiveness

1. **Real Vocal Sound Events (`ChatterboxTurboTTS`, rendered in the exact cloned voice)**:
   - `[tawa]` / `[laugh]` / `[ngakak]` — laugh out loud
   - `[terkekeh]` / `[chuckle]` — soft chuckle
   - `[hela_napas]` / `[sigh]` — sigh
   - `[terkesiap]` / `[gasp]` — surprised gasp
   - `[isak]` / `[sesenggukan]` / `[hiks]` / `[sniff]` — sniffle / sob
   - `[batuk]` / `[cough]` — cough
   - `[mengerang]` / `[groan]` — groan
   - `[ssst]` / `[shush]` — shush
   - `[berdehem]` / `[dehem]` / `[clear throat]` — clear throat
   - Example: `"Aduh lucu banget! [tawa] Aku nggak kuat. [hela_napas] Ya ampun."`
2. **Seamless Emotion Expression via LAION Humaneness Voice Converter (ON automatically for emotional segments)**:
   - Inline tags: `[senang]`, `[sedih:high]`, `[marah]`, `[antusias]`, `[ramah]`, `[bercerita]`, `[menangis]` (pair with `[isak]` for real sobs), `[berteriak]`, `[berbisik]`, and `[/]` to reset.
   - Emotional segments are automatically re-rendered through LAION's 40k-RL score-conditioned S3Gen flow decoder + Humaneness Ears Medium 99-attribute predictor (steering emotion & VoiceNet style scores while anchoring the target speaker's 14 static timbre attributes).
   - Override per call via `expressive_vc=True` (force on all speech), `expressive_vc=False` (disable), and `vc_candidates=4` (or `8`/`16`) for LAION Best-of-N calibrated reward ranking.
   - Direct Speech-to-Speech Voice Conversion: call `tts_voice_convert(source_audio_path=..., target_voice_id="bram", candidates=4)` to transfer ANY expressive human performance (acting, laughing, crying, whispering, shouting) seamlessly into a target speaker's voice.
   - Or control TTS prosody directly with `exaggeration` (`0.0–2.0`, default `0.5`) and `cfg_weight` (`0.0–1.0`, default `0.5`).
   - For repeated synthesis in the same cloned voice, register once with `tts_register_voice` so Chatterbox `Conditionals` & LAION target embeddings are cached on the server.
