"""Pydantic v2 request and response schemas for the Chatterbox-TTS API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

AudioFormat = Literal["wav", "mp3", "ogg", "opus", "flac", "pcm"]


class GenerationParams(BaseModel):
    """Chatterbox-TTS decoding and prosody controls."""

    exaggeration: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Emotion/expressiveness strength (0.0=flat, 0.5=default, 0.8-1.5=dramatic).",
    )
    cfg_weight: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Classifier-free guidance weight controlling pacing and adherence (default 0.5).",
    )
    temperature: Optional[float] = Field(default=None, ge=0.05, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.05, le=1.0)
    min_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.5)

    def to_kwargs(self) -> Dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to synthesize (supports inline [emotion] tags).")
    model: Optional[str] = Field(
        default="auto",
        description="Model alias: 'auto', 'chatterbox-indonesian', 'chatterbox-english', 'chatterbox-multilingual'.",
    )
    voice: Optional[str] = Field(
        default=None,
        description="Optional built-in speaker ('default', 'indonesian_speaker') OR registered cloned voice_id/name.",
    )
    speaker: Optional[str] = Field(
        default=None,
        description="Alias for `voice` (for drop-in compatibility with Qwen3-TTS clients).",
    )
    language: str = Field(
        default="id",
        description="Language code/name (default 'id' / Bahasa Indonesia; also 'en' or 23 multilingual codes).",
    )
    exaggeration: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Direct Chatterbox emotion exaggeration (0.0-2.0, default 0.5).",
    )
    cfg_weight: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Direct Chatterbox CFG pacing weight (0.0-1.0, default 0.5).",
    )
    emotion: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Friendly emotion preset (EN or Bahasa Indonesia, e.g. 'senang', 'sedih', 'marah', 'bercerita').",
    )
    intensity: Optional[str] = Field(
        default=None,
        description="'low', 'medium' (default), or 'high'.",
    )
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    normalize_text: Optional[bool] = Field(
        default=None,
        description="Auto-normalize numbers, currencies (Rp/$/€/etc.), and symbols (default: server setting = true).",
    )
    pronounce_foreign: Optional[bool] = Field(
        default=None,
        description="Auto-detect embedded foreign/English loanwords & acronyms for natural pronunciation (default: true).",
    )
    code_switch: Optional[bool] = Field(
        default=None,
        description="Hybrid multi-model code-switching for [en]...[/en] tags or full foreign sentences (default: true).",
    )
    expressive_vc: Optional[bool] = Field(
        default=None,
        description="Refine speech emotion & humaneness via LAION Humaneness Voice Converter (None=auto for emotional segments, true=always, false=off).",
    )
    vc_candidates: Optional[int] = Field(
        default=None,
        ge=1,
        le=16,
        description="Best-of-N candidates for LAION Humaneness-VC refinement (1=fast, 4/8/16=highest quality).",
    )
    generation: Optional[GenerationParams] = None

    @property
    def resolved_voice(self) -> Optional[str]:
        return self.voice or self.speaker


class VoiceCloneJSONRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Target text to speak in the cloned voice.")
    model: Optional[str] = Field(
        default="auto",
        description="Target model: 'auto' (routes by language), 'chatterbox-indonesian', 'chatterbox-english', 'chatterbox-multilingual'.",
    )
    language: str = Field(
        default="id",
        description="Target language (default 'id' for Bahasa Indonesia; also 'en' or 23 multilingual codes).",
    )
    voice_id: Optional[str] = Field(
        default=None,
        description="ID or name of a previously registered voice profile from POST /v1/voices.",
    )
    ref_audio_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded reference audio (WAV/MP3/OGG/FLAC/M4A; 5-15s clean speech recommended).",
    )
    ref_audio_url: Optional[str] = Field(
        default=None,
        description="Public HTTP(S) URL to a reference audio clip.",
    )
    exaggeration: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    cfg_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    emotion: Optional[str] = Field(default=None, max_length=100)
    intensity: Optional[str] = Field(default=None)
    response_format: AudioFormat = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    normalize_text: Optional[bool] = Field(
        default=None,
        description="Auto-normalize numbers, currencies (Rp/$/€/etc.), and symbols (default: server setting = true).",
    )
    pronounce_foreign: Optional[bool] = Field(
        default=None,
        description="Auto-detect embedded foreign/English loanwords & acronyms for natural pronunciation (default: true).",
    )
    code_switch: Optional[bool] = Field(
        default=None,
        description="Hybrid multi-model code-switching for [en]...[/en] tags or full foreign sentences (default: true).",
    )
    expressive_vc: Optional[bool] = Field(
        default=None,
        description="Refine speech emotion & humaneness via LAION Humaneness Voice Converter (None=auto for emotional segments, true=always, false=off).",
    )
    vc_candidates: Optional[int] = Field(
        default=None,
        ge=1,
        le=16,
        description="Best-of-N candidates for LAION Humaneness-VC refinement (1=fast, 4/8/16=highest quality).",
    )
    generation: Optional[GenerationParams] = None

    @model_validator(mode="after")
    def _validate_reference_source(self) -> "VoiceCloneJSONRequest":
        sources = [
            bool(self.voice_id),
            bool(self.ref_audio_base64),
            bool(self.ref_audio_url),
        ]
        if sum(sources) != 1:
            raise ValueError(
                "Provide exactly one of 'voice_id', 'ref_audio_base64', or 'ref_audio_url'."
            )
        return self


class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible /v1/audio/speech request payload."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(
        default="chatterbox-indonesian",
        description="Supports 'chatterbox-indonesian', 'chatterbox-english', 'chatterbox-multilingual', 'tts-1', 'tts-1-hd', or 'auto'.",
    )
    input: str = Field(..., min_length=1, description="Text to synthesize.")
    voice: str = Field(
        default="indonesian_speaker",
        description="Built-in voice ('indonesian_speaker', 'default'), OpenAI alias (alloy/echo/nova/...), or a registered voice_id/name.",
    )
    response_format: AudioFormat = Field(default="mp3")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    language: Optional[str] = Field(default=None)
    exaggeration: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    cfg_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    emotion: Optional[str] = Field(default=None, max_length=100)
    intensity: Optional[str] = Field(default=None)
    normalize_text: Optional[bool] = Field(default=None)
    pronounce_foreign: Optional[bool] = Field(default=None)
    code_switch: Optional[bool] = Field(default=None)
    expressive_vc: Optional[bool] = Field(default=None)
    vc_candidates: Optional[int] = Field(default=None, ge=1, le=16)


class VoiceConvertJSONRequest(BaseModel):
    """Expressive speech-to-speech voice conversion powered by LAION Humaneness Voice Converter."""

    source_audio_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded source expressive audio (speech, laugh, cry, whisper, shout, etc.).",
    )
    source_audio_url: Optional[str] = Field(
        default=None,
        description="Public HTTP(S) URL to the source expressive audio.",
    )
    target_voice_id: Optional[str] = Field(
        default=None,
        description="Registered voice_id or name (e.g. 'bram', 'cahaya') whose timbre will be adopted.",
    )
    target_audio_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded one-shot target speaker reference audio.",
    )
    target_audio_url: Optional[str] = Field(
        default=None,
        description="Public HTTP(S) URL to a one-shot target speaker reference audio.",
    )
    emotion: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Optional emotion steering preset (e.g. 'sedih', 'marah', 'berbisik', 'senang'). Omit to preserve source emotion faithfully.",
    )
    intensity: Optional[str] = Field(
        default=None,
        description="Steering intensity when emotion is set: 'low', 'medium', or 'high'.",
    )
    candidates: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Best-of-N candidate count (1=fast, 4/8/16=LAION calibrated reward ranking).",
    )
    flow_steps: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Conditional flow-matching diffusion steps (default 10).",
    )
    seed: int = Field(default=20261011, description="Random seed for reproducible conversion.")
    response_format: AudioFormat = Field(default="wav")

    @model_validator(mode="after")
    def _validate_vc_sources(self) -> "VoiceConvertJSONRequest":
        if bool(self.source_audio_base64) == bool(self.source_audio_url):
            raise ValueError("Provide exactly one of 'source_audio_base64' or 'source_audio_url'.")
        targets = [
            bool(self.target_voice_id),
            bool(self.target_audio_base64),
            bool(self.target_audio_url),
        ]
        if sum(targets) != 1:
            raise ValueError(
                "Provide exactly one of 'target_voice_id', 'target_audio_base64', or 'target_audio_url'."
            )
        return self


class NormalizeTextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to normalize and segment.")
    language: str = Field(default="id")
    normalize_text: Optional[bool] = Field(default=None)
    pronounce_foreign: Optional[bool] = Field(default=None)
    code_switch: Optional[bool] = Field(default=None)


class VoiceProfileResponse(BaseModel):
    voice_id: str
    name: str
    description: Optional[str] = None
    language: str = "id"
    default_exaggeration: float = 0.5
    default_cfg_weight: float = 0.5
    duration_seconds: float
    sample_rate: int
    created_at: str
    match_score: Optional[float] = None
    matched_traits: Optional[List[str]] = None


class VoiceListResponse(BaseModel):
    voices: List[VoiceProfileResponse]
    total: int
    query: Optional[str] = None


class CreateVoiceJSONRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Voice character description (gender, age, tone, speaking style, e.g. 'warm, deep, calm male narrator').",
    )
    language: str = Field(default="id")
    default_exaggeration: float = Field(default=0.5, ge=0.0, le=2.0)
    default_cfg_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    auto_describe: bool = Field(
        default=True,
        description="Auto-generate an acoustic timbre character description if `description` is omitted.",
    )
    ref_audio_base64: Optional[str] = Field(default=None)
    ref_audio_url: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def _validate_source(self) -> "CreateVoiceJSONRequest":
        if bool(self.ref_audio_base64) == bool(self.ref_audio_url):
            raise ValueError(
                "Provide exactly one of 'ref_audio_base64' or 'ref_audio_url'."
            )
        return self


class UpdateVoiceRequest(BaseModel):
    """Update a registered voice profile's name, character description, language, or default controls."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    description: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Updated voice character description (tone, gender, age, style, use cases).",
    )
    language: Optional[str] = Field(default=None, min_length=1, max_length=50)
    default_exaggeration: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    default_cfg_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class APIKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    role: Literal["client", "admin"] = Field(default="client")
    rate_limit_rpm: Optional[int] = Field(default=None, ge=1, le=10000)


class APIKeyRecordPublic(BaseModel):
    key_id: str
    name: str
    role: Literal["client", "admin"]
    prefix: str
    created_at: str
    revoked: bool = False
    rate_limit_rpm: Optional[int] = None


class APIKeyCreateResponse(APIKeyRecordPublic):
    api_key: str = Field(
        ..., description="Plaintext API key (shown only once at creation)."
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    backend: str
    device: str
    cuda_available: bool
    gpu_name: Optional[str] = None
    vram_allocated_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    models_dir: str
    loaded_models: List[str]
    registered_voices: int
    active_inferences: int
    queued_inferences: int
