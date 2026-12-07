"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Server
    app_name: str = Field(default="Chatterbox-TTS Indonesian Production API", alias="TTS_APP_NAME")
    env: str = Field(default="production", alias="TTS_ENV")
    host: str = Field(default="0.0.0.0", alias="TTS_HOST")
    port: int = Field(default=8000, alias="TTS_PORT")
    log_level: str = Field(default="INFO", alias="TTS_LOG_LEVEL")
    log_format: Literal["text", "json"] = Field(default="text", alias="TTS_LOG_FORMAT")
    cors_origins: str = Field(default="*", alias="TTS_CORS_ORIGINS")

    # Engine backend ("chatterbox" for real HuggingFace models, "mock" for fast CI/unit tests)
    engine_backend: Literal["chatterbox", "mock"] = Field(
        default="chatterbox", alias="TTS_ENGINE_BACKEND"
    )

    # HuggingFace models (cached persistently in Google Drive under HF_HOME)
    base_model_id: str = Field(
        default="ResembleAI/chatterbox",
        alias="TTS_BASE_MODEL_ID",
    )
    indonesian_model_id: str = Field(
        default="grandhigh/Chatterbox-TTS-Indonesian",
        alias="TTS_INDONESIAN_MODEL_ID",
    )
    indonesian_checkpoint_filename: str = Field(
        default="t3_cfg.safetensors",
        alias="TTS_INDONESIAN_CHECKPOINT",
    )
    indonesian_anchor_filename: str = Field(
        default="example2.wav",
        alias="TTS_INDONESIAN_ANCHOR_FILENAME",
    )
    indonesian_accent_anchor: bool = Field(
        default=True,
        alias="TTS_INDONESIAN_ACCENT_ANCHOR",
    )
    multilingual_model_id: str = Field(
        default="ResembleAI/chatterbox",
        alias="TTS_MULTILINGUAL_MODEL_ID",
    )
    turbo_model_id: str = Field(
        default="ResembleAI/chatterbox-turbo",
        alias="TTS_TURBO_MODEL_ID",
    )
    humaneness_vc_model_id: str = Field(
        default="laion/Humaneness-Voice-Converter",
        alias="TTS_HUMANENESS_VC_MODEL_ID",
    )

    # Default Chatterbox generation hyperparameters
    default_exaggeration: float = Field(default=0.5, ge=0.0, le=2.0, alias="TTS_DEFAULT_EXAGGERATION")
    default_cfg_weight: float = Field(default=0.5, ge=0.0, le=1.0, alias="TTS_DEFAULT_CFG_WEIGHT")
    default_temperature: float = Field(default=0.8, ge=0.05, le=2.0, alias="TTS_DEFAULT_TEMPERATURE")
    default_repetition_penalty: float = Field(default=1.2, ge=1.0, le=2.5, alias="TTS_DEFAULT_REPETITION_PENALTY")
    default_min_p: float = Field(default=0.05, ge=0.0, le=1.0, alias="TTS_DEFAULT_MIN_P")
    default_top_p: float = Field(default=1.0, ge=0.05, le=1.0, alias="TTS_DEFAULT_TOP_P")

    # Tokens & Persistent Model Storage on Google Drive
    hf_token: Optional[str] = Field(default=None, alias="HF_TOKEN")
    github_authtoken: Optional[str] = Field(default=None, alias="GITHUB_AUTHTOKEN")
    models_dir: Path = Field(default=PROJECT_ROOT / "models", alias="TTS_MODELS_DIR")
    hf_home: Path = Field(default=PROJECT_ROOT / "hf_cache", alias="HF_HOME")

    # Hardware / VRAM
    device: str = Field(default="auto", alias="TTS_DEVICE")
    preload_models: str = Field(default="indonesian", alias="TTS_PRELOAD_MODELS")
    max_loaded_models: int = Field(default=0, alias="TTS_MAX_LOADED_MODELS")

    # Concurrency & Safety
    max_concurrent_inference: int = Field(
        default=1, ge=1, alias="TTS_MAX_CONCURRENT_INFERENCE"
    )
    max_queue_size: int = Field(default=16, ge=1, alias="TTS_MAX_QUEUE_SIZE")
    inference_timeout_seconds: float = Field(
        default=240.0, ge=5.0, alias="TTS_INFERENCE_TIMEOUT_SECONDS"
    )
    max_text_length: int = Field(default=5000, ge=100, alias="TTS_MAX_TEXT_LENGTH")
    chunk_max_chars: int = Field(default=280, ge=80, alias="TTS_CHUNK_MAX_CHARS")
    chunk_pause_ms: int = Field(default=180, ge=0, alias="TTS_CHUNK_PAUSE_MS")
    max_upload_mb: int = Field(default=20, ge=1, alias="TTS_MAX_UPLOAD_MB")
    min_ref_audio_seconds: float = Field(
        default=1.0, ge=0.2, alias="TTS_MIN_REF_AUDIO_SECONDS"
    )
    max_ref_audio_seconds: float = Field(
        default=60.0, ge=3.0, alias="TTS_MAX_REF_AUDIO_SECONDS"
    )

    # Security & Rate Limiting
    auth_enabled: bool = Field(default=True, alias="TTS_AUTH_ENABLED")
    api_key: Optional[str] = Field(default=None, alias="TTS_API_KEY")
    admin_api_key: Optional[str] = Field(default=None, alias="TTS_ADMIN_API_KEY")
    rate_limit_rpm: int = Field(default=60, ge=1, alias="TTS_RATE_LIMIT_RPM")
    rate_limit_burst: int = Field(default=15, ge=1, alias="TTS_RATE_LIMIT_BURST")

    # Storage paths
    data_dir: Path = Field(default=PROJECT_ROOT / "data", alias="TTS_DATA_DIR")
    secrets_dir: Optional[Path] = Field(default=None, alias="TTS_SECRETS_DIR")
    voices_dir: Optional[Path] = Field(default=None, alias="TTS_VOICES_DIR")
    pronunciation_dict_path: Optional[Path] = Field(
        default=None, alias="TTS_PRONUNCIATION_DICT_PATH"
    )

    # Smart Indonesian Text Normalization & Hybrid Code-Switching
    auto_normalize_text: bool = Field(default=True, alias="TTS_AUTO_NORMALIZE_TEXT")
    auto_pronounce_foreign: bool = Field(default=True, alias="TTS_AUTO_PRONOUNCE_FOREIGN")
    auto_code_switch: bool = Field(default=True, alias="TTS_AUTO_CODE_SWITCH")
    auto_paralinguistics: bool = Field(default=True, alias="TTS_AUTO_PARALINGUISTICS")

    # LAION Humaneness Voice Converter (seamless emotion refinement & expressive S2S VC)
    expressive_vc_mode: Literal["auto", "always", "off"] = Field(
        default="auto", alias="TTS_EXPRESSIVE_VC_MODE"
    )
    expressive_vc_candidates: int = Field(
        default=1, ge=1, le=16, alias="TTS_EXPRESSIVE_VC_CANDIDATES"
    )
    expressive_vc_flow_steps: int = Field(
        default=10, ge=1, le=50, alias="TTS_EXPRESSIVE_VC_FLOW_STEPS"
    )

    # Studio Broadcast Warm Voice Mastering (100% server-side; smooths harshness & stabilizes volume)
    audio_mastering: bool = Field(default=True, alias="TTS_AUDIO_MASTERING")
    audio_mastering_target_db: float = Field(
        default=-14.5, ge=-24.0, le=-10.0, alias="TTS_AUDIO_MASTERING_TARGET_DB"
    )

    # Tunnel (Colab Public URL)
    tunnel_provider: Literal["cloudflared", "cloudflared-named", "ngrok", "none"] = (
        Field(default="ngrok", alias="TTS_TUNNEL_PROVIDER")
    )
    cloudflared_token: Optional[str] = Field(default=None, alias="CLOUDFLARED_TOKEN")
    public_url: Optional[str] = Field(default=None, alias="TTS_PUBLIC_URL")
    ngrok_authtoken: Optional[str] = Field(default=None, alias="NGROK_AUTHTOKEN")
    ngrok_domain: Optional[str] = Field(default=None, alias="NGROK_DOMAIN")

    @field_validator("data_dir", "models_dir", "hf_home", mode="before")
    @classmethod
    def _resolve_dir(cls, value: object) -> Path:
        raw = str(value).strip() if value is not None else ""
        if not raw:
            return (PROJECT_ROOT / "models").resolve()
        path = Path(raw)
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        return path

    @field_validator("secrets_dir", "voices_dir", "pronunciation_dict_path", mode="before")
    @classmethod
    def _resolve_optional_path(cls, value: object) -> Optional[Path]:
        if value is None or str(value).strip() == "":
            return None
        path = Path(str(value))
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        return path

    @property
    def resolved_secrets_dir(self) -> Path:
        return self.secrets_dir or (self.data_dir / "secrets")

    @property
    def resolved_voices_dir(self) -> Path:
        return self.voices_dir or (self.data_dir / "voices")

    @property
    def resolved_pronunciation_dict_path(self) -> Path:
        return self.pronunciation_dict_path or (self.data_dir / "pronunciation_dict.json")

    @property
    def cors_origin_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if raw == "*" or not raw:
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def preload_model_list(self) -> List[str]:
        raw = self.preload_models.strip().lower()
        if not raw or raw in {"none", "off", "false", "0"}:
            return []
        if raw == "all":
            return ["indonesian", "english", "multilingual"]
        allowed = {"indonesian", "english", "multilingual"}
        return [m.strip() for m in raw.split(",") if m.strip() in allowed]

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_secrets_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_voices_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.hf_home.mkdir(parents=True, exist_ok=True)
        (self.hf_home / "hub").mkdir(parents=True, exist_ok=True)
        try:
            self.resolved_secrets_dir.chmod(0o700)
        except OSError:
            pass

    def apply_hf_env(self) -> None:
        # Disable HF Xet symlinks which can corrupt large safetensors on Google Drive FUSE
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ["HF_HOME"] = str(self.hf_home)
        os.environ["HF_HUB_CACHE"] = str(self.hf_home / "hub")
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(self.hf_home / "hub")
        if self.hf_token:
            os.environ["HF_TOKEN"] = self.hf_token
            os.environ["HUGGING_FACE_HUB_TOKEN"] = self.hf_token
        if self.github_authtoken:
            os.environ["GITHUB_AUTHTOKEN"] = self.github_authtoken


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
