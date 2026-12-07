"""VRAM-aware Multi-Model Manager for Chatterbox-TTS (Indonesian, English, Multilingual & Voice Cloning)."""

from __future__ import annotations

import asyncio
import copy
import gc
import hashlib
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anyio
import numpy as np
import soundfile as sf
import torch

from app.config import Settings
from app.core.audio import (
    adjust_speed,
    apply_vocal_expression_effect,
    master_voice_audio,
    match_rms_loudness,
    stitch_audio_chunks,
    trim_and_clean_event_audio,
    trim_speech_chunk_edges,
)
from app.core.emotions import parse_tagged_segments, resolve_emotion_params
from app.core.humaneness_vc import (
    HUMANENESS_VC_FILES,
    HumanenessVoiceConverter,
    _MockHumanenessVC,
)
from app.core.paralinguistics import split_paralinguistic_events
from app.core.text_chunker import split_text_chunks
from app.core.text_normalizer import (
    CustomPronunciationDict,
    normalize_for_tts,
    split_language_segments,
)
from app.core.voice_store import VoiceProfile, VoiceStore

logger = logging.getLogger(__name__)

BASE_MODEL_FILES = (
    "ve.safetensors",
    "t3_cfg.safetensors",
    "s3gen.safetensors",
    "tokenizer.json",
    "conds.pt",
)

MULTILINGUAL_MODEL_FILES = (
    "ve.pt",
    "t3_mtl23ls_v2.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
)

TURBO_MODEL_FILES = (
    "ve.safetensors",
    "t3_turbo_v1.safetensors",
    "s3gen_meanflow.safetensors",
    "conds.pt",
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
)

BUILTIN_SPEAKERS: Dict[str, Dict[str, str]] = {
    "indonesian_speaker": {
        "model": "indonesian",
        "description": "Default Bahasa Indonesia speaker (grandhigh/Chatterbox-TTS-Indonesian).",
        "native_language": "Indonesian",
    },
    "default": {
        "model": "indonesian",
        "description": "Default Chatterbox built-in speaker (follows selected language/model).",
        "native_language": "Indonesian",
    },
    "english_speaker": {
        "model": "english",
        "description": "Default English speaker (ResembleAI/chatterbox).",
        "native_language": "English",
    },
    "multilingual_speaker": {
        "model": "multilingual",
        "description": "Default Multilingual 23-language speaker (ResembleAI/chatterbox).",
        "native_language": "Multilingual",
    },
}

OPENAI_VOICE_MAP: Dict[str, Tuple[str, str]] = {
    "alloy": ("indonesian", "indonesian_speaker"),
    "nova": ("indonesian", "indonesian_speaker"),
    "shimmer": ("indonesian", "indonesian_speaker"),
    "echo": ("english", "english_speaker"),
    "fable": ("english", "english_speaker"),
    "onyx": ("english", "english_speaker"),
    "sage": ("multilingual", "multilingual_speaker"),
    "ash": ("indonesian", "indonesian_speaker"),
    "coral": ("indonesian", "indonesian_speaker"),
    "indonesian": ("indonesian", "indonesian_speaker"),
    "indonesian_speaker": ("indonesian", "indonesian_speaker"),
    "indo": ("indonesian", "indonesian_speaker"),
    "id": ("indonesian", "indonesian_speaker"),
    "default": ("indonesian", "indonesian_speaker"),
    "english": ("english", "english_speaker"),
    "english_speaker": ("english", "english_speaker"),
}

INDONESIAN_LANGUAGE_ALIASES = {
    "id",
    "id-id",
    "id_id",
    "ind",
    "indo",
    "indonesian",
    "bahasa",
    "bahasa indonesia",
}

ENGLISH_LANGUAGE_ALIASES = {
    "en",
    "en-us",
    "en-gb",
    "en_us",
    "en_gb",
    "eng",
    "english",
}

MULTILINGUAL_LANGUAGE_MAP: Dict[str, str] = {
    "ar": "ar", "arabic": "ar",
    "da": "da", "danish": "da",
    "de": "de", "german": "de",
    "el": "el", "greek": "el",
    "en": "en", "english": "en",
    "es": "es", "spanish": "es",
    "fi": "fi", "finnish": "fi",
    "fr": "fr", "french": "fr",
    "he": "he", "hebrew": "he",
    "hi": "hi", "hindi": "hi",
    "it": "it", "italian": "it",
    "ja": "ja", "jp": "ja", "japanese": "ja",
    "ko": "ko", "kr": "ko", "korean": "ko",
    "ms": "ms", "malay": "ms", "melayu": "ms",
    "nl": "nl", "dutch": "nl",
    "no": "no", "norwegian": "no",
    "pl": "pl", "polish": "pl",
    "pt": "pt", "portuguese": "pt",
    "ru": "ru", "russian": "ru",
    "sv": "sv", "swedish": "sv",
    "sw": "sw", "swahili": "sw",
    "tr": "tr", "turkish": "tr",
    "zh": "zh", "zh-cn": "zh", "chinese": "zh", "mandarin": "zh",
}


# High-expression dramatic emotions where LAION Humaneness-VC auto-refinement adds vocal depth
# without overriding calm/conversational Indonesian phonetics.
HVC_AUTO_EMOTIONS = frozenset(
    {
        "sad",
        "crying",
        "angry",
        "shouting",
        "whisper",
        "scared",
        "excited",
        "dramatic",
        "urgent",
        "frustrated",
        "surprised",
        "laughing",
        "joyful",
        "happy",
    }
)


def _should_auto_hvc(em_label: Optional[str]) -> bool:
    if not em_label:
        return False
    base = em_label.split(":", 1)[0].strip().lower()
    parts = [p.strip() for p in base.split("+") if p.strip()]
    return any(p in HVC_AUTO_EMOTIONS for p in parts)


class QueueFullError(RuntimeError):
    """Raised when the inference queue has reached capacity."""


class InferenceTimeoutError(TimeoutError):
    """Raised when inference exceeds configured timeout."""


@dataclass
class SynthesisResult:
    wav: np.ndarray
    sample_rate: int
    model_key: str
    model_id: str
    speaker_or_voice: str
    language_used: str
    chunks_count: int
    elapsed_ms: float
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    emotion: Optional[str] = None
    models_used: Optional[List[str]] = None
    text_normalized: bool = False


@dataclass
class VoiceConvertResult:
    wav: np.ndarray
    sample_rate: int
    model_id: str
    target_voice: str
    emotion: Optional[str]
    candidates: int
    winner_index: int
    candidate_scores: List[Dict[str, float]]
    elapsed_ms: float


class _MockChatterboxModel:
    """Deterministic lightweight mock for CI/unit testing without downloading weights."""

    def __init__(self, model_key: str, model_id: str) -> None:
        self.model_key = model_key
        self.model_id = model_id
        self.sr = 24000
        self.device = "cpu"
        self.conds: Dict[str, Any] = {"voice": "default", "exaggeration": 0.5}

    def prepare_conditionals(self, wav_fpath: str, exaggeration: float = 0.5) -> None:
        self.conds = {"voice": str(wav_fpath), "exaggeration": float(exaggeration)}

    def generate(
        self,
        text: str,
        *,
        language_id: Optional[str] = None,
        audio_prompt_path: Optional[str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        top_p: float = 1.0,
        top_k: int = 1000,
    ) -> torch.Tensor:
        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration)
        seed = (
            f"{self.model_key}|{language_id or ''}|{self.conds.get('voice', 'default')}|"
            f"{exaggeration:.2f}|{cfg_weight:.2f}|{temperature:.2f}|{text}"
        )
        digest = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)
        freq = 220.0 + (digest % 240)
        duration = min(2.0, max(0.3, len(text) * 0.015))
        t = np.linspace(0.0, duration, int(self.sr * duration), endpoint=False)
        env = np.minimum(1.0, np.minimum(t * 20.0, (duration - t) * 20.0))
        wav = (0.25 * np.sin(2.0 * np.pi * freq * t) * env).astype(np.float32)
        return torch.from_numpy(wav).unsqueeze(0)


@dataclass
class _LoadedModelEntry:
    model: Any
    default_conds: Any


def _ensure_hf_file_flat(
    repo_id: str,
    filename: str,
    local_dir: Path,
    token: Optional[str] = None,
    min_bytes: int = 512,
) -> Path:
    """
    Download a HuggingFace file directly as a real file into `local_dir` (Drive FUSE safe).
    Avoids HF Xet symlink corruption on Google Drive by enforcing HF_HUB_DISABLE_XET=1
    and verifying the downloaded file is a real regular file above `min_bytes`.
    """
    from huggingface_hub import hf_hub_download

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    local_dir.mkdir(parents=True, exist_ok=True)
    target = local_dir / filename

    if target.exists() and not target.is_symlink() and target.stat().st_size >= min_bytes:
        return target

    if target.exists() or target.is_symlink():
        try:
            target.unlink()
        except OSError:
            pass

    logger.info("Downloading %s/%s -> %s", repo_id, filename, target)
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(local_dir),
        token=token or os.environ.get("HF_TOKEN") or None,
    )
    if not target.exists() or target.stat().st_size < min_bytes:
        raise RuntimeError(
            f"Downloaded file {target} appears corrupt or truncated "
            f"(size={target.stat().st_size if target.exists() else 0} bytes)."
        )
    return target


class ModelManager:
    """
    Manages loading, Drive-persistent caching, LRU eviction, routing, voice-clone
    conditioning isolation, and concurrency-safe inference across Chatterbox-TTS models.
    """

    def __init__(self, settings: Settings, voice_store: VoiceStore) -> None:
        self.settings = settings
        self.voice_store = voice_store

        self.model_ids: Dict[str, str] = {
            "indonesian": settings.indonesian_model_id,
            "english": settings.base_model_id,
            "multilingual": settings.multilingual_model_id,
            "turbo": settings.turbo_model_id,
        }

        self._models: "OrderedDict[str, _LoadedModelEntry]" = OrderedDict()
        self._humaneness_vc: Optional[Any] = None
        self._load_lock = threading.RLock()
        self._infer_lock = threading.Lock()

        self._semaphore = asyncio.Semaphore(settings.max_concurrent_inference)
        self._state_lock = asyncio.Lock()
        self.active_inferences: int = 0
        self.queued_inferences: int = 0

        self.resolved_device = self._detect_device()
        self.max_loaded_models = self._resolve_max_loaded_models()
        self.pronunciation_dict = CustomPronunciationDict(
            settings.resolved_pronunciation_dict_path
        )

        settings.apply_hf_env()

    def _detect_device(self) -> str:
        req = self.settings.device.strip().lower()
        cuda_ok = torch.cuda.is_available()
        if req == "auto":
            return "cuda" if cuda_ok else "cpu"
        if req.startswith("cuda") and not cuda_ok:
            logger.warning("CUDA requested (%s) but not available; falling back to CPU.", req)
            return "cpu"
        return req

    def _resolve_max_loaded_models(self) -> int:
        if self.settings.max_loaded_models > 0:
            return self.settings.max_loaded_models
        if self.settings.engine_backend == "mock":
            return 4
        if torch.cuda.is_available() and self.resolved_device.startswith("cuda"):
            props = torch.cuda.get_device_properties(0)
            total_gb = props.total_memory / (1024**3)
            if total_gb >= 14.0:
                return 3
            return 1
        return 1

    def get_hardware_status(self) -> Dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        info: Dict[str, Any] = {
            "backend": self.settings.engine_backend,
            "device": self.resolved_device,
            "cuda_available": cuda_ok,
            "gpu_name": None,
            "vram_allocated_mb": None,
            "vram_total_mb": None,
            "max_loaded_models": self.max_loaded_models,
            "models_dir": str(self.settings.models_dir),
        }
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024**2), 1)
            info["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
        return info

    @property
    def loaded_models(self) -> List[str]:
        with self._load_lock:
            names = list(self._models.keys())
            if self._humaneness_vc is not None:
                names.append("humaneness_vc")
            return names

    def _evict_if_needed(self, incoming_key: str) -> None:
        while len(self._models) >= self.max_loaded_models and incoming_key not in self._models:
            evicted_key, evicted_entry = self._models.popitem(last=False)
            logger.info("Evicting LRU model '%s' to free memory.", evicted_key)
            del evicted_entry
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _get_entry(self, model_key: str) -> _LoadedModelEntry:
        if model_key not in self.model_ids:
            raise ValueError(f"Unknown model key '{model_key}'.")

        with self._load_lock:
            if model_key in self._models:
                self._models.move_to_end(model_key)
                return self._models[model_key]

            self._evict_if_needed(model_key)
            model_id = self.model_ids[model_key]
            t0 = time.perf_counter()

            if self.settings.engine_backend == "mock":
                logger.info("Loading MOCK Chatterbox model '%s' (%s)", model_key, model_id)
                model = _MockChatterboxModel(model_key=model_key, model_id=model_id)
            else:
                model = self._load_real_chatterbox_model(model_key)

            default_conds = self._clone_conds_to_device(getattr(model, "conds", None), device=None)
            entry = _LoadedModelEntry(model=model, default_conds=default_conds)
            elapsed = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "Loaded model '%s' (%s) on %s in %.1f ms",
                model_key,
                model_id,
                self.resolved_device,
                elapsed,
            )
            self._models[model_key] = entry
            return entry

    def _ensure_base_model_dir(self) -> Path:
        base_dir = self.settings.models_dir / "chatterbox-base"
        for fname in BASE_MODEL_FILES:
            _ensure_hf_file_flat(
                repo_id=self.settings.base_model_id,
                filename=fname,
                local_dir=base_dir,
                token=self.settings.hf_token,
            )
        return base_dir

    def _ensure_indonesian_checkpoint(self) -> Path:
        indo_dir = self.settings.models_dir / "chatterbox-indonesian"
        return _ensure_hf_file_flat(
            repo_id=self.settings.indonesian_model_id,
            filename=self.settings.indonesian_checkpoint_filename,
            local_dir=indo_dir,
            token=self.settings.hf_token,
        )

    def _ensure_indonesian_anchor(self) -> Optional[Path]:
        indo_dir = self.settings.models_dir / "chatterbox-indonesian"
        try:
            return _ensure_hf_file_flat(
                repo_id=self.settings.indonesian_model_id,
                filename=self.settings.indonesian_anchor_filename,
                local_dir=indo_dir,
                token=self.settings.hf_token,
            )
        except Exception as exc:
            logger.warning("Could not fetch Indonesian accent anchor WAV: %s", exc)
            return None

    def _ensure_multilingual_model_dir(self) -> Path:
        mtl_dir = self.settings.models_dir / "chatterbox-multilingual"
        for fname in MULTILINGUAL_MODEL_FILES:
            _ensure_hf_file_flat(
                repo_id=self.settings.multilingual_model_id,
                filename=fname,
                local_dir=mtl_dir,
                token=self.settings.hf_token,
            )
        return mtl_dir

    def _ensure_turbo_model_dir(self) -> Path:
        turbo_dir = self.settings.models_dir / "chatterbox-turbo"
        for fname in TURBO_MODEL_FILES:
            _ensure_hf_file_flat(
                repo_id=self.settings.turbo_model_id,
                filename=fname,
                local_dir=turbo_dir,
                token=self.settings.hf_token,
                min_bytes=2,
            )
        return turbo_dir

    def _ensure_humaneness_vc_dir(self) -> Path:
        hvc_dir = self.settings.models_dir / "humaneness-vc"
        for fname in HUMANENESS_VC_FILES:
            _ensure_hf_file_flat(
                repo_id=self.settings.humaneness_vc_model_id,
                filename=fname,
                local_dir=hvc_dir,
                token=self.settings.hf_token,
                min_bytes=2,
            )
        return hvc_dir

    def _get_humaneness_vc(self) -> Any:
        with self._load_lock:
            if self._humaneness_vc is not None:
                return self._humaneness_vc
            t0 = time.perf_counter()
            if self.settings.engine_backend == "mock":
                logger.info("Loading MOCK LAION Humaneness Voice Converter")
                self._humaneness_vc = _MockHumanenessVC()
            else:
                hvc_dir = self._ensure_humaneness_vc_dir()
                self._humaneness_vc = HumanenessVoiceConverter(
                    model_dir=hvc_dir,
                    device=self.resolved_device,
                )
            elapsed = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "Loaded LAION Humaneness-VC (%s) on %s in %.1f ms",
                self.settings.humaneness_vc_model_id,
                self.resolved_device,
                elapsed,
            )
            return self._humaneness_vc

    def _load_real_chatterbox_model(self, model_key: str) -> Any:
        from safetensors.torch import load_file

        if model_key in {"indonesian", "english"}:
            from chatterbox.tts import ChatterboxTTS

            base_dir = self._ensure_base_model_dir()
            model = ChatterboxTTS.from_local(base_dir, device=self.resolved_device)

            if model_key == "indonesian":
                indo_ckpt = self._ensure_indonesian_checkpoint()
                logger.info("Loading Indonesian T3 weights from %s", indo_ckpt)
                t3_state = load_file(str(indo_ckpt), device="cpu")
                if "model" in t3_state:
                    t3_state = t3_state["model"][0]
                model.t3.load_state_dict(t3_state)
                model.t3.to(self.resolved_device).eval()

                # Replace English base conds.pt with a pure native Indonesian anchor WAV
                # so both default `indonesian_speaker` and T3 phonetic prompting stay 100% Indonesian.
                anchor_wav = self._ensure_indonesian_anchor()
                if anchor_wav is not None and anchor_wav.exists():
                    try:
                        with torch.no_grad():
                            model.prepare_conditionals(str(anchor_wav), exaggeration=0.5)
                        logger.info("Initialized native Indonesian T3 anchor from %s", anchor_wav)
                    except Exception as exc:
                        logger.warning("Failed to prepare Indonesian anchor conditionals: %s", exc)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return model

        if model_key == "multilingual":
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            mtl_dir = self._ensure_multilingual_model_dir()
            model = ChatterboxMultilingualTTS.from_local(mtl_dir, device=self.resolved_device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return model

        if model_key == "turbo":
            from chatterbox.tts_turbo import ChatterboxTurboTTS

            turbo_dir = self._ensure_turbo_model_dir()
            model = ChatterboxTurboTTS.from_local(turbo_dir, device=self.resolved_device)

            # Fix upstream float64 upcast bug in ChatterboxTurboTTS.norm_loudness
            orig_norm = model.norm_loudness
            model.norm_loudness = lambda wav, sr, target_lufs=-27: np.asarray(
                orig_norm(wav, sr, target_lufs), dtype=np.float32
            )

            # Guard upstream >5.0s reference audio assertion by padding short clips smoothly
            orig_prep = model.prepare_conditionals

            def _safe_prepare_conditionals(wav_fpath, exaggeration=0.5, norm_loudness=True):
                data, sr = sf.read(str(wav_fpath), dtype="float32", always_2d=False)
                arr = np.asarray(data, dtype=np.float32)
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=1, dtype=np.float32)
                min_samples = int(sr * 5.25)
                if len(arr) < min_samples and len(arr) > 0:
                    reps = (min_samples // len(arr)) + 1
                    padded = np.tile(arr, reps)[:min_samples]
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_pad:
                        sf.write(tmp_pad.name, padded, sr, format="WAV", subtype="PCM_16")
                        return orig_prep(tmp_pad.name, exaggeration=exaggeration, norm_loudness=norm_loudness)
                return orig_prep(wav_fpath, exaggeration=exaggeration, norm_loudness=norm_loudness)

            model.prepare_conditionals = _safe_prepare_conditionals
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return model

        raise ValueError(f"Unsupported model key: {model_key}")

    async def preload_configured_models(self) -> None:
        for key in self.settings.preload_model_list:
            try:
                await anyio.to_thread.run_sync(self._get_entry, key)
            except Exception as exc:
                logger.exception("Failed to preload model '%s': %s", key, exc)

    def unload_all(self) -> None:
        with self._load_lock:
            self._models.clear()
            self._humaneness_vc = None
            self.voice_store.clear_conds_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def resolve_route(
        self,
        model_alias: Optional[str],
        voice_or_speaker: Optional[str],
        language: Optional[str],
    ) -> Tuple[str, Optional[VoiceProfile], str, str]:
        """
        Resolve `(model_key, voice_profile_or_None, speaker_label, resolved_language)`.
        """
        raw_model = (model_alias or "auto").strip().lower()
        raw_voice = (voice_or_speaker or "").strip()
        raw_lang = (language or "id").strip().lower()

        # Check if voice matches a registered cloned voice profile
        voice_profile: Optional[VoiceProfile] = None
        if raw_voice:
            voice_profile = self.voice_store.get(raw_voice)

        # OpenAI alias resolution when not a cloned voice
        if voice_profile is None and raw_voice.lower() in OPENAI_VOICE_MAP:
            mapped_model, mapped_speaker = OPENAI_VOICE_MAP[raw_voice.lower()]
            if raw_model in {"auto", "tts-1", "tts-1-hd", "chatterbox"}:
                if raw_lang in INDONESIAN_LANGUAGE_ALIASES:
                    model_key = "indonesian"
                elif raw_lang in ENGLISH_LANGUAGE_ALIASES:
                    model_key = "english"
                elif raw_lang in MULTILINGUAL_LANGUAGE_MAP:
                    model_key = "multilingual"
                else:
                    model_key = mapped_model
            else:
                model_key = self._normalize_model_key(raw_model, raw_lang)
            resolved_lang = self._resolve_language_label(model_key, raw_lang)
            return model_key, None, mapped_speaker, resolved_lang

        # Determine model key
        if raw_model in {"auto", "tts-1", "tts-1-hd", "chatterbox", "voice_clone", "chatterbox-voice-clone"}:
            # Prefer explicit language, fallback to voice profile language, default Indonesian
            eff_lang = raw_lang
            if eff_lang in {"", "auto"} and voice_profile is not None:
                eff_lang = (voice_profile.language or "id").strip().lower()
            model_key = self._route_by_language(eff_lang)
        else:
            model_key = self._normalize_model_key(raw_model, raw_lang)

        resolved_lang = self._resolve_language_label(model_key, raw_lang)
        speaker_label = (
            voice_profile.voice_id
            if voice_profile is not None
            else (raw_voice or ("indonesian_speaker" if model_key == "indonesian" else f"{model_key}_speaker"))
        )
        return model_key, voice_profile, speaker_label, resolved_lang

    @staticmethod
    def _route_by_language(lang_low: str) -> str:
        if not lang_low or lang_low == "auto" or lang_low in INDONESIAN_LANGUAGE_ALIASES:
            return "indonesian"
        if lang_low in ENGLISH_LANGUAGE_ALIASES:
            return "english"
        if lang_low in MULTILINGUAL_LANGUAGE_MAP:
            return "multilingual"
        return "indonesian"

    @staticmethod
    def _normalize_model_key(raw_model: str, raw_lang: str) -> str:
        if raw_model in {"indonesian", "chatterbox-indonesian", "chatterbox-id", "id", "qwen3-indonesian"}:
            return "indonesian"
        if raw_model in {"english", "chatterbox-english", "chatterbox-base", "base", "en"}:
            return "english"
        if raw_model in {"multilingual", "chatterbox-multilingual", "chatterbox-mtl", "mtl", "qwen3-custom-voice"}:
            return "multilingual"
        return ModelManager._route_by_language(raw_lang)

    @staticmethod
    def _resolve_language_label(model_key: str, raw_lang: str) -> str:
        if model_key == "indonesian":
            return "id"
        if model_key == "english":
            return "en"
        # Multilingual requires one of the 23 supported language_id codes
        if raw_lang in MULTILINGUAL_LANGUAGE_MAP:
            return MULTILINGUAL_LANGUAGE_MAP[raw_lang]
        if raw_lang in INDONESIAN_LANGUAGE_ALIASES:
            return "ms"  # closest supported language in ResembleAI multilingual model if explicitly forced
        return "en"

    async def _run_with_queue(self, fn, *args, **kwargs):
        async with self._state_lock:
            if self.queued_inferences >= self.settings.max_queue_size:
                raise QueueFullError(
                    f"Inference queue is full ({self.settings.max_queue_size} pending requests). Retry shortly."
                )
            self.queued_inferences += 1

        try:
            async with self._semaphore:
                async with self._state_lock:
                    self.queued_inferences = max(0, self.queued_inferences - 1)
                    self.active_inferences += 1
                try:
                    with anyio.fail_after(self.settings.inference_timeout_seconds):
                        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
                except TimeoutError as exc:
                    raise InferenceTimeoutError(
                        f"Inference timed out after {self.settings.inference_timeout_seconds}s."
                    ) from exc
                finally:
                    async with self._state_lock:
                        self.active_inferences = max(0, self.active_inferences - 1)
        except Exception:
            async with self._state_lock:
                self.queued_inferences = max(0, self.queued_inferences - 1)
            raise

    @staticmethod
    def _clone_tensor_tree(obj: Any, device: Optional[str] = None) -> Any:
        """Recursively clone PyTorch tensors safely (works on non-leaf & inference tensors)."""
        if obj is None:
            return None
        if torch.is_tensor(obj):
            t = obj.detach().clone()
            return t.to(device) if device is not None else t
        if isinstance(obj, dict):
            return {k: ModelManager._clone_tensor_tree(v, device) for k, v in obj.items()}
        if isinstance(obj, list):
            return [ModelManager._clone_tensor_tree(v, device) for v in obj]
        if isinstance(obj, tuple):
            return tuple(ModelManager._clone_tensor_tree(v, device) for v in obj)
        return copy.copy(obj)

    def _clone_conds_to_device(self, conds: Any, device: Optional[str] = None) -> Any:
        if conds is None:
            return None
        if isinstance(conds, dict):
            return self._clone_tensor_tree(conds, device)
        # Chatterbox Conditionals(t3=T3Cond(...), gen=dict(...))
        if hasattr(conds, "t3") and hasattr(conds, "gen"):
            t3_cls = type(conds.t3)
            t3_fields = {
                k: self._clone_tensor_tree(v, device)
                for k, v in conds.t3.__dict__.items()
            }
            new_t3 = t3_cls(**t3_fields)
            new_gen = self._clone_tensor_tree(conds.gen, device)
            return type(conds)(new_t3, new_gen)
        return copy.deepcopy(conds)

    def preview_normalization(
        self,
        text: str,
        *,
        language: str = "id",
        normalize_text: Optional[bool] = None,
        pronounce_foreign: Optional[bool] = None,
        code_switch: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Preview language segmentation, number/currency normalization, and loanword phoneticization."""
        use_norm = self.settings.auto_normalize_text if normalize_text is None else bool(normalize_text)
        use_foreign = (
            self.settings.auto_pronounce_foreign if pronounce_foreign is None else bool(pronounce_foreign)
        )
        use_switch = self.settings.auto_code_switch if code_switch is None else bool(code_switch)
        base_lang = self._resolve_language_label(self._route_by_language(language.strip().lower()), language.strip().lower())
        custom_dict = self.pronunciation_dict.get()

        out_segments = []
        paralinguistic_events = []
        for piece in split_paralinguistic_events(text):
            if piece.kind == "event" and piece.event is not None:
                paralinguistic_events.append(
                    {
                        "id": piece.event.id,
                        "turbo_token": piece.event.turbo_token,
                        "label_id": piece.event.label_id,
                    }
                )
                out_segments.append(
                    {
                        "original": piece.text,
                        "normalized": piece.text,
                        "language": "paralinguistic",
                        "model": "turbo",
                        "explicit_tag": True,
                    }
                )
                continue

            lang_segs = split_language_segments(
                piece.text,
                default_language=base_lang,
                auto_code_switch=use_switch,
            )
            for lseg in lang_segs:
                target_model = self._route_by_language(lseg.language)
                normalized = (
                    normalize_for_tts(
                        lseg.text,
                        language=lseg.language,
                        normalize_numbers=use_norm,
                        pronounce_foreign=use_foreign and use_norm,
                        custom_dict=custom_dict,
                    )
                    if use_norm
                    else lseg.text
                )
                out_segments.append(
                    {
                        "original": lseg.text,
                        "normalized": normalized,
                        "language": lseg.language,
                        "model": target_model,
                        "explicit_tag": lseg.explicit,
                    }
                )
        return {
            "original_text": text,
            "normalized_text": " ".join(s["normalized"] for s in out_segments if s["normalized"]),
            "default_language": base_lang,
            "normalize_text": use_norm,
            "pronounce_foreign": use_foreign and use_norm,
            "code_switch": use_switch,
            "paralinguistic_events": paralinguistic_events,
            "segments": out_segments,
        }

    def _prepare_model_conditionals(
        self,
        *,
        entry: _LoadedModelEntry,
        model_key: str,
        voice_profile: Optional[VoiceProfile],
        oneshot_ref_path: Optional[str],
        exaggeration: float,
    ) -> None:
        model = entry.model
        target_device = getattr(model, "device", self.resolved_device)
        if voice_profile is not None:
            cached = self.voice_store.get_cached_conds(voice_profile.voice_id, model_key)
            if cached is None:
                with torch.no_grad():
                    model.prepare_conditionals(
                        voice_profile.audio_path,
                        exaggeration=float(exaggeration),
                    )
                cached = self._clone_conds_to_device(model.conds, device=None)
                self.voice_store.set_cached_conds(voice_profile.voice_id, model_key, cached)
            model.conds = self._clone_conds_to_device(cached, target_device)
        elif oneshot_ref_path is not None:
            with torch.no_grad():
                model.prepare_conditionals(oneshot_ref_path, exaggeration=float(exaggeration))
        else:
            model.conds = self._clone_conds_to_device(entry.default_conds, target_device)

        # Keep native Indonesian T3 phonetic prompt tokens anchored on Indonesian synthesis
        # while preserving the cloned target speaker's voice embedding (`t3.speaker_emb`) and
        # full S3Gen timbre (`conds.gen`). Prevents English/bule accent drift on short or giggly clips!
        if (
            model_key == "indonesian"
            and self.settings.indonesian_accent_anchor
            and (voice_profile is not None or oneshot_ref_path is not None)
            and hasattr(model, "conds")
            and hasattr(model.conds, "t3")
            and hasattr(entry.default_conds, "t3")
            and getattr(entry.default_conds.t3, "cond_prompt_speech_tokens", None) is not None
        ):
            model.conds.t3.cond_prompt_speech_tokens = self._clone_tensor_tree(
                entry.default_conds.t3.cond_prompt_speech_tokens, target_device
            )
            if hasattr(model.conds.t3, "cond_prompt_speech_emb"):
                model.conds.t3.cond_prompt_speech_emb = None

    def _synthesize_segments_sync(
        self,
        *,
        entry: _LoadedModelEntry,
        model_key: str,
        language_used: str,
        text: str,
        voice_profile: Optional[VoiceProfile],
        oneshot_ref_path: Optional[str],
        explicit_exaggeration: Optional[float],
        explicit_cfg_weight: Optional[float],
        emotion: Optional[str],
        intensity: Optional[str],
        speed: float,
        gen_kwargs: Optional[Dict[str, Any]],
        normalize_text: Optional[bool] = None,
        pronounce_foreign: Optional[bool] = None,
        code_switch: Optional[bool] = None,
        expressive_vc: Optional[bool] = None,
        vc_candidates: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, int, float, float, Optional[str], List[str], bool]:
        primary_sr = int(entry.model.sr)
        extra = dict(gen_kwargs or {})

        base_exag = (
            explicit_exaggeration
            if explicit_exaggeration is not None
            else extra.pop("exaggeration", None)
        )
        base_cfg = (
            explicit_cfg_weight
            if explicit_cfg_weight is not None
            else extra.pop("cfg_weight", None)
        )
        base_temp = extra.pop("temperature", None)
        rep_pen = float(extra.pop("repetition_penalty", self.settings.default_repetition_penalty))
        min_p = float(extra.pop("min_p", self.settings.default_min_p))
        top_p = float(extra.pop("top_p", self.settings.default_top_p))

        fallback_exag = (
            voice_profile.default_exaggeration
            if voice_profile is not None
            else self.settings.default_exaggeration
        )
        fallback_cfg = (
            voice_profile.default_cfg_weight
            if voice_profile is not None
            else self.settings.default_cfg_weight
        )

        use_norm = self.settings.auto_normalize_text if normalize_text is None else bool(normalize_text)
        use_foreign = (
            self.settings.auto_pronounce_foreign if pronounce_foreign is None else bool(pronounce_foreign)
        )
        use_switch = self.settings.auto_code_switch if code_switch is None else bool(code_switch)
        use_para = self.settings.auto_paralinguistics
        vc_mode = self.settings.expressive_vc_mode
        eff_vc_candidates = (
            max(1, min(16, int(vc_candidates)))
            if vc_candidates is not None
            else int(self.settings.expressive_vc_candidates)
        )
        hvc_target_audio: Optional[Tuple[np.ndarray, int, Optional[str]]] = None

        def _resolve_hvc_target(fallback_wav: np.ndarray, fallback_sr: int) -> Tuple[np.ndarray, int, Optional[str]]:
            nonlocal hvc_target_audio
            if hvc_target_audio is not None:
                return hvc_target_audio
            ref_path: Optional[str] = None
            cache_key: Optional[str] = None
            if voice_profile is not None:
                ref_path = voice_profile.audio_path
                cache_key = f"voice:{voice_profile.voice_id}"
            elif oneshot_ref_path is not None:
                ref_path = oneshot_ref_path
            if ref_path:
                data, sr = sf.read(str(ref_path), dtype="float32", always_2d=False)
                arr = np.asarray(data, dtype=np.float32)
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=1, dtype=np.float32)
                hvc_target_audio = (arr, int(sr), cache_key)
                return hvc_target_audio
            return fallback_wav, fallback_sr, None

        custom_dict = self.pronunciation_dict.get() if (use_norm and use_foreign) else {}

        segments = parse_tagged_segments(text, default_emotion=emotion, default_intensity=intensity)
        # Store (kind, wav_np, em_label, text_tail) so speech chunks & paralinguistic events are volume-leveled & paused naturally
        rendered_pieces: List[Tuple[str, np.ndarray, Optional[str], str]] = []
        total_chunks = 0
        used_emotions: List[str] = []
        models_used: List[str] = []
        last_exag = base_exag if base_exag is not None else fallback_exag
        last_cfg = base_cfg if base_cfg is not None else fallback_cfg

        touched_entries: Dict[str, _LoadedModelEntry] = {model_key: entry}
        prepared_models: set[str] = set()

        with self._infer_lock:
            try:
                for seg in segments:
                    em_exag, em_cfg, em_temp, em_speed, em_label = resolve_emotion_params(
                        seg.emotion,
                        seg.intensity,
                        base_exaggeration=fallback_exag,
                        base_cfg_weight=fallback_cfg,
                        base_temperature=self.settings.default_temperature,
                    )
                    if em_label and em_label not in used_emotions:
                        used_emotions.append(em_label)

                    seg_exag = float(base_exag if (base_exag is not None and not seg.emotion) else em_exag)
                    if base_exag is not None and seg.emotion == emotion:
                        seg_exag = float(base_exag)
                    seg_cfg = float(base_cfg if (base_cfg is not None and not seg.emotion) else em_cfg)
                    if base_cfg is not None and seg.emotion == emotion:
                        seg_cfg = float(base_cfg)
                    seg_temp = float(base_temp if base_temp is not None else em_temp)
                    last_exag = seg_exag
                    last_cfg = seg_cfg

                    pieces = (
                        split_paralinguistic_events(seg.text)
                        if use_para
                        else []
                    )
                    if not pieces:
                        from app.core.paralinguistics import SpeechOrEventPiece

                        pieces = [SpeechOrEventPiece(kind="text", text=seg.text)]

                    for piece in pieces:
                        if piece.kind == "event" and piece.event is not None:
                            if "turbo" not in touched_entries:
                                touched_entries["turbo"] = self._get_entry("turbo")
                            turbo_entry = touched_entries["turbo"]
                            turbo_model = turbo_entry.model
                            if "turbo" not in prepared_models:
                                self._prepare_model_conditionals(
                                    entry=turbo_entry,
                                    model_key="turbo",
                                    voice_profile=voice_profile,
                                    oneshot_ref_path=oneshot_ref_path,
                                    exaggeration=0.5,
                                )
                                prepared_models.add("turbo")
                            if "turbo" not in models_used:
                                models_used.append("turbo")
                            if piece.event.id not in used_emotions:
                                used_emotions.append(piece.event.id)

                            total_chunks += 1
                            ev_tensor = turbo_model.generate(
                                piece.event.turbo_token,
                                temperature=0.55,
                                top_p=0.85,
                                repetition_penalty=1.3,
                            )
                            if torch.is_tensor(ev_tensor):
                                ev_np = ev_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
                            else:
                                ev_np = np.asarray(ev_tensor, dtype=np.float32).squeeze()

                            ev_np = trim_and_clean_event_audio(
                                ev_np,
                                int(turbo_model.sr),
                                max_duration_sec=piece.event.max_duration_sec,
                            )
                            if len(ev_np) > 0:
                                rendered_pieces.append(("event", ev_np, None, ""))
                            continue

                        lang_segments = split_language_segments(
                            piece.text,
                            default_language=language_used,
                            auto_code_switch=use_switch,
                        )
                        for lseg in lang_segments:
                            if lseg.language == language_used:
                                seg_model_key = model_key
                            else:
                                seg_model_key = self._route_by_language(lseg.language)
                            seg_lang_code = self._resolve_language_label(seg_model_key, lseg.language)

                            spoken_text = (
                                normalize_for_tts(
                                    lseg.text,
                                    language=seg_lang_code,
                                    normalize_numbers=use_norm,
                                    pronounce_foreign=use_foreign,
                                    custom_dict=custom_dict,
                                )
                                if use_norm
                                else lseg.text
                            )
                            if not spoken_text.strip():
                                continue

                            if seg_model_key not in touched_entries:
                                touched_entries[seg_model_key] = self._get_entry(seg_model_key)
                            seg_entry = touched_entries[seg_model_key]
                            seg_model = seg_entry.model

                            if seg_model_key not in prepared_models:
                                self._prepare_model_conditionals(
                                    entry=seg_entry,
                                    model_key=seg_model_key,
                                    voice_profile=voice_profile,
                                    oneshot_ref_path=oneshot_ref_path,
                                    exaggeration=seg_exag,
                                )
                                prepared_models.add(seg_model_key)

                            if seg_model_key not in models_used:
                                models_used.append(seg_model_key)

                            chunks = split_text_chunks(spoken_text, max_chars=self.settings.chunk_max_chars)
                            for chunk in chunks:
                                if not chunk.strip():
                                    continue
                                total_chunks += 1
                                call_kwargs: Dict[str, Any] = {
                                    "exaggeration": seg_exag,
                                    "cfg_weight": max(0.05, seg_cfg),
                                    "temperature": seg_temp,
                                    "repetition_penalty": rep_pen,
                                    "min_p": min_p,
                                    "top_p": top_p,
                                }
                                if seg_model_key == "multilingual":
                                    call_kwargs["language_id"] = seg_lang_code

                                wav_tensor = seg_model.generate(chunk, **call_kwargs)
                                if torch.is_tensor(wav_tensor):
                                    wav_np = wav_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
                                else:
                                    wav_np = np.asarray(wav_tensor, dtype=np.float32).squeeze()

                                should_refine_vc = (
                                    True
                                    if expressive_vc is True
                                    else (
                                        False
                                        if expressive_vc is False
                                        else (
                                            True
                                            if vc_mode == "always"
                                            else (
                                                _should_auto_hvc(em_label)
                                                if vc_mode == "auto"
                                                else False
                                            )
                                        )
                                    )
                                )
                                if should_refine_vc and len(wav_np) > 0:
                                    hvc = self._get_humaneness_vc()
                                    tgt_wav, tgt_sr, tgt_key = _resolve_hvc_target(
                                        wav_np, int(seg_model.sr)
                                    )
                                    # Gentle steering on Indonesian speech keeps native phoneme articulation intact
                                    steer = 0.55 if seg_lang_code == "id" else 0.80
                                    vc_out = hvc.convert(
                                        source_wav=wav_np,
                                        source_sr=int(seg_model.sr),
                                        target_wav=tgt_wav,
                                        target_sr=tgt_sr,
                                        target_cache_key=tgt_key,
                                        emotion_label=em_label,
                                        steering_strength=steer,
                                        flow_steps=self.settings.expressive_vc_flow_steps,
                                        candidates=eff_vc_candidates,
                                    )
                                    wav_np = vc_out.wav
                                    if "humaneness_vc" not in models_used:
                                        models_used.append("humaneness_vc")
                                else:
                                    wav_np = apply_vocal_expression_effect(
                                        wav_np, int(seg_model.sr), em_label
                                    )

                                seg_total_speed = max(0.5, min(2.0, float(speed) * float(em_speed)))
                                if abs(seg_total_speed - 1.0) >= 1e-3:
                                    wav_np = adjust_speed(wav_np, int(seg_model.sr), seg_total_speed)
                                wav_np = trim_speech_chunk_edges(wav_np, int(seg_model.sr))
                                rendered_pieces.append(("speech", wav_np, em_label, chunk.rstrip()))
            finally:
                # Always restore default conditionals on every touched model so voice identity never leaks
                for touched in touched_entries.values():
                    try:
                        touched.model.conds = self._clone_conds_to_device(
                            touched.default_conds,
                            getattr(touched.model, "device", self.resolved_device),
                        )
                    except Exception:
                        pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Level speech chunks smoothly against each other (skipping whisper chunks so they stay intimate)
        # and match paralinguistic event loudness to surrounding speech RMS.
        from app.core.audio import _active_speech_rms

        normal_speech_rms_vals = [
            _active_speech_rms(w)
            for kind, w, lbl, _ in rendered_pieces
            if kind == "speech" and len(w) > 0 and not (lbl and "whisper" in lbl.lower())
        ]
        normal_speech_rms_vals = [v for v in normal_speech_rms_vals if v > 1e-4]
        target_speech_rms = float(np.median(normal_speech_rms_vals)) if normal_speech_rms_vals else 0.0
        all_wavs: List[np.ndarray] = []
        pause_ms_list: List[int] = []
        base_sentence_pause = min(self.settings.chunk_pause_ms, 160)
        for idx, (kind, w, lbl, tail_txt) in enumerate(rendered_pieces):
            if target_speech_rms > 1e-4 and len(w) > 0:
                if kind == "event":
                    all_wavs.append(match_rms_loudness(w, target_speech_rms * 0.85))
                elif kind == "speech" and not (lbl and "whisper" in lbl.lower()):
                    all_wavs.append(
                        match_rms_loudness(w, target_speech_rms, max_gain=1.65, min_gain=0.60)
                    )
                else:
                    all_wavs.append(w)
            else:
                all_wavs.append(w)

            if idx < len(rendered_pieces) - 1:
                next_kind = rendered_pieces[idx + 1][0]
                if kind == "event" or next_kind == "event":
                    pause_ms_list.append(50)
                elif tail_txt and tail_txt[-1] in ",;:—–":
                    pause_ms_list.append(min(base_sentence_pause, 85))
                else:
                    pause_ms_list.append(base_sentence_pause)

        stitched = stitch_audio_chunks(
            all_wavs,
            sample_rate=primary_sr,
            pause_ms=base_sentence_pause,
            pause_ms_list=pause_ms_list,
        )

        # Apply studio warm broadcast mastering (100% server-side; smooths harshness & stabilizes volume)
        all_speech_whisper = bool(rendered_pieces) and all(
            (kind != "speech") or bool(lbl and "whisper" in lbl.lower())
            for kind, _, lbl, _ in rendered_pieces
        )
        if self.settings.audio_mastering:
            stitched = master_voice_audio(
                stitched,
                primary_sr,
                enabled=True,
                target_active_db=self.settings.audio_mastering_target_db,
                is_whisper=all_speech_whisper,
            )
        emotion_summary = ",".join(used_emotions) if used_emotions else None
        return (
            stitched,
            primary_sr,
            max(1, total_chunks),
            last_exag,
            last_cfg,
            emotion_summary,
            models_used or [model_key],
            use_norm,
        )

    async def synthesize(
        self,
        *,
        text: str,
        model: Optional[str] = "auto",
        voice: Optional[str] = None,
        language: str = "id",
        exaggeration: Optional[float] = None,
        cfg_weight: Optional[float] = None,
        emotion: Optional[str] = None,
        intensity: Optional[str] = None,
        speed: float = 1.0,
        gen_kwargs: Optional[Dict[str, Any]] = None,
        normalize_text: Optional[bool] = None,
        pronounce_foreign: Optional[bool] = None,
        code_switch: Optional[bool] = None,
        expressive_vc: Optional[bool] = None,
        vc_candidates: Optional[int] = None,
    ) -> SynthesisResult:
        t0 = time.perf_counter()
        model_key, voice_profile, speaker_label, language_used = self.resolve_route(
            model_alias=model,
            voice_or_speaker=voice,
            language=language,
        )
        # If user passed a voice_id starting with voice_ that doesn't exist, raise 404 via KeyError
        if voice and voice.strip().startswith("voice_") and voice_profile is None:
            raise KeyError(f"Voice profile '{voice}' not found.")

        def _work() -> SynthesisResult:
            entry = self._get_entry(model_key)
            (
                wav,
                sr,
                chunks_count,
                used_exag,
                used_cfg,
                used_emotion,
                models_used,
                was_normalized,
            ) = self._synthesize_segments_sync(
                entry=entry,
                model_key=model_key,
                language_used=language_used,
                text=text,
                voice_profile=voice_profile,
                oneshot_ref_path=None,
                explicit_exaggeration=exaggeration,
                explicit_cfg_weight=cfg_weight,
                emotion=emotion,
                intensity=intensity,
                speed=speed,
                gen_kwargs=gen_kwargs,
                normalize_text=normalize_text,
                pronounce_foreign=pronounce_foreign,
                code_switch=code_switch,
                expressive_vc=expressive_vc,
                vc_candidates=vc_candidates,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SynthesisResult(
                wav=wav,
                sample_rate=sr,
                model_key=model_key,
                model_id=self.model_ids[model_key],
                speaker_or_voice=speaker_label,
                language_used=language_used,
                chunks_count=chunks_count,
                elapsed_ms=elapsed_ms,
                exaggeration=used_exag,
                cfg_weight=used_cfg,
                emotion=used_emotion,
                models_used=models_used,
                text_normalized=was_normalized,
            )

        return await self._run_with_queue(_work)

    async def synthesize_voice_clone_oneshot(
        self,
        *,
        text: str,
        ref_wav: np.ndarray,
        ref_sr: int,
        model: Optional[str] = "auto",
        language: str = "id",
        exaggeration: Optional[float] = None,
        cfg_weight: Optional[float] = None,
        emotion: Optional[str] = None,
        intensity: Optional[str] = None,
        speed: float = 1.0,
        gen_kwargs: Optional[Dict[str, Any]] = None,
        normalize_text: Optional[bool] = None,
        pronounce_foreign: Optional[bool] = None,
        code_switch: Optional[bool] = None,
        expressive_vc: Optional[bool] = None,
        vc_candidates: Optional[int] = None,
    ) -> SynthesisResult:
        t0 = time.perf_counter()
        model_key, _, _, language_used = self.resolve_route(
            model_alias=model,
            voice_or_speaker=None,
            language=language,
        )

        def _work() -> SynthesisResult:
            entry = self._get_entry(model_key)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
                sf.write(tmp_wav.name, ref_wav, ref_sr, format="WAV", subtype="PCM_16")
                (
                    wav,
                    sr,
                    chunks_count,
                    used_exag,
                    used_cfg,
                    used_emotion,
                    models_used,
                    was_normalized,
                ) = self._synthesize_segments_sync(
                    entry=entry,
                    model_key=model_key,
                    language_used=language_used,
                    text=text,
                    voice_profile=None,
                    oneshot_ref_path=tmp_wav.name,
                    explicit_exaggeration=exaggeration,
                    explicit_cfg_weight=cfg_weight,
                    emotion=emotion,
                    intensity=intensity,
                    speed=speed,
                    gen_kwargs=gen_kwargs,
                    normalize_text=normalize_text,
                    pronounce_foreign=pronounce_foreign,
                    code_switch=code_switch,
                    expressive_vc=expressive_vc,
                    vc_candidates=vc_candidates,
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SynthesisResult(
                wav=wav,
                sample_rate=sr,
                model_key=model_key,
                model_id=self.model_ids[model_key],
                speaker_or_voice="oneshot_clone",
                language_used=language_used,
                chunks_count=chunks_count,
                elapsed_ms=elapsed_ms,
                exaggeration=used_exag,
                cfg_weight=used_cfg,
                emotion=used_emotion,
                models_used=models_used,
                text_normalized=was_normalized,
            )

        return await self._run_with_queue(_work)

    async def convert_voice(
        self,
        *,
        source_wav: np.ndarray,
        source_sr: int,
        target_voice_id: Optional[str] = None,
        target_wav: Optional[np.ndarray] = None,
        target_sr: Optional[int] = None,
        emotion: Optional[str] = None,
        intensity: Optional[str] = None,
        candidates: int = 1,
        flow_steps: int = 10,
        seed: int = 20261011,
    ) -> VoiceConvertResult:
        """Direct expressive speech-to-speech voice conversion via LAION Humaneness-VC."""
        t0 = time.perf_counter()
        target_profile: Optional[VoiceProfile] = None
        if target_voice_id:
            target_profile = self.voice_store.get(target_voice_id)
            if target_profile is None:
                raise KeyError(f"Target voice profile '{target_voice_id}' not found.")
        elif target_wav is None or target_sr is None:
            raise ValueError("Provide either 'target_voice_id' or 'target_wav'/'target_sr'.")

        em_label: Optional[str] = None
        if emotion:
            _, _, _, _, em_label = resolve_emotion_params(emotion, intensity)

        def _work() -> VoiceConvertResult:
            with self._infer_lock:
                hvc = self._get_humaneness_vc()
                if target_profile is not None:
                    data, sr = sf.read(target_profile.audio_path, dtype="float32", always_2d=False)
                    tgt_arr = np.asarray(data, dtype=np.float32)
                    if tgt_arr.ndim > 1:
                        tgt_arr = np.mean(tgt_arr, axis=1, dtype=np.float32)
                    tgt_sr = int(sr)
                    cache_key: Optional[str] = f"voice:{target_profile.voice_id}"
                    target_label = target_profile.voice_id
                else:
                    assert target_wav is not None and target_sr is not None
                    tgt_arr = np.asarray(target_wav, dtype=np.float32)
                    tgt_sr = int(target_sr)
                    cache_key = None
                    target_label = "oneshot_target"

                res = hvc.convert(
                    source_wav=source_wav,
                    source_sr=int(source_sr),
                    target_wav=tgt_arr,
                    target_sr=tgt_sr,
                    target_cache_key=cache_key,
                    emotion_label=em_label,
                    flow_steps=max(1, min(50, int(flow_steps))),
                    candidates=max(1, min(16, int(candidates))),
                    seed=int(seed),
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            out_wav = res.wav
            if self.settings.audio_mastering:
                out_wav = master_voice_audio(
                    out_wav,
                    res.sample_rate,
                    enabled=True,
                    target_active_db=self.settings.audio_mastering_target_db,
                    is_whisper=bool(em_label and "whisper" in em_label.lower()),
                )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return VoiceConvertResult(
                wav=out_wav,
                sample_rate=res.sample_rate,
                model_id=self.settings.humaneness_vc_model_id,
                target_voice=target_label,
                emotion=em_label,
                candidates=res.candidates,
                winner_index=res.winner_index,
                candidate_scores=res.candidate_scores,
                elapsed_ms=elapsed_ms,
            )

        return await self._run_with_queue(_work)

    def get_catalog(self) -> Dict[str, Any]:
        loaded = set(self.loaded_models)
        return {
            "models": [
                {
                    "id": "chatterbox-indonesian",
                    "key": "indonesian",
                    "huggingface_repo": self.settings.indonesian_model_id,
                    "base_repo": self.settings.base_model_id,
                    "checkpoint": self.settings.indonesian_checkpoint_filename,
                    "languages": ["id", "Indonesian"],
                    "capabilities": ["tts", "indonesian", "voice-cloning", "exaggeration-control", "emotions"],
                    "loaded": "indonesian" in loaded,
                },
                {
                    "id": "chatterbox-english",
                    "key": "english",
                    "huggingface_repo": self.settings.base_model_id,
                    "languages": ["en", "English"],
                    "capabilities": ["tts", "english", "voice-cloning", "exaggeration-control", "emotions"],
                    "loaded": "english" in loaded,
                },
                {
                    "id": "chatterbox-multilingual",
                    "key": "multilingual",
                    "huggingface_repo": self.settings.multilingual_model_id,
                    "languages": sorted(set(MULTILINGUAL_LANGUAGE_MAP.values())),
                    "capabilities": ["tts", "multilingual-23", "voice-cloning", "exaggeration-control", "emotions"],
                    "loaded": "multilingual" in loaded,
                },
                {
                    "id": "chatterbox-turbo",
                    "key": "turbo",
                    "huggingface_repo": self.settings.turbo_model_id,
                    "languages": ["en", "paralinguistic"],
                    "capabilities": [
                        "paralinguistic-events",
                        "laugh",
                        "chuckle",
                        "sigh",
                        "gasp",
                        "sniff",
                        "cough",
                        "groan",
                        "shush",
                        "clear-throat",
                    ],
                    "loaded": "turbo" in loaded,
                },
                {
                    "id": "laion-humaneness-vc",
                    "key": "humaneness_vc",
                    "huggingface_repo": self.settings.humaneness_vc_model_id,
                    "languages": ["any", "id", "en", "multilingual"],
                    "capabilities": [
                        "voice-conversion",
                        "expressive-emotion-refinement",
                        "99-score-emotion-steering",
                        "best-of-n-reward-ranking",
                    ],
                    "loaded": "humaneness_vc" in loaded,
                },
            ]
        }
