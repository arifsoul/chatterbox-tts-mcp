"""Health, readiness, model catalog, and speaker listing routes."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from app import __version__
from app.api.deps import (
    get_app_settings,
    get_model_manager,
    get_voice_store,
    require_api_key,
)
from app.config import Settings
from app.core.model_manager import (
    BUILTIN_SPEAKERS,
    MULTILINGUAL_LANGUAGE_MAP,
    OPENAI_VOICE_MAP,
    ModelManager,
)
from app.core.voice_store import VoiceStore
from app.schemas import HealthResponse

router = APIRouter(tags=["System & Discovery"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
    voice_store: VoiceStore = Depends(get_voice_store),
) -> HealthResponse:
    hw = manager.get_hardware_status()
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=__version__,
        backend=hw["backend"],
        device=hw["device"],
        cuda_available=hw["cuda_available"],
        gpu_name=hw["gpu_name"],
        vram_allocated_mb=hw["vram_allocated_mb"],
        vram_total_mb=hw["vram_total_mb"],
        models_dir=hw["models_dir"],
        loaded_models=manager.loaded_models,
        registered_voices=len(voice_store.list_all()),
        active_inferences=manager.active_inferences,
        queued_inferences=manager.queued_inferences,
    )


@router.get("/ready")
async def readiness_check(
    manager: ModelManager = Depends(get_model_manager),
) -> Dict[str, Any]:
    return {
        "ready": True,
        "loaded_models": manager.loaded_models,
        "hardware": manager.get_hardware_status(),
    }


@router.get("/v1/models", dependencies=[Depends(require_api_key)])
async def list_models(
    manager: ModelManager = Depends(get_model_manager),
) -> Dict[str, Any]:
    catalog = manager.get_catalog()
    return {
        "object": "list",
        "data": [
            {
                "id": m["id"],
                "object": "model",
                "owned_by": "chatterbox-tts-runtime",
                "huggingface_repo": m["huggingface_repo"],
                "capabilities": m["capabilities"],
                "loaded": m["loaded"],
            }
            for m in catalog["models"]
        ],
        **catalog,
    }


@router.get("/v1/speakers", dependencies=[Depends(require_api_key)])
async def list_speakers(
    voice_store: VoiceStore = Depends(get_voice_store),
) -> Dict[str, Any]:
    return {
        "builtin": BUILTIN_SPEAKERS,
        "multilingual_languages": sorted(set(MULTILINGUAL_LANGUAGE_MAP.values())),
        "openai_aliases": {
            k: {"model": v[0], "speaker": v[1]} for k, v in OPENAI_VOICE_MAP.items()
        },
        "cloned_voices": [v.to_public_dict() for v in voice_store.list_all()],
    }
