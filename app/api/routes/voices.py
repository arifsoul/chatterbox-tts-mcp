"""Persistent cloned voice profile CRUD endpoints for Chatterbox-TTS."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from app.api.deps import get_app_settings, get_voice_store, require_api_key
from app.config import Settings
from app.core.audio import (
    AudioProcessingError,
    decode_base64_audio,
    fetch_url_audio,
    load_and_normalize_reference_audio,
)
from app.core.voice_analyzer import describe_voice_acoustics
from app.core.voice_store import VoiceStore
from app.schemas import (
    CreateVoiceJSONRequest,
    UpdateVoiceRequest,
    VoiceListResponse,
    VoiceProfileResponse,
)

router = APIRouter(
    prefix="/v1/voices",
    tags=["Voice Cloning Profiles"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "",
    response_model=VoiceProfileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a reusable cloned voice profile via multipart audio upload (no transcript needed!)",
)
async def create_voice_upload(
    name: str = Form(..., min_length=1, max_length=100),
    ref_audio: UploadFile = File(
        ..., description="Reference voice audio (WAV/MP3/OGG/FLAC/M4A; 5-15s clean speech recommended)."
    ),
    language: str = Form(default="id"),
    description: Optional[str] = Form(default=None),
    default_exaggeration: float = Form(default=0.5, ge=0.0, le=2.0),
    default_cfg_weight: float = Form(default=0.5, ge=0.0, le=1.0),
    auto_describe: bool = Form(default=True),
    settings: Settings = Depends(get_app_settings),
    voice_store: VoiceStore = Depends(get_voice_store),
) -> VoiceProfileResponse:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await ref_audio.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded audio exceeds maximum limit of {settings.max_upload_mb} MB.",
        )

    try:
        wav, sr, duration = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
    except AudioProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    resolved_description = description.strip() if (description and description.strip()) else None
    if resolved_description is None and auto_describe:
        resolved_description = describe_voice_acoustics(wav, sr)

    profile = voice_store.create(
        name=name,
        wav=wav,
        sample_rate=sr,
        duration_seconds=duration,
        language=language,
        description=resolved_description,
        default_exaggeration=default_exaggeration,
        default_cfg_weight=default_cfg_weight,
    )
    return VoiceProfileResponse(**profile.to_public_dict())


@router.post(
    "/json",
    response_model=VoiceProfileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a reusable cloned voice profile via base64 or public URL",
)
async def create_voice_json(
    payload: CreateVoiceJSONRequest,
    settings: Settings = Depends(get_app_settings),
    voice_store: VoiceStore = Depends(get_voice_store),
) -> VoiceProfileResponse:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        if payload.ref_audio_base64:
            raw_bytes = decode_base64_audio(payload.ref_audio_base64, max_bytes=max_bytes)
        else:
            assert payload.ref_audio_url is not None
            raw_bytes = await fetch_url_audio(payload.ref_audio_url, max_bytes=max_bytes)

        wav, sr, duration = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
    except AudioProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    resolved_description = (
        payload.description.strip()
        if (payload.description and payload.description.strip())
        else None
    )
    if resolved_description is None and payload.auto_describe:
        resolved_description = describe_voice_acoustics(wav, sr)

    profile = voice_store.create(
        name=payload.name,
        wav=wav,
        sample_rate=sr,
        duration_seconds=duration,
        language=payload.language,
        description=resolved_description,
        default_exaggeration=payload.default_exaggeration,
        default_cfg_weight=payload.default_cfg_weight,
    )
    return VoiceProfileResponse(**profile.to_public_dict())


@router.get(
    "",
    response_model=VoiceListResponse,
    summary="List or search registered voice profiles by character description (ID/EN)",
)
async def list_voices(
    query: Optional[str] = Query(
        default=None,
        description="Optional bilingual ID/EN voice character query (e.g. 'hangat tenang', 'deep calm', 'storyteller', 'ceria muda').",
    ),
    language: Optional[str] = Query(
        default=None,
        description="Optional language filter (e.g. 'id', 'Indonesian', 'en').",
    ),
    voice_store: VoiceStore = Depends(get_voice_store),
) -> VoiceListResponse:
    if query and query.strip():
        matches = voice_store.search(query=query, language=language)
        items = [
            VoiceProfileResponse(
                **p.to_public_dict(),
                match_score=score,
                matched_traits=matched,
            )
            for p, score, matched in matches
        ]
        return VoiceListResponse(voices=items, total=len(items), query=query.strip())

    if language and language.strip():
        matches = voice_store.search(query=None, language=language)
        items = [VoiceProfileResponse(**p.to_public_dict()) for p, _, _ in matches]
        return VoiceListResponse(voices=items, total=len(items))

    items = [VoiceProfileResponse(**p.to_public_dict()) for p in voice_store.list_all()]
    return VoiceListResponse(voices=items, total=len(items))


@router.post("/reload", response_model=VoiceListResponse, summary="Reload voice profiles from Drive disk")
async def reload_voices(
    voice_store: VoiceStore = Depends(get_voice_store),
) -> VoiceListResponse:
    voice_store.reload()
    items = [VoiceProfileResponse(**p.to_public_dict()) for p in voice_store.list_all()]
    return VoiceListResponse(voices=items, total=len(items))


@router.get("/{voice_id}", response_model=VoiceProfileResponse, summary="Get voice profile details")
async def get_voice(
    voice_id: str,
    voice_store: VoiceStore = Depends(get_voice_store),
) -> VoiceProfileResponse:
    profile = voice_store.get(voice_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice profile '{voice_id}' not found.",
        )
    return VoiceProfileResponse(**profile.to_public_dict())


@router.patch(
    "/{voice_id}",
    response_model=VoiceProfileResponse,
    summary="Update a voice profile's name, character description, or default settings",
)
async def update_voice(
    voice_id: str,
    payload: UpdateVoiceRequest,
    voice_store: VoiceStore = Depends(get_voice_store),
) -> VoiceProfileResponse:
    profile = voice_store.update(
        voice_id,
        name=payload.name,
        description=payload.description,
        language=payload.language,
        default_exaggeration=payload.default_exaggeration,
        default_cfg_weight=payload.default_cfg_weight,
    )
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice profile '{voice_id}' not found.",
        )
    return VoiceProfileResponse(**profile.to_public_dict())


@router.delete("/{voice_id}", summary="Delete a registered voice profile")
async def delete_voice(
    voice_id: str,
    voice_store: VoiceStore = Depends(get_voice_store),
) -> dict:
    deleted = voice_store.delete(voice_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Voice profile '{voice_id}' not found.",
        )
    return {"deleted": True, "voice_id": voice_id}
