"""TTS synthesis endpoints: Unified, Indonesian, Voice Cloning, and OpenAI-compatible."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import Response

from app.api.deps import get_app_settings, get_model_manager, require_api_key
from app.config import Settings
from app.core.audio import (
    AudioProcessingError,
    decode_base64_audio,
    encode_audio,
    fetch_url_audio,
    load_and_normalize_reference_audio,
)
from app.core.emotions import list_emotions
from app.core.paralinguistics import list_paralinguistic_events
from app.core.model_manager import (
    InferenceTimeoutError,
    ModelManager,
    QueueFullError,
    SynthesisResult,
    VoiceConvertResult,
)
from app.schemas import (
    AudioFormat,
    NormalizeTextRequest,
    OpenAISpeechRequest,
    SynthesizeRequest,
    VoiceCloneJSONRequest,
    VoiceConvertJSONRequest,
)

router = APIRouter(tags=["Text-to-Speech"], dependencies=[Depends(require_api_key)])


def _validate_text_length(text: str, settings: Settings) -> None:
    if len(text) > settings.max_text_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Text exceeds maximum allowed length of {settings.max_text_length} characters.",
        )


def _build_audio_response(
    request: Request,
    result: SynthesisResult,
    fmt: str,
) -> Response:
    audio_bytes, mime = encode_audio(result.wav, result.sample_rate, fmt=fmt)
    headers = {
        "Content-Disposition": f'inline; filename="speech.{fmt}"',
        "X-TTS-Model": result.model_key,
        "X-TTS-Model-Repo": result.model_id,
        "X-TTS-Voice": result.speaker_or_voice,
        "X-TTS-Language": result.language_used,
        "X-TTS-Sample-Rate": str(result.sample_rate),
        "X-TTS-Chunks": str(result.chunks_count),
        "X-TTS-Latency-Ms": str(result.elapsed_ms),
        "X-TTS-Exaggeration": str(result.exaggeration),
        "X-TTS-CFG-Weight": str(result.cfg_weight),
        "X-TTS-Normalized": "true" if result.text_normalized else "false",
        "X-TTS-Models-Used": ",".join(result.models_used or [result.model_key]),
    }
    if result.emotion:
        headers["X-TTS-Emotion"] = result.emotion
    remaining = getattr(request.state, "rate_limit_remaining", None)
    if remaining is not None:
        headers["X-RateLimit-Remaining"] = str(remaining)
    return Response(content=audio_bytes, media_type=mime, headers=headers)


def _build_vc_response(
    request: Request,
    result: VoiceConvertResult,
    fmt: str,
) -> Response:
    audio_bytes, mime = encode_audio(result.wav, result.sample_rate, fmt=fmt)
    headers = {
        "Content-Disposition": f'inline; filename="converted.{fmt}"',
        "X-TTS-Model": "humaneness_vc",
        "X-TTS-Model-Repo": result.model_id,
        "X-TTS-Voice": result.target_voice,
        "X-TTS-Sample-Rate": str(result.sample_rate),
        "X-TTS-Latency-Ms": str(result.elapsed_ms),
        "X-TTS-Models-Used": "humaneness_vc",
        "X-VC-Candidates": str(result.candidates),
        "X-VC-Winner-Index": str(result.winner_index),
    }
    if result.emotion:
        headers["X-TTS-Emotion"] = result.emotion
    if result.candidate_scores and 0 <= result.winner_index < len(result.candidate_scores):
        win = result.candidate_scores[result.winner_index]
        if "selection_reward" in win:
            headers["X-VC-Reward"] = str(win["selection_reward"])
        if "target_camp_cosine" in win:
            headers["X-VC-Speaker-Cosine"] = str(win["target_camp_cosine"])
    remaining = getattr(request.state, "rate_limit_remaining", None)
    if remaining is not None:
        headers["X-RateLimit-Remaining"] = str(remaining)
    return Response(content=audio_bytes, media_type=mime, headers=headers)


def _map_inference_error(exc: Exception) -> HTTPException:
    if isinstance(exc, AudioProcessingError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, QueueFullError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
            headers={"Retry-After": "5"},
        )
    if isinstance(exc, InferenceTimeoutError):
        return HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc))
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"TTS synthesis failed: {exc}",
    )


@router.get("/v1/emotions", summary="List supported emotion presets & native paralinguistic sound events")
async def list_supported_emotions() -> dict:
    items = list_emotions()
    events = list_paralinguistic_events()
    return {
        "emotions": items,
        "total": len(items),
        "paralinguistic_events": events,
        "paralinguistic_total": len(events),
        "intensities": ["low", "medium", "high"],
        "inline_tag_syntax": (
            "[emotion], [emotion:intensity], [/] to reset; "
            "sound events: [tawa]/[laugh], [terkekeh]/[chuckle], [hela_napas]/[sigh], "
            "[terkesiap]/[gasp], [isak]/[sniff], [batuk]/[cough], [mengerang]/[groan], [ssst]/[shush], [berdehem]"
        ),
        "native_controls": {
            "exaggeration": "0.0 - 2.0 (default 0.5; higher = more expressive/dramatic)",
            "cfg_weight": "0.0 - 1.0 (default 0.5; lower = faster/more dynamic pacing)",
        },
        "usage": (
            "Pass `exaggeration`/`cfg_weight` directly, OR use `emotion` (and optional `intensity`), "
            "OR embed inline `[emotion]` and sound-event tags in `text` "
            "(e.g. 'Lucu banget [tawa] masa sih! [berteriak] Awas! [isak] Aku sedih.')."
        ),
    }


@router.post(
    "/v1/text/normalize",
    summary="Preview automatic number/currency normalization, loanword phoneticization, and code-switching",
)
async def preview_text_normalization(
    payload: NormalizeTextRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> dict:
    _validate_text_length(payload.text, settings)
    return manager.preview_normalization(
        payload.text,
        language=payload.language,
        normalize_text=payload.normalize_text,
        pronounce_foreign=payload.pronounce_foreign,
        code_switch=payload.code_switch,
    )


@router.post("/v1/tts/synthesize", summary="Unified smart-routed Chatterbox TTS synthesis")
async def synthesize_unified(
    request: Request,
    payload: SynthesizeRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.text, settings)
    try:
        result = await manager.synthesize(
            text=payload.text,
            model=payload.model or "auto",
            voice=payload.resolved_voice,
            language=payload.language,
            exaggeration=payload.exaggeration,
            cfg_weight=payload.cfg_weight,
            emotion=payload.emotion,
            intensity=payload.intensity,
            speed=payload.speed,
            gen_kwargs=payload.generation.to_kwargs() if payload.generation else None,
            normalize_text=payload.normalize_text,
            pronounce_foreign=payload.pronounce_foreign,
            code_switch=payload.code_switch,
            expressive_vc=payload.expressive_vc,
            vc_candidates=payload.vc_candidates,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post("/v1/tts/indonesian", summary="Dedicated Bahasa Indonesia Chatterbox-TTS synthesis")
async def synthesize_indonesian(
    request: Request,
    payload: SynthesizeRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.text, settings)
    try:
        result = await manager.synthesize(
            text=payload.text,
            model="indonesian",
            voice=payload.resolved_voice,
            language="id",
            exaggeration=payload.exaggeration,
            cfg_weight=payload.cfg_weight,
            emotion=payload.emotion,
            intensity=payload.intensity,
            speed=payload.speed,
            gen_kwargs=payload.generation.to_kwargs() if payload.generation else None,
            normalize_text=payload.normalize_text,
            pronounce_foreign=payload.pronounce_foreign,
            code_switch=payload.code_switch,
            expressive_vc=payload.expressive_vc,
            vc_candidates=payload.vc_candidates,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/tts/custom-voice",
    summary="Compatibility alias for /v1/tts/synthesize (drop-in parity with qwen3-tts-mcp)",
)
async def synthesize_custom_voice_alias(
    request: Request,
    payload: SynthesizeRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    return await synthesize_unified(request, payload, settings, manager)


@router.post(
    "/v1/tts/voice-clone",
    summary="Zero-shot or profile-based voice cloning (Indonesian, English, or 23 Multilingual languages)",
)
async def synthesize_voice_clone_json(
    request: Request,
    payload: VoiceCloneJSONRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.text, settings)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    gen_kwargs = payload.generation.to_kwargs() if payload.generation else None

    try:
        if payload.voice_id:
            result = await manager.synthesize(
                text=payload.text,
                model=payload.model or "auto",
                voice=payload.voice_id,
                language=payload.language,
                exaggeration=payload.exaggeration,
                cfg_weight=payload.cfg_weight,
                emotion=payload.emotion,
                intensity=payload.intensity,
                speed=payload.speed,
                gen_kwargs=gen_kwargs,
                normalize_text=payload.normalize_text,
                pronounce_foreign=payload.pronounce_foreign,
                code_switch=payload.code_switch,
                expressive_vc=payload.expressive_vc,
                vc_candidates=payload.vc_candidates,
            )
            return _build_audio_response(request, result, payload.response_format)

        if payload.ref_audio_base64:
            raw_bytes = decode_base64_audio(payload.ref_audio_base64, max_bytes=max_bytes)
        else:
            assert payload.ref_audio_url is not None
            raw_bytes = await fetch_url_audio(payload.ref_audio_url, max_bytes=max_bytes)

        ref_wav, ref_sr, _ = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
        result = await manager.synthesize_voice_clone_oneshot(
            text=payload.text,
            ref_wav=ref_wav,
            ref_sr=ref_sr,
            model=payload.model or "auto",
            language=payload.language,
            exaggeration=payload.exaggeration,
            cfg_weight=payload.cfg_weight,
            emotion=payload.emotion,
            intensity=payload.intensity,
            speed=payload.speed,
            gen_kwargs=gen_kwargs,
            normalize_text=payload.normalize_text,
            pronounce_foreign=payload.pronounce_foreign,
            code_switch=payload.code_switch,
            expressive_vc=payload.expressive_vc,
            vc_candidates=payload.vc_candidates,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/tts/voice-clone/upload",
    summary="One-shot zero-shot voice cloning via multipart audio file upload (no transcript required)",
)
async def synthesize_voice_clone_upload(
    request: Request,
    text: str = Form(..., min_length=1, description="Target text to synthesize."),
    ref_audio: UploadFile = File(
        ..., description="Reference audio clip (WAV/MP3/OGG/FLAC/M4A; 5-15s clean speech recommended)."
    ),
    model: str = Form(default="auto"),
    language: str = Form(default="id"),
    exaggeration: Optional[float] = Form(default=None, ge=0.0, le=2.0),
    cfg_weight: Optional[float] = Form(default=None, ge=0.0, le=1.0),
    emotion: Optional[str] = Form(default=None),
    intensity: Optional[str] = Form(default=None),
    response_format: AudioFormat = Form(default="wav"),
    speed: float = Form(default=1.0, ge=0.5, le=2.0),
    normalize_text: Optional[bool] = Form(default=None),
    pronounce_foreign: Optional[bool] = Form(default=None),
    code_switch: Optional[bool] = Form(default=None),
    expressive_vc: Optional[bool] = Form(default=None),
    vc_candidates: Optional[int] = Form(default=None, ge=1, le=16),
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(text, settings)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await ref_audio.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded audio exceeds maximum limit of {settings.max_upload_mb} MB.",
        )

    try:
        ref_wav, ref_sr, _ = load_and_normalize_reference_audio(
            raw_bytes,
            min_seconds=settings.min_ref_audio_seconds,
            max_seconds=settings.max_ref_audio_seconds,
        )
        result = await manager.synthesize_voice_clone_oneshot(
            text=text,
            ref_wav=ref_wav,
            ref_sr=ref_sr,
            model=model,
            language=language,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            emotion=emotion,
            intensity=intensity,
            speed=speed,
            normalize_text=normalize_text,
            pronounce_foreign=pronounce_foreign,
            code_switch=code_switch,
            expressive_vc=expressive_vc,
            vc_candidates=vc_candidates,
        )
        return _build_audio_response(request, result, response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/audio/speech",
    summary="OpenAI-compatible Speech Synthesis endpoint (drop-in for OpenAI SDK)",
)
async def openai_audio_speech(
    request: Request,
    payload: OpenAISpeechRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    _validate_text_length(payload.input, settings)
    try:
        result = await manager.synthesize(
            text=payload.input,
            model=payload.model,
            voice=payload.voice,
            language=payload.language or "id",
            exaggeration=payload.exaggeration,
            cfg_weight=payload.cfg_weight,
            emotion=payload.emotion,
            intensity=payload.intensity,
            speed=payload.speed,
            normalize_text=payload.normalize_text,
            pronounce_foreign=payload.pronounce_foreign,
            code_switch=payload.code_switch,
            expressive_vc=payload.expressive_vc,
            vc_candidates=payload.vc_candidates,
        )
        return _build_audio_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/vc/convert",
    tags=["Voice Conversion"],
    summary="Expressive speech-to-speech voice conversion via LAION Humaneness Voice Converter (JSON)",
)
async def convert_voice_json(
    request: Request,
    payload: VoiceConvertJSONRequest,
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        if payload.source_audio_base64:
            src_bytes = decode_base64_audio(payload.source_audio_base64, max_bytes=max_bytes)
        else:
            assert payload.source_audio_url is not None
            src_bytes = await fetch_url_audio(payload.source_audio_url, max_bytes=max_bytes)

        src_wav, src_sr, _ = load_and_normalize_reference_audio(
            src_bytes,
            min_seconds=0.3,
            max_seconds=max(settings.max_ref_audio_seconds, 120.0),
        )

        target_wav = None
        target_sr = None
        if not payload.target_voice_id:
            if payload.target_audio_base64:
                tgt_bytes = decode_base64_audio(payload.target_audio_base64, max_bytes=max_bytes)
            else:
                assert payload.target_audio_url is not None
                tgt_bytes = await fetch_url_audio(payload.target_audio_url, max_bytes=max_bytes)
            target_wav, target_sr, _ = load_and_normalize_reference_audio(
                tgt_bytes,
                min_seconds=settings.min_ref_audio_seconds,
                max_seconds=settings.max_ref_audio_seconds,
            )

        result = await manager.convert_voice(
            source_wav=src_wav,
            source_sr=src_sr,
            target_voice_id=payload.target_voice_id,
            target_wav=target_wav,
            target_sr=target_sr,
            emotion=payload.emotion,
            intensity=payload.intensity,
            candidates=payload.candidates,
            flow_steps=payload.flow_steps,
            seed=payload.seed,
        )
        return _build_vc_response(request, result, payload.response_format)
    except Exception as exc:
        raise _map_inference_error(exc) from exc


@router.post(
    "/v1/vc/convert/upload",
    tags=["Voice Conversion"],
    summary="Expressive speech-to-speech voice conversion via multipart file upload (LAION Humaneness-VC)",
)
async def convert_voice_upload(
    request: Request,
    source_audio: UploadFile = File(
        ..., description="Source expressive audio clip (speech, laugh, cry, whisper, shout, etc.)."
    ),
    target_voice_id: Optional[str] = Form(
        default=None, description="Registered voice_id or name (e.g. 'bram', 'cahaya')."
    ),
    target_audio: Optional[UploadFile] = File(
        default=None, description="Optional one-shot target speaker reference audio."
    ),
    emotion: Optional[str] = Form(
        default=None, description="Optional emotion steering preset (omit to preserve source emotion)."
    ),
    intensity: Optional[str] = Form(default=None),
    candidates: int = Form(default=1, ge=1, le=16),
    flow_steps: int = Form(default=10, ge=1, le=50),
    seed: int = Form(default=20261011),
    response_format: AudioFormat = Form(default="wav"),
    settings: Settings = Depends(get_app_settings),
    manager: ModelManager = Depends(get_model_manager),
) -> Response:
    if bool(target_voice_id) == (target_audio is not None):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide exactly one of 'target_voice_id' or 'target_audio'.",
        )
    max_bytes = settings.max_upload_mb * 1024 * 1024
    src_bytes = await source_audio.read(max_bytes + 1)
    if len(src_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Source audio exceeds maximum limit of {settings.max_upload_mb} MB.",
        )

    target_wav = None
    target_sr = None
    try:
        src_wav, src_sr, _ = load_and_normalize_reference_audio(
            src_bytes,
            min_seconds=0.3,
            max_seconds=max(settings.max_ref_audio_seconds, 120.0),
        )
        if target_audio is not None:
            tgt_bytes = await target_audio.read(max_bytes + 1)
            if len(tgt_bytes) > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Target audio exceeds maximum limit of {settings.max_upload_mb} MB.",
                )
            target_wav, target_sr, _ = load_and_normalize_reference_audio(
                tgt_bytes,
                min_seconds=settings.min_ref_audio_seconds,
                max_seconds=settings.max_ref_audio_seconds,
            )

        result = await manager.convert_voice(
            source_wav=src_wav,
            source_sr=src_sr,
            target_voice_id=target_voice_id,
            target_wav=target_wav,
            target_sr=target_sr,
            emotion=emotion,
            intensity=intensity,
            candidates=candidates,
            flow_steps=flow_steps,
            seed=seed,
        )
        return _build_vc_response(request, result, response_format)
    except HTTPException:
        raise
    except Exception as exc:
        raise _map_inference_error(exc) from exc
