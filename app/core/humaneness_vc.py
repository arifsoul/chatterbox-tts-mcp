"""LAION Humaneness Voice Converter (from LAION-AI/chatterbox-voice-conversion).

Integrates `laion/Humaneness-Voice-Converter` (40k-RL score-conditioned S3Gen flow
decoder + frozen Humaneness Ears Medium 99-attribute predictor) for:
1. Direct expressive zero-shot speech-to-speech voice conversion (preserving source
   emotion, laughter, crying, prosody, and humaneness while adopting target speaker timbre).
2. Emotion-steered expressive refinement of TTS speech segments using LAION's 99
   continuous emotion & VoiceNet style scores (e.g. Anger, Sadness, Fear, Amusement,
   Elation, Distress, S_WHIS, S_DRAM, S_STRY, S_NEWS, AROU, VOLT, TENS, VULN, WARM).
3. Optional Best-of-N (1/4/8/16) candidate ranking using LAION's calibrated
   Content Enjoyment + Target Speaker Cosine + Top-2 Emotion Match reward.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import torch
from torch import nn

logger = logging.getLogger(__name__)

HUMANENESS_VC_REPO_ID = "laion/Humaneness-Voice-Converter"
HUMANENESS_VC_FILES: Tuple[str, ...] = (
    "model.safetensors",
    "conditioning/score_order.json",
    "conditioning/reward_calibration.json",
    "conditioning/ears-medium/classes.json",
    "conditioning/ears-medium/model.py",
    "conditioning/ears-medium/training_normalization.json",
    "conditioning/ears-medium/medium/config.json",
    "conditioning/ears-medium/medium/model.safetensors",
    "conditioning/ears-medium/medium/preprocessor_config.json",
)

# 14 stable vocal-timbre dimensions anchored to the target speaker voice
TARGET_STATIC_SCORES = frozenset(
    {
        "AGEV", "GEND", "BRGT", "HARM", "ROUG", "SMTH", "WARM",
        "R_CHST", "R_HEAD", "R_MASK", "R_MIXD", "R_NASL", "R_ORAL", "R_THRT",
    }
)

_INTENSITY_FACTOR = {"low": 0.55, "medium": 0.80, "high": 1.0}

# Mapping from app.core.emotions canonical emotion IDs to LAION 99-dim score targets (0..1 scale)
EMOTION_TO_HVC_SCORES: Dict[str, Dict[str, float]] = {
    "neutral": {
        "Contentment": 0.45, "CLRT": 0.78, "genuineness_0_6": 0.90,
    },
    "happy": {
        "Elation": 0.78, "Amusement": 0.65, "Hope_Enthusiasm_Optimism": 0.72,
        "Contentment": 0.65, "VALN": 0.82, "AROU": 0.65, "genuineness_0_6": 0.90,
    },
    "excited": {
        "Elation": 0.88, "Hope_Enthusiasm_Optimism": 0.88, "Astonishment_Surprise": 0.55,
        "AROU": 0.88, "EMPH": 0.82, "VOLT": 0.78, "VALN": 0.85, "genuineness_0_6": 0.90,
    },
    "joyful": {
        "Elation": 0.90, "Pleasure_Ecstasy": 0.75, "Amusement": 0.75,
        "S_PLAY": 0.72, "VALN": 0.88, "AROU": 0.76, "genuineness_0_6": 0.90,
    },
    "laughing": {
        "Amusement": 0.92, "Elation": 0.82, "S_PLAY": 0.78,
        "AROU": 0.78, "VALN": 0.88, "genuineness_0_6": 0.92,
    },
    "amused": {
        "Amusement": 0.82, "Teasing": 0.55, "S_PLAY": 0.65, "VALN": 0.76,
    },
    "proud": {
        "Pride": 0.85, "Triumph": 0.70, "S_AUTH": 0.68, "EMPH": 0.70, "VALN": 0.75,
    },
    "grateful": {
        "Thankfulness_Gratitude": 0.88, "Affection": 0.68, "Relief": 0.58,
        "VALN": 0.78, "genuineness_0_6": 0.92,
    },
    "loving": {
        "Affection": 0.90, "Infatuation": 0.68, "Contentment": 0.65,
        "VULN": 0.55, "VALN": 0.82, "genuineness_0_6": 0.92,
    },
    "hopeful": {
        "Hope_Enthusiasm_Optimism": 0.85, "Interest": 0.70, "VALN": 0.75,
    },
    "relieved": {
        "Relief": 0.88, "Contentment": 0.72, "AROU": 0.35, "TENS": 0.22,
    },
    "surprised": {
        "Astonishment_Surprise": 0.92, "Awe": 0.72, "AROU": 0.82, "RANG": 0.82,
    },
    "sad": {
        "Sadness": 0.86, "Disappointment": 0.68, "Longing": 0.60,
        "VULN": 0.78, "AROU": 0.32, "VALN": 0.22, "genuineness_0_6": 0.92,
    },
    "crying": {
        "Sadness": 0.95, "Distress": 0.90, "Pain": 0.82, "Helplessness": 0.80,
        "VULN": 0.92, "TENS": 0.65, "VALN": 0.14, "genuineness_0_6": 0.94,
    },
    "angry": {
        "Anger": 0.92, "Impatience_and_Irritability": 0.82, "AROU": 0.88,
        "TENS": 0.85, "VOLT": 0.84, "EMPH": 0.86, "S_RANT": 0.72, "VALN": 0.16,
    },
    "annoyed": {
        "Impatience_and_Irritability": 0.85, "Anger": 0.62, "Sourness": 0.55,
        "TENS": 0.68, "VALN": 0.28,
    },
    "frustrated": {
        "Impatience_and_Irritability": 0.85, "Anger": 0.68, "Distress": 0.68,
        "TENS": 0.76, "AROU": 0.72, "VALN": 0.24,
    },
    "disappointed": {
        "Disappointment": 0.88, "Sadness": 0.70, "Bitterness": 0.50,
        "VULN": 0.65, "AROU": 0.35, "VALN": 0.26,
    },
    "scared": {
        "Fear": 0.92, "Distress": 0.85, "Helplessness": 0.68,
        "VULN": 0.85, "TENS": 0.82, "AROU": 0.82, "VALN": 0.18,
    },
    "nervous": {
        "Fear": 0.68, "Doubt": 0.70, "Confusion": 0.55,
        "TENS": 0.72, "VULN": 0.72, "AROU": 0.68,
    },
    "lonely": {
        "Sadness": 0.82, "Longing": 0.82, "Helplessness": 0.68,
        "VULN": 0.80, "AROU": 0.28, "VALN": 0.22,
    },
    "guilty": {
        "Shame": 0.85, "Embarrassment": 0.75, "Sadness": 0.68,
        "VULN": 0.80, "AROU": 0.36, "VALN": 0.26,
    },
    "sarcastic": {
        "Contempt": 0.72, "Teasing": 0.78, "Amusement": 0.55, "S_PLAY": 0.58,
    },
    "calm": {
        "Contentment": 0.75, "Relief": 0.55, "AROU": 0.30, "TENS": 0.22, "genuineness_0_6": 0.88,
    },
    "soothing": {
        "Affection": 0.70, "Contentment": 0.78, "S_ASMR": 0.55, "AROU": 0.25, "TENS": 0.18,
    },
    "whisper": {
        "S_WHIS": 0.95, "S_ASMR": 0.78, "VOLT": 0.18, "AROU": 0.28, "TENS": 0.22,
    },
    "sleepy": {
        "Fatigue_Exhaustion": 0.90, "AROU": 0.18, "VOLT": 0.30, "TEMP": 0.28, "S_CASU": 0.65,
    },
    "serious": {
        "Concentration": 0.82, "S_FORM": 0.72, "S_AUTH": 0.68, "FOCS": 0.80,
    },
    "thoughtful": {
        "Contemplation": 0.88, "Concentration": 0.72, "AROU": 0.35, "TEMP": 0.38,
    },
    "professional": {
        "S_FORM": 0.82, "CLRT": 0.85, "Concentration": 0.75, "S_NARR": 0.65,
    },
    "friendly": {
        "Affection": 0.68, "Interest": 0.72, "S_CONV": 0.78, "VALN": 0.76, "genuineness_0_6": 0.90,
    },
    "confident": {
        "Pride": 0.72, "S_AUTH": 0.75, "CLRT": 0.82, "FOCS": 0.80, "EMPH": 0.72,
    },
    "storytelling": {
        "S_STRY": 0.88, "S_NARR": 0.82, "Interest": 0.75, "RANG": 0.76, "genuineness_0_6": 0.90,
    },
    "dramatic": {
        "S_DRAM": 0.92, "Awe": 0.65, "EMPH": 0.85, "RANG": 0.85, "AROU": 0.78,
    },
    "news_anchor": {
        "S_NEWS": 0.90, "S_FORM": 0.82, "CLRT": 0.88, "Concentration": 0.78,
    },
    "commanding": {
        "S_AUTH": 0.90, "Pride": 0.72, "EMPH": 0.85, "VOLT": 0.80, "FOCS": 0.85,
    },
    "urgent": {
        "AROU": 0.90, "TENS": 0.85, "EMPH": 0.86, "VOLT": 0.82, "Distress": 0.68, "TEMP": 0.78,
    },
    "shouting": {
        "Anger": 0.82, "AROU": 0.96, "VOLT": 0.96, "TENS": 0.90, "EMPH": 0.92,
        "S_RANT": 0.82, "S_DRAM": 0.72, "genuineness_0_6": 0.90,
    },
    "mysterious": {
        "S_WHIS": 0.62, "S_DRAM": 0.72, "Awe": 0.65, "Contemplation": 0.72, "AROU": 0.38,
    },
    "motivational": {
        "Hope_Enthusiasm_Optimism": 0.88, "Pride": 0.75, "Triumph": 0.72,
        "S_AUTH": 0.78, "EMPH": 0.84, "AROU": 0.80, "VALN": 0.84,
    },
    "empathetic": {
        "Affection": 0.82, "Sadness": 0.45, "VULN": 0.65, "S_CONV": 0.75, "genuineness_0_6": 0.92,
    },
}


class StyledSpeakerProjection(nn.Module):
    """Exact 99-score projection layer used by LAION's Humaneness Voice Converter 40k."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.style = nn.Sequential(
            nn.Linear(198, 256),
            nn.SiLU(),
            nn.Linear(256, 80),
        )
        self.condition: Optional[torch.Tensor] = None
        self.present: Optional[torch.Tensor] = None
        self.scale: float = 1.0

    def forward(self, camp: torch.Tensor) -> torch.Tensor:
        if self.condition is None or self.present is None:
            raise RuntimeError("Set the 99 conditioning scores before inference.")
        features = torch.cat((self.condition * self.present, self.present), dim=-1)
        return self.base(camp) + self.scale * self.style(features)


def resample_audio(wave: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return np.asarray(wave, dtype=np.float32)
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(
        np.asarray(wave, dtype=np.float32),
        target_rate // divisor,
        source_rate // divisor,
    ).astype(np.float32)


def _tokenize_waveform(tokenizer: Any, wave16: np.ndarray) -> np.ndarray:
    """Bounded 29-second windows with 4-second overlap (matching LAION training)."""
    window, stride = 29 * 16000, 25 * 16000
    segments = []
    start = 0
    while start < len(wave16):
        end = min(start + window, len(wave16))
        tokens, lengths = tokenizer([wave16[start:end]])
        segments.append(tokens[0, : int(lengths[0])].cpu().numpy().astype(np.int64))
        if end == len(wave16):
            break
        start += stride
    return np.concatenate(
        [
            codes[0 if i == 0 else 50 : len(codes) if i == len(segments) - 1 else -50]
            for i, codes in enumerate(segments)
        ]
    )


def apply_emotion_steering_to_scores(
    base_scores: np.ndarray,
    score_names: Sequence[str],
    emotion_label: Optional[str],
    *,
    strength: float = 0.85,
) -> np.ndarray:
    """
    Blend requested emotion & VoiceNet style overrides into a 99-dim HVC score vector
    while preserving target speaker static timbre (`TARGET_STATIC_SCORES`).
    """
    out = base_scores.copy()
    name_to_idx = {name: i for i, name in enumerate(score_names)}

    # Always favor naturalness/humaneness
    if "genuineness_0_6" in name_to_idx:
        idx = name_to_idx["genuineness_0_6"]
        out[idx] = max(float(out[idx]), 0.85)
    if "blend_0_10" in name_to_idx:
        idx = name_to_idx["blend_0_10"]
        out[idx] = max(float(out[idx]), 0.85)

    if not emotion_label or not emotion_label.strip():
        return out

    raw = emotion_label.strip().lower()
    intensity = "medium"
    if ":" in raw:
        raw, int_part = raw.rsplit(":", 1)
        if int_part in _INTENSITY_FACTOR:
            intensity = int_part

    alpha = max(0.0, min(1.0, strength * _INTENSITY_FACTOR.get(intensity, 0.80)))
    emotion_ids = [part.strip() for part in raw.split("+") if part.strip()]
    merged_targets: Dict[str, List[float]] = {}
    for eid in emotion_ids:
        mapping = EMOTION_TO_HVC_SCORES.get(eid)
        if not mapping:
            continue
        for k, v in mapping.items():
            if k in TARGET_STATIC_SCORES:
                continue
            merged_targets.setdefault(k, []).append(v)

    for score_name, vals in merged_targets.items():
        idx = name_to_idx.get(score_name)
        if idx is None:
            continue
        target_val = float(sum(vals) / len(vals))
        out[idx] = float(np.clip((1.0 - alpha) * float(out[idx]) + alpha * target_val, 0.0, 1.0))

    return out


@dataclass
class VCResult:
    wav: np.ndarray
    sample_rate: int
    candidates: int
    winner_index: int
    candidate_scores: List[Dict[str, float]]
    elapsed_ms: float


class HumanenessVoiceConverter:
    """Production wrapper around LAION's Humaneness Voice Converter 40k checkpoint."""

    def __init__(self, model_dir: Path, device: str = "cuda") -> None:
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor
        from chatterbox.models.s3gen import S3Gen

        self.model_dir = Path(model_dir)
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.sr = 24000

        # Auto-select BF16 only on Ampere+ GPUs (cc >= 8.0); FP32 on Turing/T4/CPU for speed & numerical safety
        self.use_bf16 = False
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            self.use_bf16 = major >= 8

        # 1. Load 40k-RL score-conditioned S3Gen flow decoder + HiFT vocoder
        s3gen = S3Gen()
        s3gen.flow.spk_embed_affine_layer = StyledSpeakerProjection(s3gen.flow.spk_embed_affine_layer)
        s3gen.load_state_dict(load_file(str(self.model_dir / "model.safetensors")), strict=True)
        s3gen.to(self.device).eval().requires_grad_(False)
        s3gen.flow.decoder.training_cfg_rate = 0.0
        self.s3gen = s3gen

        # 2. Load frozen Humaneness Ears Medium 99-score predictor
        ears_dir = self.model_dir / "conditioning" / "ears-medium"
        spec = importlib.util.spec_from_file_location(
            "humaneness_ears_release_model", ears_dir / "model.py"
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load Humaneness Ears predictor from {ears_dir / 'model.py'}")
        ears_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ears_mod)

        classes = json.loads((ears_dir / "classes.json").read_text(encoding="utf-8"))["names"]
        ears = ears_mod.LayeredMultiTaskWhisper(
            ears_dir / "medium", len(classes), initialize_pretrained=False
        )
        ears.load_state_dict(
            load_file(str(ears_dir / "medium" / "model.safetensors")), strict=True
        )
        ears.to(self.device).eval().requires_grad_(False)
        self.ears = ears
        self.extractor = WhisperFeatureExtractor.from_pretrained(
            str(ears_dir / "medium"), local_files_only=True
        )
        self.norm = json.loads((ears_dir / "training_normalization.json").read_text(encoding="utf-8"))
        self.score_names: List[str] = json.loads(
            (self.model_dir / "conditioning" / "score_order.json").read_text(encoding="utf-8")
        )["score_order"]
        self.calibration = json.loads(
            (self.model_dir / "conditioning" / "reward_calibration.json").read_text(encoding="utf-8")
        )
        self._target_cache: Dict[str, Tuple[dict, np.ndarray]] = {}

    def _ears_raw_scores(self, waves24: List[np.ndarray]) -> np.ndarray:
        waves16 = [resample_audio(w, 24000, 16000) for w in waves24]
        features = self.extractor(
            waves16,
            sampling_rate=16000,
            padding="longest",
            truncation=True,
            max_length=480000,
            return_attention_mask=True,
            return_tensors="np",
        )
        mel = features["input_features"].astype(np.float32)
        mask = features["attention_mask"].astype(np.int64)
        if mel.shape[-1] % 2:
            mel = np.pad(mel, ((0, 0), (0, 0), (0, 1)))
            mask = np.pad(mask, ((0, 0), (0, 1)))
        amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=amp_dtype, enabled=self.device.type == "cuda"
        ):
            output = self.ears(
                torch.from_numpy(mel).to(self.device),
                torch.from_numpy(mask).to(self.device),
                predict_events=False,
            )
        raw = output["scores"].float().cpu().numpy()
        raw = raw * np.asarray(self.norm["score_std"], np.float32) + np.asarray(
            self.norm["score_mean"], np.float32
        )
        return raw

    def _make_reference(self, target24: np.ndarray) -> dict:
        from chatterbox.models.s3gen.utils.mel import mel_spectrogram

        target24 = np.asarray(target24, dtype=np.float32).reshape(-1)
        # Ensure at least 1.5s target audio for >= 25 S3 tokens
        if len(target24) < 36000 and len(target24) > 0:
            reps = (36000 // len(target24)) + 1
            target24 = np.tile(target24, reps)[:36000]
        target16 = resample_audio(target24, 24000, 16000)

        with torch.inference_mode():
            codes = _tokenize_waveform(self.s3gen.tokenizer, target16)
            length = min(len(codes), 250)
            camp = (
                self.s3gen.speaker_encoder.inference(
                    torch.from_numpy(target16[:160000].copy())[None].to(self.device)
                )
                .flatten()
                .float()
            )
            mel = mel_spectrogram(torch.from_numpy(target24).to(self.device)[None]).squeeze(0).float()

        frames = 2 * length
        if mel.shape[1] < frames:
            mel = torch.nn.functional.pad(mel, (0, frames - mel.shape[1]), mode="replicate")
        mel = mel[:, :frames].T.contiguous()
        return {
            "prompt_token": torch.from_numpy(codes[:length].copy())[None].to(self.device),
            "prompt_token_len": torch.tensor([length], device=self.device),
            "prompt_feat": mel[None],
            "prompt_feat_len": torch.tensor([frames], device=self.device),
            "embedding": camp[None].to(self.device),
        }

    def _get_target_state(
        self, target24: np.ndarray, cache_key: Optional[str] = None
    ) -> Tuple[dict, np.ndarray]:
        if cache_key and cache_key in self._target_cache:
            return self._target_cache[cache_key]
        ref = self._make_reference(target24)
        t_raw = self._ears_raw_scores([target24])[0, :99].copy()
        t_raw[:98] /= 6.0
        t_raw[98] /= 10.0
        if cache_key:
            self._target_cache[cache_key] = (ref, t_raw)
        return ref, t_raw

    def convert(
        self,
        source_wav: np.ndarray,
        source_sr: int,
        target_wav: np.ndarray,
        target_sr: int,
        *,
        target_cache_key: Optional[str] = None,
        emotion_label: Optional[str] = None,
        steering_strength: float = 0.80,
        flow_steps: int = 10,
        candidates: int = 1,
        seed: int = 20261011,
    ) -> VCResult:
        """
        Convert `source_wav` into `target_wav`'s speaker identity with LAION Humaneness
        score conditioning and optional emotion/style steering + Best-of-N ranking.
        """
        import time

        t0 = time.perf_counter()
        source24 = resample_audio(np.asarray(source_wav, dtype=np.float32).reshape(-1), source_sr, 24000)
        target24 = resample_audio(np.asarray(target_wav, dtype=np.float32).reshape(-1), target_sr, 24000)

        # Pad very short source segments (< 1.1s) gently and trim back after conversion
        orig_len_24 = len(source24)
        padded_short = False
        if orig_len_24 < 26400:
            pad_samples = 26400 - orig_len_24
            source24 = np.concatenate([source24, np.zeros(pad_samples, dtype=np.float32)])
            padded_short = True

        # Handle long sources (> 28s) by chunking cleanly into 26s windows
        max_chunk_samples = 26 * 24000
        if len(source24) > max_chunk_samples:
            pieces: List[np.ndarray] = []
            for start in range(0, len(source24), max_chunk_samples):
                sub = source24[start : start + max_chunk_samples]
                if len(sub) < 4800:
                    continue
                sub_res = self.convert(
                    sub,
                    24000,
                    target24,
                    24000,
                    target_cache_key=target_cache_key,
                    emotion_label=emotion_label,
                    steering_strength=steering_strength,
                    flow_steps=flow_steps,
                    candidates=candidates,
                    seed=seed,
                )
                pieces.append(sub_res.wav)
            combined = np.concatenate(pieces, axis=0) if pieces else source24
            return VCResult(
                wav=combined.astype(np.float32),
                sample_rate=24000,
                candidates=candidates,
                winner_index=0,
                candidate_scores=[],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        reference, target_scores = self._get_target_state(target24, cache_key=target_cache_key)
        source_raw_full = self._ears_raw_scores([source24])[0]
        scores = source_raw_full[:99].copy()
        scores[:98] /= 6.0
        scores[98] /= 10.0

        # Anchor target speaker's 14 static timbre attributes
        for sname in TARGET_STATIC_SCORES:
            if sname in self.score_names:
                idx = self.score_names.index(sname)
                scores[idx] = target_scores[idx]

        # Apply optional emotion/style steering
        scores = apply_emotion_steering_to_scores(
            scores,
            self.score_names,
            emotion_label=emotion_label,
            strength=steering_strength,
        )

        projection: StyledSpeakerProjection = self.s3gen.flow.spk_embed_affine_layer
        projection.condition = torch.from_numpy(scores[None].astype(np.float32)).to(self.device)
        projection.present = torch.ones((1, 99), dtype=torch.float32, device=self.device)

        source16 = resample_audio(source24, 24000, 16000)
        with torch.inference_mode():
            tokens = _tokenize_waveform(self.s3gen.tokenizer, source16)
        token_tensor = torch.from_numpy(tokens[None]).to(self.device)

        n_cand = max(1, min(16, int(candidates)))
        microbatch = min(4, n_cand)
        waves: List[np.ndarray] = []

        for offset in range(0, n_cand, microbatch):
            count = min(microbatch, n_cand - offset)
            torch.manual_seed(seed + 100003 * offset)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed + 100003 * offset)
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.use_bf16
            ):
                mel = self.s3gen.flow_inference(
                    speech_tokens=token_tensor.expand(count, -1).contiguous(),
                    ref_dict=dict(reference),
                    n_cfm_timesteps=int(flow_steps),
                    finalize=True,
                )
                generated, _ = self.s3gen.hift_inference(mel)
            batch = generated.float().cpu().numpy()
            waves.extend(batch[i].reshape(-1) for i in range(count))
            del mel, generated

        winner_index = 0
        candidate_scores: List[Dict[str, float]] = []
        if n_cand > 1:
            terms = self.calibration["terms"]
            desired_emo_40 = (scores[:40] * 6.0) if emotion_label else source_raw_full[:40]
            top2 = np.argsort(desired_emo_40)[-2:]
            ce_index = self.norm["score_names"].index("audiobox:CE")
            pq_index = self.norm["score_names"].index("audiobox:PQ")
            output_raw = self._ears_raw_scores([np.asarray(w, np.float32) for w in waves])
            target_camp = reference["embedding"].float().cpu().numpy().reshape(-1)
            target_camp = target_camp / max(float(np.linalg.norm(target_camp)), 1e-8)

            waves16_list = [resample_audio(np.asarray(w, np.float32), 24000, 16000) for w in waves]
            min_w16 = min(len(w) for w in waves16_list)
            waves16 = np.stack([w[:min_w16] for w in waves16_list])
            with torch.inference_mode():
                camp = (
                    self.s3gen.speaker_encoder.inference(torch.from_numpy(waves16).to(self.device))
                    .float()
                    .cpu()
                    .numpy()
                )
            camp = camp / np.maximum(np.linalg.norm(camp, axis=1, keepdims=True), 1e-8)

            def _z(term_name: str, val: float) -> float:
                return (val - terms[term_name]["mean"]) / terms[term_name]["std"]

            for idx, pred in enumerate(output_raw):
                ce = float(pred[ce_index])
                pq = float(pred[pq_index])
                mse = float(np.mean((pred[top2] - desired_emo_40[top2]) ** 2))
                cosine = float(camp[idx] @ target_camp)
                reward = (_z("audiobox_ce", ce) + _z("target_camp_cosine", cosine) - _z("top2_emotion_mse", mse)) / 3.0
                candidate_scores.append(
                    {
                        "index": idx,
                        "audiobox_ce": round(ce, 4),
                        "audiobox_pq": round(pq, 4),
                        "top2_emotion_mse": round(mse, 4),
                        "target_camp_cosine": round(cosine, 4),
                        "selection_reward": round(reward, 4),
                    }
                )
            winner_index = max(
                range(len(candidate_scores)),
                key=lambda i: (candidate_scores[i]["selection_reward"], -i),
            )

        out_wav = np.clip(np.asarray(waves[winner_index], dtype=np.float32), -1.0, 1.0)
        if padded_short and len(out_wav) > orig_len_24:
            out_wav = out_wav[:orig_len_24]

        return VCResult(
            wav=out_wav,
            sample_rate=24000,
            candidates=n_cand,
            winner_index=winner_index,
            candidate_scores=candidate_scores,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


class _MockHumanenessVC:
    """Lightweight deterministic mock for unit tests without downloading weights."""

    def __init__(self) -> None:
        self.sr = 24000

    def convert(
        self,
        source_wav: np.ndarray,
        source_sr: int,
        target_wav: np.ndarray,
        target_sr: int,
        *,
        target_cache_key: Optional[str] = None,
        emotion_label: Optional[str] = None,
        steering_strength: float = 0.80,
        flow_steps: int = 10,
        candidates: int = 1,
        seed: int = 20261011,
    ) -> VCResult:
        out = resample_audio(np.asarray(source_wav, dtype=np.float32).reshape(-1), source_sr, 24000)
        return VCResult(
            wav=np.clip(out, -1.0, 1.0).astype(np.float32),
            sample_rate=24000,
            candidates=max(1, int(candidates)),
            winner_index=0,
            candidate_scores=[
                {
                    "index": 0,
                    "audiobox_ce": 6.5,
                    "audiobox_pq": 8.0,
                    "top2_emotion_mse": 0.08,
                    "target_camp_cosine": 0.82,
                    "selection_reward": 1.0,
                }
            ],
            elapsed_ms=1.5,
        )
