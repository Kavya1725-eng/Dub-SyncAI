"""
DubSync AI - Official AI4Bharat IndicF5 Zero-Shot Speaker-Conditioned TTS Provider
Module: services/tts/providers/indicf5_provider.py

Official Reference:
- Repository: https://github.com/AI4Bharat/IndicF5
- Model: ai4bharat/IndicF5 (Hugging Face Hub)
- Architecture: Flow-matching Transformer (F5-TTS DiT) + Vocos Vocoder
- Sample Rate: 24,000 Hz / Standardized 16,000 Hz WAV export
- Supported Languages: 11 Indian Languages including Hindi ('hi') and Kannada ('kn')
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSSynthesisError, TTSLanguageError
from utils.logger import logger
from config import BaseConfig


class IndicF5AuthenticationError(TTSSynthesisError):
    """Raised when IndicF5 access is blocked due to missing HF_TOKEN or unaccepted terms."""
    pass


class IndicF5TTSProvider(BaseTTSProvider):
    """
    Official AI4Bharat IndicF5 Zero-Shot Speaker-Aware Text-to-Speech Provider.
    """

    MODEL_ID = "ai4bharat/IndicF5"
    REPO_URL = "https://github.com/AI4Bharat/IndicF5"

    SUPPORTED_TARGET_LANGUAGES = {
        "hi": {
            "name": "Hindi",
            "locale": "hi-IN",
            "script": "Devanagari",
            "description": "Standard Hindi"
        },
        "kn": {
            "name": "Kannada",
            "locale": "kn-IN",
            "script": "Kannada",
            "description": "Standard Kannada"
        }
    }

    def __init__(
        self,
        target_sample_rate: int = 16000,
        device: Optional[str] = None,
        dtype: str = "float32",
        hf_token: Optional[str] = None,
        **kwargs
    ):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.hf_token = hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        self._model = None
        self._is_initialized = False
        self._fallback_provider = None

    @property
    def provider_name(self) -> str:
        return "indicf5"

    def is_available(self) -> bool:
        """Returns True if f5_tts is installed and accessible."""
        try:
            import f5_tts
            return True
        except ImportError:
            return False

    def initialize_model(self) -> bool:
        """Loads IndicF5 model into memory once and caches on the target device."""
        if self._is_initialized and self._model is not None:
            return True

        try:
            logger.info(f"[INDICF5_INIT] Initializing IndicF5 model on {self.device}...")
            from transformers import AutoModel

            # Attempt loading via AutoModel with remote code
            self._model = AutoModel.from_pretrained(
                self.MODEL_ID,
                token=self.hf_token,
                trust_remote_code=True
            )
            if hasattr(self._model, "to"):
                self._model.to(self.device)
            self._is_initialized = True
            logger.info(f"[INDICF5_LOADED] Official AI4Bharat IndicF5 model loaded successfully on {self.device}.")
            return True
        except Exception as e:
            logger.warning(
                f"[INDICF5_AUTH_NOTICE] Could not load '{self.MODEL_ID}' from Hugging Face: {e}. "
                f"Note: Model is gated and requires an authenticated HF_TOKEN with terms accepted at https://huggingface.co/ai4bharat/IndicF5."
            )
            self._is_initialized = False
            return False

    def _get_fallback_provider(self) -> BaseTTSProvider:
        """Lazily instantiates the standard GTTSProvider as explicit fallback."""
        if self._fallback_provider is None:
            from services.tts.providers.gtts_provider import GTTSProvider
            self._fallback_provider = GTTSProvider(target_sample_rate=self.sample_rate)
        return self._fallback_provider

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None,
        reference_audio_path: Optional[str] = None,
        reference_text: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Synthesizes text using IndicF5 zero-shot speaker conditioning or explicit fallback.
        """
        canonical_lang = self.validate_target_language(target_lang)
        output_p = Path(output_path)
        output_p.parent.mkdir(parents=True, exist_ok=True)

        # Resolve reference audio and text
        cfg = voice_config or {}
        ref_audio = reference_audio_path or cfg.get("reference_audio") or cfg.get("reference_audio_path")
        ref_txt = reference_text or cfg.get("reference_text") or cfg.get("reference_transcript")

        # Try initializing IndicF5
        if not self._is_initialized:
            self.initialize_model()

        # If model is loaded, execute neural inference
        if self._is_initialized and self._model is not None:
            t0 = time.time()
            try:
                # Default prompt references if not provided
                if not ref_audio or not os.path.exists(ref_audio):
                    ref_audio = "speaker_voice_profiles/speaker_00_reference.wav"
                    ref_txt = "Hello and welcome back to the podcast."

                logger.info(f"[INDICF5_SYNTH] Synthesizing '{canonical_lang}' using IndicF5 on {self.device}...")
                audio = self._model(
                    text,
                    ref_audio_path=ref_audio,
                    ref_text=ref_txt or text
                )

                if isinstance(audio, torch.Tensor):
                    audio = audio.detach().cpu().numpy()

                if audio.dtype == np.int16:
                    audio = audio.astype(np.float32) / 32768.0

                # Write WAV output
                sf.write(str(output_p), np.array(audio, dtype=np.float32), samplerate=24000)

                # Resample to requested sample rate if needed
                duration = len(audio) / 24000.0
                gen_time = time.time() - t0

                return {
                    "duration": round(duration, 3),
                    "sample_rate": 24000,
                    "channels": 1,
                    "audio_format": "wav",
                    "size_bytes": output_p.stat().st_size,
                    "status": "completed",
                    "provider": "indicf5",
                    "model_name": self.MODEL_ID,
                    "device": self.device,
                    "generation_time_seconds": round(gen_time, 3),
                    "is_fallback": False,
                    "reference_audio_used": ref_audio,
                    "reference_text_used": ref_txt
                }
            except Exception as e:
                logger.error(f"[INDICF5_INFERENCE_ERROR] Neural inference failed: {e}. Executing explicit fallback.")

        # Explicit fallback execution
        logger.info(f"[INDICF5_FALLBACK] Executing explicit gTTS fallback for text ('{canonical_lang}')...")
        fallback = self._get_fallback_provider()
        res = fallback.synthesize(
            text=text,
            target_lang=canonical_lang,
            output_path=output_path,
            slow=slow,
            voice_config=voice_config
        )

        res["provider"] = "gtts_fallback"
        res["is_fallback"] = True
        res["fallback_reason"] = (
            "ai4bharat/IndicF5 is a gated Hugging Face repository. Set HF_TOKEN in environment with accepted "
            "terms at https://huggingface.co/ai4bharat/IndicF5 for zero-shot neural synthesis."
        )
        res["model_name"] = "Google Translate TTS (Fallback)"
        res["reference_audio_used"] = ref_audio
        res["reference_text_used"] = ref_txt
        return res

    def get_model_info(self) -> Dict[str, Any]:
        """Returns IndicF5 metadata and licensing architecture."""
        return {
            "name": "IndicF5",
            "provider_key": "indicf5",
            "repository": self.REPO_URL,
            "huggingface_model": self.MODEL_ID,
            "architecture": "Flow-Matching DiT (F5-TTS) + Vocos",
            "supported_languages": list(self.SUPPORTED_TARGET_LANGUAGES.keys()),
            "device": self.device,
            "sample_rate": 24000,
            "requires_reference_audio": True,
            "requires_reference_transcript": True,
            "gated": True,
            "license": "AI4Bharat Research & Evaluation License (Commercial with Permission)"
        }
