"""
DubSync AI - XTTS-v2 Voice Cloning Engine
Module: services/tts/xtts_service.py

Provides zero-shot voice cloning using Coqui XTTS-v2 on GPU/CPU.
Enforces strict language support checks:
- Supports Hindi ('hi') where model supports Hindi.
- Excludes Kannada ('kn') since standard XTTS-v2 lacks native Kannada phonemes,
  gracefully delegating Kannada to IndicTTSService.
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional

import soundfile as sf
import librosa

from services.tts.base_tts import BaseTTS
from services.tts.voice_registry import VoiceProfile, voice_registry
from services.tts.indic_tts_service import IndicTTSService
from services.tts.duration_controller import DurationController
from services.device_manager import device_manager
from utils.logger import logger


class XTTSService(BaseTTS):
    """
    Coqui XTTS-v2 Voice Cloning TTS Service with CUDA GPU acceleration.
    """

    SUPPORTED_XTTS_LANGUAGES = {"hi", "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh", "hu", "ko", "ja"}

    def __init__(self, target_sample_rate: int = 16000):
        super().__init__(target_sample_rate=target_sample_rate)
        self.device = device_manager.get_device()
        self.indic_fallback = IndicTTSService(target_sample_rate=target_sample_rate)
        self._model = None
        logger.info(f"XTTSService initialized on device: {self.device}")

    @property
    def provider_name(self) -> str:
        return "xtts"

    def synthesize_speech(
        self,
        text: str,
        target_language: str,
        output_path: str,
        voice_profile: Optional[VoiceProfile] = None,
        speaker_id: str = "SPEAKER_00",
        gender: str = "unknown",
        target_duration: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes speech using XTTS-v2 if language is supported and model available,
        otherwise delegates to IndicTTSService.
        """
        norm_lang = self.validate_target_language(target_language)

        # STRICT LANGUAGE CHECK: Do NOT force XTTS-v2 for Kannada
        if norm_lang not in self.SUPPORTED_XTTS_LANGUAGES:
            logger.info(
                f"Target language '{norm_lang}' is not supported by standard XTTS-v2 model. "
                f"Routing to specialized IndicTTSService."
            )
            return self.indic_fallback.synthesize_speech(
                text=text,
                target_language=norm_lang,
                output_path=output_path,
                voice_profile=voice_profile,
                speaker_id=speaker_id,
                gender=gender,
                target_duration=target_duration
            )

        # Try XTTS-v2 synthesis if TTS package is installed
        try:
            # Check if TTS module is available
            from TTS.api import TTS
            if self._model is None:
                logger.info(f"Loading XTTS-v2 model onto {self.device}...")
                self._model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)

            ref_wav = voice_profile.speaker_wav if (voice_profile and voice_profile.speaker_wav) else None
            temp_out = tempfile.mktemp(suffix=".wav")

            if ref_wav and os.path.exists(ref_wav):
                self._model.tts_to_file(
                    text=text,
                    file_path=temp_out,
                    speaker_wav=ref_wav,
                    language=norm_lang
                )
            else:
                # Use default speaker
                self._model.tts_to_file(
                    text=text,
                    file_path=temp_out,
                    language=norm_lang
                )

            # Apply duration control if needed
            if target_duration and target_duration > 0.05:
                timing_meta = DurationController.fit_audio_to_duration(
                    input_audio_path=temp_out,
                    output_audio_path=output_path,
                    target_duration=target_duration,
                    target_start=0.0,
                    target_end=target_duration,
                    speaker_id=speaker_id
                )
            else:
                y, sr = librosa.load(temp_out, sr=self.sample_rate, mono=True)
                sf.write(output_path, y, sr, subtype="PCM_16")
                timing_meta = {}

            if os.path.exists(temp_out):
                try:
                    os.remove(temp_out)
                except Exception:
                    pass

            final_info = sf.info(output_path)
            return {
                "status": "success",
                "output_path": output_path,
                "duration": final_info.duration,
                "sample_rate": self.sample_rate,
                "channels": 1,
                "voice_id": "xtts_cloned",
                "language": norm_lang,
                "device": self.device,
                "timing_meta": timing_meta
            }

        except Exception as e:
            logger.warning(f"XTTS synthesis unavailable ({e}). Falling back to IndicTTSService.")
            return self.indic_fallback.synthesize_speech(
                text=text,
                target_language=norm_lang,
                output_path=output_path,
                voice_profile=voice_profile,
                speaker_id=speaker_id,
                gender=gender,
                target_duration=target_duration
            )
