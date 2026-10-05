"""
DubSync AI - Voice Profile Service
Module: services/voice_cloning/voice_profile_service.py

Manages speaker acoustic profiling, speaker embedding extraction,
and cross-segment voice identity persistence for long videos (up to 25 mins).
Ensures that each detected speaker (e.g. SPEAKER_00, SPEAKER_01) receives a
consistent voice profile generated ONCE for the whole video.
"""

import os
import time
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timezone

import soundfile as sf
import librosa

from services.voice_cloning.base_voice_cloning_provider import VoiceProfileData
from utils.logger import logger


class VoiceConsentRequiredError(Exception):
    """Raised when voice cloning is requested without explicit user consent authorization."""
    pass


class VoiceProfileService:
    """
    Constructs and persists speaker acoustic profiles.
    Extracts acoustic features (F0 mean, spectral centroids, energy, MFCC embedding)
    and binds them to persistent global speaker profiles.
    Enforces strict consent authorization to prevent unauthorized voice cloning.
    """

    def __init__(self, profiles_dir: Optional[str] = None):
        self.profiles_dir = Path(profiles_dir or "storage/voice_profiles")
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self._active_profiles: Dict[str, VoiceProfileData] = {}

    def extract_acoustic_embedding(self, audio_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Extracts acoustic properties and embedding from reference audio:
        1. Fundamental frequency (F0 / pitch)
        2. MFCC 32-dim speaker representation
        3. Spectral centroid & rolloff
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Reference audio not found: {audio_path}")

        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        if len(y) < 1600:  # < 0.1s
            y = np.pad(y, (0, 1600 - len(y)))

        # Extract pitch (F0)
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr
        )
        valid_f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        mean_pitch = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 180.0
        
        # Estimate gender based on pitch
        # Typical female pitch: 165 - 255 Hz, male pitch: 85 - 155 Hz
        estimated_gender = "female" if mean_pitch >= 160.0 else "male"

        # Extract 32-dim MFCC embedding
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=32)
        embedding = np.mean(mfcc, axis=1)

        metrics = {
            "duration_sec": round(len(y) / sr, 2),
            "mean_pitch_hz": round(mean_pitch, 1),
            "estimated_gender": estimated_gender,
            "sample_rate": sr
        }

        return embedding, metrics

    def create_global_voice_profile(
        self,
        job_id: str,
        speaker_id: str,
        reference_audio_path: str,
        target_language: str = "hi",
        consent_status: str = "authorized"
    ) -> VoiceProfileData:
        """
        Creates a single global voice profile for a speaker in a job.
        Strictly requires consent_status == 'authorized'.
        """
        norm_consent = str(consent_status).lower().strip()
        if norm_consent != "authorized":
            msg = (
                f"Voice cloning requires explicit consent authorization ('authorized') for speaker '{speaker_id}'. "
                f"Received status: '{consent_status}'. Unauthorized voice cloning is blocked."
            )
            logger.error(f"[VOICE_CONSENT_GATE] {msg}")
            raise VoiceConsentRequiredError(msg)
        profile_key = f"{job_id}_{speaker_id}"
        if profile_key in self._active_profiles:
            logger.info(f"Reusing existing global voice profile for {speaker_id} in Job {job_id}")
            return self._active_profiles[profile_key]

        embedding, metrics = self.extract_acoustic_embedding(reference_audio_path)
        gender = metrics.get("estimated_gender", "female")

        voice_id = f"VP_{speaker_id}_{gender.upper()}_{target_language.upper()}"

        profile = VoiceProfileData(
            speaker_id=speaker_id,
            voice_id=voice_id,
            language=target_language,
            gender=gender,
            reference_audio_path=reference_audio_path,
            sample_rate=metrics.get("sample_rate", 16000),
            embedding=embedding.tolist(),
            consent_status=consent_status,
            metadata=metrics
        )

        self._active_profiles[profile_key] = profile
        logger.info(
            f"Created Global Voice Profile: [{speaker_id}] -> {voice_id} "
            f"(Pitch: {metrics['mean_pitch_hz']}Hz, Gender: {gender}, Consent: {consent_status})"
        )
        return profile

    def get_profile(self, job_id: str, speaker_id: str) -> Optional[VoiceProfileData]:
        """Retrieves an existing cached profile for a speaker."""
        return self._active_profiles.get(f"{job_id}_{speaker_id}")

    def clear_job_profiles(self, job_id: str) -> None:
        """Cleans up in-memory profiles after job completion."""
        keys_to_remove = [k for k in self._active_profiles if k.startswith(f"{job_id}_")]
        for k in keys_to_remove:
            self._active_profiles.pop(k, None)


# Global singleton
voice_profile_service = VoiceProfileService()
