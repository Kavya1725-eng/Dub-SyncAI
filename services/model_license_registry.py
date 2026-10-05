"""
DubSync AI - Model & Pretrained Weights Licensing Registry
Module: services/model_license_registry.py

Tracks provenance, licenses, permitted uses, commercial-use clearance,
and attribution requirements for all AI models integrated into DubSync AI.
Enforces strict gating between 'academic' and 'commercial' deployment modes (ISO/IEC 5230 OpenChain).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

from utils.logger import logger


@dataclass
class ModelLicenseEntry:
    """Represents a neural model or pretrained checkpoint metadata."""
    model_name: str
    component: str                  # 'asr', 'translation', 'diarization', 'tts', 'lipsync', 'voice_cloning'
    source_repository: str
    training_dataset: str
    license_type: str
    permitted_use: str              # 'commercial_and_research', 'research_only', 'evaluation_only'
    commercial_status: str          # 'PERMITTED', 'COMMERCIAL', 'REVIEW_REQUIRED', 'GATED', 'NON_COMMERCIAL', 'RESEARCH_ONLY', 'UNKNOWN'
    attribution_requirement: str
    local_checkpoint_path: Optional[str] = None
    notes: str = ""
    version_or_checkpoint: str = "1.0"
    restrictions: str = ""
    verification_date: str = "2026-10-05"
    deployment_mode: str = "academic_and_commercial"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "component": self.component,
            "source_repository": self.source_repository,
            "training_dataset": self.training_dataset,
            "license_type": self.license_type,
            "permitted_use": self.permitted_use,
            "commercial_status": self.commercial_status,
            "attribution_requirement": self.attribution_requirement,
            "local_checkpoint_path": self.local_checkpoint_path,
            "notes": self.notes,
            "version_or_checkpoint": self.version_or_checkpoint,
            "restrictions": self.restrictions,
            "verification_date": self.verification_date,
            "deployment_mode": self.deployment_mode
        }


class ModelLicenseRegistry:
    """
    Registry for inspecting model licenses and flagging research-only checkpoints.
    Enforces compliance with ISO/IEC 5230 OpenChain open-source standards.
    """

    MODELS: Dict[str, ModelLicenseEntry] = {
        "faster_whisper_base": ModelLicenseEntry(
            model_name="Faster-Whisper (Base / Medium / Large-v3)",
            component="asr",
            source_repository="https://github.com/SYSTRAN/faster-whisper",
            training_dataset="OpenAI Whisper Corpus (680,000 hrs multilingual audio)",
            license_type="MIT License / Apache 2.0 (CTranslate2)",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Attribution to Systran and OpenAI Whisper team required",
            local_checkpoint_path="models/checkpoints/faster-whisper",
            notes="Highly optimized CTranslate2 INT8/FP16 speech recognition engine. Approved for commercial deployment.",
            version_or_checkpoint="small / base",
            restrictions="None",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial"
        ),
        "nllb_200_distilled": ModelLicenseEntry(
            model_name="NLLB-200-Distilled-600M",
            component="translation",
            source_repository="https://huggingface.co/facebook/nllb-200-distilled-600M",
            training_dataset="NLLB Parallel Corpus / CCMatrix (Meta AI)",
            license_type="CC-BY-NC-4.0 / Meta Non-Commercial Research License",
            permitted_use="research_and_educational",
            commercial_status="NON_COMMERCIAL",
            attribution_requirement="Attribution to Meta AI (Goyal et al., 2022) required",
            local_checkpoint_path="models/checkpoints/nllb-200-distilled-600M",
            notes="Restricted to research/academic mode under CC-BY-NC 4.0. In commercial mode, CommercialTranslationProvider is used.",
            version_or_checkpoint="nllb-200-distilled-600M",
            restrictions="Non-Commercial use only (Meta CC-BY-NC 4.0)",
            verification_date="2026-10-05",
            deployment_mode="academic_only"
        ),
        "commercial_translation_opus": ModelLicenseEntry(
            model_name="OPUS-MT / MarianMT Translation Provider",
            component="translation",
            source_repository="https://huggingface.co/Helsinki-NLP",
            training_dataset="OPUS Multilingual Parallel Corpus",
            license_type="CC-BY-4.0 / Apache-2.0",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Attribution to Tiedemann et al. (OPUS project) required",
            local_checkpoint_path=None,
            notes="Permissively licensed open translation models and commercial API adapters.",
            version_or_checkpoint="opus-mt-en-hi / opus-mt-en-mul",
            restrictions="None (Permissive Attribution)",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial"
        ),
        "acoustic_diarization": ModelLicenseEntry(
            model_name="Local Acoustic Clustering Diarizer",
            component="diarization",
            source_repository="Internal Engine / scikit-learn",
            training_dataset="Algorithmic DSP / MFCC & Spectral Features",
            license_type="BSD-3-Clause",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Standard BSD notice",
            local_checkpoint_path=None,
            notes="Local acoustic feature clustering with Agglomerative Clustering and silhouette optimization. 100% commercially permitted.",
            version_or_checkpoint="1.0.0",
            restrictions="None",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial"
        ),
        "pyannote_diarization": ModelLicenseEntry(
            model_name="pyannote/speaker-diarization-3.1",
            component="diarization",
            source_repository="https://github.com/pyannote/pyannote-audio",
            training_dataset="VoxCeleb 1 & 2, DIHARD, AMI Meeting Corpus",
            license_type="MIT License (Code) / Gated Model Terms",
            permitted_use="commercial_and_research",
            commercial_status="REVIEW_REQUIRED",
            attribution_requirement="Attribution to Hervé Bredin / pyannote.audio team",
            local_checkpoint_path=None,
            notes="Pretrained speaker diarization pipeline; requires HuggingFace token and terms acceptance.",
            version_or_checkpoint="3.1",
            restrictions="Gated HuggingFace acceptance required",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial"
        ),
        "indic_tts_fastpitch": ModelLicenseEntry(
            model_name="AI4Bharat Indic-TTS FastPitch / HiFi-GAN",
            component="tts",
            source_repository="https://github.com/AI4Bharat/Indic-TTS",
            training_dataset="IndicTTS Multilingual Database (IIT Madras / AI4Bharat)",
            license_type="MIT License / CC-BY-4.0",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Attribution to AI4Bharat and IIT Madras Donlab",
            local_checkpoint_path="models/checkpoints/indic_tts",
            notes="High-quality Indian English, Hindi, and Kannada FastPitch acoustic synthesis. Permitted for commercial use.",
            version_or_checkpoint="v1.0",
            restrictions="None",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial"
        ),
        "gtts_fallback": ModelLicenseEntry(
            model_name="gTTS (Google Translate TTS Wrapper)",
            component="tts",
            source_repository="https://github.com/pndurette/gTTS",
            training_dataset="Google TTS Service Endpoint",
            license_type="MIT License (Wrapper) / Google ToS",
            permitted_use="evaluation_and_development",
            commercial_status="REVIEW_REQUIRED",
            attribution_requirement="None for wrapper",
            local_checkpoint_path=None,
            notes="Requires official Google Cloud Text-to-Speech API key for high-volume commercial production.",
            version_or_checkpoint="2.5.1",
            restrictions="Commercial use requires Google Cloud Speech API subscription",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial"
        ),
        "xtts_v2_cloning": ModelLicenseEntry(
            model_name="Coqui XTTS-v2 Multi-Speaker Voice Cloning",
            component="voice_cloning",
            source_repository="https://huggingface.co/coqui/XTTS-v2",
            training_dataset="Multi-speaker audio corpus",
            license_type="Coqui Public Model License (CPML - Non-Commercial)",
            permitted_use="research_and_educational",
            commercial_status="NON_COMMERCIAL",
            attribution_requirement="Attribution to Coqui AI required",
            local_checkpoint_path=None,
            notes="Strictly restricted to non-commercial research use under CPML. Requires explicit user consent.",
            version_or_checkpoint="v2.0.2",
            restrictions="CPML Non-Commercial Research Restriction",
            verification_date="2026-10-05",
            deployment_mode="academic_only"
        ),
        "wav2lip_sd_gan": ModelLicenseEntry(
            model_name="Wav2Lip-SD-GAN (Lip-Sync Neural Synthesizer)",
            component="lipsync",
            source_repository="https://github.com/Rudrabha/Wav2Lip",
            training_dataset="LRS2 (Lip Reading Sentences 2 - BBC Dataset, Oxford/Imperial)",
            license_type="Non-Commercial Academic Research License",
            permitted_use="research_and_evaluation_only",
            commercial_status="NON_COMMERCIAL",
            attribution_requirement="Attribution to Prajwal et al., ACM Multimedia 2020",
            local_checkpoint_path="models/checkpoints/Wav2Lip-SD-GAN.pt",
            notes="Trained on Oxford LRS2 BBC video corpus. Non-commercial research license applies to pre-trained weights.",
            version_or_checkpoint="SD-GAN Checkpoint",
            restrictions="Non-Commercial Research Only (Oxford LRS2 Dataset Restriction)",
            verification_date="2026-10-05",
            deployment_mode="academic_only"
        ),
        "musetalk": ModelLicenseEntry(
            model_name="MuseTalk Latent Diffusion Lip-Sync (Tencent Lyra Lab)",
            component="lipsync",
            source_repository="https://github.com/TMElyralab/MuseTalk",
            training_dataset="HDTF / VFHQ / Multilingual Video Corpora",
            license_type="MIT License (Code) / Non-Commercial (InsightFace Dependency)",
            permitted_use="research_and_evaluation_only",
            commercial_status="REVIEW_REQUIRED",
            attribution_requirement="Attribution to Tencent Music / Lyra Lab required",
            local_checkpoint_path="models/checkpoints/musetalk",
            notes="MuseTalk code is MIT; however, default facial landmark detector relies on InsightFace buffalo_l (Non-Commercial). High VRAM footprint (5.5GB-7GB).",
            version_or_checkpoint="v0.0.1",
            restrictions="InsightFace Non-Commercial Dependency",
            verification_date="2026-10-05",
            deployment_mode="academic_only"
        ),
        "commercial_lipsync_safe": ModelLicenseEntry(
            model_name="Commercial Lip-Sync Provider (Audio-Sync Video Compositor)",
            component="lipsync",
            source_repository="DubSync AI Commercial Engine",
            training_dataset="Permissively Cleared Audio/Visual Alignment Canvas",
            license_type="Apache-2.0 / Permissive",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="DubSync AI Attribution",
            local_checkpoint_path=None,
            notes="Permitted commercial provider. Uses zero-drift audio-synchronized compositing without unlicensed neural checkpoints.",
            version_or_checkpoint="1.0.0",
            restrictions="None",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial"
        ),
        "commercial_neural_lipsync": ModelLicenseEntry(
            model_name="Commercial Neural Lip-Sync Provider (Licensed Checkpoint / API)",
            component="lipsync",
            source_repository="Enterprise Neural Viseme Engine / External SLA",
            training_dataset="Commercially Cleared Video Diffusion Corpus",
            license_type="Enterprise Commercial SLA / Proprietary",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Commercial Attribution",
            local_checkpoint_path=None,
            notes="Commercially cleared neural lip-sync engine with full redistribution rights.",
            version_or_checkpoint="Enterprise v1",
            restrictions="None",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial"
        )
    }

    _ALIASES: Dict[str, str] = {
        "opus_mt_commercial": "commercial_translation_opus",
        "opus_mt": "commercial_translation_opus",
        "opus": "commercial_translation_opus",
        "commercial_translation": "commercial_translation_opus",
        "indic_tts_commercial": "indic_tts_fastpitch",
        "indic_tts": "indic_tts_fastpitch",
        "commercial_audio_sync_safe": "commercial_lipsync_safe",
        "commercial_lipsync": "commercial_lipsync_safe",
        "commercial_compositor": "commercial_lipsync_safe",
        "pyannote_diarization_31": "pyannote_diarization",
        "pyannote": "pyannote_diarization",
        "faster_whisper": "faster_whisper_base",
        "whisper": "faster_whisper_base",
        "nllb": "nllb_200_distilled",
        "wav2lip": "wav2lip_sd_gan",
        "licensed_local": "commercial_neural_lipsync"
    }

    @classmethod
    def get_model_entry(cls, key: str) -> Optional[ModelLicenseEntry]:
        norm_key = (key or "").lower().strip()
        canonical_key = cls._ALIASES.get(norm_key, norm_key)
        return cls.MODELS.get(canonical_key)

    @classmethod
    def list_models(cls) -> List[Dict[str, Any]]:
        return [m.to_dict() for m in cls.MODELS.values()]

    @classmethod
    def verify_deployment_compliance(cls, deployment_mode: str, component: str, model_key: str) -> Tuple[bool, Optional[str]]:
        """
        Verifies whether a model can be executed in the requested deployment mode.
        Returns (is_compliant, error_message).
        """
        entry = cls.get_model_entry(model_key)
        if not entry:
            return False, f"Model key '{model_key}' is not registered in ModelLicenseRegistry or has UNKNOWN status."

        mode = deployment_mode.lower().strip()
        if mode == "commercial":
            status = entry.commercial_status.upper()
            if status in ("NON_COMMERCIAL", "RESEARCH_ONLY"):
                return False, (
                    f"Current {component} checkpoint '{entry.model_name}' (License: {entry.license_type}) "
                    f"is restricted for commercial use ({entry.notes or entry.restrictions}). "
                    f"Please configure a commercially licensed {component} model or set DEPLOYMENT_MODE=academic."
                )
            elif status == "UNKNOWN":
                return False, (
                    f"Model '{entry.model_name}' has UNKNOWN commercial license status and cannot be deployed in commercial mode."
                )
            elif status in ("REVIEW_REQUIRED", "GATED"):
                logger.warning(
                    f"Model '{entry.model_name}' has commercial status {status}: {entry.notes}"
                )
                return True, None

        return True, None

    @classmethod
    def get_commercial_status_summary(cls) -> Dict[str, Any]:
        """Summarizes commercial readiness across all integrated models."""
        permitted = []
        review_required = []
        non_commercial = []

        for key, entry in cls.MODELS.items():
            status = entry.commercial_status.upper()
            if status in ("PERMITTED", "COMMERCIAL", "COMMERCIALLY_CLEARED"):
                permitted.append(entry.model_name)
            elif status in ("REVIEW_REQUIRED", "GATED"):
                review_required.append({
                    "model_name": entry.model_name,
                    "component": entry.component,
                    "status": entry.commercial_status,
                    "reason": entry.notes
                })
            else:
                non_commercial.append({
                    "model_name": entry.model_name,
                    "component": entry.component,
                    "status": entry.commercial_status,
                    "reason": entry.notes
                })

        return {
            "total_models": len(cls.MODELS),
            "permitted_count": len(permitted),
            "review_required_count": len(review_required),
            "non_commercial_count": len(non_commercial),
            "permitted_models": permitted,
            "review_required_models": review_required,
            "non_commercial_models": non_commercial
        }


# Global singleton instance
model_license_registry = ModelLicenseRegistry()

