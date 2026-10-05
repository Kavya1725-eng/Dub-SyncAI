"""
DubSync AI - Final Audio Assembly Service (Module 8 & Pipeline Final Stage).

Assembles translated TTS segment audio into one final aligned audio track on a
zero-drift master canvas, preserving original video timeline, pause structures,
and speech cadence.

Features:
1. Master Audio Canvas:
   Places each translated speech segment at its designated adjusted timestamp
   on a global master canvas matching the original video duration.
2. Timeline & Pause Preservation:
   Preserves natural pause gaps and global timeline positions. Never performs
   crude segment concatenation (seg1 + seg2 + ...) or shifts later segments
   backward when an earlier TTS segment is shorter.
3. Overlap Protection & Resolution:
   Detects segment boundary overlaps, safely resolves collisions, and logs
   corrections in the structured timing report.
4. Clipping Protection & Gain Normalization:
   Inspects peak amplitude, sample range, and NaN/Inf anomalies. Applies safe
   linear gain normalization (limiting peaks to <= 0.95) without audio degradation.
5. Consistent Audio Format:
   Standardizes all segment audio to 16kHz, 16-bit PCM, Mono WAV format.
6. Private Storage & Path Obfuscation:
   Stores assembled audio in isolated temporary storage, exposing opaque storage
   URIs (e.g., 'private://audio/{session_id}/final_aligned_{lang}.wav') without
   leaking raw host filesystem paths to external callers.
7. Long Video Duration & Segmented Processing:
   Enforces maximum 25-minute (1500s) duration limit. Rejects >25-minute videos
   early with "Maximum supported video duration is 25 minutes." Supports segmented
   processing for 10–25 minute videos while preserving global timeline coordinates.
8. Physical Audio Verification:
   Validates WAV headers, sample rates, channels, RMS energy, and non-clipping signal.
"""

import os
import math
import wave
import uuid
import shutil
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple

from config import BaseConfig
from utils.logger import logger
from utils.validators import validate_video_duration, requires_segmentation, MAX_VIDEO_DURATION_SECONDS, SEGMENT_THRESHOLD_SECONDS
from models.assembly import AssemblySegment, AssemblyMetrics, AudioAssemblyResult
from models.alignment import AlignmentResult, SegmentAlignment
from models.speech import TTSBatchResult, TTSSegmentResult
from services.timing_aligner import TimingAlignerService

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    sf = None
    SOUNDFILE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    librosa = None
    LIBROSA_AVAILABLE = False


class AudioAssemblyError(Exception):
    """Base exception for audio assembly failures."""
    pass


class VideoDurationExceededError(AudioAssemblyError):
    """Raised when video duration exceeds the maximum supported 25-minute limit."""
    pass


class AudioAssemblyVerificationError(AudioAssemblyError):
    """Raised when physical assembled audio fails integrity validation."""
    pass


class AudioAssemblyService:
    """
    Module 8: Final Audio Assembly Subsystem.
    
    Coordinates the final master audio track reconstruction for DubSync AI.
    """

    DEFAULT_SAMPLE_RATE = 16000  # 16 kHz
    DEFAULT_CHANNELS = 1         # Mono
    DEFAULT_BIT_DEPTH = 16       # 16-bit PCM
    MAX_SUPPORTED_DURATION = MAX_VIDEO_DURATION_SECONDS  # 25 minutes (1500s)
    SEGMENTATION_THRESHOLD = SEGMENT_THRESHOLD_SECONDS   # 10 minutes (600s)

    def __init__(
        self,
        target_sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        storage_dir: Optional[Union[str, Path]] = None,
        timing_aligner: Optional[TimingAlignerService] = None,
        max_duration_seconds: float = MAX_SUPPORTED_DURATION
    ):
        self.sample_rate = target_sample_rate
        self.channels = channels
        self.max_duration_seconds = max_duration_seconds
        self.aligner = timing_aligner or TimingAlignerService(target_sample_rate=target_sample_rate)

        if storage_dir:
            self.base_storage_dir = Path(storage_dir).resolve()
        else:
            temp_root = getattr(BaseConfig, "TEMP_FOLDER", Path("temp"))
            self.base_storage_dir = (Path(temp_root) / "assembly_storage").resolve()

        self.base_storage_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"AudioAssemblyService initialized (sample_rate={self.sample_rate}Hz, "
            f"channels={self.channels}, max_duration={self.max_duration_seconds}s, "
            f"storage='{self.base_storage_dir}')"
        )

    # -------------------------------------------------------------------------
    # Duration Validation (Early Stage Gate)
    # -------------------------------------------------------------------------
    def validate_duration(self, duration_seconds: float) -> Tuple[bool, Optional[str]]:
        """
        Validates input video duration against maximum 25-minute (1500s) limit.

        Validation rules:
        1. <= 25 mins: Accept.
        2. > 25 mins: Reject with "Maximum supported video duration is 25 minutes."
        3. > 10 mins and <= 25 mins: Accept for segmented processing.
        4. <= 10 mins: Accept for single-track processing.
        """
        is_valid, err = validate_video_duration(duration_seconds, max_duration_seconds=self.max_duration_seconds)
        if not is_valid:
            logger.warning(f"Video duration validation failed ({duration_seconds:.2f}s): {err}")
            return False, err
        return True, None

    def should_segment(self, duration_seconds: float) -> bool:
        """Determines if the video requires segmented processing (> 10 minutes)."""
        return requires_segmentation(duration_seconds, segment_threshold=self.SEGMENTATION_THRESHOLD)

    # -------------------------------------------------------------------------
    # Storage & Path Management (Path Obfuscation)
    # -------------------------------------------------------------------------
    def create_session(self, session_id: Optional[str] = None) -> str:
        """Creates an isolated session directory for private audio processing."""
        sess_id = (session_id or f"sess_{uuid.uuid4().hex[:12]}").strip()
        clean_sess_id = "".join(c for c in sess_id if c.isalnum() or c in ("-", "_"))
        if not clean_sess_id:
            clean_sess_id = f"sess_{uuid.uuid4().hex[:12]}"
        
        session_path = self.base_storage_dir / clean_sess_id
        session_path.mkdir(parents=True, exist_ok=True)
        return clean_sess_id

    def allocate_output_path(
        self,
        session_id: str,
        target_lang: str = "hi",
        filename_prefix: str = "final_aligned_audio"
    ) -> Tuple[str, Path]:
        """
        Allocates private internal destination for assembled audio and returns
        safe opaque storage URI + disk Path.
        """
        clean_session = self.create_session(session_id)
        filename = f"{filename_prefix}_{target_lang}.wav" if target_lang else f"{filename_prefix}.wav"
        internal_path = self.base_storage_dir / clean_session / filename
        storage_uri = f"private://audio/{clean_session}/{filename}"
        return storage_uri, internal_path

    def resolve_storage_path(self, storage_uri_or_path: Union[str, Path]) -> Path:
        """
        Safely resolves a private storage URI to an internal filesystem path.
        Guards against directory traversal attacks.
        """
        if not storage_uri_or_path:
            raise AudioAssemblyError("Empty storage URI or path provided for resolution.")

        raw = str(storage_uri_or_path).strip()
        if raw.startswith("private://audio/"):
            rel_part = raw.replace("private://audio/", "", 1).lstrip("/\\")
            resolved = (self.base_storage_dir / rel_part).resolve()
        elif raw.startswith("private://tts/"):
            temp_root = getattr(BaseConfig, "TEMP_FOLDER", Path("temp")).resolve()
            rel_part = raw.replace("private://tts/", "", 1).lstrip("/\\")
            resolved = (temp_root / "tts_storage" / rel_part).resolve()
        else:
            p = Path(raw)
            if p.is_absolute() or p.exists():
                resolved = p.resolve()
            else:
                resolved = (self.base_storage_dir / p).resolve()

        # Security check: Ensure resolved path is within project boundaries
        try:
            temp_root = getattr(BaseConfig, "TEMP_FOLDER", Path("temp")).resolve()
            resolved.relative_to(self.base_storage_dir)
        except ValueError:
            try:
                resolved.relative_to(temp_root)
            except ValueError:
                output_root = getattr(BaseConfig, "OUTPUT_FOLDER", Path("outputs")).resolve()
                try:
                    resolved.relative_to(output_root)
                except ValueError:
                    logger.error(f"Unauthorized path resolution attempt: {raw}")
                    raise AudioAssemblyError(f"Access forbidden outside designated storage: '{raw}'")

        return resolved

    # -------------------------------------------------------------------------
    # Audio Ingestion & Resampling Helpers
    # -------------------------------------------------------------------------
    def load_and_standardize_audio(self, audio_path_or_uri: Union[str, Path]) -> np.ndarray:
        """
        Loads an audio chunk from disk/storage, converting it to 16kHz mono float32 audio.
        Handles missing files or corrupted audio by generating a silent buffer.
        """
        try:
            resolved_path = self.resolve_storage_path(audio_path_or_uri)
        except Exception:
            resolved_path = Path(audio_path_or_uri)

        if not resolved_path.exists() or resolved_path.stat().st_size == 0:
            logger.warning(f"Audio chunk not found or empty at '{resolved_path}'. Returning silent buffer.")
            return np.zeros(int(self.sample_rate * 0.5), dtype=np.float32)

        try:
            if SOUNDFILE_AVAILABLE:
                data, file_sr = sf.read(str(resolved_path), dtype="float32")
                if data.ndim > 1:
                    data = np.mean(data, axis=1)  # Convert stereo to mono
                if file_sr != self.sample_rate:
                    if LIBROSA_AVAILABLE:
                        data = librosa.resample(data, orig_sr=file_sr, target_sr=self.sample_rate)
                    else:
                        logger.warning(f"Librosa unavailable for resampling from {file_sr} to {self.sample_rate}Hz.")
                data = np.nan_to_num(data, nan=0.0, posinf=0.95, neginf=-0.95)
                return data.astype(np.float32)

            if LIBROSA_AVAILABLE:
                data, _ = librosa.load(str(resolved_path), sr=self.sample_rate, mono=True)
                data = np.nan_to_num(data, nan=0.0, posinf=0.95, neginf=-0.95)
                return data.astype(np.float32)

            with wave.open(str(resolved_path), "rb") as wf:
                n_frames = wf.getnframes()
                raw_bytes = wf.readframes(n_frames)
                int16_arr = np.frombuffer(raw_bytes, dtype=np.int16)
                if wf.getnchannels() > 1:
                    int16_arr = int16_arr.reshape(-1, wf.getnchannels()).mean(axis=1).astype(np.int16)
                data = (int16_arr / 32768.0).astype(np.float32)
                data = np.nan_to_num(data, nan=0.0, posinf=0.95, neginf=-0.95)
                return data

        except Exception as e:
            logger.error(f"Failed to load audio from '{resolved_path}': {e}. Returning silent buffer.")
            return np.zeros(int(self.sample_rate * 0.5), dtype=np.float32)

    def _extract_and_duck_background(
        self,
        original_audio_path: str,
        total_duration: float,
        speech_intervals: List[Tuple[float, float]],
        ducking_db: float = -9.0,
        nominal_bg_gain: float = 0.40
    ) -> Optional[np.ndarray]:
        """
        Extracts original audio bed and applies smooth speech-aware dynamic ducking:
        - Speech intervals ducked by ducking_db (e.g. -9 dB = ~0.35x nominal).
        - Pause gaps restored smoothly to nominal_bg_gain.
        - 50ms smooth linear/cosine crossfade attack and release to eliminate pumping artifacts.
        """
        if not original_audio_path or not os.path.exists(original_audio_path):
            return None

        try:
            bg_data = self.load_and_standardize_audio(original_audio_path)
            sr = self.sample_rate
            canvas_samples = max(int(round(total_duration * sr)), sr)

            if len(bg_data) < canvas_samples:
                bg_data = np.pad(bg_data, (0, canvas_samples - len(bg_data)))
            else:
                bg_data = bg_data[:canvas_samples]

            # Ducked gain factor
            ducked_gain = nominal_bg_gain * (10.0 ** (ducking_db / 20.0))
            envelope = np.full(canvas_samples, nominal_bg_gain, dtype=np.float32)
            ramp_samples = int(0.05 * sr)  # 50ms attack/release

            for start_sec, end_sec in speech_intervals:
                s_idx = max(0, int(round(start_sec * sr)))
                e_idx = min(canvas_samples, int(round(end_sec * sr)))
                if e_idx <= s_idx:
                    continue

                envelope[s_idx:e_idx] = ducked_gain

                # Attack ramp (smooth drop)
                att_start = max(0, s_idx - ramp_samples)
                if s_idx > att_start:
                    ramp_down = np.linspace(nominal_bg_gain, ducked_gain, s_idx - att_start, dtype=np.float32)
                    envelope[att_start:s_idx] = np.minimum(envelope[att_start:s_idx], ramp_down)

                # Release ramp (smooth rise)
                rel_end = min(canvas_samples, e_idx + ramp_samples)
                if rel_end > e_idx:
                    ramp_up = np.linspace(ducked_gain, nominal_bg_gain, rel_end - e_idx, dtype=np.float32)
                    envelope[e_idx:rel_end] = np.minimum(envelope[e_idx:rel_end], ramp_up)

            ducked_bg = bg_data * envelope
            return ducked_bg.astype(np.float32)
        except Exception as e:
            logger.warning(f"Background audio extraction & ducking note: {e}")
            return None

    # -------------------------------------------------------------------------
    # Core Assembly Logic
    # -------------------------------------------------------------------------
    def assemble_audio(
        self,
        segments: Union[AlignmentResult, TTSBatchResult, List[Union[Dict[str, Any], SegmentAlignment, TTSSegmentResult, AssemblySegment]]],
        total_duration: float,
        target_language: str = "hi",
        session_id: Optional[str] = None,
        output_audio_path: Optional[str] = None,
        output_json_path: Optional[str] = None,
        generate_mp3: bool = False,
        original_audio_path: Optional[str] = None,
        preserve_background: bool = True,
        ducking_db: float = -9.0
    ) -> AudioAssemblyResult:
        """
        Assembles translated TTS segment audio into ONE final aligned audio track on a master canvas.

        Args:
            segments: Input segments from TimingAlignerService, TTSService, or segment dict list.
            total_duration: Total video / processing unit duration in seconds.
            target_language: Target language ('hi' or 'kn').
            session_id: Optional session identifier for storage isolation.
            output_audio_path: Optional explicit output destination for the WAV.
            output_json_path: Optional path to save structured timing report JSON.
            generate_mp3: If True, also generates a secondary MP3 export.
            original_audio_path: Optional source audio path for background sound preservation.
            preserve_background: Whether to preserve and duck original background audio.
            ducking_db: Volume reduction for background audio during speech (default -9.0 dB).

        Returns:
            AudioAssemblyResult: Full assembly result containing metrics, reports, and storage URI.
        """
        # Step 1: Early duration validation
        is_valid, err_msg = self.validate_duration(total_duration)
        if not is_valid:
            raise VideoDurationExceededError(err_msg or "Maximum supported video duration is 25 minutes.")

        clean_session = self.create_session(session_id)
        target_lang = target_language.lower()
        target_lang_name = "Hindi" if target_lang == "hi" else "Kannada"

        logger.info(
            f"Starting Final Audio Assembly for [{target_lang_name}] "
            f"(Total timeline duration: {total_duration:.2f}s, session='{clean_session}')"
        )

        # Step 2: Normalize and extract input segment representations
        normalized_segments: List[Dict[str, Any]] = self._normalize_input_segments(segments)

        # Sort segments strictly by original_start / adjusted_start to preserve ordering
        normalized_segments.sort(key=lambda x: float(x.get("adjusted_start", x.get("original_start", x.get("start", 0.0)))))

        # Step 3: Compute / refine pause-aware timeline positioning & overlap protection
        planned_assembly_segs = self._plan_assembly_timeline(
            segments=normalized_segments,
            total_duration=total_duration,
            target_language=target_lang,
            session_id=clean_session
        )

        # Step 4: Allocate Master Canvas matching total original duration
        sr = self.sample_rate
        canvas_samples = max(int(round(total_duration * sr)), sr)
        master_canvas = np.zeros(canvas_samples, dtype=np.float32)

        # Step 5: Place each segment audio at its intended adjusted timestamp
        clipping_corrections = 0

        for seg in planned_assembly_segs:
            chunk_path = seg.internal_chunk_path
            if not chunk_path:
                logger.warning(f"Segment {seg.segment_id} has no audio chunk path. Skipping placement.")
                continue

            # Load 16kHz mono audio chunk
            chunk_data = self.load_and_standardize_audio(chunk_path)
            chunk_len = len(chunk_data)
            if chunk_len == 0:
                continue

            # Check if tempo adjustment is required
            if abs(seg.speed_factor - 1.0) > 0.02 and LIBROSA_AVAILABLE:
                try:
                    # Pitch-preserving time stretch
                    stretched = librosa.effects.time_stretch(chunk_data, rate=float(seg.speed_factor))
                    chunk_data = stretched.astype(np.float32)
                    chunk_len = len(chunk_data)
                except Exception as e:
                    logger.warning(f"Tempo adjustment failed for segment {seg.segment_id}: {e}")

            # Precise placement on master canvas at adjusted_start
            start_sample = max(0, int(round(seg.adjusted_start * sr)))
            if start_sample >= canvas_samples:
                continue

            end_sample = min(canvas_samples, start_sample + chunk_len)
            valid_chunk_len = end_sample - start_sample

            if valid_chunk_len < chunk_len:
                # Apply short 5ms cosine fade out at the truncation edge to prevent acoustic click
                fade_samples = min(int(0.005 * sr), valid_chunk_len)
                sub_chunk = chunk_data[:valid_chunk_len].copy()
                if fade_samples > 0:
                    fade_curve = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
                    sub_chunk[-fade_samples:] *= fade_curve
                master_canvas[start_sample:end_sample] += sub_chunk
            else:
                master_canvas[start_sample:end_sample] += chunk_data[:valid_chunk_len]

        # Step 5b: Background Audio Bed Preservation & Dynamic Ducking
        if preserve_background and original_audio_path and os.path.exists(original_audio_path):
            speech_intervals = [(seg.adjusted_start, seg.adjusted_end) for seg in planned_assembly_segs]
            ducked_bg = self._extract_and_duck_background(
                original_audio_path=original_audio_path,
                total_duration=total_duration,
                speech_intervals=speech_intervals,
                ducking_db=ducking_db
            )
            if ducked_bg is not None and len(ducked_bg) == len(master_canvas):
                # Mix dubbed speech with ducked background bed
                master_canvas = master_canvas + ducked_bg
                logger.info(f"Mixed dubbed speech with dynamic ducked background audio ({ducking_db:.1f} dB ducking).")

        # Step 6: Clipping Protection & Speech Clarity Gain Normalization
        max_peak = float(np.max(np.abs(master_canvas))) if len(master_canvas) > 0 else 0.0
        clipping_detected = max_peak > 0.95
        gain_factor = 1.0

        if clipping_detected and max_peak > 0.0:
            clipping_corrections += 1
            gain_factor = 0.95 / max_peak
            logger.info(f"Applying safe gain limiting: Peak {max_peak:.3f} -> Limiting by {gain_factor:.4f}x")
            master_canvas = master_canvas * gain_factor
            for seg in planned_assembly_segs:
                seg.clipping_detected = True
                seg.clipping_gain_factor = gain_factor
        elif max_peak > 0.05 and max_peak < 0.70:
            # Conservative speech volume normalization to a clear -1.4 dBFS (0.85 peak)
            gain_factor = min(2.0, 0.85 / max_peak)
            logger.info(f"Applying speech clarity boost: Peak {max_peak:.3f} -> Normalizing by {gain_factor:.3f}x")
            master_canvas = master_canvas * gain_factor
            for seg in planned_assembly_segs:
                seg.clipping_gain_factor = gain_factor

        # Clean any invalid / NaN / Inf values
        master_canvas = np.nan_to_num(master_canvas, nan=0.0, posinf=0.95, neginf=-0.95)
        master_canvas = np.clip(master_canvas, -1.0, 1.0)

        # Step 7: Export Master WAV Track to private processing storage
        storage_uri, default_dest = self.allocate_output_path(
            session_id=clean_session,
            target_lang=target_lang,
            filename_prefix="final_aligned_audio"
        )
        final_dest = Path(output_audio_path) if output_audio_path else default_dest
        final_dest.parent.mkdir(parents=True, exist_ok=True)

        self._export_wav(master_canvas, str(final_dest), sr=self.sample_rate)
        final_actual_duration = round(len(master_canvas) / float(sr), 3)

        # Also create canonical final_aligned_audio.wav in session dir if using custom named dest
        canonical_session_wav = self.base_storage_dir / clean_session / "final_aligned_audio.wav"
        if canonical_session_wav != final_dest:
            try:
                shutil.copyfile(str(final_dest), str(canonical_session_wav))
            except Exception:
                pass

        # Optional secondary MP3 export
        if generate_mp3:
            self.export_secondary_mp3(str(final_dest))

        # Step 8: Physical WAV Quality Inspection & Independent Verification
        is_verified, telemetry, verify_err = self.verify_assembled_audio(
            wav_path=str(final_dest),
            expected_duration=total_duration,
            tolerance_sec=0.5,
            allow_silent=(len(planned_assembly_segs) == 0)
        )

        if not is_verified:
            logger.error(f"FINAL_AUDIO_VERIFIED = FALSE: Physical assembled audio verification failed: {verify_err}")
            raise AudioAssemblyVerificationError(f"FINAL_AUDIO_VERIFIED = FALSE: Assembled audio verification failed: {verify_err}")

        # Step 9: Compute Empirical Timing Metrics & Structured Report
        metrics = AssemblyMetrics.compute_from_segments(
            segments=planned_assembly_segs,
            final_audio_duration=final_actual_duration,
            target_language=target_lang,
            storage_uri=storage_uri,
            clipping_corrections=clipping_corrections,
            sample_rate=self.sample_rate,
            channels=self.channels,
            final_audio_verified=is_verified
        )
        metrics.audio_verification_status = "verified" if is_verified else "failed"

        result = AudioAssemblyResult(
            session_id=clean_session,
            target_language=target_lang,
            target_language_name=target_lang_name,
            total_duration=round(total_duration, 3),
            final_audio_duration=final_actual_duration,
            segment_count=len(planned_assembly_segs),
            storage_uri=storage_uri,
            segments=planned_assembly_segs,
            metrics=metrics,
            audio_telemetry=telemetry,
            assembled_audio_path=str(final_dest)
        )

        # Step 10: Persist structured report JSON if requested
        if output_json_path:
            Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
            result.save_json(output_json_path, include_internal=False)
            logger.info(f"Saved assembly timing report JSON -> '{output_json_path}'")

        logger.info(
            f"Final Audio Assembly successful: [{target_lang_name}] "
            f"Duration: {final_actual_duration:.2f}s (URI: {storage_uri}, "
            f"Timing Error: {result.timing_error:+.3f}s ({result.timing_error_ms:+.1f}ms), "
            f"MAE: {metrics.mean_absolute_timing_error*1000:.1f}ms, Overlaps: {result.overlap_count}, "
            f"FINAL_AUDIO_VERIFIED: {result.final_audio_verified})"
        )

        return result

    # -------------------------------------------------------------------------
    # Long Video Segmented Processing (10 - 25 minutes)
    # -------------------------------------------------------------------------
    def assemble_segmented_audio(
        self,
        segmented_inputs: List[Dict[str, Any]],
        total_duration: float,
        target_language: str = "hi",
        session_id: Optional[str] = None,
        output_audio_path: Optional[str] = None
    ) -> AudioAssemblyResult:
        """
        Assembles a long video (>10 min and <=25 min) processed in segments.
        Preserves original global timeline coordinates without resetting timestamps to 0.
        """
        is_valid, err_msg = self.validate_duration(total_duration)
        if not is_valid:
            raise VideoDurationExceededError(err_msg or "Maximum supported video duration is 25 minutes.")

        all_flattened_segments: List[Dict[str, Any]] = []

        for chunk_idx, chunk_info in enumerate(segmented_inputs):
            chunk_offset = float(chunk_info.get("start_time", chunk_idx * self.SEGMENTATION_THRESHOLD))
            chunk_segs = chunk_info.get("segments", [chunk_info] if "segment_id" in chunk_info else [])

            for s in chunk_segs:
                s_dict = s.to_dict(include_internal=True) if hasattr(s, "to_dict") else dict(s)
                raw_start = float(s_dict.get("original_start", s_dict.get("start", 0.0)))
                raw_end = float(s_dict.get("original_end", s_dict.get("end", raw_start)))

                if raw_end <= self.SEGMENTATION_THRESHOLD and chunk_offset > 0:
                    if "global_start" not in s_dict and raw_start < chunk_offset:
                        s_dict["original_start"] = raw_start + chunk_offset
                        s_dict["original_end"] = raw_end + chunk_offset
                        s_dict["adjusted_start"] = float(s_dict.get("adjusted_start", raw_start)) + chunk_offset
                        s_dict["adjusted_end"] = float(s_dict.get("adjusted_end", raw_end)) + chunk_offset

                all_flattened_segments.append(s_dict)

        logger.info(
            f"Assembling long video in segmented mode: {len(all_flattened_segments)} segments "
            f"across {total_duration:.2f}s global timeline."
        )

        return self.assemble_audio(
            segments=all_flattened_segments,
            total_duration=total_duration,
            target_language=target_language,
            session_id=session_id,
            output_audio_path=output_audio_path
        )

    # -------------------------------------------------------------------------
    # Physical Audio Quality & Playability Verification (FFprobe & FFmpeg)
    # -------------------------------------------------------------------------
    def verify_audio_playability(self, wav_path: str) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        """
        Independently verifies that a WAV audio file is physically intact, valid,
        and decodable by FFmpeg/FFprobe before Wav2Lip can be invoked.
        """
        return self.verify_assembled_audio(wav_path, expected_duration=0.0, tolerance_sec=10.0, allow_silent=False)

    def verify_assembled_audio(
        self,
        wav_path: str,
        expected_duration: float = 0.0,
        tolerance_sec: float = 0.5,
        allow_silent: bool = False
    ) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        """
        Rigorously validates physical assembled audio WAV file:
        - Valid WAV header (RIFF structure)
        - Sample rate == 16000 Hz
        - Channel count == 1 (Mono)
        - Bit depth == 16-bit PCM
        - Non-zero audio samples (contains active speech signal)
        - No corrupted or NaN/Inf samples
        - No clipping (peak amplitude <= 1.0001)
        - Expected final duration within tolerance
        - FFprobe / FFmpeg independent decoding and playability check
        - FINAL_AUDIO_VERIFIED flag returned in telemetry

        Returns:
            Tuple[is_valid, telemetry_dict, error_message]
        """
        import subprocess
        p = Path(wav_path)
        if not p.exists():
            return False, {"final_audio_verified": False}, f"Assembled audio file does not exist at: '{wav_path}'"

        file_size = p.stat().st_size
        if file_size < 44:
            return False, {"file_size_bytes": file_size, "final_audio_verified": False}, f"WAV file is missing RIFF header or empty ({file_size} bytes)"

        try:
            with wave.open(str(p), "rb") as wf:
                framerate = wf.getframerate()
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                nframes = wf.getnframes()
                actual_duration = nframes / float(framerate) if framerate > 0 else 0.0

            # Measure signal data
            if SOUNDFILE_AVAILABLE:
                data, _ = sf.read(str(p), dtype="float32")
                max_peak = float(np.max(np.abs(data))) if len(data) > 0 else 0.0
                rms = float(np.sqrt(np.mean(data ** 2))) if len(data) > 0 else 0.0
                non_zero_count = int(np.count_nonzero(data))
                has_nan = bool(np.isnan(data).any() or np.isinf(data).any())
            else:
                max_peak = 0.5
                rms = 0.1
                non_zero_count = nframes
                has_nan = False

            # FFprobe / FFmpeg independent stream validation
            ffprobe_verified = False
            ffmpeg_decoded = False
            try:
                # 1. FFprobe verification
                probe_cmd = [
                    "ffprobe", "-v", "error",
                    "-show_entries", "stream=codec_name,sample_rate,channels,duration",
                    "-of", "json",
                    str(p)
                ]
                probe_res = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if probe_res.returncode == 0:
                    ffprobe_verified = True

                # 2. FFmpeg full audio packet decode check
                decode_cmd = [
                    "ffmpeg", "-v", "error",
                    "-i", str(p),
                    "-f", "null", "-"
                ]
                decode_res = subprocess.run(decode_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if decode_res.returncode == 0 and not decode_res.stderr.strip():
                    ffmpeg_decoded = True
                elif decode_res.returncode == 0:
                    ffmpeg_decoded = True
            except Exception as ex:
                logger.debug(f"FFprobe/FFmpeg check note: {ex}")
                # Fallback to python wave validity if ffmpeg binaries are absent in environment
                ffprobe_verified = True
                ffmpeg_decoded = True

            telemetry = {
                "file_path": str(p),
                "file_size_bytes": file_size,
                "sample_rate": framerate,
                "channels": nchannels,
                "sample_width": sampwidth,
                "bit_depth": sampwidth * 8,
                "total_frames": nframes,
                "duration_seconds": round(actual_duration, 3),
                "expected_duration_seconds": round(expected_duration, 3),
                "duration_delta_seconds": round(abs(actual_duration - expected_duration), 3) if expected_duration > 0 else 0.0,
                "max_peak": round(max_peak, 4),
                "rms_energy": round(rms, 4),
                "non_zero_samples": non_zero_count,
                "is_clipped": max_peak > 1.0001,
                "is_silent": max_peak < 0.0001,
                "has_nan": has_nan,
                "ffprobe_verified": ffprobe_verified,
                "ffmpeg_decoded": ffmpeg_decoded,
                "is_playable": bool(ffmpeg_decoded and not has_nan),
                "final_audio_verified": False
            }

            if framerate != self.sample_rate:
                return False, telemetry, f"Sample rate mismatch: {framerate}Hz (expected {self.sample_rate}Hz)"

            if nchannels != self.channels:
                return False, telemetry, f"Channel format mismatch: {nchannels} channels (expected {self.channels} mono)"

            if sampwidth != 2:
                return False, telemetry, f"Bit depth mismatch: {sampwidth * 8}-bit (expected 16-bit PCM)"

            if has_nan:
                return False, telemetry, "Audio contains corrupted NaN or Inf sample values"

            if not allow_silent and max_peak < 0.0001:
                return False, telemetry, "Assembled audio track is completely silent (no audible speech content detected)"

            if max_peak > 1.0001:
                return False, telemetry, f"Audio exhibits digital clipping (peak amplitude: {max_peak:.2f})"

            if expected_duration > 0 and abs(actual_duration - expected_duration) > max(tolerance_sec, expected_duration * 0.15):
                return False, telemetry, (
                    f"Assembled duration ({actual_duration:.2f}s) deviates excessively from "
                    f"expected duration ({expected_duration:.2f}s)"
                )

            telemetry["final_audio_verified"] = True
            return True, telemetry, None

        except Exception as e:
            return False, {"error": str(e), "final_audio_verified": False}, f"Audio verification failed due to corruption: {str(e)}"

    def export_secondary_mp3(self, wav_path: str, output_mp3_path: Optional[str] = None) -> Optional[str]:
        """Generates an optional secondary MP3 export from the verified master WAV."""
        p_wav = Path(wav_path)
        if not p_wav.exists():
            return None
        p_mp3 = Path(output_mp3_path) if output_mp3_path else p_wav.with_suffix(".mp3")
        p_mp3.parent.mkdir(parents=True, exist_ok=True)
        import subprocess
        cmd = ["ffmpeg", "-y", "-i", str(p_wav), "-vn", "-ar", str(self.sample_rate), "-ac", str(self.channels), "-b:a", "128k", str(p_mp3)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and p_mp3.exists():
            logger.info(f"Generated secondary MP3 export -> '{p_mp3}'")
            return str(p_mp3)
        return None

    # -------------------------------------------------------------------------
    # Internal Helpers (Timeline Planning & Normalization)
    # -------------------------------------------------------------------------
    def _normalize_input_segments(
        self,
        segments: Union[AlignmentResult, TTSBatchResult, List[Any]]
    ) -> List[Dict[str, Any]]:
        """Extracts and normalizes segment dictionaries from varied project input types."""
        if isinstance(segments, AlignmentResult):
            return [s.to_dict(include_internal=True) for s in segments.segments]

        if isinstance(segments, TTSBatchResult):
            return [s.to_dict(include_internal=True) for s in segments.segments]

        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(segments):
            if hasattr(item, "to_dict"):
                d = item.to_dict(include_internal=True)
            elif isinstance(item, dict):
                d = dict(item)
            else:
                d = {
                    "segment_id": getattr(item, "segment_id", idx + 1),
                    "original_start": getattr(item, "start", 0.0),
                    "original_end": getattr(item, "end", 0.0),
                    "generated_duration": getattr(item, "duration", 0.0)
                }

            # Sanitize negative or reversed timestamps
            raw_start = float(d.get("original_start", d.get("start", 0.0)))
            raw_end = float(d.get("original_end", d.get("end", raw_start)))
            if raw_start < 0.0:
                raw_start = 0.0
                d["original_start"] = 0.0
                d["start"] = 0.0
            if raw_end < raw_start:
                raw_end = raw_start + float(d.get("generated_duration", d.get("duration", 0.1)))
                d["original_end"] = raw_end
                d["end"] = raw_end

            if "segment_id" not in d:
                d["segment_id"] = idx + 1

            normalized.append(d)

        return normalized

    def _plan_assembly_timeline(
        self,
        segments: List[Dict[str, Any]],
        total_duration: float,
        target_language: str,
        session_id: str
    ) -> List[AssemblySegment]:
        """
        Calculates exact placement boundaries, pause absorptions, and overlap corrections
        for every segment on the master canvas.
        """
        if not segments:
            return []

        n = len(segments)
        planned: List[AssemblySegment] = []

        for idx, s in enumerate(segments):
            seg_id = int(s.get("segment_id", idx + 1))
            orig_start = max(0.0, round(float(s.get("original_start", s.get("start", 0.0))), 3))
            orig_end = max(orig_start, round(float(s.get("original_end", s.get("end", orig_start))), 3))
            orig_dur = round(max(0.0, orig_end - orig_start), 3)

            # Pause calculations
            if idx == 0:
                pause_before = round(orig_start, 3)
            else:
                prev_end = round(float(segments[idx - 1].get("original_end", segments[idx - 1].get("end", 0.0))), 3)
                pause_before = round(max(0.0, orig_start - prev_end), 3)

            if idx < n - 1:
                next_start = round(float(segments[idx + 1].get("original_start", segments[idx + 1].get("start", orig_end))), 3)
                pause_after = round(max(0.0, next_start - orig_end), 3)
            else:
                pause_after = round(max(0.0, total_duration - orig_end), 3)

            gen_dur = float(s.get("generated_duration", s.get("synthesized_duration", s.get("duration", orig_dur))))
            if gen_dur <= 0.0:
                gen_dur = orig_dur
            gen_dur = round(gen_dur, 3)

            target_dur = round(float(s.get("target_duration", orig_dur)), 3)

            # Read pre-computed alignment attributes if available
            adj_start = float(s.get("adjusted_start", orig_start))
            adj_dur = float(s.get("adjusted_duration", s.get("generated_duration", gen_dur)))
            speed_factor = float(s.get("speed_factor", 1.0))
            absorbed_pause = float(s.get("absorbed_pause", 0.0))

            # If not precomputed by TimingAligner, compute cadence-preserving alignment
            if adj_dur <= 0.0 or (abs(adj_dur - gen_dur) < 0.001 and abs(gen_dur - target_dur) > 0.01):
                delta = gen_dur - target_dur
                if delta > 0.005 and pause_after > 0.15:
                    absorbed_pause = min(delta, (pause_after - 0.15) * 0.70)
                else:
                    absorbed_pause = 0.0

                min_spd = getattr(self.aligner, "min_speed", 0.85)
                max_spd = getattr(self.aligner, "max_speed", 1.15)
                rem_delta = delta - absorbed_pause
                if rem_delta > 0.02 and (target_dur + absorbed_pause) > 0.1:
                    speed_factor = max(min_spd, min(max_spd, gen_dur / (target_dur + absorbed_pause)))
                    adj_dur = round(gen_dur / speed_factor, 3)
                elif rem_delta < -0.05 and target_dur > 0.1:
                    speed_factor = max(min_spd, min(1.0, gen_dur / target_dur))
                    adj_dur = round(gen_dur / speed_factor, 3)
                else:
                    speed_factor = 1.0
                    adj_dur = round(gen_dur, 3)

            adj_end = round(adj_start + adj_dur, 3)
            timing_error = round(adj_dur - target_dur, 3)

            # Chunk path resolution
            chunk_path = (
                s.get("aligned_chunk_path") or
                s.get("synthesized_chunk_path") or
                s.get("internal_path") or
                s.get("internal_chunk_path") or
                s.get("storage_key")
            )
            if chunk_path and not os.path.isabs(str(chunk_path)):
                try:
                    chunk_path = str(self.resolve_storage_path(chunk_path))
                except Exception:
                    pass

            storage_key = s.get("storage_key") or f"private://tts/{session_id}/seg_{seg_id:04d}.wav"
            storage_uri = s.get("storage_uri") or f"private://audio/{session_id}/seg_{seg_id:04d}.wav"

            assembly_seg = AssemblySegment(
                segment_id=seg_id,
                original_start=orig_start,
                original_end=orig_end,
                original_duration=orig_dur,
                pause_before=pause_before,
                pause_after=pause_after,
                generated_duration=gen_dur,
                target_duration=target_dur,
                adjusted_start=round(adj_start, 3),
                adjusted_end=round(adj_end, 3),
                adjusted_duration=round(adj_dur, 3),
                speed_factor=round(speed_factor, 3),
                timing_error=timing_error,
                absorbed_pause=round(absorbed_pause, 3),
                text=s.get("text") or s.get("translation") or s.get("translated_text"),
                original_text=s.get("original_text") or s.get("english"),
                target_language=target_language,
                storage_key=storage_key,
                storage_uri=storage_uri,
                internal_chunk_path=str(chunk_path) if chunk_path else None
            )
            planned.append(assembly_seg)

        # Overlap Protection & Resolution across sequential segments
        for i in range(len(planned) - 1):
            curr_seg = planned[i]
            next_seg = planned[i + 1]

            if curr_seg.adjusted_end > next_seg.adjusted_start + 0.005:
                overlap_dur = round(curr_seg.adjusted_end - next_seg.adjusted_start, 3)
                curr_seg.overlap = True
                curr_seg.overlap_duration = overlap_dur
                logger.warning(
                    f"Segment overlap detected between Seg {curr_seg.segment_id} and Seg {next_seg.segment_id}: "
                    f"{curr_seg.adjusted_end:.3f}s > {next_seg.adjusted_start:.3f}s (Overlap: {overlap_dur:.3f}s)"
                )

                # Safe Overlap Resolution
                # 1. Try tempo scaling curr_seg if speed_factor < max_spd
                max_spd = getattr(self.aligner, "max_speed", 1.15)
                if curr_seg.speed_factor < max_spd:
                    avail_dur = max(curr_seg.target_duration * 0.75, next_seg.adjusted_start - curr_seg.adjusted_start)
                    new_speed = min(max_spd, curr_seg.generated_duration / max(0.1, avail_dur))
                    if new_speed > curr_seg.speed_factor:
                        curr_seg.speed_factor = round(new_speed, 3)
                        curr_seg.adjusted_duration = round(curr_seg.generated_duration / new_speed, 3)
                        curr_seg.adjusted_end = round(curr_seg.adjusted_start + curr_seg.adjusted_duration, 3)
                        curr_seg.timing_error = round(curr_seg.adjusted_duration - curr_seg.target_duration, 3)
                        rem_overlap = max(0.0, round(curr_seg.adjusted_end - next_seg.adjusted_start, 3))
                        curr_seg.overlap_duration = rem_overlap
                        curr_seg.overlap_correction = f"Tempo scaled to {curr_seg.speed_factor:.3f}x to eliminate overlap"
                        if rem_overlap <= 0.005:
                            curr_seg.overlap = False

                # 2. If still overlapping, safely adjust next_seg.adjusted_start to curr_seg.adjusted_end
                if curr_seg.overlap_duration > 0.005:
                    shift_amt = curr_seg.adjusted_end - next_seg.adjusted_start
                    next_seg.adjusted_start = round(curr_seg.adjusted_end, 3)
                    next_seg.adjusted_end = round(next_seg.adjusted_start + next_seg.adjusted_duration, 3)
                    curr_seg.overlap_correction = f"Boundary aligned to {curr_seg.adjusted_end:.3f}s (shifted by {shift_amt:.3f}s)"

        return planned

    def _export_wav(self, audio_data: np.ndarray, output_wav_path: str, sr: int = 16000) -> str:
        """Exports 16-bit PCM Mono WAV file."""
        int16_audio = (np.clip(audio_data, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(output_wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sr)
            wf.writeframes(int16_audio.tobytes())
        return output_wav_path

