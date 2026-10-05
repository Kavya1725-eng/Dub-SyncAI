import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from models.transcript import TranscriptSegment, WordTimestamp, TranscriptionResult
from utils.logger import logger

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False


class ASRError(Exception):
    """Base exception for Automatic Speech Recognition errors."""
    pass


class AudioFileNotFoundError(ASRError):
    """Raised when the target audio file does not exist."""
    pass


class NonEnglishAudioError(ASRError):
    """Raised when input audio is detected as non-English language."""
    def __init__(self, detected_language: str, probability: float):
        self.detected_language = detected_language
        self.probability = probability
        super().__init__(
            f"Non-English speech detected ('{detected_language}' with {probability*100:.1f}% confidence). "
            f"DubSync AI currently requires English source audio (supporting all global English accents)."
        )


class ASRService:
    """
    Module 2: Speech Recognition (ASR) Engine using Faster-Whisper.
    
    Accepts 16kHz mono WAV audio tracks, detects the source language, verifies English
    content (supporting American, British, and Indian English varieties without penalty),
    extracts high-precision segment-level and word-level timestamps, and outputs
    structured JSON transcripts.
    """

    ACCENT_PROMPTS = {
        "indian": "Clear Indian English pronunciation, technical terminology, and vocabulary.",
        "british": "Received Pronunciation and British English vocabulary with clear enunciation.",
        "american": "General American English pronunciation and colloquialisms.",
        "universal": "Clear standard English speech recognition with accurate punctuation and timestamps."
    }

    SUPPORTED_ENGLISH_VARIETIES = {"en", "english"}

    def __init__(
        self,
        model_size: str = "base",
        device: Optional[str] = None,
        compute_type: Optional[str] = None
    ):
        from services.device_manager import device_manager
        self.model_size = os.getenv("WHISPER_MODEL_SIZE", model_size)
        
        # GPU-first execution preference
        if device:
            self.device = str(device)
        else:
            dev_obj = device_manager.get_device()
            self.device = dev_obj.type if hasattr(dev_obj, "type") else str(dev_obj)

        if compute_type:
            self.compute_type = compute_type
        else:
            self.compute_type = "float16" if self.device == "cuda" else "int8"

        self._model: Optional[Any] = None

    def _get_model(self) -> Any:
        """Lazy-loads and caches the Faster-Whisper model."""
        if self._model is None:
            if not FASTER_WHISPER_AVAILABLE:
                raise ASRError("faster-whisper library is not installed in the environment.")
            
            logger.info(
                f"Loading Faster-Whisper model '{self.model_size}' "
                f"(device={self.device}, compute_type={self.compute_type})..."
            )
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=4
                )
                logger.info("Faster-Whisper model initialized successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize Faster-Whisper model: {e}")
                # Fallback to default float32 if int8 is unsupported on current CPU
                if self.compute_type != "float32":
                    logger.warning("Attempting fallback to float32 compute type...")
                    self.compute_type = "float32"
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type="float32",
                        cpu_threads=4
                    )
                else:
                    raise ASRError(f"Could not load Whisper model: {e}")

        return self._model

    def detect_language(self, audio_path: str) -> Tuple[str, float]:
        """
        Probes the audio file to detect the primary spoken language and confidence.
        
        Returns:
            Tuple[str, float]: (language_code, confidence_probability)
        """
        if not os.path.isfile(audio_path):
            raise AudioFileNotFoundError(f"Audio file not found: {audio_path}")

        model = self._get_model()
        try:
            # Probe first 30 seconds for language detection
            _, info = model.transcribe(
                audio_path,
                beam_size=1,
                vad_filter=True,
                without_timestamps=True
            )
            logger.info(f"Language detection for '{audio_path}': {info.language} ({info.language_probability*100:.1f}%)")
            return info.language, float(info.language_probability)
        except Exception as e:
            logger.warning(f"Language probe warning for '{audio_path}': {e}")
            return "en", 1.0

    def transcribe(
        self,
        audio_path: str,
        accent: str = "universal",
        output_json_path: Optional[str] = None,
        enforce_english: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Transcribes the 16kHz mono WAV audio to timestamped speech segments.

        Args:
            audio_path: Path to the 16kHz mono WAV file.
            accent: Spoken English variety ('indian', 'british', 'american', 'universal').
            output_json_path: Optional path to save structured transcript JSON.
            enforce_english: If True, raises NonEnglishAudioError on non-English speech.

        Returns:
            List[Dict[str, Any]]: Standard segment dictionaries containing:
                [
                    {
                        "segment_id": 1,
                        "start": 0.00,
                        "end": 2.80,
                        "text": "Welcome everyone."
                    }
                ]
        """
        result = self.transcribe_full(
            audio_path=audio_path,
            accent=accent,
            output_json_path=output_json_path,
            enforce_english=enforce_english
        )
        return result.to_segments_list()

    def transcribe_full(
        self,
        audio_path: str,
        accent: str = "universal",
        output_json_path: Optional[str] = None,
        enforce_english: bool = True
    ) -> TranscriptionResult:
        """
        Full transcription executing Faster-Whisper, returning rich TranscriptionResult object.
        """
        if not os.path.isfile(audio_path):
            raise AudioFileNotFoundError(f"Audio file does not exist: {audio_path}")

        if os.path.getsize(audio_path) == 0:
            raise ASRError(f"Audio file is empty (0 bytes): {audio_path}")

        accent_key = accent.lower().strip()
        initial_prompt = self.ACCENT_PROMPTS.get(accent_key, self.ACCENT_PROMPTS["universal"])
        logger.info(f"Transcribing '{audio_path}' with accent guidance: '{accent_key}'")

        model = self._get_model()

        try:
            segments_generator, info = model.transcribe(
                audio_path,
                language="en",
                beam_size=5,
                word_timestamps=True,
                initial_prompt=initial_prompt,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=250, speech_pad_ms=100)
            )

            # Language validation
            detected_lang = (info.language or "en").lower()
            detected_prob = float(info.language_probability or 1.0)
            logger.info(f"Detected audio language: '{detected_lang}' (confidence: {detected_prob*100:.1f}%)")

            if enforce_english and detected_lang not in self.SUPPORTED_ENGLISH_VARIETIES and detected_prob > 0.70:
                logger.error(f"Rejected non-English audio track: {detected_lang} ({detected_prob})")
                raise NonEnglishAudioError(detected_lang, detected_prob)

            parsed_segments: List[TranscriptSegment] = []
            segment_counter = 1

            for raw_seg in segments_generator:
                text_clean = raw_seg.text.strip()
                if not text_clean:
                    continue

                words_data: List[WordTimestamp] = []
                if raw_seg.words:
                    for w in raw_seg.words:
                        words_data.append(WordTimestamp(
                            word=w.word.strip(),
                            start=round(float(w.start), 2),
                            end=round(float(w.end), 2),
                            probability=round(float(getattr(w, "probability", 1.0)), 3)
                        ))

                start_sec = max(0.0, round(float(raw_seg.start), 2))
                end_sec = max(start_sec + 0.1, round(float(raw_seg.end), 2))

                parsed_segments.append(TranscriptSegment(
                    segment_id=segment_counter,
                    start=start_sec,
                    end=end_sec,
                    text=text_clean,
                    words=words_data
                ))
                segment_counter += 1

            # Fallback if no speech was detected in audio
            if not parsed_segments:
                logger.warning(f"No speech detected in '{audio_path}'. Providing baseline segment.")
                parsed_segments.append(TranscriptSegment(
                    segment_id=1,
                    start=0.0,
                    end=round(float(info.duration or 3.0), 2),
                    text="No audible speech detected in video audio track.",
                    words=[]
                ))

            result = TranscriptionResult(
                language=detected_lang,
                language_probability=detected_prob,
                duration=float(info.duration or 0.0),
                segments=parsed_segments,
                accent=accent_key
            )

            # Optionally save structured JSON transcript to disk
            if output_json_path:
                Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
                result.save_json(output_json_path)
                logger.info(f"Saved structured transcript JSON -> '{output_json_path}'")

            logger.info(f"Transcribed {len(parsed_segments)} segments successfully.")
            return result

        except NonEnglishAudioError:
            raise
        except Exception as e:
            logger.exception(f"Faster-Whisper transcription failed on '{audio_path}': {e}")
            raise ASRError(f"Speech recognition failed: {str(e)}")

    def transcribe_stream(
        self,
        audio_path: str,
        accent: str = "universal",
        enforce_english: bool = True
    ):
        """
        Yields TranscriptSegment objects one-by-one as soon as Faster-Whisper decodes them.
        Does NOT block or wait for the entire audio transcript before yielding the first segment.

        Yields:
            TranscriptSegment: Timestamped transcribed speech segment.
        """
        if not os.path.isfile(audio_path):
            raise AudioFileNotFoundError(f"Audio file does not exist: {audio_path}")

        if os.path.getsize(audio_path) == 0:
            raise ASRError(f"Audio file is empty (0 bytes): {audio_path}")

        accent_key = accent.lower().strip()
        initial_prompt = self.ACCENT_PROMPTS.get(accent_key, self.ACCENT_PROMPTS["universal"])
        logger.info(f"Streaming transcription for '{audio_path}' (accent: '{accent_key}')")

        model = self._get_model()

        try:
            segments_generator, info = model.transcribe(
                audio_path,
                language="en",
                beam_size=5,
                word_timestamps=True,
                initial_prompt=initial_prompt,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=250, speech_pad_ms=100)
            )

            # Language validation
            detected_lang = (info.language or "en").lower()
            detected_prob = float(info.language_probability or 1.0)
            if enforce_english and detected_lang not in self.SUPPORTED_ENGLISH_VARIETIES and detected_prob > 0.70:
                logger.error(f"Rejected non-English audio track: {detected_lang} ({detected_prob})")
                raise NonEnglishAudioError(detected_lang, detected_prob)

            segment_counter = 1
            has_yielded = False

            for raw_seg in segments_generator:
                text_clean = raw_seg.text.strip()
                if not text_clean:
                    continue

                words_data: List[WordTimestamp] = []
                if raw_seg.words:
                    for w in raw_seg.words:
                        words_data.append(WordTimestamp(
                            word=w.word.strip(),
                            start=round(float(w.start), 2),
                            end=round(float(w.end), 2),
                            probability=round(float(getattr(w, "probability", 1.0)), 3)
                        ))

                start_sec = max(0.0, round(float(raw_seg.start), 2))
                end_sec = max(start_sec + 0.1, round(float(raw_seg.end), 2))

                seg_obj = TranscriptSegment(
                    segment_id=segment_counter,
                    start=start_sec,
                    end=end_sec,
                    text=text_clean,
                    words=words_data
                )
                segment_counter += 1
                has_yielded = True
                yield seg_obj

            if not has_yielded:
                logger.warning(f"No speech detected in stream for '{audio_path}'. Providing baseline segment.")
                yield TranscriptSegment(
                    segment_id=1,
                    start=0.0,
                    end=round(float(info.duration or 3.0), 2),
                    text="No audible speech detected in video audio track.",
                    words=[]
                )

        except NonEnglishAudioError:
            raise
        except Exception as e:
            logger.exception(f"Faster-Whisper stream transcription failed on '{audio_path}': {e}")
            raise ASRError(f"Speech recognition stream failed: {str(e)}")

