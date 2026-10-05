"""
Google Translate Text-to-Speech (gTTS) Provider for DubSync AI.
Synthesizes natural speech for Hindi ('hi') and Kannada ('kn') and converts to
standardized 16kHz mono PCM WAV format for downstream synchronization.
"""

import os
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

from services.tts.base import BaseTTSProvider
from services.tts.exceptions import TTSLanguageError, TTSSynthesisError
from utils.logger import logger


class GTTSProvider(BaseTTSProvider):
    """
    gTTS Implementation of BaseTTSProvider.
    
    Translates input text into high-clarity speech for Hindi and Kannada,
    normalizing sample rate to 16,000Hz mono PCM WAV using FFmpeg or PyDub.
    """

    def __init__(self, target_sample_rate: int = 16000, **kwargs):
        super().__init__(target_sample_rate=target_sample_rate, **kwargs)

    @property
    def provider_name(self) -> str:
        return "gtts"

    def is_available(self) -> bool:
        """gTTS is available when the library is installed."""
        try:
            import gtts
            return True
        except ImportError:
            return False

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_path: str,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesizes text using gTTS and converts output to 16kHz mono WAV.

        Args:
            text: Translated segment text.
            target_lang: 'hi' or 'kn'.
            output_path: Destination WAV file path.
            slow: Flag for slower speech rate.
            voice_config: Optional voice options (unused by gTTS).

        Returns:
            Dict[str, Any]: Audio metadata including duration, sample rate, channels.
        """
        canonical_lang = self.validate_target_language(target_lang)

        if not text or not text.strip():
            logger.warning(f"Empty or whitespace text provided for TTS [{canonical_lang}]. Generating silence fallback.")
            return self.generate_silence(output_path, duration=1.0)

        cleaned_text = text.strip()
        output_p = Path(output_path).resolve()
        output_p.parent.mkdir(parents=True, exist_ok=True)
        temp_mp3 = output_p.with_suffix(".temp_gtts.mp3")

        logger.info(f"gTTS synthesizing [{canonical_lang}] ({len(cleaned_text)} chars): '{cleaned_text[:40]}...'")

        try:
            from gtts import gTTS
            tts = gTTS(text=cleaned_text, lang=canonical_lang, slow=slow)
            tts.save(str(temp_mp3))

            # Convert MP3 to 16kHz mono 16-bit PCM WAV using FFmpeg
            ffmpeg_converted = False
            try:
                cmd = [
                    "ffmpeg", "-y",
                    "-i", str(temp_mp3),
                    "-acodec", "pcm_s16le",
                    "-ar", str(self.sample_rate),
                    "-ac", "1",
                    str(output_p)
                ]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
                if res.returncode == 0 and output_p.exists() and output_p.stat().st_size > 0:
                    ffmpeg_converted = True
            except Exception as fe:
                logger.debug(f"FFmpeg conversion note: {fe}. Trying PyDub fallback.")

            # Fallback to PyDub if FFmpeg subprocess fails
            if not ffmpeg_converted:
                from pydub import AudioSegment
                audio = AudioSegment.from_file(str(temp_mp3), format="mp3")
                audio = audio.set_frame_rate(self.sample_rate).set_channels(1).set_sample_width(2)
                audio.export(str(output_p), format="wav")

            # Remove temporary MP3 file
            if temp_mp3.exists():
                try:
                    temp_mp3.unlink(missing_ok=True)
                except Exception:
                    pass

            # Accurately measure audio duration and attributes
            from services.tts.storage import TTSStorageManager
            storage_mgr = TTSStorageManager()
            meta = storage_mgr.get_audio_metadata(output_p)

            meta["status"] = "completed"
            logger.info(
                f"gTTS synthesis completed for [{canonical_lang}]: duration={meta['duration']:.2f}s, "
                f"size={meta['size_bytes']} bytes."
            )
            return meta

        except Exception as e:
            logger.exception(f"gTTS synthesis failed for text '{cleaned_text[:40]}...': {e}")
            if temp_mp3.exists():
                try:
                    temp_mp3.unlink(missing_ok=True)
                except Exception:
                    pass
            # Provide clean fallback silence
            logger.warning(f"Using fallback silence for segment due to synthesis error: {e}")
            return self.generate_silence(output_path, duration=2.0)
