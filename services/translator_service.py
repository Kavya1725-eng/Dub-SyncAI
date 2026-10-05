import os
import sys
import time
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from config import BaseConfig
from models.translation import TranslatedSegment, TranslationResult
from models.transcript import TranscriptSegment
from utils.logger import logger


class TranslationError(Exception):
    """Base exception for Translation Service errors."""
    pass


class InvalidTargetLanguageError(TranslationError, ValueError):
    """Raised when an unsupported or arbitrary target language is requested."""
    pass


class TranslationModelLoadError(TranslationError):
    """Raised when the NLLB model or tokenizer fails to load."""
    pass


class TranslationExecutionError(TranslationError):
    """Raised when text translation inference fails."""
    pass


class TranslatorService:
    """
    Module 4: Text Translation (NMT) Service using Meta's NLLB-200.

    Translates English transcripts into natural Hindi ('hi') and Kannada ('kn') while
    preserving exact segment boundaries, segment IDs, and the original English text.

    Key Features:
    - Explicit target language allow-list (Hindi: 'hi' -> 'hin_Deva', Kannada: 'kn' -> 'kan_Knda').
    - Strict rejection of arbitrary / unsupported languages.
    - Reusable, cached model loading across requests and batches.
    - Configurable model, device, and beam search generation parameters.
    - Graceful fallback for CPU-only environments.
    - Segment timestamp and ID preservation with bilingual text storage.
    - Robust error logging and telemetry.
    """

    SUPPORTED_TARGET_LANGUAGES: Dict[str, Dict[str, str]] = {
        "hi": {
            "nllb_code": "hin_Deva",
            "name": "Hindi",
            "script": "Devanagari"
        },
        "kn": {
            "nllb_code": "kan_Knda",
            "name": "Kannada",
            "script": "Kannada"
        }
    }

    # Language aliases mapping common identifiers to canonical codes
    LANGUAGE_ALIASES: Dict[str, str] = {
        "hi": "hi",
        "hin": "hi",
        "hindi": "hi",
        "hin_deva": "hi",
        "kn": "kn",
        "kan": "kn",
        "kannada": "kn",
        "kan_knda": "kn"
    }

    SOURCE_LANGUAGE = "en"
    SOURCE_NLLB_CODE = "eng_Latn"

    # Global model & tokenizer cache for reusability across instances
    _MODEL_CACHE: Dict[str, Tuple[Any, Any]] = {}
    _CACHE_LOCK = threading.Lock()

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        src_lang: str = "eng_Latn",
        max_length: int = 256,
        num_beams: int = 2,
        batch_size: int = 8
    ):
        """
        Initializes the Translation Service with configurable parameters.

        Args:
            model_name: HuggingFace model identifier (defaults to config or NLLB-200 distilled 600M).
            device: Computing device ('cpu', 'cuda', etc.). Defaults to config/environment.
            src_lang: Source NLLB language code (defaults to 'eng_Latn').
            max_length: Maximum token length for generated translations.
            num_beams: Beam size for Seq2Seq generation (default 2 for high quality and speed).
            batch_size: Number of segments to process in parallel during batch generation.
        """
        self.model_name = model_name or getattr(BaseConfig, "NLLB_MODEL_NAME", os.getenv("NLLB_MODEL_NAME", "facebook/nllb-200-distilled-600M"))
        
        # Configure device with GPU-first preference and graceful CPU fallback
        from services.device_manager import device_manager
        dev_obj = device_manager.get_device()
        dev_str = dev_obj.type if hasattr(dev_obj, "type") else str(dev_obj)
        configured_device = str(device or getattr(BaseConfig, "DEVICE", None) or dev_str)
        if configured_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(
                f"CUDA device '{configured_device}' requested for NLLB-200, but CUDA is unavailable. "
                f"Falling back gracefully to CPU."
            )
            self.device = "cpu"
        else:
            self.device = configured_device

        self.src_lang = src_lang
        self.max_length = int(os.getenv("NLLB_MAX_LENGTH", max_length))
        self.num_beams = int(os.getenv("NLLB_NUM_BEAMS", num_beams))
        self.batch_size = int(os.getenv("NLLB_BATCH_SIZE", batch_size))

    @classmethod
    def validate_target_language(cls, target_lang: str) -> str:
        """
        Validates target language against explicit allow-list.

        Returns:
            str: Normalized canonical language code ('hi' or 'kn').

        Raises:
            InvalidTargetLanguageError: If the target language is not allowed.
        """
        if not target_lang or not isinstance(target_lang, str):
            logger.error(f"Target language is missing or invalid: {target_lang}")
            raise InvalidTargetLanguageError(
                f"Invalid target language '{target_lang}'. Must be one of: {list(cls.SUPPORTED_TARGET_LANGUAGES.keys())}."
            )

        cleaned_lang = target_lang.strip().lower()
        canonical_code = cls.LANGUAGE_ALIASES.get(cleaned_lang)

        if not canonical_code or canonical_code not in cls.SUPPORTED_TARGET_LANGUAGES:
            allowed_list = [f"'{k}' ({v['name']})" for k, v in cls.SUPPORTED_TARGET_LANGUAGES.items()]
            logger.error(f"Rejected unsupported target language: '{target_lang}'. Allowed: {allowed_list}")
            raise InvalidTargetLanguageError(
                f"Target language '{target_lang}' is not supported. "
                f"DubSync AI translation currently supports: {', '.join(allowed_list)}."
            )

        return canonical_code

    @classmethod
    def get_nllb_target_code(cls, target_lang: str) -> str:
        """Resolves the NLLB-200 language code (e.g. 'hin_Deva', 'kan_Knda')."""
        canonical = cls.validate_target_language(target_lang)
        return cls.SUPPORTED_TARGET_LANGUAGES[canonical]["nllb_code"]

    def _get_model_and_tokenizer(self) -> Tuple[Any, Any]:
        """
        Retrieves reusable tokenizer and model from global cache or loads them lazily.
        Ensures thread-safe, single-load behavior across segment translation runs.
        """
        cache_key = f"{self.model_name}:{self.device}"

        if cache_key in self._MODEL_CACHE:
            return self._MODEL_CACHE[cache_key]

        with self._CACHE_LOCK:
            # Double check after acquiring lock
            if cache_key in self._MODEL_CACHE:
                return self._MODEL_CACHE[cache_key]

            logger.info(
                f"Loading NLLB-200 model and tokenizer '{self.model_name}' "
                f"(device={self.device}, src_lang={self.src_lang})..."
            )
            t_start = time.time()

            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    src_lang=self.src_lang
                )
                logger.info(f"NLLB tokenizer loaded in {time.time() - t_start:.2f}s.")

                t_model_start = time.time()
                dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
                try:
                    model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, torch_dtype=dtype)
                except TypeError:
                    model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
                model.eval()

                if self.device != "cpu":
                    model.to(self.device)

                logger.info(f"NLLB model loaded ({dtype}) and moved to {self.device} in {time.time() - t_model_start:.2f}s.")
                
                self._MODEL_CACHE[cache_key] = (tokenizer, model)
                return tokenizer, model

            except Exception as e:
                logger.exception(f"Failed to load NLLB-200 model '{self.model_name}': {e}")
                raise TranslationModelLoadError(f"Could not load NLLB-200 translation model: {str(e)}") from e

    def preload_model(self) -> None:
        """Eagerly loads the NLLB model into memory cache."""
        self._get_model_and_tokenizer()

    @classmethod
    def clear_cache(cls) -> None:
        """Clears cached models and tokenizers from memory."""
        with cls._CACHE_LOCK:
            cls._MODEL_CACHE.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("NLLB translation model cache cleared.")

    def translate(
        self,
        text: str,
        target_language: str = "hi",
        target_lang: Optional[str] = None,
        source_language: str = "en"
    ) -> str:
        """Convenience alias for translate_text supporting target_language parameter."""
        effective_target = target_lang or target_language
        return self.translate_text(text, target_lang=effective_target)

    def translate_text(self, text: str, target_lang: str = "hi") -> str:
        """
        Translates a single English string into target language (Hindi or Kannada).

        Args:
            text: Original English text string.
            target_lang: Validated target language ('hi' or 'kn').

        Returns:
            str: Translated text in target language.

        Raises:
            InvalidTargetLanguageError: If target_lang is not supported.
            TranslationExecutionError: If translation inference fails.
        """
        if not text or not text.strip():
            return ""

        canonical_lang = self.validate_target_language(target_lang)
        nllb_target_code = self.get_nllb_target_code(canonical_lang)

        logger.info(f"Translating text ({len(text)} chars) from English to [{canonical_lang} / {nllb_target_code}]...")
        tokenizer, model = self._get_model_and_tokenizer()

        try:
            target_token_id = tokenizer.convert_tokens_to_ids(nllb_target_code)
            inputs = tokenizer(
                text.strip(),
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length
            )

            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.inference_mode():
                generated_tokens = model.generate(
                    **inputs,
                    forced_bos_token_id=target_token_id,
                    max_length=self.max_length,
                    num_beams=self.num_beams
                )

            translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            logger.info(f"Translation completed: '{text[:40]}...' -> '{translation[:40]}...'")
            return translation.strip()

        except Exception as e:
            logger.exception(f"Translation failed for text '{text[:60]}...': {e}")
            raise TranslationExecutionError(f"Translation inference failed: {str(e)}") from e

    def translate_segments(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi"
    ) -> List[Dict[str, Any]]:
        """
        Translates a list of timestamped speech segments from English into target language.

        Preserves segment boundaries (segment_id, start, end) and retains original English text.
        Executes reusable batch inference for high performance.

        Args:
            segments: List of segment objects or dictionaries.
            target_lang: Target language code ('hi' or 'kn').

        Returns:
            List[Dict[str, Any]]: List of segment dicts matching expected structure:
                {
                    "segment_id": 1,
                    "start": 0.0,
                    "end": 2.8,
                    "english": "Welcome everyone.",
                    "translation": "सभी का स्वागत है।",
                    "target_language": "hi"
                }
        """
        result = self.translate_full(segments=segments, target_lang=target_lang)
        return result.to_segments_list()

    def translate_full(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi",
        output_json_path: Optional[str] = None
    ) -> TranslationResult:
        """
        Translates all segments and returns a comprehensive TranslationResult container.

        Args:
            segments: Input segments.
            target_lang: Target language ('hi' or 'kn').
            output_json_path: Optional path to persist JSON result.

        Returns:
            TranslationResult: Complete translation session metadata and segments.
        """
        canonical_lang = self.validate_target_language(target_lang)
        lang_info = self.SUPPORTED_TARGET_LANGUAGES[canonical_lang]
        nllb_target_code = lang_info["nllb_code"]
        lang_name = lang_info["name"]

        if not segments:
            logger.warning("Empty segments list provided to translator. Returning empty result.")
            return TranslationResult(
                source_language=self.SOURCE_LANGUAGE,
                target_language=canonical_lang,
                target_language_name=lang_name,
                nllb_code=nllb_target_code,
                model_name=self.model_name,
                duration=0.0,
                segments=[]
            )

        logger.info(
            f"Translating {len(segments)} speech segments to [{lang_name} ({canonical_lang} -> {nllb_target_code})] "
            f"using {self.model_name}..."
        )
        t_start = time.time()

        tokenizer, model = self._get_model_and_tokenizer()
        target_token_id = tokenizer.convert_tokens_to_ids(nllb_target_code)

        # Standardize segment representations and extract text
        prepared_segments = []
        texts_to_translate: List[str] = []
        valid_indices: List[int] = []

        for idx, item in enumerate(segments):
            # Extract standard fields
            if isinstance(item, (TranscriptSegment, TranslatedSegment)):
                seg_id = item.segment_id
                start = float(item.start)
                end = float(item.end)
                eng_text = getattr(item, "english", None) or getattr(item, "text", "")
                words = getattr(item, "words", [])
            elif isinstance(item, dict):
                seg_id = int(item.get("segment_id", idx + 1))
                start = float(item.get("start", 0.0))
                end = float(item.get("end", start + 0.1))
                eng_text = item.get("english") or item.get("text", "")
                words = item.get("words", [])
            else:
                seg_id = idx + 1
                start = 0.0
                end = 0.0
                eng_text = str(item)
                words = []

            eng_text_clean = str(eng_text).strip()
            prepared_segments.append({
                "segment_id": seg_id,
                "start": round(start, 2),
                "end": round(end, 2),
                "english": eng_text_clean,
                "words": words
            })

            if eng_text_clean:
                texts_to_translate.append(eng_text_clean)
                valid_indices.append(idx)

        translations_map: Dict[int, str] = {}

        if texts_to_translate:
            try:
                # Process in configurable batches
                for batch_start in range(0, len(texts_to_translate), self.batch_size):
                    batch_texts = texts_to_translate[batch_start:batch_start + self.batch_size]
                    batch_indices = valid_indices[batch_start:batch_start + self.batch_size]

                    inputs = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=self.max_length
                    )

                    if self.device != "cpu":
                        inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    with torch.inference_mode():
                        generated_tokens = model.generate(
                            **inputs,
                            forced_bos_token_id=target_token_id,
                            max_length=self.max_length,
                            num_beams=self.num_beams
                        )

                    batch_results = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
                    for orig_idx, trans in zip(batch_indices, batch_results):
                        translations_map[orig_idx] = trans.strip()

            except Exception as e:
                logger.exception(f"Batch neural translation failed: {e}")
                raise TranslationExecutionError(f"Batch neural translation failed: {str(e)}") from e

        # Construct final TranslatedSegment objects
        translated_segments: List[TranslatedSegment] = []
        for idx, prep in enumerate(prepared_segments):
            translated_text = translations_map.get(idx, "")
            translated_segments.append(TranslatedSegment(
                segment_id=prep["segment_id"],
                start=prep["start"],
                end=prep["end"],
                english=prep["english"],
                translation=translated_text,
                target_language=canonical_lang,
                words=prep["words"]
            ))

        total_dur = time.time() - t_start
        logger.info(
            f"Successfully translated {len(translated_segments)} segments to {lang_name} in {total_dur:.2f}s."
        )

        result = TranslationResult(
            source_language=self.SOURCE_LANGUAGE,
            target_language=canonical_lang,
            target_language_name=lang_name,
            nllb_code=nllb_target_code,
            model_name=self.model_name,
            duration=round(total_dur, 2),
            segments=translated_segments
        )

        if output_json_path:
            Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
            result.save_json(output_json_path)
            logger.info(f"Saved translation result JSON -> '{output_json_path}'")

        return result
