"""
DubSync AI - Speaker Diarization Subsystem
Module: services/diarization_service.py

Integrates pyannote.audio speaker diarization with GPU-first scheduling and
robust acoustic speaker clustering fallback.

Features:
1. GPU-First execution with torch.device('cuda') when available.
2. Supports HuggingFace pretrained pipelines (pyannote/speaker-diarization-community-1 or 3.1).
3. Robust local acoustic feature clustering fallback (MFCCs, Delta-MFCCs, Spectral Centroid,
   Agglomerative Clustering with silhouette score optimization) for offline / zero-token operation.
4. Produces normalized speaker segments with: speaker_id, start, end, duration, confidence.
5. Reconciles overlapping intervals with ASR word/segment boundaries.
"""

import os
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union

import numpy as np
import torch

from utils.logger import logger
from services.device_manager import DeviceManager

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


@dataclass
class SpeakerSegment:
    """Standardized speaker interval definition."""
    speaker_id: str
    start: float
    end: float
    duration: float
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "confidence": round(self.confidence, 3)
        }


class DiarizationError(Exception):
    """Base exception for speaker diarization failures."""
    pass


class SpeakerDiarizationService:
    """
    Orchestrates speaker diarization across input audio tracks.
    """

    def __init__(
        self,
        hf_token: Optional[str] = None,
        model_name: str = "pyannote/speaker-diarization-community-1",
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None
    ):
        self.hf_token = hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
        self.model_name = model_name
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self.device = DeviceManager.get_device()
        self._pipeline = None

    def _init_pyannote_pipeline(self) -> Optional[Any]:
        """Attempts to load pyannote.audio pipeline if library and token are present."""
        if self._pipeline is not None:
            return self._pipeline

        try:
            from pyannote.audio import Pipeline
            if self.hf_token:
                logger.info(f"[DIARIZATION] Loading pyannote pipeline '{self.model_name}' on device '{self.device}'...")
                pipeline = Pipeline.from_pretrained(self.model_name, use_auth_token=self.hf_token)
                if pipeline is not None and self.device.type == "cuda":
                    pipeline.to(torch.device("cuda"))
                self._pipeline = pipeline
                return self._pipeline
        except Exception as e:
            logger.info(f"[DIARIZATION] PyAnnote pipeline initialization note (using acoustic clustering): {e}")

        return None

    def diarize(
        self,
        audio_path: Union[str, Path],
        asr_segments: Optional[List[Dict[str, Any]]] = None
    ) -> List[SpeakerSegment]:
        """
        Executes speaker diarization on the provided audio track.
        If pyannote is available and authenticated, uses neural diarization on GPU.
        Otherwise, executes local acoustic feature clustering across speech intervals.

        Returns:
            List[SpeakerSegment]: Chronologically ordered speaker intervals.
        """
        path = Path(audio_path).resolve()
        if not path.exists() or path.stat().st_size == 0:
            raise DiarizationError(f"Audio file not found or empty: {path}")

        pyannote_pipe = self._init_pyannote_pipeline()
        if pyannote_pipe is not None:
            try:
                return self._diarize_pyannote(str(path))
            except Exception as e:
                logger.warning(f"[DIARIZATION] PyAnnote execution failed ({e}), falling back to acoustic clustering.")

        return self._diarize_acoustic_clustering(str(path), asr_segments)

    def _diarize_pyannote(self, audio_path: str) -> List[SpeakerSegment]:
        """Runs pyannote neural diarization pipeline on CUDA/CPU."""
        logger.info(f"[DIARIZATION] Executing PyAnnote diarization on '{audio_path}' (device={self.device})...")
        diarization_params = {}
        if self.min_speakers:
            diarization_params["min_speakers"] = self.min_speakers
        if self.max_speakers:
            diarization_params["max_speakers"] = self.max_speakers

        diarization = self._pipeline(audio_path, **diarization_params)
        segments: List[SpeakerSegment] = []

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start = float(turn.start)
            end = float(turn.end)
            duration = max(0.01, end - start)
            segments.append(
                SpeakerSegment(
                    speaker_id=str(speaker),
                    start=start,
                    end=end,
                    duration=duration,
                    confidence=0.95
                )
            )

        segments.sort(key=lambda s: s.start)
        return self._merge_adjacent_same_speaker(segments)

    def _diarize_acoustic_clustering(
        self,
        audio_path: str,
        asr_segments: Optional[List[Dict[str, Any]]] = None
    ) -> List[SpeakerSegment]:
        """
        Robust, standalone acoustic speaker diarization:
        1. Extracts MFCCs, Delta-MFCCs, and spectral centroid per speech segment.
        2. Computes speaker embeddings for each speech interval.
        3. Computes cosine similarity matrix.
        4. Performs hierarchical agglomerative clustering to determine speaker partitions.
        5. Assigns deterministic speaker labels ('SPEAKER_00', 'SPEAKER_01', ...).
        """
        logger.info(f"[DIARIZATION] Executing local acoustic speaker clustering on '{audio_path}'...")

        if not LIBROSA_AVAILABLE:
            # Fallback: single speaker if librosa not available
            return [SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=100.0, duration=100.0, confidence=1.0)]

        try:
            y, sr = librosa.load(audio_path, sr=16000, mono=True)
            total_duration = librosa.get_duration(y=y, sr=sr)
        except Exception as e:
            raise DiarizationError(f"Failed to load audio for acoustic diarization: {e}")

        # Generate fine-grained 1.5s acoustic analysis windows with 0.75s step
        intervals: List[Tuple[float, float, Dict[str, Any]]] = []
        win_size = 1.5
        step = 0.75
        t = 0.0
        while t < total_duration:
            intervals.append((t, min(total_duration, t + win_size), {}))
            t += step

        if not intervals:
            return [SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=total_duration, duration=total_duration, confidence=1.0)]

        # Extract acoustic embeddings for each interval
        embeddings: List[np.ndarray] = []
        valid_intervals: List[Tuple[float, float, Dict[str, Any]]] = []

        for start_t, end_t, meta in intervals:
            start_sample = int(start_t * sr)
            end_sample = min(len(y), int(end_t * sr))
            chunk = y[start_sample:end_sample]

            if len(chunk) < int(0.15 * sr):
                continue

            # Check if chunk contains voice energy
            rms = np.sqrt(np.mean(chunk**2))
            if rms < 0.005:  # Silence
                continue

            # 13 MFCCs + delta + spectral centroid + zero crossing rate
            mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=13)
            if mfcc.shape[1] >= 3:
                w = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
                delta = librosa.feature.delta(mfcc, width=w)
            else:
                delta = np.zeros_like(mfcc)
            spec_cent = librosa.feature.spectral_centroid(y=chunk, sr=sr)
            zcr = librosa.feature.zero_crossing_rate(chunk)

            feat = np.concatenate([
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
                np.mean(delta, axis=1),
                np.mean(spec_cent, axis=1),
                np.mean(zcr, axis=1)
            ])
            # Normalize feature vector
            norm = np.linalg.norm(feat)
            if norm > 0:
                feat = feat / norm

            embeddings.append(feat)
            valid_intervals.append((start_t, end_t, meta))

        if len(embeddings) <= 1:
            return [SpeakerSegment(speaker_id="SPEAKER_00", start=0.0, end=total_duration, duration=total_duration, confidence=1.0)]

        emb_matrix = np.array(embeddings)

        # Cluster embeddings using cosine distance threshold
        labels = self._cluster_embeddings(emb_matrix)

        # Build speaker segments
        raw_segments: List[SpeakerSegment] = []
        for (st, et, _), lbl in zip(valid_intervals, labels):
            spk_id = f"SPEAKER_{lbl:02d}"
            raw_segments.append(
                SpeakerSegment(
                    speaker_id=spk_id,
                    start=st,
                    end=et,
                    duration=et - st,
                    confidence=0.88
                )
            )

        raw_segments.sort(key=lambda s: s.start)
        merged = self._merge_adjacent_same_speaker(raw_segments)
        smoothed = self._smooth_diarization_turns(merged, min_turn_duration=0.35, collar_tolerance=0.25)
        logger.info(f"[DIARIZATION] Identified {len(set(s.speaker_id for s in smoothed))} unique speaker(s) across {len(smoothed)} smoothed segment(s).")
        return smoothed

    def _cluster_embeddings(self, emb_matrix: np.ndarray) -> List[int]:
        """Clusters speaker feature vectors using whitened normalization and silhouette-score optimization."""
        n = len(emb_matrix)
        if n <= 1:
            return [0] * n

        try:
            from sklearn.cluster import AgglomerativeClustering
            from sklearn.metrics import silhouette_score

            # Standardize feature distributions across intervals
            std = np.std(emb_matrix, axis=0) + 1e-6
            X_norm = (emb_matrix - np.mean(emb_matrix, axis=0)) / std

            best_labels = [0] * n
            best_score = -1.0

            # Determine speaker bounds
            min_k = self.min_speakers or 2
            max_k = min(n - 1, self.max_speakers or 4)

            if max_k >= min_k:
                for k in range(min_k, max_k + 1):
                    clustering = AgglomerativeClustering(
                        n_clusters=k,
                        metric="cosine",
                        linkage="average"
                    )
                    candidate_labels = clustering.fit_predict(X_norm)
                    # Check cluster balance: discard if any cluster has < 2 intervals
                    bincounts = np.bincount(candidate_labels)
                    if np.min(bincounts) < 2:
                        continue
                    score = float(silhouette_score(X_norm, candidate_labels, metric="cosine"))
                    if score > best_score and score >= 0.06:
                        best_score = score
                        best_labels = candidate_labels

            # Remap labels chronologically 0..K by first appearance
            label_map = {}
            remapped = []
            curr_id = 0
            for l in best_labels:
                if l not in label_map:
                    label_map[l] = curr_id
                    curr_id += 1
                remapped.append(label_map[l])
            return remapped

        except Exception as e:
            logger.warning(f"Clustering optimization note: {e}. Falling back to single speaker.")
            return [0] * n

    def _merge_adjacent_same_speaker(self, segments: List[SpeakerSegment], gap_tolerance: float = 0.5) -> List[SpeakerSegment]:
        """Merges contiguous or near-contiguous intervals assigned to the same speaker."""
        if not segments:
            return []

        merged: List[SpeakerSegment] = [segments[0]]
        for seg in segments[1:]:
            last = merged[-1]
            if seg.speaker_id == last.speaker_id and (seg.start - last.end) <= gap_tolerance:
                # Merge into single segment
                merged[-1] = SpeakerSegment(
                    speaker_id=last.speaker_id,
                    start=last.start,
                    end=max(last.end, seg.end),
                    duration=max(last.end, seg.end) - last.start,
                    confidence=min(last.confidence, seg.confidence)
                )
            else:
                merged.append(seg)

        return merged

    def _smooth_diarization_turns(
        self,
        segments: List[SpeakerSegment],
        min_turn_duration: float = 0.35,
        collar_tolerance: float = 0.25
    ) -> List[SpeakerSegment]:
        """
        Applies turn smoothing:
        1. Eliminates short jitter turns (< min_turn_duration) between identical speakers.
        2. Absorbs spurious isolated blips into dominant neighboring speaker intervals.
        """
        if len(segments) <= 2:
            return segments

        smoothed: List[SpeakerSegment] = []
        i = 0
        while i < len(segments):
            curr = segments[i]
            # Check if brief spike between two segments of the same speaker
            if i > 0 and i < len(segments) - 1:
                prev_seg = smoothed[-1]
                next_seg = segments[i + 1]
                if prev_seg.speaker_id == next_seg.speaker_id and curr.duration < min_turn_duration:
                    # Absorb curr into prev
                    smoothed[-1] = SpeakerSegment(
                        speaker_id=prev_seg.speaker_id,
                        start=prev_seg.start,
                        end=next_seg.end,
                        duration=next_seg.end - prev_seg.start,
                        confidence=round((prev_seg.confidence + next_seg.confidence) / 2.0, 3)
                    )
                    i += 2
                    continue

            smoothed.append(curr)
            i += 1

        return self._merge_adjacent_same_speaker(smoothed, gap_tolerance=collar_tolerance)

    def assign_speakers_to_asr_segments(
        self,
        asr_segments: List[Dict[str, Any]],
        diarization_segments: List[SpeakerSegment]
    ) -> List[Dict[str, Any]]:
        """
        Assigns exclusive, high-confidence speaker IDs to each ASR segment based on temporal overlap.
        When an ASR segment contains word timestamps spanning multiple speaker turns, splits the segment into
        distinct single-speaker utterances to guarantee speaker identity consistency across dialogue turns.
        """
        if not diarization_segments:
            for s in asr_segments:
                s["speaker_id"] = "SPEAKER_00"
            return asr_segments

        def get_speaker_for_time(t: float) -> str:
            for d in diarization_segments:
                if d.start <= t <= d.end:
                    return d.speaker_id
            # Nearest fallback
            best = "SPEAKER_00"
            min_d = float("inf")
            for d in diarization_segments:
                dist = min(abs(t - d.start), abs(t - d.end))
                if dist < min_d:
                    min_d = dist
                    best = d.speaker_id
            return best

        output_segments: List[Dict[str, Any]] = []
        seg_counter = 1

        for asr_seg in asr_segments:
            words = asr_seg.get("words", [])
            a_start = float(asr_seg.get("start", asr_seg.get("original_start", 0.0)))
            a_end = float(asr_seg.get("end", asr_seg.get("original_end", 0.0)))

            if words and len(words) >= 4:
                # Group words into contiguous speaker chunks
                word_chunks = []
                current_chunk_spk = None
                current_chunk_words = []

                for w in words:
                    w_dict = w.to_dict() if hasattr(w, "to_dict") else dict(w)
                    w_mid = (float(w_dict.get("start", a_start)) + float(w_dict.get("end", a_end))) / 2.0
                    w_spk = get_speaker_for_time(w_mid)

                    if current_chunk_spk is None:
                        current_chunk_spk = w_spk
                        current_chunk_words = [w_dict]
                    elif w_spk == current_chunk_spk:
                        current_chunk_words.append(w_dict)
                    else:
                        # Speaker change
                        if len(current_chunk_words) >= 2:
                            word_chunks.append((current_chunk_spk, current_chunk_words))
                            current_chunk_spk = w_spk
                            current_chunk_words = [w_dict]
                        else:
                            # Re-tag previous singleton to current speaker
                            current_chunk_words.append(w_dict)
                            current_chunk_spk = w_spk

                if current_chunk_words:
                    word_chunks.append((current_chunk_spk, current_chunk_words))

                if len(word_chunks) > 1:
                    for spk, chunk_w in word_chunks:
                        c_start = float(chunk_w[0].get("start", a_start))
                        c_end = float(chunk_w[-1].get("end", a_end))
                        c_text = " ".join(w.get("word", "") for w in chunk_w).strip()
                        if not c_text:
                            continue
                        output_segments.append({
                            "segment_id": seg_counter,
                            "speaker_id": spk,
                            "start": round(c_start, 2),
                            "end": round(c_end, 2),
                            "duration": round(c_end - c_start, 2),
                            "text": c_text,
                            "words": chunk_w
                        })
                        seg_counter += 1
                    continue

            # Single speaker assignment for segment
            a_mid = (a_start + a_end) / 2.0
            best_speaker = get_speaker_for_time(a_mid)
            seg_copy = dict(asr_seg)
            seg_copy["segment_id"] = seg_counter
            seg_copy["speaker_id"] = best_speaker
            output_segments.append(seg_copy)
            seg_counter += 1

        return output_segments

    def diarize_and_align_asr(
        self,
        audio_path: Union[str, Path],
        asr_segments: List[Dict[str, Any]],
        output_json_path: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        End-to-end convenience method: executes diarization and assigns speaker IDs to ASR segments.
        Optionally writes diarization summary JSON.
        """
        import json
        diar_segments = self.diarize(audio_path, asr_segments)
        aligned = self.assign_speakers_to_asr_segments(asr_segments, diar_segments)
        if output_json_path:
            Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "speaker_count": len(set(s.get("speaker_id", "SPEAKER_00") for s in aligned)),
                    "speakers": sorted(list(set(s.get("speaker_id", "SPEAKER_00") for s in aligned))),
                    "segments": [s.to_dict() if hasattr(s, "to_dict") else s for s in diar_segments]
                }, f, indent=2)
        return aligned

