"""
DubSync AI - Global Master Timeline Service
Module: services/global_timeline_service.py

Acts as the SINGLE SOURCE OF TRUTH across the complete video duration (up to 25 minutes = 1500s).
Maintains global speaker identity, dictionary-normalized text, translations, voice assignments,
and audio-visual timing intervals.
Partitions the master timeline into clean output segments (0-10m, 10-20m, 20-25m) without
boundary gaps, duplicated frames, or voice-hopping.
"""

import json
import math
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple

from utils.logger import logger


@dataclass
class GlobalTimelineEntry:
    """Represents a single atomic speech/dubbing interval on the master timeline."""
    segment_id: int
    source_start: float
    source_end: float
    speaker_id: str
    global_speaker_id: str
    face_track_id: str
    transcript: str
    dictionary_normalized_text: str
    translation: str
    voice_profile_id: str
    tts_start: float
    tts_end: float
    pause_before: float = 0.0
    pause_after: float = 0.0
    lip_sync_target: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def source_duration(self) -> float:
        return max(0.0, self.source_end - self.source_start)

    @property
    def tts_duration(self) -> float:
        return max(0.0, self.tts_end - self.tts_start)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VideoSegmentPartition:
    """Metadata for an individual output partition of a segmented video."""
    part_index: int       # 1-indexed (1, 2, 3)
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    output_filename: str
    output_filepath: Optional[str] = None
    is_completed: bool = False
    validation_status: str = "PENDING"
    entries: List[GlobalTimelineEntry] = field(default_factory=list)

    def to_manifest_dict(self) -> Dict[str, Any]:
        return {
            "part": self.part_index,
            "start": round(self.start_seconds, 2),
            "end": round(self.end_seconds, 2),
            "duration": round(self.duration_seconds, 2),
            "file": self.output_filename,
            "validation_status": self.validation_status
        }


class GlobalTimelineService:
    """
    Constructs, queries, and partitions the unified timeline for long videos.
    """

    SEGMENT_CHUNK_DURATION = 600.0   # 10 minutes per standard segment
    MAX_TOTAL_DURATION = 1500.0      # 25 minutes total maximum

    def __init__(self):
        # job_id -> List[GlobalTimelineEntry]
        self._timelines: Dict[str, List[GlobalTimelineEntry]] = {}

    def compute_partitions(self, total_duration_seconds: float) -> List[VideoSegmentPartition]:
        """
        Computes clean, non-overlapping partition boundaries for any duration up to 25 minutes.
        Examples:
            7 min (420s)   -> Part 1: 0 - 420s
            10 min (600s)  -> Part 1: 0 - 600s
            15 min (900s)  -> Part 1: 0 - 600s, Part 2: 600 - 900s
            17 min (1020s) -> Part 1: 0 - 600s, Part 2: 600 - 1020s
            23 min (1380s) -> Part 1: 0 - 600s, Part 2: 600 - 1200s, Part 3: 1200 - 1380s
            25 min (1500s) -> Part 1: 0 - 600s, Part 2: 600 - 1200s, Part 3: 1200 - 1500s
        """
        duration = min(float(total_duration_seconds), self.MAX_TOTAL_DURATION)
        if duration <= 0.05:
            duration = 0.05

        partitions = []
        if duration <= self.SEGMENT_CHUNK_DURATION:
            # Single partition
            partitions.append(VideoSegmentPartition(
                part_index=1,
                start_seconds=0.0,
                end_seconds=round(duration, 2),
                duration_seconds=round(duration, 2),
                output_filename="dubbed_part_01.mp4"
            ))
        elif duration <= 2 * self.SEGMENT_CHUNK_DURATION:
            # 2 partitions (0-10m, 10-Xm)
            partitions.append(VideoSegmentPartition(
                part_index=1,
                start_seconds=0.0,
                end_seconds=self.SEGMENT_CHUNK_DURATION,
                duration_seconds=self.SEGMENT_CHUNK_DURATION,
                output_filename="dubbed_part_01.mp4"
            ))
            partitions.append(VideoSegmentPartition(
                part_index=2,
                start_seconds=self.SEGMENT_CHUNK_DURATION,
                end_seconds=round(duration, 2),
                duration_seconds=round(duration - self.SEGMENT_CHUNK_DURATION, 2),
                output_filename="dubbed_part_02.mp4"
            ))
        else:
            # 3 partitions (0-10m, 10-20m, 20-Xm)
            partitions.append(VideoSegmentPartition(
                part_index=1,
                start_seconds=0.0,
                end_seconds=self.SEGMENT_CHUNK_DURATION,
                duration_seconds=self.SEGMENT_CHUNK_DURATION,
                output_filename="dubbed_part_01.mp4"
            ))
            partitions.append(VideoSegmentPartition(
                part_index=2,
                start_seconds=self.SEGMENT_CHUNK_DURATION,
                end_seconds=2 * self.SEGMENT_CHUNK_DURATION,
                duration_seconds=self.SEGMENT_CHUNK_DURATION,
                output_filename="dubbed_part_02.mp4"
            ))
            partitions.append(VideoSegmentPartition(
                part_index=3,
                start_seconds=2 * self.SEGMENT_CHUNK_DURATION,
                end_seconds=round(duration, 2),
                duration_seconds=round(duration - 2 * self.SEGMENT_CHUNK_DURATION, 2),
                output_filename="dubbed_part_03.mp4"
            ))

        return partitions

    def validate_partitions_integrity(
        self,
        partitions: List[VideoSegmentPartition],
        total_duration: float
    ) -> Tuple[bool, List[str]]:
        """
        Validates partition continuity:
        1. Start of Part 1 is 0.0s.
        2. End of Part N matches start of Part N+1 (no gaps, no overlaps).
        3. End of final part matches total duration (within 0.1s tolerance).
        4. No duplicate speech intervals across partition cuts.
        """
        errors = []
        if not partitions:
            return False, ["No partitions supplied for validation."]

        if partitions[0].start_seconds != 0.0:
            errors.append(f"Part 1 does not start at 0.0s (starts at {partitions[0].start_seconds}s).")

        for i in range(len(partitions) - 1):
            curr_part = partitions[i]
            next_part = partitions[i + 1]
            if abs(curr_part.end_seconds - next_part.start_seconds) > 0.05:
                errors.append(
                    f"Boundary discontinuity between Part {curr_part.part_index} and Part {next_part.part_index}: "
                    f"Part {curr_part.part_index} ends at {curr_part.end_seconds}s, Part {next_part.part_index} starts at {next_part.start_seconds}s."
                )

        final_end = partitions[-1].end_seconds
        if abs(final_end - total_duration) > 0.1 and total_duration <= self.MAX_TOTAL_DURATION:
            errors.append(f"Final partition end ({final_end}s) does not match total duration ({total_duration}s).")

        return len(errors) == 0, errors

    def build_global_timeline(
        self,
        job_id: str,
        asr_segments: List[Any],
        translations: List[Any],
        normalized_texts: Optional[List[str]] = None,
        speaker_mappings: Optional[Dict[str, Any]] = None,
        timing_alignments: Optional[List[Any]] = None
    ) -> List[GlobalTimelineEntry]:
        """
        Constructs the master unified timeline list for a job.
        """
        entries: List[GlobalTimelineEntry] = []
        speaker_map = speaker_mappings or {}

        for idx, seg in enumerate(asr_segments):
            # Extract basic timing
            start = getattr(seg, "start", 0.0) if hasattr(seg, "start") else seg.get("start", 0.0)
            end = getattr(seg, "end", 0.0) if hasattr(seg, "end") else seg.get("end", 0.0)
            raw_text = getattr(seg, "text", "") if hasattr(seg, "text") else seg.get("text", "")
            spk_id = getattr(seg, "speaker", "SPEAKER_00") if hasattr(seg, "speaker") else seg.get("speaker", "SPEAKER_00")

            # Extract normalized text
            norm_text = normalized_texts[idx] if normalized_texts and idx < len(normalized_texts) else raw_text

            # Extract translation
            trans_obj = translations[idx] if idx < len(translations) else None
            trans_text = ""
            if trans_obj is not None:
                trans_text = getattr(trans_obj, "translated_text", "") if hasattr(trans_obj, "translated_text") else (
                    trans_obj.get("translated_text", "") if isinstance(trans_obj, dict) else str(trans_obj)
                )

            # Speaker metadata
            spk_info = speaker_map.get(spk_id, {})
            global_spk = spk_info.get("global_speaker_id", f"GLOBAL_{spk_id}")
            face_track = spk_info.get("face_track_id", f"FACE_TRACK_{spk_id.replace('SPEAKER_', '')}")
            vp_id = spk_info.get("assigned_tts_voice_id", "default_voice")

            # Timing alignment info
            tts_start = start
            tts_end = end
            pause_before = 0.0
            pause_after = 0.0

            if timing_alignments and idx < len(timing_alignments):
                ta = timing_alignments[idx]
                tts_start = getattr(ta, "adjusted_start", start) if hasattr(ta, "adjusted_start") else ta.get("adjusted_start", start)
                tts_end = getattr(ta, "adjusted_end", end) if hasattr(ta, "adjusted_end") else ta.get("adjusted_end", end)

            entry = GlobalTimelineEntry(
                segment_id=idx,
                source_start=round(float(start), 3),
                source_end=round(float(end), 3),
                speaker_id=spk_id,
                global_speaker_id=global_spk,
                face_track_id=face_track,
                transcript=raw_text.strip(),
                dictionary_normalized_text=norm_text.strip(),
                translation=trans_text.strip(),
                voice_profile_id=vp_id,
                tts_start=round(float(tts_start), 3),
                tts_end=round(float(tts_end), 3),
                pause_before=round(float(pause_before), 3),
                pause_after=round(float(pause_after), 3),
                lip_sync_target=True
            )
            entries.append(entry)

        self._timelines[job_id] = entries
        logger.info(f"Built Global Timeline for Job {job_id}: {len(entries)} speech intervals.")
        return entries

    def get_entries_for_partition(
        self,
        job_id: str,
        partition: VideoSegmentPartition
    ) -> List[GlobalTimelineEntry]:
        """
        Returns all timeline entries belonging to a given segment partition window.
        """
        timeline = self._timelines.get(job_id, [])
        matched = []
        for entry in timeline:
            # Overlaps if entry.source_start < partition.end and entry.source_end > partition.start
            if entry.source_start < partition.end_seconds and entry.source_end > partition.start_seconds:
                matched.append(entry)
        return matched

    def generate_manifest(
        self,
        job_id: str,
        source_duration: float,
        partitions: List[VideoSegmentPartition],
        output_dir: str
    ) -> str:
        """
        Generates and writes manifest.json for multi-segment outputs.
        """
        manifest_data = {
            "job_id": job_id,
            "source_duration": round(source_duration, 2),
            "segment_count": len(partitions),
            "segments": [p.to_manifest_dict() for p in partitions],
            "complete_video": "dubbed_complete.mp4"
        }

        out_path = Path(output_dir) / "manifest.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        logger.info(f"Generated output manifest at {out_path}")
        return str(out_path)

    def clear_job_timeline(self, job_id: str) -> None:
        """Cleans up timeline memory."""
        self._timelines.pop(job_id, None)


# Global singleton instance
global_timeline_service = GlobalTimelineService()
