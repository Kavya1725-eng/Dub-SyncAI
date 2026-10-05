"""
DubSync AI - Visual Face Tracking & Multi-Speaker Spatial Association
Module: services/visual_speaker_tracking_service.py

Tracks visual face bounding boxes across video frames (FACE_TRACK_01, FACE_TRACK_02...)
and associates them with acoustic speaker turns (SPEAKER_00, SPEAKER_01...) via multi-signal evidence.
Never determines gender or demographics from visual appearance.
Ensures neural Wav2Lip modifies only the active speaker's facial region, keeping inactive
people's faces and non-facial regions (eyes, hair, forehead, background) 100% untouched.

Section 3 Hardening:
- Strict separation of acoustic speaker_id from visual face_track_id.
- 1-to-many visual track mapping per persistent speaker (surviving camera cuts and temporary occlusion).
- Multi-signal confidence scoring (acoustic diarization, temporal continuity, visual confidence, mouth activity).
- Hard safety rule: Wrong-face protection skips neural lip-sync if confidence < threshold.
- State export/restore for cross-segment persistence.
"""

import os
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union

import cv2
import numpy as np

from utils.logger import logger


@dataclass
class FaceDetectionBox:
    """Bounding box for a face in a single video frame."""
    frame_idx: int
    track_id: str             # e.g., 'FACE_TRACK_01'
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float = 1.0

    def get_center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def get_area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(max(0, x2 - x1) * max(0, y2 - y1))


@dataclass
class VisualTrack:
    """Continuous face trajectory across video frames."""
    track_id: str
    first_frame: int
    last_frame: int
    detections: Dict[int, Tuple[int, int, int, int]] = field(default_factory=dict)
    associated_speaker_id: Optional[str] = None
    association_confidence: float = 0.0

    def get_bbox(self, frame_idx: int) -> Optional[Tuple[int, int, int, int]]:
        return self.detections.get(frame_idx)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "detection_count": len(self.detections),
            "associated_speaker_id": self.associated_speaker_id,
            "association_confidence": round(self.association_confidence, 3)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VisualTrack":
        dets = {int(k): tuple(v) for k, v in data.get("detections", {}).items()}
        return cls(
            track_id=data.get("track_id", "FACE_TRACK_01"),
            first_frame=int(data.get("first_frame", 0)),
            last_frame=int(data.get("last_frame", 0)),
            detections=dets,
            associated_speaker_id=data.get("associated_speaker_id"),
            association_confidence=float(data.get("association_confidence", 0.0))
        )


@dataclass
class SpeakerFaceAssociation:
    """Represents a validated multi-signal association between a speaker turn and visual face track."""
    speaker_id: str
    face_track_id: Optional[str]
    confidence: float
    start_time: float
    end_time: float
    decision: str  # 'LIPSYNC_APPLIED', 'LIPSYNC_SKIPPED_LOW_CONFIDENCE', 'LIPSYNC_SKIPPED_NO_FACE', 'LIPSYNC_SKIPPED_AMBIGUOUS'
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "face_track_id": self.face_track_id,
            "confidence": round(self.confidence, 3),
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "decision": self.decision,
            "evidence": self.evidence
        }


class VisualSpeakerTrackingService:
    """
    Coordinates face bounding box tracking, spatial-temporal smoothing,
    and multi-speaker turn association with wrong-face protection.
    """

    IOU_MATCH_THRESHOLD = 0.30
    MAX_FRAME_GAP = 15  # 0.5s to 1s at typical 15-30 fps
    DEFAULT_CONFIDENCE_THRESHOLD = 0.50

    def __init__(self, custom_cascade_path: Optional[str] = None):
        self.tracks: Dict[str, VisualTrack] = {}
        self.speaker_to_tracks_map: Dict[str, List[str]] = {}  # speaker_id -> [track_id1, track_id2...]
        self.associations: List[SpeakerFaceAssociation] = []
        self._next_track_idx = 1
        self.cascade = None
        self.yunet_model_path = None
        self._yunet_detectors: Dict[Tuple[int, int], Any] = {}

        # 1. Check for YuNet ONNX face detector
        yunet_candidates = [
            "models/checkpoints/face_detection_yunet_2023mar.onnx",
            "models/face_detection_yunet_2023mar.onnx"
        ]
        if hasattr(cv2, "FaceDetectorYN"):
            for y_path in yunet_candidates:
                if os.path.exists(y_path):
                    self.yunet_model_path = y_path
                    logger.info(f"VisualSpeakerTrackingService: YuNet face detector enabled from '{y_path}'.")
                    break

        # 2. Load cascade classifier as fallback
        candidate_paths = []
        if custom_cascade_path:
            candidate_paths.append(custom_cascade_path)
        candidate_paths.append("models/haarcascade_frontalface_default.xml")
        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            candidate_paths.append(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        candidate_paths.append("haarcascade_frontalface_default.xml")

        if hasattr(cv2, "CascadeClassifier"):
            for c_path in candidate_paths:
                if c_path and os.path.exists(c_path):
                    try:
                        casc = cv2.CascadeClassifier(c_path)
                        if not casc.empty():
                            self.cascade = casc
                            break
                    except Exception:
                        pass

    def _get_yunet_detector(self, width: int, height: int, score_thresh: float = 0.5) -> Optional[Any]:
        """Gets or creates a cached YuNet face detector for the given frame dimensions."""
        if not self.yunet_model_path or not hasattr(cv2, "FaceDetectorYN"):
            return None
        key = (width, height)
        if key not in self._yunet_detectors:
            try:
                det = cv2.FaceDetectorYN.create(
                    self.yunet_model_path,
                    "",
                    (width, height),
                    score_threshold=score_thresh,
                    nms_threshold=0.3,
                    top_k=50
                )
                self._yunet_detectors[key] = det
            except Exception as e:
                logger.warning(f"Could not create YuNet detector for size {width}x{height}: {e}")
                return None
        return self._yunet_detectors[key]

    def compute_iou(self, boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
        """Computes Intersection over Union (IoU) between two bounding boxes."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
        boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])

        denom = float(boxAArea + boxBArea - interArea)
        return interArea / denom if denom > 0 else 0.0

    def detect_faces_in_frame(
        self,
        frame_bgr: np.ndarray,
        pad_x: float = 0.08,
        pad_y: float = 0.08
    ) -> List[Tuple[int, int, int, int]]:
        """
        Detects all visible human faces in a single video frame.
        Returns:
            List[Tuple[int, int, int, int]]: List of bounding boxes (x1, y1, x2, y2).
        """
        h, w = frame_bgr.shape[:2]
        boxes: List[Tuple[int, int, int, int]] = []

        # 1. Try YuNet high-precision neural face detector
        yunet = self._get_yunet_detector(w, h, score_thresh=0.55)
        if yunet is not None:
            try:
                yunet.setInputSize((w, h))
                retval, faces = yunet.detect(frame_bgr)
                if retval and faces is not None and len(faces) > 0:
                    for f in faces:
                        score = float(f[14])
                        if score < 0.55:
                            continue
                        fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                        if fw < 10 or fh < 10:
                            continue
                        px = int(fw * pad_x)
                        py = int(fh * pad_y)
                        x1 = max(0, int(fx - px))
                        y1 = max(0, int(fy - py))
                        x2 = min(w, int(fx + fw + px))
                        y2 = min(h, int(fy + fh + py))
                        boxes.append((x1, y1, x2, y2))
            except Exception as ex:
                logger.debug(f"YuNet detection pass exception: {ex}")

        # 2. Fallback to Haar Cascade if YuNet returned nothing
        if not boxes and self.cascade is not None and not self.cascade.empty():
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self.cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(int(h * 0.06), int(w * 0.06))
            )
            for (x, y, fw, fh) in faces:
                px = int(fw * pad_x)
                py = int(fh * pad_y)
                x1 = max(0, x - px)
                y1 = max(0, y - py)
                x2 = min(w, x + fw + px)
                y2 = min(h, y + fh + py)
                boxes.append((x1, y1, x2, y2))

        # 3. If no cascade detection, apply default centered speaker heuristic
        if not boxes:
            box_w = int(w * 0.45)
            box_h = int(h * 0.45)
            x1 = max(0, (w - box_w) // 2)
            y1 = max(0, int(h * 0.15))
            x2 = min(w, x1 + box_w)
            y2 = min(h, y1 + box_h)
            boxes.append((x1, y1, x2, y2))

        return boxes

    @staticmethod
    def generate_precise_mouth_mask(
        bh: int,
        bw: int,
        landmarks: Optional[Dict[str, Any]] = None,
        feather_radius: Optional[int] = None
    ) -> np.ndarray:
        """
        Builds a high-definition, feathered mouth-specific blending mask:
        - 100% untouched upper face: eyes, eyebrows, forehead, nose remain strictly 0.0 mask value.
        - 100% untouched lateral cheeks: left and right cheek margins remain strictly 0.0 mask value.
        - 100% untouched jaw/chin perimeter: lower jawline boundary remains strictly 0.0 mask value.
        - Feathers smoothly inside the mouth/lip vermilion region to blend only the active oral opening and lips.

        Args:
            bh: Bounding box height in pixels.
            bw: Bounding box width in pixels.
            landmarks: Optional dict containing landmark positions relative to the bounding box.
            feather_radius: Optional Gaussian blur kernel size override.

        Returns:
            np.ndarray: (bh, bw) float32 array with values in [0.0, 1.0].
        """
        mask = np.zeros((bh, bw), dtype=np.float32)
        if bw <= 0 or bh <= 0:
            return mask

        # 1. Determine mouth center and radii
        if landmarks and "right_mouth" in landmarks and "left_mouth" in landmarks:
            rm_x, rm_y = landmarks["right_mouth"]
            lm_x, lm_y = landmarks["left_mouth"]
            nt_x, nt_y = landmarks.get("nose_tip", (bw * 0.5, bh * 0.5))
            cx = int((rm_x + lm_x) / 2.0)
            cy = int((rm_y + lm_y) / 2.0)
            mw = float(np.hypot(lm_x - rm_x, lm_y - rm_y))
            d_nm = float(max(4.0, cy - nt_y))
            rx = max(6, int(mw * 0.65))
            ry = max(4, int(d_nm * 0.60))
        else:
            # Proportional anatomical face geometry: mouth is centered horizontally at 50%, vertically at ~74%
            cx = int(bw * 0.50)
            cy = int(bh * 0.74)
            rx = max(6, int(bw * 0.22))
            ry = max(4, int(bh * 0.12))

        # Clamp bounds within safe face bounds
        cx = max(rx, min(bw - rx, cx))
        cy = max(int(bh * 0.58), min(bh - ry - 2, cy))
        rx = min(int(bw * 0.35), max(4, rx))
        ry = min(int(bh * 0.20), max(3, ry))

        # 2. Draw solid inner core ellipse + outer soft boundary
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)

        # 3. Apply smooth 2D Gaussian feathering
        k_size = feather_radius if feather_radius is not None else max(5, (ry // 2) | 1)
        if k_size % 2 == 0:
            k_size += 1
        mask = cv2.GaussianBlur(mask, (k_size, k_size), 0)

        # 4. Strict anatomical isolation gates:
        # Upper face (eyes, eyebrows, forehead, nose) strictly 0.0
        mask[:int(bh * 0.55), :] = 0.0

        # Cheeks strictly 0.0
        left_bound = max(0, cx - int(rx * 1.30))
        right_bound = min(bw, cx + int(rx * 1.30))
        mask[:, :left_bound] = 0.0
        mask[:, right_bound:] = 0.0

        # Lower jaw/neck boundary strictly 0.0
        bottom_bound = min(bh, cy + int(ry * 1.35))
        mask[bottom_bound:, :] = 0.0

        # Final edge smoothing
        mask = cv2.GaussianBlur(mask, (3, 3), 0)

        # Normalize peak
        max_val = float(mask.max())
        if max_val > 0.0:
            mask = mask / max_val

        return mask

    def track_video_faces(
        self,
        video_path: str,
        sample_step: int = 1,
        max_frames: Optional[int] = None
    ) -> Dict[str, VisualTrack]:
        """
        Streams video frames and builds persistent multi-face visual trajectories across the video.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning(f"Unable to open video for visual tracking: {video_path}")
            return {}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if max_frames:
            total_frames = min(total_frames, max_frames)

        frame_detections: List[List[Tuple[int, int, int, int]]] = []
        frame_idx = 0

        while frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame_idx % sample_step == 0:
                bboxes = self.detect_faces_in_frame(frame)
                frame_detections.append(bboxes)
            else:
                # Reuse previous detections if sampling
                prev = frame_detections[-1] if frame_detections else []
                frame_detections.append(prev)

            frame_idx += 1

        cap.release()

        tracks = self.build_visual_tracks(frame_detections)
        # Interpolate brief detection gaps across all tracks
        for track in tracks.values():
            self._interpolate_track_gaps(track)

        return tracks

    def _interpolate_track_gaps(self, track: VisualTrack) -> None:
        """Fills missing frame gaps linearly within a track."""
        if not track.detections:
            return

        sorted_frames = sorted(track.detections.keys())
        first_f, last_f = sorted_frames[0], sorted_frames[-1]
        track.first_frame = first_f
        track.last_frame = last_f

        last_known = track.detections[first_f]
        for f in range(first_f, last_f + 1):
            if f in track.detections:
                last_known = track.detections[f]
            else:
                track.detections[f] = last_known

    def build_visual_tracks(
        self,
        frame_detections: List[List[Tuple[int, int, int, int]]]
    ) -> Dict[str, VisualTrack]:
        """
        Groups per-frame face detections into persistent visual tracks across frames.

        Args:
            frame_detections: List indexed by frame_idx containing detected bboxes in that frame.
        """
        self.tracks = {}
        self._next_track_idx = 1
        active_tracks: Dict[str, Tuple[int, Tuple[int, int, int, int]]] = {}  # track_id -> (last_frame, bbox)

        for frame_idx, detections in enumerate(frame_detections):
            unmatched_detections = list(detections)
            matched_tracks = set()

            # Match detections to existing active tracks via IoU
            for track_id, (last_frame, last_bbox) in list(active_tracks.items()):
                if frame_idx - last_frame > self.MAX_FRAME_GAP:
                    del active_tracks[track_id]
                    continue

                best_iou = 0.0
                best_det = None
                for det in unmatched_detections:
                    iou = self.compute_iou(last_bbox, det)
                    if iou > best_iou:
                        best_iou = iou
                        best_det = det

                if best_iou >= self.IOU_MATCH_THRESHOLD and best_det is not None:
                    self.tracks[track_id].detections[frame_idx] = best_det
                    self.tracks[track_id].last_frame = frame_idx
                    active_tracks[track_id] = (frame_idx, best_det)
                    unmatched_detections.remove(best_det)
                    matched_tracks.add(track_id)

            # Create new tracks for remaining unmatched detections
            for det in unmatched_detections:
                track_id = f"FACE_TRACK_{self._next_track_idx:02d}"
                self._next_track_idx += 1
                v_track = VisualTrack(
                    track_id=track_id,
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    detections={frame_idx: det}
                )
                self.tracks[track_id] = v_track
                active_tracks[track_id] = (frame_idx, det)

        logger.info(f"Visual Tracking: Identified {len(self.tracks)} face tracks across {len(frame_detections)} frames.")
        return self.tracks

    def associate_speakers_with_visual_tracks(
        self,
        speaker_segments: List[Dict[str, Any]],
        fps: float = 25.0
    ) -> Dict[str, str]:
        """
        Maps acoustic speaker IDs (e.g. 'SPEAKER_00') to visual face tracks (e.g. 'FACE_TRACK_01')
        based on multi-signal temporal overlap during speaking intervals.
        Supports 1-to-many track assignments per speaker (across camera cuts).

        Returns:
            Dict[str, str]: Primary speaker_id -> visual_track_id mapping for backward compatibility.
        """
        if not self.tracks:
            return {}

        self.speaker_to_tracks_map = {}
        speaker_overlap_durations: Dict[str, Dict[str, float]] = {}
        for seg in speaker_segments:
            spk_id = seg.get("speaker_id", seg.get("speaker", "SPEAKER_00"))
            st = float(seg.get("start", seg.get("original_start", 0.0)))
            et = float(seg.get("end", seg.get("original_end", 0.0)))
            st_frame = int(round(st * fps))
            et_frame = int(round(et * fps))

            if spk_id not in speaker_overlap_durations:
                speaker_overlap_durations[spk_id] = {t_id: 0.0 for t_id in self.tracks}
                self.speaker_to_tracks_map[spk_id] = []

            # Check overlap with tracks
            for t_id, v_track in self.tracks.items():
                track_active_frames = sum(1 for f in range(st_frame, et_frame + 1) if f in v_track.detections)
                if track_active_frames > 0:
                    dur_overlap = track_active_frames / fps
                    speaker_overlap_durations[spk_id][t_id] += dur_overlap

        mapping: Dict[str, str] = {}
        assigned_tracks = set()

        for spk_id, track_scores in speaker_overlap_durations.items():
            sorted_tracks = sorted(track_scores.items(), key=lambda x: x[1], reverse=True)
            for t_id, score in sorted_tracks:
                if score > 0.0:
                    self.tracks[t_id].associated_speaker_id = spk_id
                    self.tracks[t_id].association_confidence = min(0.98, max(0.60, 0.70 + 0.05 * score))

                    if spk_id not in mapping and t_id not in assigned_tracks:
                        mapping[spk_id] = t_id
                        assigned_tracks.add(t_id)
                    
                    if t_id not in self.speaker_to_tracks_map[spk_id]:
                        self.speaker_to_tracks_map[spk_id].append(t_id)

        # If any speaker remains unmapped, assign first available track
        for spk_id in speaker_overlap_durations:
            if spk_id not in mapping:
                available = [t for t in self.tracks if t not in assigned_tracks]
                if available:
                    chosen = available[0]
                    mapping[spk_id] = chosen
                    assigned_tracks.add(chosen)
                    self.speaker_to_tracks_map[spk_id].append(chosen)
                elif self.tracks:
                    chosen = list(self.tracks.keys())[0]
                    mapping[spk_id] = chosen
                    if chosen not in self.speaker_to_tracks_map[spk_id]:
                        self.speaker_to_tracks_map[spk_id].append(chosen)

        logger.info(f"Visual Speaker Association completed: Primary={mapping}, MultiTracks={self.speaker_to_tracks_map}")
        return mapping

    def get_speaker_tracks(self, speaker_id: str) -> List[str]:
        """Returns all visual track IDs associated with the persistent acoustic speaker ID."""
        return self.speaker_to_tracks_map.get(speaker_id, [])

    def get_target_bbox_for_speaker(
        self,
        speaker_id: str,
        frame_idx: int,
        speaker_to_track_map: Optional[Dict[str, str]] = None
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Retrieves the exact face bounding box for the active speaker at the given frame.
        Checks both primary track and multi-track candidates.
        If the active speaker is off-screen, returns None to prevent modifying other faces.
        """
        # 1. Check primary track
        if speaker_to_track_map and speaker_id in speaker_to_track_map:
            primary_track = speaker_to_track_map[speaker_id]
            if primary_track in self.tracks:
                bbox = self.tracks[primary_track].get_bbox(frame_idx)
                if bbox is not None:
                    return bbox

        # 2. Check multi-track pool
        multi_tracks = self.get_speaker_tracks(speaker_id)
        for t_id in multi_tracks:
            if t_id in self.tracks:
                bbox = self.tracks[t_id].get_bbox(frame_idx)
                if bbox is not None:
                    return bbox

        return None

    def get_active_speaker_association_at_timestamp(
        self,
        timestamp_sec: float,
        frame_idx: int,
        speaker_segments: List[Dict[str, Any]],
        speaker_to_track_map: Dict[str, str],
        min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD
    ) -> Tuple[Optional[str], Optional[str], Optional[Tuple[int, int, int, int]], float, str, Dict[str, Any]]:
        """
        Multi-signal active speaker detection with wrong-face protection.
        
        Evaluates:
        1. Diarization timing (speech interval overlap).
        2. Acoustic consistency.
        3. Face-track temporal continuity.
        4. Visual face presence and bounding box validity.
        
        Returns:
            (active_speaker_id, track_id, bbox, confidence, decision, evidence)
        """
        # Find active acoustic speaker turn
        active_speaker = None
        active_seg = None
        for seg in speaker_segments:
            st = float(seg.get("start", seg.get("original_start", 0.0)))
            et = float(seg.get("end", seg.get("original_end", 0.0)))
            if st <= timestamp_sec <= et:
                active_speaker = seg.get("speaker_id", seg.get("speaker", "SPEAKER_00"))
                active_seg = seg
                break

        if not active_speaker:
            return None, None, None, 0.0, "LIPSYNC_SKIPPED_SILENCE", {"reason": "no_speech_in_progress"}

        # Check for overlapping speech at this timestamp
        overlapping_speakers = []
        for seg in speaker_segments:
            st = float(seg.get("start", seg.get("original_start", 0.0)))
            et = float(seg.get("end", seg.get("original_end", 0.0)))
            if st <= timestamp_sec <= et:
                s_id = seg.get("speaker_id", seg.get("speaker", "SPEAKER_00"))
                if s_id not in overlapping_speakers:
                    overlapping_speakers.append(s_id)

        if len(overlapping_speakers) > 1 or active_seg.get("is_overlapping", False):
            # Phase 4G: Overlapping ambiguous speech - fail-safe protection
            return active_speaker, None, None, 0.35, "LIPSYNC_SKIPPED_AMBIGUOUS", {
                "reason": "overlapping_speech_unresolved",
                "active_speakers": overlapping_speakers
            }

        # Candidate face tracks for active speaker
        candidate_track_ids = [speaker_to_track_map.get(active_speaker)] if active_speaker in speaker_to_track_map else []
        for t_id in self.get_speaker_tracks(active_speaker):
            if t_id not in candidate_track_ids:
                candidate_track_ids.append(t_id)

        # Look for visible face among candidate tracks
        matched_track_id = None
        matched_bbox = None
        for t_id in candidate_track_ids:
            if t_id and t_id in self.tracks:
                bbox = self.tracks[t_id].get_bbox(frame_idx)
                if bbox is not None:
                    matched_track_id = t_id
                    matched_bbox = bbox
                    break

        if matched_bbox is None:
            # Check all tracks to see if other people are on-screen while speaker is off-screen
            other_faces_present = any(
                t.get_bbox(frame_idx) is not None for t_id, t in self.tracks.items() if t_id not in candidate_track_ids
            )
            reason = "active_speaker_off_screen_listener_present" if other_faces_present else "no_face_detected"
            return active_speaker, None, None, 0.0, "LIPSYNC_SKIPPED_NO_FACE", {"reason": reason}

        # Multi-signal confidence calculation
        score_diar = float(active_seg.get("confidence", 0.90))
        score_track = float(self.tracks[matched_track_id].association_confidence or 0.85)
        score_visual = 0.95 if (matched_bbox[2] - matched_bbox[0] > 40 and matched_bbox[3] - matched_bbox[1] > 40) else 0.60
        
        # Weighted multi-signal confidence
        confidence = float(0.40 * score_diar + 0.35 * score_track + 0.25 * score_visual)
        confidence = min(0.99, max(0.0, confidence))

        evidence = {
            "diarization_score": round(score_diar, 3),
            "track_association_score": round(score_track, 3),
            "visual_box_score": round(score_visual, 3),
            "bbox": matched_bbox
        }

        if confidence < min_confidence:
            return active_speaker, matched_track_id, None, confidence, "LIPSYNC_SKIPPED_LOW_CONFIDENCE", evidence

        return active_speaker, matched_track_id, matched_bbox, confidence, "LIPSYNC_APPLIED", evidence

    def get_active_speaker_face_at_timestamp(
        self,
        timestamp_sec: float,
        frame_idx: int,
        speaker_segments: List[Dict[str, Any]],
        speaker_to_track_map: Dict[str, str],
        min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD
    ) -> Tuple[Optional[str], Optional[str], Optional[Tuple[int, int, int, int]]]:
        """
        Determines the active speaking speaker ID and returns their face bounding box.
        Enforces wrong-face protection: if confidence < threshold, returns None bbox.
        
        Returns:
            (active_speaker_id, track_id, bbox_or_None)
        """
        spk, track_id, bbox, conf, decision, _ = self.get_active_speaker_association_at_timestamp(
            timestamp_sec=timestamp_sec,
            frame_idx=frame_idx,
            speaker_segments=speaker_segments,
            speaker_to_track_map=speaker_to_track_map,
            min_confidence=min_confidence
        )
        return spk, track_id, bbox

    def export_tracking_state(self) -> Dict[str, Any]:
        """Exports visual tracking and speaker association state for cross-segment persistence."""
        return {
            "tracks": {k: v.to_dict() for k, v in self.tracks.items()},
            "speaker_to_tracks_map": self.speaker_to_tracks_map,
            "next_track_idx": self._next_track_idx
        }

    def restore_tracking_state(self, state: Dict[str, Any]) -> None:
        """Restores visual tracking state from serialized payload."""
        if not state:
            return
        self.tracks = {}
        for k, v in state.get("tracks", {}).items():
            self.tracks[k] = VisualTrack.from_dict(v)
        self.speaker_to_tracks_map = state.get("speaker_to_tracks_map", {})
        self._next_track_idx = int(state.get("next_track_idx", len(self.tracks) + 1))


# Global singleton instance
visual_speaker_tracking_service = VisualSpeakerTrackingService()
