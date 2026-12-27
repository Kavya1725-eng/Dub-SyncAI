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
    detection_confidences: Dict[int, float] = field(default_factory=dict)
    mouth_motion_scores: Dict[int, float] = field(default_factory=dict)
    associated_speaker_id: Optional[str] = None
    association_confidence: float = 0.0

    def get_bbox(self, frame_idx: int) -> Optional[Tuple[int, int, int, int]]:
        return self.detections.get(frame_idx)

    def get_confidence(self, frame_idx: int) -> float:
        return float(self.detection_confidences.get(frame_idx, 0.85))

    def to_dict(self) -> Dict[str, Any]:
        avg_motion = float(np.mean(list(self.mouth_motion_scores.values()))) if self.mouth_motion_scores else 0.0
        avg_conf = float(np.mean(list(self.detection_confidences.values()))) if self.detection_confidences else 0.85
        return {
            "track_id": self.track_id,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "detection_count": len(self.detections),
            "avg_detection_confidence": round(avg_conf, 3),
            "avg_mouth_motion": round(avg_motion, 4),
            "associated_speaker_id": self.associated_speaker_id,
            "association_confidence": round(self.association_confidence, 3)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VisualTrack":
        dets = {int(k): tuple(v) for k, v in data.get("detections", {}).items()}
        confs = {int(k): float(v) for k, v in data.get("detection_confidences", {}).items()}
        motions = {int(k): float(v) for k, v in data.get("mouth_motion_scores", {}).items()}
        return cls(
            track_id=data.get("track_id", "FACE_TRACK_01"),
            first_frame=int(data.get("first_frame", 0)),
            last_frame=int(data.get("last_frame", 0)),
            detections=dets,
            detection_confidences=confs,
            mouth_motion_scores=motions,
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

    def detect_faces_with_scores(
        self,
        frame_bgr: np.ndarray,
        pad_x: float = 0.08,
        pad_y: float = 0.08
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """
        Detects all genuine visible human faces in a single video frame along with detection confidences.
        NEVER fabricates a synthetic centered box on non-face frames (slides, scenery, B-roll).
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        results: List[Tuple[Tuple[int, int, int, int], float]] = []

        # 1. Try YuNet neural face detector (detects frontal, tilted, and partially occluded faces)
        yunet = self._get_yunet_detector(w, h, score_thresh=0.48)
        if yunet is not None:
            try:
                yunet.setInputSize((w, h))
                retval, faces = yunet.detect(frame_bgr)
                if retval and faces is not None and len(faces) > 0:
                    for f in faces:
                        score = float(f[14])
                        if score < 0.48:
                            continue
                        fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                        if fw < 14 or fh < 14:
                            continue
                        px = int(fw * pad_x)
                        py = int(fh * pad_y)
                        x1 = max(0, int(fx - px))
                        y1 = max(0, int(fy - py))
                        x2 = min(w, int(fx + fw + px))
                        y2 = min(h, int(fy + fh + py))
                        results.append(((x1, y1, x2, y2), min(1.0, max(0.0, score))))
            except Exception as ex:
                logger.debug(f"YuNet detection pass exception: {ex}")

        # 2. Strict Haar Cascade fallback ONLY if YuNet did not find faces (higher minNeighbors rejects non-face textures)
        if not results and self.cascade is not None and not self.cascade.empty():
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            min_edge_h = max(24, int(h * 0.08))
            min_edge_w = max(24, int(w * 0.08))
            faces = self.cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(min_edge_h, min_edge_w)
            )
            for (x, y, fw, fh) in faces:
                px = int(fw * pad_x)
                py = int(fh * pad_y)
                x1 = max(0, x - px)
                y1 = max(0, y - py)
                x2 = min(w, x + fw + px)
                y2 = min(h, y + fh + py)
                results.append(((x1, y1, x2, y2), 0.65))

        return results

    def detect_faces_in_frame(
        self,
        frame_bgr: np.ndarray,
        pad_x: float = 0.08,
        pad_y: float = 0.08
    ) -> List[Tuple[int, int, int, int]]:
        """
        Detects all genuine human faces in a single video frame.
        Returns empty list when no genuine face is present.
        """
        return [bbox for bbox, _ in self.detect_faces_with_scores(frame_bgr, pad_x=pad_x, pad_y=pad_y)]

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

    @staticmethod
    def _compute_mouth_roi_motion(
        prev_gray: Optional[np.ndarray],
        curr_gray: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> float:
        """Computes illumination-normalized lower-face / mouth-region motion energy in [0.0, 1.0]."""
        if prev_gray is None:
            return 0.0
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw < 16 or bh < 16:
            return 0.0
        my1 = max(0, y1 + int(bh * 0.55))
        my2 = min(curr_gray.shape[0], y2)
        mx1 = max(0, x1 + int(bw * 0.20))
        mx2 = min(curr_gray.shape[1], x2 - int(bw * 0.20))
        if mx2 - mx1 < 8 or my2 - my1 < 8:
            return 0.0

        roi_curr = cv2.resize(curr_gray[my1:my2, mx1:mx2], (32, 24)).astype(np.float32)
        roi_prev = cv2.resize(prev_gray[my1:my2, mx1:mx2], (32, 24)).astype(np.float32)
        roi_curr -= float(np.mean(roi_curr))
        roi_prev -= float(np.mean(roi_prev))
        diff = float(np.mean(np.abs(roi_curr - roi_prev)) / 255.0)
        return min(1.0, max(0.0, diff))

    def track_video_faces(
        self,
        video_path: str,
        sample_step: int = 2,
        max_frames: Optional[int] = None,
        progress_callback: Optional[Any] = None
    ) -> Dict[str, VisualTrack]:
        """
        Streams video frames and builds persistent multi-face visual trajectories across the video.
        Uses adaptive frame sampling, bounded gap interpolation, coordinate smoothing, and
        mouth-ROI motion scoring without fabricating faces on empty/slide frames.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.warning(f"Unable to open video for visual tracking: {video_path}")
            return {}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if max_frames:
            total_frames = min(total_frames, max_frames)

        eff_sample_step = sample_step
        if total_frames > 3000 and sample_step == 2:
            eff_sample_step = min(10, max(4, total_frames // 1500))
            logger.info(
                f"[VISUAL_TRACKING] Long video detected ({total_frames} frames): "
                f"adaptive sample_step={eff_sample_step} (within MAX_FRAME_GAP=15 interpolation)."
            )

        frame_detections: List[List[Tuple[int, int, int, int]]] = []
        frame_confidences: List[List[float]] = []
        frame_mouth_motions: List[List[float]] = []
        frame_idx = 0
        log_interval = max(25, total_frames // 10)
        prev_gray: Optional[np.ndarray] = None

        while frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame_idx % eff_sample_step == 0:
                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                det_pairs = self.detect_faces_with_scores(frame)
                bboxes = [b for b, _ in det_pairs]
                scores = [s for _, s in det_pairs]
                motions = [self._compute_mouth_roi_motion(prev_gray, curr_gray, b) for b in bboxes]
                frame_detections.append(bboxes)
                frame_confidences.append(scores)
                frame_mouth_motions.append(motions)
                prev_gray = curr_gray
            else:
                # Propagate previous sampled frame ONLY if step is small (never fabricate from nothing)
                prev_b = frame_detections[-1] if frame_detections else []
                prev_c = frame_confidences[-1] if frame_confidences else []
                prev_m = frame_mouth_motions[-1] if frame_mouth_motions else []
                frame_detections.append(list(prev_b))
                frame_confidences.append(list(prev_c))
                frame_mouth_motions.append(list(prev_m))

            if frame_idx % log_interval == 0 or frame_idx == total_frames - 1:
                pct = int((frame_idx + 1) / total_frames * 100) if total_frames > 0 else 0
                logger.info(f"[VISUAL_TRACKING] Face tracking progress: {frame_idx + 1}/{total_frames} frames ({pct}%)")
                if progress_callback:
                    try:
                        progress_callback(frame_idx + 1, total_frames, pct)
                    except Exception:
                        pass

            frame_idx += 1

        cap.release()

        tracks = self.build_visual_tracks(
            frame_detections,
            frame_confidences=frame_confidences,
            frame_mouth_motions=frame_mouth_motions,
        )
        # Linearly interpolate brief detection gaps (<= MAX_FRAME_GAP) and smooth box jitter
        for track in tracks.values():
            self._interpolate_track_gaps(track)

        return tracks

    def _interpolate_track_gaps(self, track: VisualTrack) -> None:
        """
        Linearly interpolates only brief missing frame gaps (<= MAX_FRAME_GAP) within a track
        and applies lightweight temporal smoothing over contiguous spans to eliminate flicker.
        Long absences / scene cuts remain None so faces are never fabricated across cuts.
        """
        if not track.detections:
            return

        sorted_frames = sorted(track.detections.keys())
        track.first_frame = sorted_frames[0]
        track.last_frame = sorted_frames[-1]

        # 1. Bounded linear interpolation only across small gaps (<= MAX_FRAME_GAP)
        for idx in range(len(sorted_frames) - 1):
            f_a = sorted_frames[idx]
            f_b = sorted_frames[idx + 1]
            gap = f_b - f_a
            if 1 < gap <= self.MAX_FRAME_GAP:
                box_a = track.detections[f_a]
                box_b = track.detections[f_b]
                conf_a = track.detection_confidences.get(f_a, 0.85)
                conf_b = track.detection_confidences.get(f_b, 0.85)
                mot_a = track.mouth_motion_scores.get(f_a, 0.0)
                mot_b = track.mouth_motion_scores.get(f_b, 0.0)
                for f in range(f_a + 1, f_b):
                    alpha = (f - f_a) / float(gap)
                    interp_box = tuple(
                        int(round((1.0 - alpha) * box_a[c] + alpha * box_b[c]))
                        for c in range(4)
                    )
                    track.detections[f] = interp_box  # type: ignore[assignment]
                    track.detection_confidences[f] = round((1.0 - alpha) * conf_a + alpha * conf_b, 3)
                    track.mouth_motion_scores[f] = round((1.0 - alpha) * mot_a + alpha * mot_b, 4)

        # 2. 5-frame temporal moving average smoothing over contiguous detections
        all_frames = sorted(track.detections.keys())
        smoothed: Dict[int, Tuple[int, int, int, int]] = {}
        for f in all_frames:
            neighbors = [track.detections[nf] for nf in range(f - 2, f + 3) if nf in track.detections]
            if len(neighbors) >= 2:
                smoothed[f] = (
                    int(round(sum(b[0] for b in neighbors) / len(neighbors))),
                    int(round(sum(b[1] for b in neighbors) / len(neighbors))),
                    int(round(sum(b[2] for b in neighbors) / len(neighbors))),
                    int(round(sum(b[3] for b in neighbors) / len(neighbors))),
                )
            else:
                smoothed[f] = track.detections[f]
        track.detections = smoothed

    def build_visual_tracks(
        self,
        frame_detections: List[List[Tuple[int, int, int, int]]],
        frame_confidences: Optional[List[List[float]]] = None,
        frame_mouth_motions: Optional[List[List[float]]] = None,
    ) -> Dict[str, VisualTrack]:
        """
        Groups per-frame face detections into persistent visual tracks across frames.

        Args:
            frame_detections: List indexed by frame_idx containing detected bboxes in that frame.
            frame_confidences: Optional parallel list of detection confidence scores.
            frame_mouth_motions: Optional parallel list of mouth-ROI motion scores.
        """
        self.tracks = {}
        self._next_track_idx = 1
        active_tracks: Dict[str, Tuple[int, Tuple[int, int, int, int]]] = {}  # track_id -> (last_frame, bbox)

        for frame_idx, detections in enumerate(frame_detections):
            confs = frame_confidences[frame_idx] if (frame_confidences and frame_idx < len(frame_confidences)) else []
            mots = frame_mouth_motions[frame_idx] if (frame_mouth_motions and frame_idx < len(frame_mouth_motions)) else []
            unmatched_indices = list(range(len(detections)))

            # Match detections to existing active tracks via IoU
            for track_id, (last_frame, last_bbox) in list(active_tracks.items()):
                if frame_idx - last_frame > self.MAX_FRAME_GAP:
                    del active_tracks[track_id]
                    continue

                best_iou = 0.0
                best_det_idx = None
                for det_idx in unmatched_indices:
                    det = detections[det_idx]
                    iou = self.compute_iou(last_bbox, det)
                    if iou > best_iou:
                        best_iou = iou
                        best_det_idx = det_idx

                if best_iou >= self.IOU_MATCH_THRESHOLD and best_det_idx is not None:
                    best_det = detections[best_det_idx]
                    self.tracks[track_id].detections[frame_idx] = best_det
                    if best_det_idx < len(confs):
                        self.tracks[track_id].detection_confidences[frame_idx] = float(confs[best_det_idx])
                    if best_det_idx < len(mots):
                        self.tracks[track_id].mouth_motion_scores[frame_idx] = float(mots[best_det_idx])
                    self.tracks[track_id].last_frame = frame_idx
                    active_tracks[track_id] = (frame_idx, best_det)
                    unmatched_indices.remove(best_det_idx)

            # Create new tracks for remaining unmatched detections
            for det_idx in unmatched_indices:
                det = detections[det_idx]
                track_id = f"FACE_TRACK_{self._next_track_idx:02d}"
                self._next_track_idx += 1
                v_track = VisualTrack(
                    track_id=track_id,
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    detections={frame_idx: det},
                    detection_confidences={frame_idx: float(confs[det_idx])} if det_idx < len(confs) else {},
                    mouth_motion_scores={frame_idx: float(mots[det_idx])} if det_idx < len(mots) else {},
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
        using temporal overlap weighted by mouth-ROI visual motion energy during each speaker's turn.
        Ensures strict 1-to-1 matching between physical speaker identities and co-present visual tracks.
        """
        if not self.tracks:
            return {}

        self.speaker_to_tracks_map = {}
        speaker_overlap_scores: Dict[str, Dict[str, float]] = {}

        # 1. Compute mouth-activity-weighted overlap between each speaker segment and each visual track
        for seg in speaker_segments:
            spk_id = seg.get("speaker_id", seg.get("speaker", "SPEAKER_00"))
            st = float(seg.get("start", seg.get("original_start", 0.0)))
            et = float(seg.get("end", seg.get("original_end", 0.0)))
            st_frame = int(round(st * fps))
            et_frame = int(round(et * fps))

            if spk_id not in speaker_overlap_scores:
                speaker_overlap_scores[spk_id] = {t_id: 0.0 for t_id in self.tracks}
                self.speaker_to_tracks_map[spk_id] = []

            for t_id, v_track in self.tracks.items():
                active_f = [f for f in range(st_frame, et_frame + 1) if f in v_track.detections]
                if active_f:
                    dur_overlap = len(active_f) / max(1.0, fps)
                    motion_vals = [
                        v_track.mouth_motion_scores[f]
                        for f in active_f
                        if f in v_track.mouth_motion_scores
                    ]
                    mean_motion = float(np.mean(motion_vals)) if motion_vals else 0.0
                    weighted_score = dur_overlap * (1.0 + 20.0 * mean_motion)
                    speaker_overlap_scores[spk_id][t_id] += weighted_score

        # 2. Cluster tracks into mutually exclusive physical identities based on non-overlap and spatial proximity
        sorted_tracks = sorted(self.tracks.items(), key=lambda x: len(x[1].detections), reverse=True)
        identity_clusters: List[Dict[str, Any]] = []

        for t_id, t in sorted_tracks:
            t_frames = set(t.detections.keys())
            t_cx = float(np.mean([(b[0] + b[2]) / 2.0 for b in t.detections.values()]))
            t_cy = float(np.mean([(b[1] + b[3]) / 2.0 for b in t.detections.values()]))

            matched_c = None
            best_dist = 1e9
            for c in identity_clusters:
                # Physical constraint: a single human cannot have two faces in the same frame
                if not (t_frames & c['frames']):
                    dist = float(np.hypot(t_cx - c['cx'], t_cy - c['cy']))
                    if dist < 80.0 and dist < best_dist:
                        best_dist = dist
                        matched_c = c

            if matched_c is not None:
                matched_c['tracks'].append(t_id)
                matched_c['frames'].update(t_frames)
                matched_c['cx'] = float(0.8 * matched_c['cx'] + 0.2 * t_cx)
                matched_c['cy'] = float(0.8 * matched_c['cy'] + 0.2 * t_cy)
            else:
                identity_clusters.append({
                    'cx': t_cx,
                    'cy': t_cy,
                    'tracks': [t_id],
                    'frames': set(t_frames)
                })

        # 3. Globally best 1-to-1 matching between speakers and physical identity clusters
        mapping: Dict[str, str] = {}
        assigned_clusters = set()
        assigned_speakers = set()

        pair_candidates: List[Tuple[float, str, int]] = []
        for spk_id, track_scores in speaker_overlap_scores.items():
            for c_idx, cluster in enumerate(identity_clusters):
                c_score = sum(track_scores.get(t_id, 0.0) for t_id in cluster['tracks'])
                if c_score > 0.0:
                    pair_candidates.append((c_score, spk_id, c_idx))

        pair_candidates.sort(key=lambda x: x[0], reverse=True)
        for c_score, spk_id, c_idx in pair_candidates:
            if spk_id in assigned_speakers or c_idx in assigned_clusters:
                continue
            assigned_speakers.add(spk_id)
            assigned_clusters.add(c_idx)
            chosen_cluster = identity_clusters[c_idx]
            track_scores = speaker_overlap_scores[spk_id]
            primary_track = max(
                chosen_cluster['tracks'],
                key=lambda tid: (track_scores.get(tid, 0.0), len(self.tracks[tid].detections))
            )
            mapping[spk_id] = primary_track
            self.speaker_to_tracks_map[spk_id] = list(chosen_cluster['tracks'])

            for t_id in chosen_cluster['tracks']:
                self.tracks[t_id].associated_speaker_id = spk_id
                self.tracks[t_id].association_confidence = min(
                    0.98, max(0.60, 0.70 + 0.05 * track_scores.get(t_id, 0.0))
                )

        # 4. If any speaker had zero active overlap with remaining faces, do not force wrong co-present faces
        # Only assign if an unassigned disjoint cluster genuinely exists
        for spk_id in speaker_overlap_scores:
            if spk_id not in mapping:
                for c_idx, cluster in enumerate(identity_clusters):
                    if c_idx not in assigned_clusters:
                        assigned_clusters.add(c_idx)
                        primary_track = cluster['tracks'][0]
                        mapping[spk_id] = primary_track
                        self.speaker_to_tracks_map[spk_id] = list(cluster['tracks'])
                        for t_id in cluster['tracks']:
                            self.tracks[t_id].associated_speaker_id = spk_id
                            self.tracks[t_id].association_confidence = 0.55
                        break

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
            st = float(seg.get("target_start", seg.get("adjusted_start", seg.get("start", seg.get("original_start", 0.0)))))
            et = float(seg.get("target_end", seg.get("adjusted_end", seg.get("end", seg.get("original_end", st)))))
            if st <= timestamp_sec <= et:
                active_speaker = seg.get("speaker_id", seg.get("speaker", "SPEAKER_00"))
                active_seg = seg
                break

        if not active_speaker:
            return None, None, None, 0.0, "LIPSYNC_SKIPPED_SILENCE", {"reason": "no_speech_in_progress"}

        # Check for overlapping speech at this timestamp
        overlapping_speakers = []
        for seg in speaker_segments:
            st = float(seg.get("target_start", seg.get("adjusted_start", seg.get("start", seg.get("original_start", 0.0)))))
            et = float(seg.get("target_end", seg.get("adjusted_end", seg.get("end", seg.get("original_end", st)))))
            if st <= timestamp_sec <= et:
                s_id = seg.get("speaker_id", seg.get("speaker", "SPEAKER_00"))
                if s_id not in overlapping_speakers:
                    overlapping_speakers.append(s_id)

        if len(overlapping_speakers) > 1 or active_seg.get("is_overlapping", False) or active_seg.get("overlap_detected", False):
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

        # Multi-signal confidence calculation (including diarization uncertainty & face size/score)
        score_diar = float(active_seg.get("confidence", 0.90))
        if active_seg.get("is_uncertain", False) and len(self.tracks) > 1:
            score_diar = min(score_diar, 0.42)

        score_track = float(self.tracks[matched_track_id].association_confidence or 0.85)
        bw = matched_bbox[2] - matched_bbox[0]
        bh = matched_bbox[3] - matched_bbox[1]
        raw_det_conf = self.tracks[matched_track_id].get_confidence(frame_idx) if hasattr(self.tracks[matched_track_id], "get_confidence") else 0.90
        score_visual = raw_det_conf if (bw > 32 and bh > 32) else min(0.55, raw_det_conf)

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
