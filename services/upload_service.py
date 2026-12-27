import errno
import mimetypes
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Tuple, Optional
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename
from config import BaseConfig
from database.db import db
from models.job import DubbingJob, JobStepLog
from services.quality_profile import QualityProfileManager, InvalidQualityProfileError
from utils.validators import MAX_VIDEO_DURATION_SECONDS, validate_video_duration
from utils.logger import logger

# Supported formats: MP4, MOV, WEBM, MKV, AVI
ALLOWED_EXTENSIONS = {"mp4", "mov", "webm", "mkv", "avi"}
ALLOWED_MIME_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/webm",
    "video/x-matroska",
    "video/mkv",
    "video/x-msvideo",
    "video/avi",
    "application/octet-stream"  # Browser generic binary fallback
}


def format_size_limit(size_bytes: int) -> str:
    """Format byte counts cleanly for UI labels and validation errors (e.g., 1 GB, 500 MB)."""
    size_bytes = max(0, int(size_bytes or 0))
    gb = 1024 * 1024 * 1024
    mb = 1024 * 1024
    if size_bytes >= gb:
        val = size_bytes / gb
        if abs(val - round(val)) < 1e-6:
            return f"{int(round(val))} GB"
        return f"{val:.2f} GB"
    if size_bytes >= mb:
        val = size_bytes / mb
        if abs(val - round(val)) < 1e-6:
            return f"{int(round(val))} MB"
        return f"{val:.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} bytes"


class VideoUploadService:
    """
    Secure Video Upload Subsystem Service.
    Enforces extension validation, MIME type checking, size limitations,
    bounded chunked disk streaming, incomplete upload cleanup, disk-space checks,
    safe unique filename generation, container validation, and DB record persistence.
    """

    def __init__(
        self,
        upload_folder: Optional[str] = None,
        max_size_bytes: Optional[int] = None,
        max_duration_seconds: Optional[float] = None,
        chunk_size: Optional[int] = None,
        min_free_disk_bytes: Optional[int] = None,
        strict_media_validation: bool = False,
    ):
        self.upload_folder = Path(upload_folder) if upload_folder else Path(getattr(BaseConfig, "UPLOAD_FOLDER", "uploads"))
        self.upload_folder.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = int(
            max_size_bytes if max_size_bytes is not None else getattr(BaseConfig, "MAX_CONTENT_LENGTH", 1024 * 1024 * 1024)
        )
        self.max_duration_seconds = float(
            max_duration_seconds if max_duration_seconds is not None else getattr(BaseConfig, "MAX_VIDEO_DURATION_SECONDS", MAX_VIDEO_DURATION_SECONDS)
        )
        self.chunk_size = max(
            64 * 1024,
            int(chunk_size if chunk_size is not None else getattr(BaseConfig, "UPLOAD_CHUNK_SIZE", 8 * 1024 * 1024))
        )
        self.min_free_disk_bytes = max(
            0,
            int(min_free_disk_bytes if min_free_disk_bytes is not None else getattr(BaseConfig, "MIN_FREE_DISK_BUFFER_BYTES", 100 * 1024 * 1024))
        )
        self.strict_media_validation = bool(strict_media_validation)
        self.last_error_code: int = 400

    def cleanup_stale_part_files(self, max_age_seconds: int = 3600) -> int:
        """Remove abandoned hidden .*.part staging files older than max_age_seconds."""
        removed = 0
        now = time.time()
        try:
            for candidate in self.upload_folder.glob(".*.part"):
                try:
                    if candidate.is_file() and (now - candidate.stat().st_mtime) >= max_age_seconds:
                        candidate.unlink(missing_ok=True)
                        removed += 1
                except Exception:
                    pass
        except Exception:
            pass
        return removed

    def _estimate_stream_size(self, file: FileStorage, expected_size: Optional[int] = None) -> Optional[int]:
        """Determine known upload size without reading stream contents into memory."""
        if expected_size is not None and expected_size > 0:
            return int(expected_size)
        header_len = getattr(file, "content_length", None)
        if header_len and int(header_len) > 0:
            return int(header_len)
        stream = getattr(file, "stream", None)
        if stream is not None and hasattr(stream, "seekable"):
            try:
                if stream.seekable():
                    pos = stream.tell()
                    stream.seek(0, os.SEEK_END)
                    end_pos = stream.tell()
                    stream.seek(pos)
                    return int(end_pos)
            except Exception:
                try:
                    stream.seek(0)
                except Exception:
                    pass
        return None

    def validate_file(self, file: Optional[FileStorage], expected_size: Optional[int] = None) -> Tuple[bool, Optional[str]]:
        """
        Validates uploaded file against missing files, empty filenames,
        forbidden extensions, disallowed MIME types, and oversized limits.
        """
        self.last_error_code = 400

        if file is None or not isinstance(file, FileStorage):
            return False, "No file was provided in the upload request."

        if not file.filename or file.filename.strip() == "":
            return False, "No file selected or empty filename provided."

        filename = file.filename.strip()
        if "." not in filename:
            return False, f"File missing valid extension. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS)).upper()}."

        ext = filename.rsplit(".", 1)[-1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            return False, f"Invalid file format '.{ext}'. Supported video formats: {', '.join(sorted(ALLOWED_EXTENSIONS)).upper()}."

        # MIME type validation: accept video/* or generic octet-stream, reject explicit non-video content types
        content_type = (file.content_type or "").lower().split(";")[0].strip()
        if content_type and content_type not in ALLOWED_MIME_TYPES:
            guessed_type, _ = mimetypes.guess_type(filename)
            is_video_subtype = content_type.startswith("video/")
            if not (is_video_subtype and guessed_type and guessed_type.lower() in ALLOWED_MIME_TYPES):
                logger.warning(f"Rejected MIME type '{content_type}' for file '{filename}'.")
                return False, f"Invalid video content type '{content_type}'. Must be a valid video stream."

        # Check known file size without reading payload into memory
        file_size = self._estimate_stream_size(file, expected_size=expected_size)
        if file_size is not None:
            if file_size <= 0:
                return False, "The uploaded video file is empty (0 bytes)."

            if file_size > self.max_size_bytes:
                self.last_error_code = 413
                return False, (
                    f"File size ({format_size_limit(file_size)}) exceeds the maximum allowed limit "
                    f"of {format_size_limit(self.max_size_bytes)}."
                )

        return True, None

    def process_and_save(
        self,
        file: Optional[FileStorage],
        user_id: Optional[int] = None,
        source_accent: str = "universal",
        target_language: str = "hi",
        email_recipient: Optional[str] = None,
        quality_profile: Optional[str] = None,
        expected_size: Optional[int] = None,
    ) -> Tuple[Optional[DubbingJob], Optional[str]]:
        """
        Streams the validated video file in fixed chunks to a temporary .part file,
        atomically promotes it outside static/, probes container validity and 25-min duration limit,
        and creates the associated database record linked to the user.
        """
        is_valid, error = self.validate_file(file, expected_size=expected_size)
        if not is_valid:
            return None, error

        # Resolve & validate quality profile
        try:
            profile_cfg = QualityProfileManager.get_profile(quality_profile)
            effective_profile = profile_cfg.name
        except InvalidQualityProfileError as e:
            self.last_error_code = 400
            return None, str(e)

        known_size = self._estimate_stream_size(file, expected_size=expected_size)
        try:
            free_bytes = shutil.disk_usage(self.upload_folder).free
            required_bytes = (known_size if known_size and known_size > 0 else 0) + self.min_free_disk_bytes
            if free_bytes < required_bytes or free_bytes <= self.min_free_disk_bytes:
                self.last_error_code = 507
                logger.error(
                    f"Insufficient disk space in '{self.upload_folder}': "
                    f"free={free_bytes}, required_with_buffer={required_bytes}"
                )
                return None, "Insufficient server storage space to save this video upload."
        except Exception as disk_err:
            logger.warning(f"Disk usage pre-check skipped: {disk_err}")

        part_path: Optional[Path] = None
        stored_path: Optional[Path] = None

        try:
            # 1. Sanitize original filename (for display only - NEVER trust for filesystem path)
            clean_original = secure_filename(file.filename) or "uploaded_video.mp4"
            ext = clean_original.rsplit(".", 1)[-1].lower() if "." in clean_original else "mp4"

            # 2. Generate cryptographically safe unique UUID filename + hidden .part staging file
            unique_filename = f"{uuid.uuid4().hex}.{ext}"
            stored_path = self.upload_folder / unique_filename
            part_path = self.upload_folder / f".{unique_filename}.part"

            # 3. Stream upload to disk in fixed chunks (bounded RAM regardless of file size)
            stream = file.stream
            try:
                if hasattr(stream, "seek") and hasattr(stream, "seekable") and stream.seekable():
                    stream.seek(0)
            except Exception:
                pass

            bytes_written = 0
            max_bytes = self.max_size_bytes
            size_exceeded_msg: Optional[str] = None

            try:
                with open(part_path, "wb") as out_f:
                    while True:
                        chunk = stream.read(self.chunk_size)
                        if not chunk:
                            break
                        bytes_written += len(chunk)
                        if bytes_written > max_bytes:
                            size_exceeded_msg = (
                                f"File size ({format_size_limit(bytes_written)}) exceeds the maximum allowed limit "
                                f"of {format_size_limit(max_bytes)}."
                            )
                            break
                        out_f.write(chunk)
                    if not size_exceeded_msg:
                        out_f.flush()
            except OSError as os_err:
                part_path.unlink(missing_ok=True)
                if os_err.errno == errno.ENOSPC:
                    self.last_error_code = 507
                    logger.error(f"ENOSPC while streaming upload '{clean_original}': {os_err}")
                    return None, "Insufficient server storage space while saving this video upload."
                self.last_error_code = 400
                logger.warning(f"Interrupted upload stream for '{clean_original}': {os_err}")
                return None, "Upload stream was interrupted before completion. Partial upload cleaned up."

            if size_exceeded_msg:
                part_path.unlink(missing_ok=True)
                self.last_error_code = 413
                logger.warning(f"Rejected oversized upload '{clean_original}': {size_exceeded_msg}")
                return None, size_exceeded_msg

            if bytes_written <= 0:
                part_path.unlink(missing_ok=True)
                self.last_error_code = 400
                return None, "The uploaded video file is empty (0 bytes)."

            if expected_size is not None and expected_size > 0 and bytes_written < int(expected_size):
                part_path.unlink(missing_ok=True)
                self.last_error_code = 400
                logger.warning(
                    f"Truncated upload '{clean_original}': received {bytes_written} bytes, expected {expected_size}."
                )
                return None, "Incomplete upload detected: received fewer bytes than expected. Partial upload cleaned up."

            # Atomically move completed upload into place
            os.replace(str(part_path), str(stored_path))
            part_path = None
            file_size = os.path.getsize(str(stored_path))

            # 3b. Validate container metadata and 25-minute maximum duration limit
            probed_duration = 0.0
            has_video_stream = False
            probe_failed = False
            try:
                from utils.ffmpeg_utils import probe_media_info
                probe_data = probe_media_info(str(stored_path))
                probed_duration = float((probe_data or {}).get("duration") or 0.0)
                has_video_stream = bool((probe_data or {}).get("has_video"))
            except Exception as probe_err:
                probe_failed = True
                logger.debug(f"Upload duration probe note for '{clean_original}': {probe_err}")

            if self.strict_media_validation and (probe_failed or not has_video_stream or probed_duration <= 0.0):
                stored_path.unlink(missing_ok=True)
                self.last_error_code = 400
                logger.warning(f"Rejected corrupted/unreadable video '{clean_original}' (has_video={has_video_stream}, duration={probed_duration}).")
                return None, "Uploaded file is corrupted or does not contain a readable video stream."

            if probed_duration > 0.0:
                is_dur_ok, dur_err = validate_video_duration(probed_duration, self.max_duration_seconds)
                if not is_dur_ok:
                    stored_path.unlink(missing_ok=True)
                    self.last_error_code = 400
                    logger.warning(f"Rejected upload '{clean_original}' (duration={probed_duration:.1f}s): {dur_err}")
                    return None, dur_err

            logger.info(
                f"Securely saved upload: '{clean_original}' -> '{unique_filename}' "
                f"({file_size} bytes, duration={probed_duration:.2f}s, Profile: {effective_profile})"
            )

            # 4. Create Database Job record
            job = DubbingJob(
                user_id=user_id,
                input_type="file",
                original_filename=clean_original,
                stored_filename=unique_filename,
                video_path=str(stored_path),
                file_size_bytes=file_size,
                duration_seconds=probed_duration if probed_duration > 0.0 else None,
                source_language="en",
                source_accent=source_accent,
                target_language=target_language,
                quality_profile=effective_profile,
                email_recipient=email_recipient,
                status="pending",
                progress=0,
                current_step="Uploaded & Validated"
            )
            db.session.add(job)
            db.session.commit()

            # 5. Log initial step
            initial_log = JobStepLog(
                job_id=job.id,
                step_name="Video Ingestion",
                status="completed",
                message=f"Securely uploaded and validated video ({file_size / (1024*1024):.2f} MB)."
            )
            db.session.add(initial_log)
            db.session.commit()

            return job, None

        except Exception as e:
            if part_path is not None:
                try:
                    part_path.unlink(missing_ok=True)
                except Exception:
                    pass
            if stored_path is not None:
                try:
                    stored_path.unlink(missing_ok=True)
                except Exception:
                    pass
            self.last_error_code = 500
            logger.exception(f"Failed to process and store video upload: {e}")
            db.session.rollback()
            return None, f"Internal error during file storage: {str(e)}"
