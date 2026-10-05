import os
import uuid
import mimetypes
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename
from database.db import db
from models.job import DubbingJob, JobStepLog
from services.quality_profile import QualityProfileManager, InvalidQualityProfileError
from utils.logger import logger

# Supported formats: MP4, MOV, WEBM, MKV
ALLOWED_EXTENSIONS = {"mp4", "mov", "webm", "mkv"}
ALLOWED_MIME_TYPES = {
    "video/mp4",
    "video/quicktime",
    "video/webm",
    "video/x-matroska",
    "video/mkv",
    "application/octet-stream"  # Browser generic binary fallback
}


class VideoUploadService:
    """
    Secure Video Upload Subsystem Service.
    Enforces extension validation, MIME type checking, size limitations,
    safe unique filename generation, and DB record persistence.
    """

    def __init__(self, upload_folder: Optional[str] = None, max_size_bytes: int = 50 * 1024 * 1024):
        self.upload_folder = Path(upload_folder) if upload_folder else Path("uploads")
        self.upload_folder.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = max_size_bytes

    def validate_file(self, file: Optional[FileStorage]) -> Tuple[bool, Optional[str]]:
        """
        Validates uploaded file against missing files, empty filenames,
        forbidden extensions, disallowed MIME types, and oversized limits.
        """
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

        # MIME type validation where possible
        content_type = (file.content_type or "").lower().split(";")[0].strip()
        if content_type and content_type not in ALLOWED_MIME_TYPES:
            # Fallback check against extension MIME
            guessed_type, _ = mimetypes.guess_type(filename)
            if guessed_type and guessed_type.lower() not in ALLOWED_MIME_TYPES:
                logger.warning(f"Rejected MIME type '{content_type}' for file '{filename}'.")
                return False, f"Invalid video content type '{content_type}'. Must be a valid video stream."

        # Check file length / size
        # Check stream content length if available
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)  # Reset stream position to start

        if file_size <= 0:
            return False, "The uploaded video file is empty (0 bytes)."

        if file_size > self.max_size_bytes:
            max_mb = self.max_size_bytes / (1024 * 1024)
            actual_mb = file_size / (1024 * 1024)
            return False, f"File size ({actual_mb:.1f}MB) exceeds the maximum allowed limit of {max_mb:.0f}MB."

        return True, None

    def process_and_save(
        self,
        file: FileStorage,
        user_id: Optional[int] = None,
        source_accent: str = "indian",
        target_language: str = "hi",
        email_recipient: Optional[str] = None,
        quality_profile: Optional[str] = None
    ) -> Tuple[Optional[DubbingJob], Optional[str]]:
        """
        Saves the validated video file with a safe unique filename outside static/
        and creates an associated database record linked to the user.
        """
        is_valid, error = self.validate_file(file)
        if not is_valid:
            return None, error

        # Resolve & validate quality profile
        try:
            profile_cfg = QualityProfileManager.get_profile(quality_profile)
            effective_profile = profile_cfg.name
        except InvalidQualityProfileError as e:
            return None, str(e)

        try:
            # 1. Sanitize original filename (for display only - NEVER trust for filesystem path)
            clean_original = secure_filename(file.filename) or "uploaded_video.mp4"
            ext = clean_original.rsplit(".", 1)[-1].lower() if "." in clean_original else "mp4"

            # 2. Generate cryptographically safe unique UUID filename
            unique_filename = f"{uuid.uuid4().hex}.{ext}"
            stored_path = self.upload_folder / unique_filename

            # 3. Save stream directly to secure storage directory
            file.save(str(stored_path))
            file_size = os.path.getsize(str(stored_path))

            logger.info(f"Securely saved upload: '{clean_original}' -> '{unique_filename}' ({file_size} bytes, Profile: {effective_profile})")

            # 4. Create Database Job record
            job = DubbingJob(
                user_id=user_id,
                input_type="file",
                original_filename=clean_original,
                stored_filename=unique_filename,
                video_path=str(stored_path),
                file_size_bytes=file_size,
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
            logger.exception(f"Failed to process and store video upload: {e}")
            db.session.rollback()
            return None, f"Internal error during file storage: {str(e)}"
