import os
import queue
import threading
from pathlib import Path
from flask import Blueprint, request, jsonify, current_app, Response, send_file
from flask_login import current_user
from database.db import db
from models.job import DubbingJob, JobStepLog
from models.dictionary import CustomDictionaryEntry
from services.custom_dictionary_service import custom_dictionary_service, CustomDictionaryValidationError
from utils.validators import allowed_file, validate_job_parameters
from utils.file_utils import sanitize_filename, generate_unique_filename, cleanup_temp_files
from services.url_downloader import URLDownloaderService
from services.url_video_service import (
    URLVideoService,
    URLVideoServiceError,
    SSRFSecurityError,
    UnsupportedURLError,
    VideoDownloadError,
    VideoDurationExceededError,
    VideoSizeLimitExceededError
)
from services.pipeline_orchestrator import PipelineOrchestrator
from services.dubbing_pipeline import DubbingPipelineService
from services.quality_profile import QualityProfileManager, InvalidQualityProfileError
from utils.logger import logger

api_bp = Blueprint("api", __name__, url_prefix="/api")


def check_job_api_auth(job: DubbingJob) -> bool:
    """Verifies that the current user owns this job if it has an owner."""
    if job.user_id is not None:
        if not current_user.is_authenticated or current_user.id != job.user_id:
            return False
    return True


def async_run_pipeline(app, job_id: str):
    """Executes dubbing pipeline within Flask application context in a separate thread."""
    with app.app_context():
        pipeline = DubbingPipelineService(app)
        pipeline.run(job_id)


from services.upload_service import VideoUploadService

@api_bp.route("/profiles", methods=["GET"])
@api_bp.route("/quality-profiles", methods=["GET"])
def get_quality_profiles():
    """Returns available quality profiles for frontend UI selection."""
    return jsonify({
        "success": True,
        "profiles": QualityProfileManager.list_profiles(),
        "default": QualityProfileManager.get_default_profile_name()
    })


@api_bp.route("/video/check-url", methods=["GET", "POST"])
def check_video_url():
    """
    Inspects an online video URL (YouTube, Instagram, Facebook, Direct)
    and returns its metadata (title, duration, provider, thumbnail, resolution)
    without downloading the entire stream.
    """
    if request.method == "POST":
        data = request.get_json(silent=True) or request.form
        url = (data.get("url") or data.get("video_url") or "").strip()
    else:
        url = request.args.get("url", "").strip()

    if not url:
        return jsonify({"success": False, "error": "Video URL is required."}), 400

    service = URLVideoService()
    if not service.is_valid_url(url):
        return jsonify({
            "success": False,
            "error": "Invalid video URL. Scheme must be http/https and cannot access local or private network resources."
        }), 400

    try:
        metadata = service.inspect_url(url)
        return jsonify({
            "success": True,
            "metadata": metadata.to_dict()
        })
    except SSRFSecurityError as e:
        return jsonify({"success": False, "error": f"Security restriction: {str(e)}"}), 400
    except UnsupportedURLError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        logger.warning(f"URL check failed for {url}: {e}")
        return jsonify({
            "success": False,
            "error": "Unable to import this video from the provided URL. The video may be private, restricted, protected, or unsupported."
        }), 400


@api_bp.route("/upload", methods=["POST"])
def api_upload():
    """
    Dedicated REST endpoint for secure video upload & validation.
    Returns JSON metadata without exposing server filesystem paths.
    """
    file = request.files.get("video")
    source_accent = request.form.get("source_accent", "indian").strip().lower()
    target_language = request.form.get("target_language", "hi").strip().lower()
    quality_profile = request.form.get("quality_profile", current_app.config.get("DUBBING_QUALITY_PROFILE", "fast")).strip().lower()
    email_recipient = request.form.get("email", "").strip()

    upload_service = VideoUploadService(
        upload_folder=current_app.config["UPLOAD_FOLDER"],
        max_size_bytes=current_app.config.get("MAX_CONTENT_LENGTH", 50 * 1024 * 1024)
    )

    user_id = current_user.id if current_user.is_authenticated else None
    job, error_msg = upload_service.process_and_save(
        file=file,
        user_id=user_id,
        source_accent=source_accent,
        target_language=target_language,
        email_recipient=email_recipient,
        quality_profile=quality_profile
    )

    if error_msg:
        return jsonify({"success": False, "error": error_msg}), 400

    return jsonify({
        "success": True,
        "job_id": job.id,
        "original_filename": job.original_filename,
        "file_size_bytes": job.file_size_bytes,
        "quality_profile": job.quality_profile,
        "status": job.status,
        "created_at": job.created_at.isoformat() if job.created_at else None
    }), 201


@api_bp.route("/jobs", methods=["POST"])
def create_job():
    """
    Accepts video upload (file or URL) and initiates the real AI dubbing pipeline.
    """
    source_language = request.form.get("source_language", "en").strip().lower()
    source_accent = request.form.get("source_accent", "universal").strip().lower()
    target_language = request.form.get("target_language", "hi").strip().lower()
    quality_profile = request.form.get("quality_profile", current_app.config.get("DUBBING_QUALITY_PROFILE", "fast")).strip().lower()
    email_recipient = request.form.get("email", "").strip()
    save_to_history = request.form.get("save_to_history", "true").lower() == "true"
    input_mode = request.form.get("input_mode", "").strip().lower()
    video_url = request.form.get("video_url", "").strip()
    file = request.files.get("video")

    # Validate language parameters
    is_valid, err_msg = validate_job_parameters(source_language, source_accent, target_language)
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    # Validate quality profile
    try:
        profile_cfg = QualityProfileManager.get_profile(quality_profile)
        effective_profile = profile_cfg.name
    except InvalidQualityProfileError as e:
        return jsonify({"success": False, "error": str(e)}), 400

    upload_folder = Path(current_app.config["UPLOAD_FOLDER"])
    upload_folder.mkdir(parents=True, exist_ok=True)

    is_url_mode = (input_mode == "url") or (not input_mode and video_url and (not file or not file.filename))
    is_file_mode = (input_mode == "file") or (not input_mode and file and file.filename)

    # 1. Handle URL input if in URL mode
    if is_url_mode:
        if not video_url:
            return jsonify({"success": False, "error": "Please enter a valid video URL."}), 400

        url_service = URLVideoService(target_folder=upload_folder)
        if not url_service.is_valid_url(video_url):
            return jsonify({
                "success": False,
                "error": "Invalid video URL provided. Scheme must be http or https and cannot access private/local networks."
            }), 400

        try:
            url_meta = url_service.download_video(video_url)
            user_id = current_user.id if current_user.is_authenticated else None
            job = DubbingJob(
                user_id=user_id,
                input_type="url",
                source_url=video_url,
                original_filename=url_meta.original_filename,
                stored_filename=Path(url_meta.downloaded_path).name,
                video_path=url_meta.downloaded_path,
                file_size_bytes=url_meta.file_size_bytes,
                duration_seconds=url_meta.duration_seconds,
                source_language=source_language,
                source_accent=source_accent,
                target_language=target_language,
                quality_profile=effective_profile,
                save_to_history=save_to_history,
                email_recipient=email_recipient
            )
            # Store URL source telemetry
            parsed_domain = ""
            try:
                from urllib.parse import urlparse
                parsed_domain = urlparse(video_url).netloc
            except Exception:
                pass

            job.set_processing_metadata({
                "source_type": "url",
                "source_provider": url_meta.provider,
                "source_url_domain": parsed_domain,
                "original_filename": url_meta.original_filename,
                "downloaded_filename": Path(url_meta.downloaded_path).name,
                "source_duration": url_meta.duration_seconds,
                "source_resolution": list(url_meta.resolution)
            })
            db.session.add(job)
            db.session.commit()
        except SSRFSecurityError as e:
            return jsonify({"success": False, "error": f"Security restriction: {str(e)}"}), 400
        except (VideoDurationExceededError, VideoSizeLimitExceededError) as e:
            return jsonify({"success": False, "error": str(e)}), 400
        except URLVideoServiceError as e:
            logger.warning(f"URL video download failed for {video_url}: {e}")
            return jsonify({"success": False, "error": str(e)}), 400
        except Exception as e:
            logger.warning(f"URL video download unexpected failure for {video_url}: {e}")
            return jsonify({
                "success": False,
                "error": "Unable to import this video from the provided URL. The video may be private, restricted, protected, or unsupported."
            }), 400

    # 2. Handle File Upload using VideoUploadService
    elif is_file_mode:
        if not file or not file.filename:
            return jsonify({"success": False, "error": "Please provide a valid video file."}), 400

        upload_service = VideoUploadService(
            upload_folder=current_app.config["UPLOAD_FOLDER"],
            max_size_bytes=current_app.config.get("MAX_CONTENT_LENGTH", 50 * 1024 * 1024)
        )
        user_id = current_user.id if current_user.is_authenticated else None
        job, error_msg = upload_service.process_and_save(
            file=file,
            user_id=user_id,
            source_accent=source_accent,
            target_language=target_language,
            email_recipient=email_recipient,
            quality_profile=effective_profile
        )
        if error_msg:
            return jsonify({"success": False, "error": error_msg}), 400
        job.save_to_history = save_to_history
        db.session.commit()

    else:
        return jsonify({"success": False, "error": "Please provide either a video file upload or a video URL."}), 400

    logger.info(f"Created DubbingJob ID: {job.id} (Input: {job.input_type}, Target: {target_language}, Profile: {job.quality_profile})")

    # Launch AI Pipeline in background thread
    app_obj = current_app._get_current_object()
    thread = threading.Thread(target=async_run_pipeline, args=(app_obj, job.id), daemon=True)
    thread.start()

    return jsonify({
        "success": True,
        "job_id": job.id,
        "message": "AI Video Dubbing pipeline initiated.",
        "job": job.to_dict()
    }), 201


@api_bp.route("/jobs/<job_id>/status", methods=["GET"])
def get_job_status(job_id: str):
    """Returns real-time progress, status, and download links for the job."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job."}), 403

    return jsonify({
        "success": True,
        "job": job.to_dict()
    })


@api_bp.route("/jobs/<job_id>/logs", methods=["GET"])
def get_job_logs(job_id: str):
    """Returns live step logs for execution traceability."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job logs."}), 403

    logs = JobStepLog.query.filter_by(job_id=job_id).order_by(JobStepLog.timestamp.asc()).all()
    return jsonify({
        "success": True,
        "logs": [l.to_dict() for l in logs]
    })


@api_bp.route("/jobs/<job_id>", methods=["DELETE"])
def delete_job(job_id: str):
    """Deletes a job and its associated temp/output files."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized to delete this job."}), 403

    cleanup_temp_files(
        job.video_path,
        job.extracted_audio_path,
        job.synthesized_audio_path,
        job.aligned_audio_path,
        job.output_video_path
    )

    db.session.delete(job)
    db.session.commit()
    logger.info(f"Deleted Job ID: {job_id}")

    return jsonify({"success": True, "message": f"Job {job_id} deleted successfully."})


def async_run_lipsync(app, job_id: str):
    """Executes Stage 10 lip sync within Flask application context in a separate thread."""
    with app.app_context():
        orchestrator = PipelineOrchestrator(app)
        orchestrator.run_lipsync(job_id)


@api_bp.route("/jobs/<job_id>/lipsync", methods=["POST"])
def trigger_lipsync(job_id: str):
    """
    Triggers Stage 10: Audio-Video Merging & Lip Synchronization (Wav2Lip / Fallback)
    for a job that has completed audio alignment and verification.
    """
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not job.aligned_audio_path or not os.path.exists(job.aligned_audio_path):
        return jsonify({
            "success": False,
            "error": "Master aligned audio is not yet generated or verified for this job."
        }), 400

    app_obj = current_app._get_current_object()
    thread = threading.Thread(target=async_run_lipsync, args=(app_obj, job.id), daemon=True)
    thread.start()

    return jsonify({
        "success": True,
        "job_id": job.id,
        "message": "Lip synchronization initiated.",
        "status": job.status
    }), 202


@api_bp.route("/lipsync/environment", methods=["GET"])
def get_lipsync_environment():
    """
    Returns diagnostic inspection of PyTorch, CUDA, FFmpeg, and Wav2Lip checkpoint status.
    Never downloads arbitrary weights files.
    """
    from services.lipsync_service import LipSyncService
    lipsync = LipSyncService()
    env_status = lipsync.check_environment_compatibility()
    return jsonify({
        "success": True,
        "environment": env_status.to_dict()
    })


from services.incremental_pipeline_orchestrator import (
    IncrementalPipelineOrchestrator,
    PipelineEventBroker,
    PipelineEventType
)
from flask import Response
import json


def async_run_incremental_pipeline(app, job_id: str):
    """Executes the incremental pipeline within Flask app context in a background thread."""
    with app.app_context():
        orchestrator = IncrementalPipelineOrchestrator(app)
        orchestrator.run_incremental_pipeline(job_id)


@api_bp.route("/jobs/incremental", methods=["POST"])
def create_incremental_job():
    """
    Initiates the live/incremental progressive dubbing pipeline.
    Segments are processed through ASR -> NMT -> TTS -> Alignment -> Assembly -> Wav2Lip on the fly.
    """
    source_language = request.form.get("source_language", "en").strip().lower()
    source_accent = request.form.get("source_accent", "universal").strip().lower()
    target_language = request.form.get("target_language", "hi").strip().lower()
    quality_profile = request.form.get("quality_profile", current_app.config.get("DUBBING_QUALITY_PROFILE", "fast")).strip().lower()
    save_to_history = request.form.get("save_to_history", "true").lower() == "true"
    email_recipient = request.form.get("email", "").strip()

    is_valid, err_msg = validate_job_parameters(source_language, source_accent, target_language)
    if not is_valid:
        return jsonify({"success": False, "error": err_msg}), 400

    if "video" not in request.files:
        return jsonify({"success": False, "error": "Video file upload is required for incremental dubbing."}), 400

    file = request.files["video"]
    upload_service = VideoUploadService(
        upload_folder=current_app.config["UPLOAD_FOLDER"],
        max_size_bytes=current_app.config.get("MAX_CONTENT_LENGTH", 100 * 1024 * 1024)
    )
    user_id = current_user.id if current_user.is_authenticated else None
    job, error_msg = upload_service.process_and_save(
        file=file,
        user_id=user_id,
        source_accent=source_accent,
        target_language=target_language,
        email_recipient=email_recipient,
        quality_profile=quality_profile
    )
    if error_msg:
        return jsonify({"success": False, "error": error_msg}), 400

    job.save_to_history = save_to_history
    db.session.commit()

    logger.info(f"Created Incremental DubbingJob ID: {job.id} (Target: {target_language})")

    # Launch Incremental Pipeline in background thread
    app_obj = current_app._get_current_object()
    thread = threading.Thread(target=async_run_incremental_pipeline, args=(app_obj, job.id), daemon=True)
    thread.start()

    return jsonify({
        "success": True,
        "job_id": job.id,
        "message": "Incremental live dubbing pipeline initiated.",
        "mode": "incremental",
        "events_url": f"/api/jobs/{job.id}/events",
        "job": job.to_dict()
    }), 201


@api_bp.route("/jobs/<job_id>/events", methods=["GET"])
def stream_job_events(job_id: str):
    """
    SSE (Server-Sent Events) endpoint streaming real-time segment-by-segment progress events.
    """
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job events."}), 403

    def _event_generator():
        q = PipelineEventBroker.subscribe(job_id)
        try:
            while True:
                try:
                    event = q.get(timeout=20)
                    yield f"data: {json.dumps(event.to_dict())}\n\n"
                    if event.event_type in (PipelineEventType.FINAL_VIDEO_READY, PipelineEventType.PIPELINE_ERROR):
                        break
                except queue.Empty:
                    # Heartbeat comment to keep connection alive
                    yield ": keepalive\n\n"
        finally:
            PipelineEventBroker.unsubscribe(job_id, q)

    return Response(
        _event_generator(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )


@api_bp.route("/jobs/<job_id>/incremental_status", methods=["GET"])
def get_incremental_status(job_id: str):
    """
    Polling-based status endpoint returning latest job status and all granular segment events.
    """
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job status."}), 403

    history = PipelineEventBroker.get_history(job_id)
    return jsonify({
        "success": True,
        "job": job.to_dict(),
        "events": history
    })


# ==============================================================================
# Custom Dictionary API Endpoints
# ==============================================================================

@api_bp.route("/dictionary", methods=["GET"])
def get_dictionary_entries():
    """Returns custom dictionary entries with optional filters."""
    target_lang = request.args.get("target_language") or request.args.get("language")
    category = request.args.get("category")
    search = request.args.get("search") or request.args.get("q")
    enabled_only = request.args.get("enabled_only", "false").lower() in ("true", "1", "yes")
    user_id = current_user.id if current_user.is_authenticated else None

    # Seed default terms if database is empty
    custom_dictionary_service.seed_default_terms_if_empty(user_id=user_id)

    entries = custom_dictionary_service.get_entries(
        user_id=user_id,
        target_language=target_lang,
        category=category,
        search=search,
        enabled_only=enabled_only
    )
    return jsonify({
        "success": True,
        "count": len(entries),
        "entries": [e.to_dict() for e in entries]
    })


@api_bp.route("/dictionary", methods=["POST"])
def create_dictionary_entry():
    """Adds a new custom dictionary entry."""
    data = request.get_json(silent=True) or request.form
    src = (data.get("source_term") or "").strip()
    rep = (data.get("replacement_term") or "").strip()
    target_lang = (data.get("target_language") or "all").strip()
    case_sens = bool(data.get("case_sensitive", False))
    cat = (data.get("category") or "general").strip()
    enabled = bool(data.get("enabled", True))
    user_id = current_user.id if current_user.is_authenticated else None

    try:
        entry = custom_dictionary_service.add_entry(
            source_term=src,
            replacement_term=rep,
            target_language=target_lang,
            user_id=user_id,
            case_sensitive=case_sens,
            category=cat,
            enabled=enabled
        )
        return jsonify({
            "success": True,
            "message": f"Added dictionary entry for '{src}' -> '{rep}'",
            "entry": entry.to_dict()
        }), 201
    except CustomDictionaryValidationError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        logger.error(f"Error creating dictionary entry: {e}")
        return jsonify({"success": False, "error": f"Failed to create dictionary entry: {str(e)}"}), 500


@api_bp.route("/dictionary/<int:entry_id>", methods=["PUT", "PATCH"])
def update_dictionary_entry(entry_id: int):
    """Updates an existing custom dictionary entry."""
    data = request.get_json(silent=True) or request.form
    user_id = current_user.id if current_user.is_authenticated else None

    try:
        entry = custom_dictionary_service.update_entry(
            entry_id=entry_id,
            source_term=data.get("source_term"),
            replacement_term=data.get("replacement_term"),
            target_language=data.get("target_language"),
            case_sensitive=data.get("case_sensitive"),
            category=data.get("category"),
            enabled=data.get("enabled"),
            user_id=user_id
        )
        return jsonify({
            "success": True,
            "message": "Dictionary entry updated successfully.",
            "entry": entry.to_dict()
        })
    except CustomDictionaryValidationError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Failed to update entry: {str(e)}"}), 500


@api_bp.route("/dictionary/<int:entry_id>", methods=["DELETE"])
def delete_dictionary_entry(entry_id: int):
    """Deletes a custom dictionary entry."""
    user_id = current_user.id if current_user.is_authenticated else None
    deleted = custom_dictionary_service.delete_entry(entry_id=entry_id, user_id=user_id)
    if not deleted:
        return jsonify({"success": False, "error": "Dictionary entry not found or unauthorized."}), 404
    return jsonify({"success": True, "message": "Dictionary entry deleted successfully."})


@api_bp.route("/dictionary/import", methods=["POST"])
def import_dictionary_csv():
    """Imports dictionary terms from an uploaded CSV file or text payload."""
    user_id = current_user.id if current_user.is_authenticated else None
    csv_text = ""

    if "file" in request.files:
        uploaded = request.files["file"]
        if uploaded and uploaded.filename:
            csv_text = uploaded.read().decode("utf-8", errors="replace")
    elif request.is_json:
        data = request.get_json(silent=True) or {}
        csv_text = data.get("csv_content", "")
    elif request.form.get("csv_content"):
        csv_text = request.form.get("csv_content", "")

    if not csv_text.strip():
        return jsonify({"success": False, "error": "No CSV content or file provided."}), 400

    result = custom_dictionary_service.import_from_csv(csv_content=csv_text, user_id=user_id)
    return jsonify({
        "success": True,
        "imported_count": result["imported_count"],
        "skipped_count": result["skipped_count"],
        "errors": result["errors"]
    })


@api_bp.route("/dictionary/export", methods=["GET"])
def export_dictionary_csv():
    """Exports custom dictionary entries as downloadable CSV."""
    user_id = current_user.id if current_user.is_authenticated else None
    target_lang = request.args.get("target_language")
    csv_str = custom_dictionary_service.export_to_csv(user_id=user_id, target_language=target_lang)

    return Response(
        csv_str,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=dubsync_custom_dictionary.csv",
            "Content-Type": "text/csv; charset=utf-8"
        }
    )


# ==============================================================================
# Segments & Manifest API Endpoints
# ==============================================================================

@api_bp.route("/jobs/<job_id>/segments", methods=["GET"])
def get_job_segments(job_id: str):
    """Returns the segmented outputs metadata and download URLs for a job."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job segments."}), 403

    segments = job.get_segments()
    return jsonify({
        "success": True,
        "job_id": job.id,
        "duration_seconds": job.duration_seconds,
        "is_segmented": job.is_segmented,
        "segment_count": job.segment_count or len(segments),
        "completed_segments": job.completed_segments,
        "segments": segments,
        "complete_download_url": f"/api/jobs/{job.id}/download/complete" if job.status in ("completed", "COMPLETED") else None
    })


@api_bp.route("/jobs/<job_id>/manifest", methods=["GET"])
def get_job_manifest(job_id: str):
    """Returns manifest.json content for a completed job."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized access to job manifest."}), 403

    manifest_path = job.output_manifest_path or str(Path("outputs") / job.id / "manifest.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            return jsonify({"success": True, "manifest": manifest_data})
        except Exception as e:
            return jsonify({"success": False, "error": f"Failed to parse manifest: {e}"}), 500

    # Build fallback manifest representation from job record
    return jsonify({
        "success": True,
        "manifest": {
            "job_id": job.id,
            "source_duration": job.duration_seconds,
            "segment_count": job.segment_count,
            "segments": job.get_segments(),
            "complete_video": "dubbed_complete.mp4"
        }
    })


@api_bp.route("/jobs/<job_id>/segments/<int:part_index>/download", methods=["GET"])
def download_job_segment(job_id: str, part_index: int):
    """Downloads a specific output segment (e.g. dubbed_part_01.mp4)."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized download access."}), 403

    part_filename = f"dubbed_part_{part_index:02d}.mp4"
    part_path = Path("outputs") / job.id / part_filename

    # Also check if it was single segment fallback
    if not part_path.exists():
        if part_index == 1 and job.output_video_path and os.path.exists(job.output_video_path):
            part_path = Path(job.output_video_path)
        else:
            return jsonify({"success": False, "error": f"Segment part {part_index} not found on server."}), 404

    target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
    return send_file(
        str(part_path),
        as_attachment=True,
        download_name=f"DubSync_{target_lang_name}_{Path(job.original_filename).stem}_Part{part_index:02d}.mp4"
    )


@api_bp.route("/jobs/<job_id>/download/complete", methods=["GET"])
def download_complete_job_video(job_id: str):
    """Downloads the combined complete dubbed video."""
    job = DubbingJob.query.get(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found."}), 404

    if not check_job_api_auth(job):
        return jsonify({"success": False, "error": "Unauthorized download access."}), 403

    complete_path = Path("outputs") / job.id / "dubbed_complete.mp4"
    if not complete_path.exists():
        if job.output_video_path and os.path.exists(job.output_video_path):
            complete_path = Path(job.output_video_path)
        else:
            return jsonify({"success": False, "error": "Complete video file not found on server."}), 404

    target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
    return send_file(
        str(complete_path),
        as_attachment=True,
        download_name=f"DubSync_{target_lang_name}_{Path(job.original_filename).stem}_Complete.mp4"
    )



