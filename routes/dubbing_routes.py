import os
from pathlib import Path
from flask import Blueprint, render_template, abort, send_file, redirect, url_for, flash, request, jsonify, current_app
from flask_login import current_user, login_required
from database.db import db
from models.job import DubbingJob, JobStepLog
from services.upload_service import VideoUploadService
from services.url_video_service import (
    URLVideoService,
    URLVideoServiceError,
    SSRFSecurityError,
    UnsupportedURLError,
    VideoDurationExceededError,
    VideoSizeLimitExceededError
)
from services.quality_profile import QualityProfileManager
from utils.logger import logger

dubbing_bp = Blueprint("dubbing", __name__)


def verify_job_authorization(job: DubbingJob) -> bool:
    """
    Ensures the requesting user has permission to access the job.
    If the job belongs to a user, the current_user must be authenticated and match user_id.
    """
    if job.user_id is not None:
        if not current_user.is_authenticated or current_user.id != job.user_id:
            return False
    return True


@dubbing_bp.route("/new", methods=["GET", "POST"])
@dubbing_bp.route("/upload", methods=["GET", "POST"])
def upload_page():
    """Renders the New Dubbing / Upload page and handles video submissions (File or URL)."""
    if request.method == "POST":
        input_mode = request.form.get("input_mode", "").strip().lower()
        file = request.files.get("video")
        video_url = request.form.get("video_url", "").strip()
        source_language = request.form.get("source_language", "en").strip().lower()
        source_accent = request.form.get("source_accent", "indian").strip().lower()
        target_language = request.form.get("target_language", "hi").strip().lower()
        quality_profile = request.form.get("quality_profile", current_app.config.get("DUBBING_QUALITY_PROFILE", "fast")).strip().lower()
        email_recipient = request.form.get("email", "").strip()

        is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json

        if source_language != "en":
            error_msg = "Only English source videos are supported. English speech was not detected or specified."
            if is_ajax:
                return jsonify({"success": False, "error": error_msg}), 400
            flash(error_msg, "danger")
            return render_template("upload.html", profiles=QualityProfileManager.list_profiles(), default_profile=QualityProfileManager.get_default_profile_name()), 400

        if target_language not in ("hi", "kn"):
            error_msg = f"Unsupported target language '{target_language}'. Only Hindi ('hi') and Kannada ('kn') are supported."
            if is_ajax:
                return jsonify({"success": False, "error": error_msg}), 400
            flash(error_msg, "danger")
            return render_template("upload.html", profiles=QualityProfileManager.list_profiles(), default_profile=QualityProfileManager.get_default_profile_name()), 400

        job = None
        error_msg = None
        user_id = current_user.id if current_user.is_authenticated else None

        # Determine effective mode
        is_url_mode = (input_mode == "url") or (not input_mode and video_url and (not file or not file.filename))
        is_file_mode = (input_mode == "file") or (not input_mode and file and file.filename)

        # 1. Handle URL Import
        if is_url_mode:
            if not video_url:
                error_msg = "Please enter a valid video URL to import."
            else:
                url_service = URLVideoService(target_folder=current_app.config["UPLOAD_FOLDER"])
                if not url_service.is_valid_url(video_url):
                    error_msg = "Invalid video URL provided. Scheme must be http or https and cannot access private/local networks."
                else:
                    try:
                        url_meta = url_service.download_video(video_url)
                        parsed_domain = ""
                        try:
                            from urllib.parse import urlparse
                            parsed_domain = urlparse(video_url).netloc
                        except Exception:
                            pass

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
                            quality_profile=quality_profile,
                            save_to_history=True,
                            email_recipient=email_recipient
                        )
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
                        error_msg = f"Security restriction: {str(e)}"
                    except (VideoDurationExceededError, VideoSizeLimitExceededError) as e:
                        error_msg = str(e)
                    except URLVideoServiceError as e:
                        logger.warning(f"URL video download failed on upload page for {video_url}: {e}")
                        error_msg = str(e)
                    except Exception as e:
                        logger.warning(f"URL video download unexpected failure on upload page for {video_url}: {e}")
                        error_msg = "Unable to import this video from the provided URL. The video may be private, restricted, protected, or unsupported."

        # 2. Handle File Upload
        elif is_file_mode:
            if not file or not file.filename:
                error_msg = "Please select a valid video file to upload."
            else:
                upload_service = VideoUploadService(
                    upload_folder=current_app.config["UPLOAD_FOLDER"],
                    max_size_bytes=current_app.config.get("MAX_CONTENT_LENGTH", 50 * 1024 * 1024)
                )
                job, error_msg = upload_service.process_and_save(
                    file=file,
                    user_id=user_id,
                    source_accent=source_accent,
                    target_language=target_language,
                    email_recipient=email_recipient,
                    quality_profile=quality_profile
                )
        else:
            error_msg = "Please select a video file or enter a video URL."

        if error_msg:
            if is_ajax:
                return jsonify({"success": False, "error": error_msg}), 400
            flash(error_msg, "danger")
            return render_template("upload.html", profiles=QualityProfileManager.list_profiles(), default_profile=QualityProfileManager.get_default_profile_name()), 400

        # Launch background pipeline thread (skip in unit test environments)
        if not current_app.config.get("TESTING"):
            from routes.api_routes import async_run_pipeline
            import threading
            app_obj = current_app._get_current_object()
            thread = threading.Thread(target=async_run_pipeline, args=(app_obj, job.id), daemon=True)
            thread.start()

        if is_ajax:
            return jsonify({
                "success": True,
                "job_id": job.id,
                "original_filename": job.original_filename,
                "status": job.status,
                "redirect_url": url_for("dubbing.processing_page", job_id=job.id)
            }), 201

        flash(f"Video '{job.original_filename}' submitted! Dubbing pipeline started.", "success")
        return redirect(url_for("dubbing.processing_page", job_id=job.id))

    profiles = QualityProfileManager.list_profiles()
    default_profile = QualityProfileManager.get_default_profile_name()
    return render_template("upload.html", profiles=profiles, default_profile=default_profile)


@dubbing_bp.route("/processing/<job_id>")
def processing_page(job_id: str):
    """Renders the real-time processing dashboard for an active or completed dubbing job."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You do not have permission to access this dubbing job.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    step_logs = JobStepLog.query.filter_by(job_id=job_id).order_by(JobStepLog.timestamp.asc()).all()
    quality_cfg = QualityProfileManager.get_profile(job.quality_profile)
    return render_template("processing.html", job=job, logs=step_logs, quality_config=quality_cfg)


@dubbing_bp.route("/result/<job_id>")
def result_page(job_id: str):
    """Renders the final result preview and download page for a completed dubbing job."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You do not have permission to access this dubbing job result.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    # If job is still processing, redirect to processing page
    if job.status not in ("completed", "COMPLETED", "failed", "FAILED"):
        return redirect(url_for("dubbing.processing_page", job_id=job.id))

    meta = job.get_processing_metadata()
    quality_cfg = QualityProfileManager.get_profile(job.quality_profile)
    return render_template("result.html", job=job, meta=meta, quality_config=quality_cfg)


@dubbing_bp.route("/jobs/<job_id>")
def job_detail(job_id: str):
    """Router for job details: redirects to result if completed, else processing."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You do not have permission to access this job.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    if job.status in ("completed", "COMPLETED"):
        return redirect(url_for("dubbing.result_page", job_id=job.id))
    return redirect(url_for("dubbing.processing_page", job_id=job.id))


@dubbing_bp.route("/history")
@login_required
def history_page():
    """Renders user's personal video dubbing history records."""
    jobs = DubbingJob.query.filter_by(user_id=current_user.id).order_by(DubbingJob.created_at.desc()).all()
    return render_template("history.html", jobs=jobs)


@dubbing_bp.route("/download/<job_id>")
def download_output(job_id: str):
    """Securely validates and serves the final dubbed video MP4."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You are not authorized to download this video.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    if job.status not in ("completed", "COMPLETED"):
        flash("Video processing is not yet completed.", "warning")
        return redirect(url_for("dubbing.processing_page", job_id=job.id))

    if not job.output_video_path or not os.path.exists(job.output_video_path):
        flash("The final video file is not available on the server.", "danger")
        return redirect(url_for("dubbing.history_page"))

    target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
    return send_file(
        job.output_video_path,
        as_attachment=True,
        download_name=f"DubSync_{target_lang_name}_{Path(job.original_filename).stem}.mp4"
    )


@dubbing_bp.route("/stream/<job_id>")
def stream_video(job_id: str):
    """Streams the final dubbed video directly for in-browser playback."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        abort(403, description="Unauthorized to stream this video.")

    if not job.output_video_path or not os.path.exists(job.output_video_path):
        abort(404, description="Output video file not found on server.")

    return send_file(
        job.output_video_path,
        mimetype="video/mp4",
        as_attachment=False
    )


@dubbing_bp.route("/stream_original/<job_id>")
def stream_original_video(job_id: str):
    """Streams the original source video for side-by-side comparison in Result."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        abort(403, description="Unauthorized to stream this video.")

    if not job.video_path or not os.path.exists(job.video_path):
        abort(404, description="Original source video not found on server.")

    return send_file(
        job.video_path,
        mimetype="video/mp4",
        as_attachment=False
    )


@dubbing_bp.route("/dictionary")
def dictionary_page():
    """Renders the Custom Dictionary management page."""
    return render_template("dictionary.html")


@dubbing_bp.route("/download/<job_id>/part/<int:part_index>")
def download_segment_output(job_id: str, part_index: int):
    """Securely downloads a specific dubbed segment partition (e.g. dubbed_part_01.mp4)."""
    job = DubbingJob.query.get_or_404(job_id)
    
    if not verify_job_authorization(job):
        flash("You are not authorized to download this video segment.", "danger")
        return redirect(url_for("auth.dashboard") if current_user.is_authenticated else url_for("main.index")), 403

    part_filename = f"dubbed_part_{part_index:02d}.mp4"
    part_path = Path("outputs") / job.id / part_filename

    if not part_path.exists():
        if part_index == 1 and job.output_video_path and os.path.exists(job.output_video_path):
            part_path = Path(job.output_video_path)
        else:
            flash(f"Segment Part {part_index} not found on server.", "danger")
            return redirect(url_for("dubbing.result_page", job_id=job.id))

    target_lang_name = "Hindi" if job.target_language == "hi" else "Kannada"
    return send_file(
        str(part_path),
        as_attachment=True,
        download_name=f"DubSync_{target_lang_name}_{Path(job.original_filename).stem}_Part{part_index:02d}.mp4"
    )

