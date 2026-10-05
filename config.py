import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Ensure required runtime folders exist
(BASE_DIR / "database").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "uploads").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "outputs").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "temp").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)

DEFAULT_SQLITE_PATH = (BASE_DIR / "database" / "dubsync.db").as_posix()


def _resolve_database_uri() -> str:
    """Resolve database URI, converting relative SQLite paths to absolute paths."""
    uri = os.getenv("DATABASE_URL")
    if not uri:
        return f"sqlite:///{DEFAULT_SQLITE_PATH}"
    
    if uri.startswith("postgres://"):
        return uri.replace("postgres://", "postgresql://", 1)

    if uri.startswith("sqlite:///"):
        raw_path = uri[10:]
        if raw_path == ":memory:":
            return "sqlite:///:memory:"
        # If relative path
        if not os.path.isabs(raw_path) and ":" not in raw_path:
            abs_p = (BASE_DIR / raw_path).resolve()
            abs_p.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{abs_p.as_posix()}"
        else:
            return f"sqlite:///{Path(raw_path).as_posix()}"
            
    return uri


class BaseConfig:
    """Base configuration with shared defaults."""
    SECRET_KEY = os.getenv("SECRET_KEY", "dubsync-ai-default-dev-secret-key-change-in-prod-2026")
    
    # Project Paths
    BASE_DIR = BASE_DIR
    UPLOAD_FOLDER = BASE_DIR / os.getenv("UPLOAD_FOLDER", "uploads")
    OUTPUT_FOLDER = BASE_DIR / os.getenv("OUTPUT_FOLDER", "outputs")
    TEMP_FOLDER = BASE_DIR / os.getenv("TEMP_FOLDER", "temp")
    
    # Upload Limitations
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", 100 * 1024 * 1024))  # 100MB
    ALLOWED_EXTENSIONS = {"mp4", "webm", "mov", "mkv", "avi"}
    MAX_VIDEO_DURATION_SECONDS = int(os.getenv("MAX_VIDEO_DURATION_SECONDS", 1500))  # 25 mins (1500s)
    
    # URL Video Ingestion Limitations & Security
    MAX_URL_VIDEO_SIZE_MB = int(os.getenv("MAX_URL_VIDEO_SIZE_MB", 50))  # 50MB
    MAX_URL_VIDEO_DURATION_SECONDS = int(os.getenv("MAX_URL_VIDEO_DURATION_SECONDS", 1500))  # 25 mins
    URL_DOWNLOAD_TIMEOUT_SECONDS = int(os.getenv("URL_DOWNLOAD_TIMEOUT_SECONDS", 120))  # 120 seconds
    
    # Supported Languages (Universal English Speech Recognition)
    SUPPORTED_SOURCE_LANGUAGES = {"en": "English (All Accents Supported)"}
    SUPPORTED_TARGET_LANGUAGES = {
        "hi": "Hindi",
        "kn": "Kannada"
    }
    
    # Database Configuration
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_DATABASE_URI = _resolve_database_uri()

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = BASE_DIR / "logs" / "dubsync.log"

    # AI Pipeline Models & Device Configuration
    WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
    NLLB_MODEL_NAME = os.getenv("NLLB_MODEL_NAME", "facebook/nllb-200-distilled-600M")
    DEVICE = os.getenv("DEVICE", "cuda" if os.getenv("USE_CUDA", "false").lower() == "true" else "cpu")

    # Wav2Lip Neural Lip Sync Configuration
    WAV2LIP_CHECKPOINT_PATH = os.getenv(
        "WAV2LIP_CHECKPOINT_PATH",
        (BASE_DIR / "models" / "checkpoints" / "Wav2Lip-SD-GAN.pt").as_posix()
    )
    WAV2LIP_DEVICE = os.getenv("WAV2LIP_DEVICE", "cpu" if os.name == "nt" else "cuda")
    WAV2LIP_BATCH_SIZE = int(os.getenv("WAV2LIP_BATCH_SIZE", "8" if os.name == "nt" else "32"))
    WAV2LIP_FALLBACK_ON_ERROR = os.getenv("WAV2LIP_FALLBACK_ON_ERROR", "true").lower() == "true"
    WAV2LIP_SMOOTH_BOX = os.getenv("WAV2LIP_SMOOTH_BOX", "true").lower() == "true"

    # Deployment & Licensing Mode ('academic' or 'commercial')
    DEPLOYMENT_MODE = os.getenv("DEPLOYMENT_MODE", "academic").lower()

    # AI Pipeline Providers
    ASR_PROVIDER = os.getenv("ASR_PROVIDER", "faster_whisper").lower()
    TRANSLATION_PROVIDER = os.getenv("TRANSLATION_PROVIDER", "nllb").lower()
    TTS_PROVIDER = os.getenv("TTS_PROVIDER", "indic_tts").lower()
    DIARIZATION_PROVIDER = os.getenv("DIARIZATION_PROVIDER", "pyannote").lower()
    LIPSYNC_PROVIDER = os.getenv("LIPSYNC_PROVIDER", "wav2lip").lower()

    # Configurable Quality Profile System ('fast', 'standard', 'high')
    DUBBING_QUALITY_PROFILE = os.getenv("DUBBING_QUALITY_PROFILE", "standard").lower()
    FAST_VIDEO_HEIGHT = int(os.getenv("FAST_VIDEO_HEIGHT", "360"))
    FAST_VIDEO_FPS = float(os.getenv("FAST_VIDEO_FPS", "15.0"))
    FAST_WAV2LIP_BATCH_SIZE = int(os.getenv("FAST_WAV2LIP_BATCH_SIZE", "8"))
    STANDARD_VIDEO_HEIGHT = int(os.getenv("STANDARD_VIDEO_HEIGHT", "720"))
    STANDARD_WAV2LIP_BATCH_SIZE = int(os.getenv("STANDARD_WAV2LIP_BATCH_SIZE", "12"))
    HIGH_VIDEO_HEIGHT = int(os.getenv("HIGH_VIDEO_HEIGHT", "1080"))
    HIGH_WAV2LIP_BATCH_SIZE = int(os.getenv("HIGH_WAV2LIP_BATCH_SIZE", "16"))


class DevelopmentConfig(BaseConfig):
    """Development environment configuration."""
    DEBUG = True
    TESTING = False
    ENV = "development"


class TestingConfig(BaseConfig):
    """Testing environment configuration."""
    DEBUG = False
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    WTF_CSRF_ENABLED = False


class ProductionConfig(BaseConfig):
    """Production environment configuration."""
    DEBUG = False
    TESTING = False
    ENV = "production"
    SECRET_KEY = os.getenv("SECRET_KEY")


config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig
}


def get_config():
    env = os.getenv("FLASK_ENV", os.getenv("APP_ENV", "development")).lower()
    return config_by_name.get(env, DevelopmentConfig)
