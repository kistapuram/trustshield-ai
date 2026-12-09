"""Configuration for TrustShield AI."""
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

PRODUCTION = os.environ.get("APP_ENV") == "production"


def _database_url():
    url = os.environ.get("DATABASE_URL") or f"sqlite:///{BASE_DIR / 'instance' / 'trustshield.db'}"
    # Hosts hand out postgres:// or postgresql:// URLs. Name the driver we install
    # (psycopg2): newer SQLAlchemy would otherwise pick psycopg 3 and fail to start.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg2://" + url[len(prefix):]
    return url


def _local_secret():
    """A random key for this installation, kept outside version control."""
    if PRODUCTION:
        return secrets.token_hex(32)
    path = BASE_DIR / "instance" / "secret_key"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32), encoding="ascii")
    return path.read_text(encoding="ascii").strip()


class Config:
    SECRET_KEY = os.environ.get("TRUSTSHIELD_SECRET_KEY") or _local_secret()
    SQLALCHEMY_DATABASE_URI = _database_url()
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "").strip() or "gemini-flash-lite-latest"

    ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "")
    ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
    TRUST_PROXY = PRODUCTION
    SESSION_COOKIE_SECURE = PRODUCTION
    REMEMBER_COOKIE_SECURE = PRODUCTION
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    MODEL_DIR = BASE_DIR / "models"
    UPLOAD_DIR = BASE_DIR / "app" / "uploads"
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB uploads
    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}

    # Fraud Risk Score bands
    RISK_BANDS = {"low": (0, 30), "medium": (31, 60), "high": (61, 100)}

    SUPPORTED_LANGUAGES = {
        "en": "English",
        "hi": "हिन्दी",
        "te": "తెలుగు",
    }
    DEFAULT_LANGUAGE = "en"

    SESSION_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_DURATION = 60 * 60 * 24 * 14
