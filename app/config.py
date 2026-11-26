"""Environment configuration. The Hugging Face token is never logged or returned."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_ID = "pyannote/speaker-diarization-community-1"
SPEAKER_COUNT_TARGET_SECONDS = 1.0  # latency target for speaker-count detection
_PLACEHOLDER_TOKENS = {"", "your token", "your_token", "your-token", "your_hf_token", "hf_xxx"}


def _resolve_dir(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _env_number(name: str, default, cast=float):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass(frozen=True)
class Settings:
    hf_token: str = field(default="", repr=False)  # repr=False keeps it out of logs
    model_id: str = DEFAULT_MODEL_ID
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    report_dir: Path = PROJECT_ROOT / "data" / "reports"
    max_upload_mb: int = 500
    speaker_count_target_seconds: float = SPEAKER_COUNT_TARGET_SECONDS
    speaker_count_hard_limit_seconds: float = 1.5
    torch_threads: int = field(default_factory=lambda: os.cpu_count() or 1)
    batch_size: int | None = None  # None = pyannote default

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def temp_dir(self) -> Path:
        return self.upload_dir / "_tmp"

    def model_config_error(self) -> str | None:
        """Return a safe (token-free) message when the model cannot be configured."""
        if self.hf_token.strip().strip('"').lower() in _PLACEHOLDER_TOKENS:
            return "HF_TOKEN is not configured. Set a Hugging Face access token in the .env file."
        if not self.model_id.strip():
            return "MODEL_ID is not configured."
        return None

    def ensure_dirs(self) -> None:
        for directory in (self.upload_dir, self.report_dir, self.temp_dir):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    batch = int(_env_number("PIPELINE_BATCH_SIZE", 0, int)) or None
    return Settings(
        hf_token=os.getenv("HF_TOKEN", "").strip(),
        model_id=os.getenv("MODEL_ID", DEFAULT_MODEL_ID).strip(),
        upload_dir=_resolve_dir(os.getenv("UPLOAD_DIR", "data/uploads")),
        report_dir=_resolve_dir(os.getenv("REPORT_DIR", "data/reports")),
        max_upload_mb=int(_env_number("MAX_UPLOAD_MB", 500, int)),
        speaker_count_hard_limit_seconds=float(
            _env_number("SPEAKER_COUNT_HARD_LIMIT_SECONDS", 1.5)
        ),
        torch_threads=int(_env_number("TORCH_NUM_THREADS", os.cpu_count() or 1, int)),
        batch_size=batch,
    )


class _SecretFilter(logging.Filter):
    """Replaces the token with *** in every log record."""

    def __init__(self, secret: str):
        super().__init__()
        self._secret = secret

    def filter(self, record: logging.LogRecord) -> bool:
        if self._secret:
            message = record.getMessage()
            if self._secret in message:
                record.msg = message.replace(self._secret, "***")
                record.args = ()
        return True


def install_log_redaction(token: str) -> None:
    if token and len(token) > 4:
        flt = _SecretFilter(token)
        for handler in logging.getLogger().handlers:
            handler.addFilter(flt)
        for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "app"):
            logging.getLogger(name).addFilter(flt)
