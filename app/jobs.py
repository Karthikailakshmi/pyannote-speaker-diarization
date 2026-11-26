"""Thread-safe in-memory job registry.

NOTE: job state lives in process memory only. Restarting the server loses every
job (uploaded files stay on disk but can no longer be analysed or queried).
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from .audio_converter import AudioInfo


class JobStatus(str, Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    CONVERTING = "converting"
    DIARIZING = "diarizing"
    COMPLETED = "completed"
    FAILED = "failed"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Segment:
    speaker: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Job:
    job_id: str
    original_filename: str
    stored_path: Path
    size_bytes: int
    audio: AudioInfo
    status: JobStatus = JobStatus.UPLOADED
    error: str | None = None
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    segments: list[Segment] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)  # raw numeric measurements


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def begin_analysis(self, job_id: str) -> tuple[bool, JobStatus | None]:
        """Atomically move UPLOADED/FAILED -> QUEUED. Returns (started, current_status)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, None
            if job.status in (JobStatus.UPLOADED, JobStatus.FAILED):
                job.status = JobStatus.QUEUED
                job.error = None
                job.started_at = job.finished_at = None
                return True, job.status
            return False, job.status

    def set_status(self, job_id: str, status: JobStatus) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = status
            if job.started_at is None:
                job.started_at = _now()

    def complete(self, job_id: str, segments: list[Segment], metrics: dict) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.segments = segments
            job.metrics = metrics
            job.status = JobStatus.COMPLETED
            job.finished_at = _now()

    def fail(self, job_id: str, message: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.FAILED
            job.error = message
            job.finished_at = _now()
