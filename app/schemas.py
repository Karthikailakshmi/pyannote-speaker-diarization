from typing import Any, Literal
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    job_id: str
    filename: str
    audio_duration_seconds: float | None = None
    status: str = "uploaded"


class AnalyzeResponse(BaseModel):
    job_id: str
    status: str
    message: str


class Segment(BaseModel):
    speaker_id: str
    start_seconds: float
    end_seconds: float
    duration_seconds: float


class MissedSpeechInterval(BaseModel):
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    reason: str
    status: Literal["suspected", "reviewed"] = "suspected"


class AnalysisResult(BaseModel):
    job_id: str
    filename: str
    status: str
    audio_duration_seconds: float | None = None
    speaker_count: int | None = None
    speaker_count_status: str = "unconfirmed"
    speaker_count_latency_seconds: float | None = None
    speaker_count_deadline_met: bool | None = None
    full_processing_latency_seconds: float | None = None
    rtf: float | None = None
    cpu_percent: float | None = None
    peak_rss_mb: float | None = None
    speakers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    segments: list[Segment] = Field(default_factory=list)
    suspected_missed_speech: list[MissedSpeechInterval] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
