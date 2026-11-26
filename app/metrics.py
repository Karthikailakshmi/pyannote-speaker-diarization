import os
import time
from dataclasses import dataclass
import psutil


@dataclass
class ResourceSnapshot:
    cpu_percent: float
    rss_mb: float


def snapshot_resources() -> ResourceSnapshot:
    process = psutil.Process(os.getpid())
    try:
        cpu = psutil.cpu_percent(interval=None)
    except Exception:
        cpu = 0.0
    rss_mb = process.memory_info().rss / (1024 * 1024)
    return ResourceSnapshot(cpu_percent=float(cpu), rss_mb=float(rss_mb))


def real_time_factor(processing_seconds: float, audio_seconds: float | None) -> float | None:
    if not audio_seconds or audio_seconds <= 0:
        return None
    return processing_seconds / audio_seconds
