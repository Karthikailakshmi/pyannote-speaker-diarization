"""Diarization engine (pyannote, CPU) and the background job runner."""

from __future__ import annotations

import inspect
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio_converter import (
    TARGET_SAMPLE_RATE, AudioError, FFmpegNotFoundError, convert_to_wav, load_samples,
    make_temp_wav, needs_conversion, safe_unlink,
)
from .config import Settings
from .jobs import JobStatus, JobStore, Segment

log = logging.getLogger("app.diarization")


class ModelError(Exception):
    """Model loading/inference failure with a client-safe message."""


@dataclass
class DiarizationRun:
    segments: list[Segment]
    inference_seconds: float
    speaker_detection_seconds: float | None  # None when it could not be measured


class DiarizationEngine:
    """Loads the pyannote pipeline once and reuses it for every job (CPU only)."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._pipeline = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def ensure_loaded(self) -> float:
        """Load the model if needed. Returns the load time (0.0 if already loaded)."""
        if self._pipeline is not None:
            return 0.0
        with self._lock:
            if self._pipeline is not None:
                return 0.0
            problem = self._settings.model_config_error()
            if problem:
                raise ModelError(problem)
            started = time.perf_counter()
            try:
                self._pipeline = self._load()
            except ModelError:
                raise
            except Exception as exc:  # network, auth, gated model, corrupt cache ...
                token = self._settings.hf_token
                log.error("Model load failed: %s: %s", type(exc).__name__,
                          str(exc).replace(token, "***") if token else exc)
                self.load_error = ("Could not load the diarization model. Check HF_TOKEN, MODEL_ID, "
                                   "your internet connection, and that you accepted the model "
                                   "conditions on Hugging Face.")
                raise ModelError(self.load_error) from None
            self.load_seconds = time.perf_counter() - started
            self.load_error = None
            log.info("Diarization model loaded in %.2fs on CPU", self.load_seconds)
            return self.load_seconds

    def warm_up(self) -> None:
        try:
            self.ensure_loaded()
        except ModelError as exc:
            log.warning("Warm-up skipped: %s", exc)

    def _load(self):
        import torch
        from pyannote.audio import Pipeline

        torch.set_num_threads(self._settings.torch_threads)
        token = self._settings.hf_token
        try:
            pipeline = Pipeline.from_pretrained(self._settings.model_id, token=token)
        except TypeError:  # pyannote.audio 3.x used `use_auth_token`
            pipeline = Pipeline.from_pretrained(self._settings.model_id, use_auth_token=token)
        if pipeline is None:
            raise ModelError("The model could not be downloaded. Accept the model conditions on "
                             "Hugging Face and check HF_TOKEN.")
        pipeline.to(torch.device("cpu"))
        if self._settings.batch_size:
            for attr in ("segmentation_batch_size", "embedding_batch_size"):
                try:
                    setattr(pipeline, attr, self._settings.batch_size)
                except Exception:  # attribute not supported by this version
                    pass
        return pipeline

    def diarize(self, samples: np.ndarray) -> DiarizationRun:
        import torch

        pipeline = self._pipeline
        if pipeline is None:
            raise ModelError("Model is not loaded.")

        started = time.perf_counter()
        marks: dict[str, float] = {}

        def hook(step_name, step_artifact, file=None, total=None, completed=None):
            # Clustering has finished once the discrete diarization exists: the final
            # speaker count is known at this point.
            if step_name == "discrete_diarization" and "speakers" not in marks:
                marks["speakers"] = time.perf_counter() - started

        kwargs = {}
        try:
            if "hook" in inspect.signature(pipeline.apply).parameters:
                kwargs["hook"] = hook
        except (TypeError, ValueError, AttributeError):
            pass

        audio = {"waveform": torch.from_numpy(samples).unsqueeze(0),
                 "sample_rate": TARGET_SAMPLE_RATE, "uri": "audio"}
        try:
            with torch.inference_mode():
                output = pipeline(audio, **kwargs)
        except Exception as exc:
            log.error("Inference failed: %s: %s", type(exc).__name__, exc)
            raise ModelError("Diarization failed while processing this audio.") from None
        inference = time.perf_counter() - started

        annotation = getattr(output, "speaker_diarization", output)  # 4.x output or Annotation
        segments = [Segment(str(label), float(turn.start), float(turn.end))
                    for turn, _, label in annotation.itertracks(yield_label=True)
                    if turn.end > turn.start]
        segments.sort(key=lambda s: (s.start, s.end, s.speaker))
        return DiarizationRun(segments, inference, marks.get("speakers"))


def _speaker_detection_status(seconds: float | None, settings: Settings) -> str:
    if seconds is None:
        return "not_measured"
    if seconds <= settings.speaker_count_target_seconds:
        return "within_target"
    if seconds <= settings.speaker_count_hard_limit_seconds:
        return "within_hard_limit"
    return "exceeded_hard_limit"


def run_job(job_id: str, store: JobStore, settings: Settings, engine) -> None:
    """Background worker: convert -> load -> diarize -> store results. Never raises."""
    job = store.get(job_id)
    if job is None:
        return
    full_start = time.perf_counter()
    temp_wav: Path | None = None
    try:
        # ---- conversion (skipped for 16 kHz mono PCM WAV) ----
        store.set_status(job_id, JobStatus.CONVERTING)
        if not job.stored_path.exists():
            raise AudioError("The uploaded file is no longer available. Upload it again.")

        samples = None
        conversion = 0.0
        converted = False
        load_audio = 0.0
        if not needs_conversion(job.audio, job.stored_path):
            t = time.perf_counter()
            try:
                samples = load_samples(job.stored_path)
                load_audio = time.perf_counter() - t
            except AudioError:
                samples = None  # unusual WAV layout: fall back to FFmpeg
        if samples is None:
            temp_wav = make_temp_wav(settings.temp_dir)
            t = time.perf_counter()
            convert_to_wav(job.stored_path, temp_wav, job.audio.duration)
            conversion = time.perf_counter() - t
            converted = True
            t = time.perf_counter()
            samples = load_samples(temp_wav)
            load_audio = time.perf_counter() - t
            safe_unlink(temp_wav)
            temp_wav = None

        # ---- model (loaded once, reused) ----
        store.set_status(job_id, JobStatus.DIARIZING)
        model_load = engine.ensure_loaded()

        # ---- inference ----
        run = engine.diarize(samples)

        # ---- aggregate ----
        full = time.perf_counter() - full_start
        audio_seconds = len(samples) / TARGET_SAMPLE_RATE
        metrics = {
            "audio_seconds": audio_seconds,
            "converted": converted,
            "conversion_seconds": conversion,
            "audio_load_seconds": load_audio,
            "model_load_seconds": model_load,
            "diarization_seconds": run.inference_seconds,
            "full_seconds": full,
            "real_time_factor": full / audio_seconds if audio_seconds else None,
            "speaker_detection_seconds": run.speaker_detection_seconds,
            "speaker_detection_status": _speaker_detection_status(run.speaker_detection_seconds, settings),
        }
        store.complete(job_id, run.segments, metrics)
        try:
            from .reports import write_json_report
            write_json_report(store.get(job_id), settings)
        except Exception:  # the stored report is a convenience copy only
            log.warning("Could not write JSON report for job %s", job_id)
    except AudioError as exc:
        store.fail(job_id, str(exc))
    except ModelError as exc:
        store.fail(job_id, str(exc))
    except MemoryError:
        store.fail(job_id, "Not enough memory to process this audio file.")
    except Exception:
        log.exception("Unexpected error in job %s", job_id)
        store.fail(job_id, "Internal processing error.")
    finally:
        safe_unlink(temp_wav)


__all__ = ["DiarizationEngine", "DiarizationRun", "ModelError", "run_job", "FFmpegNotFoundError"]
