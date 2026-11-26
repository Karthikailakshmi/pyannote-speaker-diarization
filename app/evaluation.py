
"""Reference annotation validation and diarization evaluation using pyannote.metrics."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

ANNOTATION_NEEDS_REVIEW = "needs_review"
ANNOTATION_VERIFIED = "verified"

VALID_ANNOTATION_STATUSES = {
    ANNOTATION_NEEDS_REVIEW,
    ANNOTATION_VERIFIED,
}

TIME_TOLERANCE_SECONDS = 0.05
MAX_REFERENCE_SEGMENTS = 10_000
MAX_REPORTED_ERRORS = 20

_SPEAKER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.\- ]{1,64}$")

# Evaluation settings
COLLAR_SECONDS = 0.0
SKIP_OVERLAP = False

EVALUATION_SETTINGS: dict[str, Any] = {
    "tool": "pyannote.metrics.diarization.DiarizationErrorRate",
    "collar_seconds": COLLAR_SECONDS,
    "skip_overlapping_speech": SKIP_OVERLAP,
    "speaker_mapping": "optimal one-to-one",
    "evaluation_region": "entire audio file",
}


class ReferenceValidationError(ValueError):
    """Raised when reference annotations contain invalid data."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


class EvaluationUnavailable(RuntimeError):
    """Raised when diarization evaluation cannot be completed."""


def _is_number(value: Any) -> bool:
    """Return whether value is a finite number, excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def reference_file_name(filename: str | None) -> str:
    """Generate a reference annotation filename."""
    stem = Path(filename or "audio").stem or "audio"
    return f"{stem}_reference.json"


def build_reference_template(
    filename: str,
    segments: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build a draft reference from model predictions.

    This is NOT ground truth. A person must independently review and
    correct the draft before changing annotation_status to 'verified'.
    """
    reference_segments: list[dict[str, Any]] = []

    for segment in segments:
        reference_segments.append(
            {
                "start": round(float(segment["start_seconds"]), 3),
                "end": round(float(segment["end_seconds"]), 3),
                "speaker_id": str(segment["speaker_id"]),
            }
        )

    return {
        "filename": filename,
        "annotation_status": ANNOTATION_NEEDS_REVIEW,
        "note": (
            "This draft was generated from model predictions and is not "
            "ground truth. Independently review the audio, timestamps, "
            "and speaker labels before marking the annotation as verified."
        ),
        "reference_segments": reference_segments,
    }


def validate_reference(
    annotation_status: str,
    reference_segments: list[dict[str, Any]],
    audio_duration: float | None,
) -> list[dict[str, Any]]:
    """
    Validate and normalize reference segments.

    Expected format:
        {"start": 0.0, "end": 2.5, "speaker_id": "SPEAKER_00"}
    """
    errors: list[str] = []

    if annotation_status not in VALID_ANNOTATION_STATUSES:
        errors.append(
            "annotation_status must be 'needs_review' or 'verified'."
        )

    if not _is_number(audio_duration) or audio_duration <= 0:
        raise ReferenceValidationError(
            errors + ["Audio duration must be a finite positive number."]
        )

    if not isinstance(reference_segments, list):
        raise ReferenceValidationError(
            errors + ["reference_segments must be a list."]
        )

    if len(reference_segments) > MAX_REFERENCE_SEGMENTS:
        raise ReferenceValidationError(
            errors
            + [
                f"Too many reference segments. Maximum: "
                f"{MAX_REFERENCE_SEGMENTS}."
            ]
        )

    if annotation_status == ANNOTATION_VERIFIED and not reference_segments:
        errors.append("A verified reference must contain at least one segment.")

    clean: list[dict[str, Any]] = []

    for index, segment in enumerate(reference_segments, start=1):
        if len(errors) >= MAX_REPORTED_ERRORS:
            errors.append("Too many errors; remaining segments were not checked.")
            break

        label = f"Segment {index}"

        if not isinstance(segment, dict):
            errors.append(f"{label}: segment must be an object.")
            continue

        start = segment.get("start")
        end = segment.get("end")
        speaker = segment.get("speaker_id")

        if not _is_number(start) or not _is_number(end):
            errors.append(f"{label}: start and end must be finite numbers.")
            continue

        if start < 0:
            errors.append(f"{label}: start must be greater than or equal to 0.")
            continue

        if end <= start:
            errors.append(f"{label}: end must be greater than start.")
            continue

        if start >= audio_duration:
            errors.append(
                f"{label}: start is at or beyond the audio duration "
                f"({audio_duration:.3f}s)."
            )
            continue

        if end > audio_duration + TIME_TOLERANCE_SECONDS:
            errors.append(
                f"{label}: end exceeds the audio duration "
                f"({audio_duration:.3f}s)."
            )
            continue

        if (
            not isinstance(speaker, str)
            or not _SPEAKER_ID_PATTERN.fullmatch(speaker.strip())
        ):
            errors.append(
                f"{label}: speaker_id must contain 1-64 permitted "
                "characters: letters, digits, spaces, _, ., or -."
            )
            continue

        normalized_start = round(float(start), 3)
        normalized_end = round(
            min(float(end), float(audio_duration)), 3
        )

        if normalized_end <= normalized_start:
            errors.append(
                f"{label}: segment duration is too short after normalization."
            )
            continue

        clean.append(
            {
                "start": normalized_start,
                "end": normalized_end,
                "speaker_id": speaker.strip(),
            }
        )

    if errors:
        raise ReferenceValidationError(errors)

    clean.sort(key=lambda item: (item["start"], item["end"]))
    return clean


def matches_prediction(
    reference: list[dict[str, Any]],
    hypothesis: list[dict[str, Any]],
) -> bool:
    """
    Compare reference segments with predictions for diagnostic purposes.

    Matching predictions does not establish that a reference is ground truth.
    """
    try:
        ref = sorted(
            (
                round(float(segment["start"]), 2),
                round(float(segment["end"]), 2),
                str(segment["speaker_id"]),
            )
            for segment in reference
        )

        hyp = sorted(
            (
                round(float(segment["start_seconds"]), 2),
                round(float(segment["end_seconds"]), 2),
                str(segment["speaker_id"]),
            )
            for segment in hypothesis
            if float(segment["end_seconds"])
            > float(segment["start_seconds"])
        )

        return ref == hyp

    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _to_annotation(
    rows: list[tuple[float, float, str]],
) -> Any:
    """Convert (start, end, speaker_id) rows into a pyannote Annotation."""
    from pyannote.core import Annotation, Segment

    annotation = Annotation()

    for track, (start, end, speaker) in enumerate(rows):
        annotation[Segment(start, end), track] = speaker

    return annotation


def _component_value(
    components: dict[str, Any],
    *possible_names: str,
) -> float:
    """Read component values across pyannote.metrics naming variations."""
    normalized = {
        str(key).strip().lower().replace("_", " "): value
        for key, value in components.items()
    }

    for name in possible_names:
        key = name.strip().lower().replace("_", " ")

        if key not in normalized:
            continue

        try:
            value = float(normalized[key])
            if math.isfinite(value):
                return max(0.0, value)
        except (TypeError, ValueError, OverflowError):
            continue

    return 0.0


def _normalize_evaluation_segments(
    segments: list[dict[str, Any]],
    audio_duration: float,
    *,
    reference: bool,
) -> list[tuple[float, float, str]]:
    """Validate and clip segments to the audio interval."""
    if not isinstance(segments, list):
        raise ValueError("Segments must be provided as a list.")

    rows: list[tuple[float, float, str]] = []

    start_key = "start" if reference else "start_seconds"
    end_key = "end" if reference else "end_seconds"

    for index, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict):
            raise ValueError(f"Segment {index} must be an object.")

        start = segment.get(start_key)
        end = segment.get(end_key)
        speaker = segment.get("speaker_id")

        if not _is_number(start) or not _is_number(end):
            raise ValueError(
                f"Segment {index}: start and end must be finite numbers."
            )

        if (
            not isinstance(speaker, str)
            or not _SPEAKER_ID_PATTERN.fullmatch(speaker.strip())
        ):
            raise ValueError(
                f"Segment {index}: speaker_id is missing or invalid."
            )

        if start < 0 or end <= start:
            raise ValueError(
                f"Segment {index}: timestamps must satisfy 0 <= start < end."
            )

        if start >= audio_duration or end <= 0:
            # Entire segment is outside the audio.
            continue

        clipped_start = max(0.0, float(start))
        clipped_end = min(float(audio_duration), float(end))

        if clipped_end > clipped_start:
            rows.append(
                (clipped_start, clipped_end, speaker.strip())
            )

    return rows


def evaluate_against_reference(
    reference_segments: list[dict[str, Any]],
    hypothesis_segments: list[dict[str, Any]],
    audio_duration: float,
    reference_status: str = ANNOTATION_VERIFIED,
) -> dict[str, Any]:
    """
    Calculate diarization error rate (DER) against a verified reference.

    Reference segment:
        {"start": 0.0, "end": 2.5, "speaker_id": "SPEAKER_00"}

    Hypothesis segment:
        {
            "start_seconds": 0.0,
            "end_seconds": 2.5,
            "speaker_id": "SPEAKER_00"
        }

    DER and component percentages are returned in percentage units.
    Component durations are returned in seconds.

    The default reference_status preserves compatibility with callers that
    already enforce verification before invoking this function. Callers that
    accept user-supplied references should pass the stored status explicitly.
    """
    if reference_status != ANNOTATION_VERIFIED:
        raise EvaluationUnavailable(
            "Evaluation requires a verified reference annotation."
        )

    if not _is_number(audio_duration) or audio_duration <= 0:
        raise ValueError("audio_duration must be a finite positive number.")

    try:
        from pyannote.metrics.diarization import DiarizationErrorRate
    except ImportError as exc:
        raise EvaluationUnavailable(
            "pyannote.metrics is unavailable in the active environment. "
            "Install it with: pip install pyannote.metrics"
        ) from exc

    try:
        reference_rows = _normalize_evaluation_segments(
            reference_segments,
            float(audio_duration),
            reference=True,
        )
        hypothesis_rows = _normalize_evaluation_segments(
            hypothesis_segments,
            float(audio_duration),
            reference=False,
        )

        if not reference_rows:
            raise ValueError(
                "The reference contains no valid speech segments "
                "inside the audio."
            )

        reference = _to_annotation(reference_rows)
        hypothesis = _to_annotation(hypothesis_rows)

        metric = DiarizationErrorRate(
            collar=COLLAR_SECONDS,
            skip_overlap=SKIP_OVERLAP,
        )

        # pyannote returns DER as a ratio (e.g. 0.15 = 15%).
        der_ratio = float(metric(reference, hypothesis))

        if not math.isfinite(der_ratio) or der_ratio < 0:
            raise ValueError("pyannote.metrics returned an invalid DER.")

        # Obtain the underlying durations from the same metric configuration.
        components = metric.compute_components(reference, hypothesis)

        reference_total = _component_value(components, "total")
        missed = _component_value(
            components,
            "missed detection",
            "missed speech",
            "miss",
        )
        false_alarm = _component_value(components, "false alarm")
        confusion = _component_value(components, "confusion")

        def percentage(seconds: float) -> float | None:
            if reference_total <= 0:
                return None
            return round(seconds / reference_total * 100.0, 3)

        return {
            "reference_status": ANNOTATION_VERIFIED,
            "der": round(der_ratio * 100.0, 3),
            "missed_speech": percentage(missed),
            "false_alarm": percentage(false_alarm),
            "speaker_confusion": percentage(confusion),
            "components_seconds": {
                "missed_speech": round(missed, 3),
                "false_alarm": round(false_alarm, 3),
                "speaker_confusion": round(confusion, 3),
                "reference_speech_total": round(reference_total, 3),
            },
            "metric_units": "percent",
            "evaluation_settings": dict(EVALUATION_SETTINGS),
            "note": (
                "Metrics were calculated against the supplied verified "
                "reference. Error-component percentages use reference speech "
                "duration as the denominator. DER may exceed 100%."
            ),
        }

    except EvaluationUnavailable:
        raise
    except Exception as exc:
        raise EvaluationUnavailable(
            f"Could not calculate diarization metrics: {exc}"
        ) from exc
