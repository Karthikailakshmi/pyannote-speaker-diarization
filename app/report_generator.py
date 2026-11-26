
"""Report generation for the speaker diarization backend.

This module formats diarization results and exports JSON, TXT, and CSV.
It does not invent latency measurements or calculate evaluation metrics
without a verified reference.
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any

CSV_FIELDS = [
    "job_id",
    "filename",
    "speaker_id",
    "turn_number",
    "start_seconds",
    "end_seconds",
    "duration_seconds",
]

PROCESSING_SCOPE = (
    "Cumulative processing latency includes only the stages timed by the "
    "application. It should include audio conversion, duration measurement, "
    "model inference, and result aggregation when those stages are timed. "
    "Report writing and reference evaluation are excluded unless explicitly "
    "included by the caller."
)

UNVERIFIED_NOTE = (
    "Reference annotation has not been verified. Evaluation metrics are "
    "unavailable until a human-reviewed reference is saved and verified."
)


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def _to_float(value: Any) -> float | None:
    """Convert a value to a finite float, or return None."""
    if value is None or isinstance(value, bool):
        return None

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    return number if math.isfinite(number) else None


def _round(value: Any, digits: int = 2) -> float | None:
    number = _to_float(value)
    return None if number is None else round(number, digits)


def _seconds(value: Any) -> str:
    """Format a numeric duration as a readable seconds string."""
    number = _to_float(value)
    return "N/A" if number is None else f"{number:.1f}s"


def _first_number(data: dict[str, Any], *keys: str) -> float | None:
    """Return the first available finite numeric value."""
    for key in keys:
        number = _to_float(data.get(key))
        if number is not None:
            return number
    return None


def _format_turn(turn_number: int, start: Any, end: Any) -> str:
    start_value = _to_float(start)
    end_value = _to_float(end)

    if start_value is None or end_value is None:
        return f"Turn {turn_number} (N/A)"

    return (
        f"Turn {turn_number} "
        f"({_seconds(start_value)} to {_seconds(end_value)})"
    )


# ---------------------------------------------------------------------
# Segment normalization
# ---------------------------------------------------------------------

def normalize_segments(
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Normalize and chronologically sort valid result segments."""
    normalized: list[dict[str, Any]] = []
    raw_segments = result.get("segments") or []

    if not isinstance(raw_segments, list):
        return normalized

    for segment in raw_segments:
        if not isinstance(segment, dict):
            continue

        start = _first_number(segment, "start_seconds", "start")
        end = _first_number(segment, "end_seconds", "end")
        duration = _first_number(
            segment, "duration_seconds", "duration"
        )

        if start is None:
            continue

        if end is None and duration is not None:
            end = start + duration

        if end is None or end <= start:
            continue

        actual_duration = end - start
        speaker_id = str(
            segment.get("speaker_id") or "Unknown"
        ).strip() or "Unknown"

        normalized.append(
            {
                "speaker_id": speaker_id,
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "duration_seconds": round(actual_duration, 3),
            }
        )

    normalized.sort(
        key=lambda item: (
            item["start_seconds"],
            item["end_seconds"],
            item["speaker_id"],
        )
    )
    return normalized


def speaking_times_from_segments(
    segments: list[dict[str, Any]],
) -> dict[str, float]:
    """Sum segment durations for each speaker."""
    totals: dict[str, float] = {}

    for segment in segments:
        speaker_id = str(segment.get("speaker_id") or "Unknown")
        duration = _to_float(segment.get("duration_seconds"))

        if duration is None or duration <= 0:
            continue

        totals[speaker_id] = totals.get(speaker_id, 0.0) + duration

    return {
        speaker_id: round(duration, 3)
        for speaker_id, duration in sorted(totals.items())
    }


# ---------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------

def _get_evaluation_metrics(
    result: dict[str, Any],
) -> dict[str, Any]:
    """Normalize evaluation results without inventing unavailable metrics."""
    reference_document = result.get("reference_document") or {}
    if not isinstance(reference_document, dict):
        reference_document = {}

    evaluation = result.get("evaluation")
    if not isinstance(evaluation, dict):
        evaluation = {}

    reference_status = (
        reference_document.get("annotation_status")
        or result.get("reference_status")
        or evaluation.get("reference_status")
        or "needs_review"
    )
    is_verified = str(reference_status).strip().lower() == "verified"

    evaluation_ok = (
        is_verified
        and evaluation.get("status", "ok") == "ok"
        and bool(evaluation)
    )

    if not evaluation_ok:
        reason = (
            evaluation.get("reason")
            or result.get("evaluation_error")
            or UNVERIFIED_NOTE
        )
        return {
            "missed_speech": None,
            "false_alarm": None,
            "speaker_confusion": None,
            "der": None,
            "reference_status": (
                "verified" if is_verified else "needs_review"
            ),
            "components_seconds": None,
            "settings": None,
            "note": reason,
        }

    components = evaluation.get("components_seconds")
    if not isinstance(components, dict):
        components = {}

    missed = _first_number(
        evaluation, "missed_speech", "missed_speech_percent"
    )
    false_alarm = _first_number(
        evaluation, "false_alarm", "false_alarm_percent"
    )
    confusion = _first_number(
        evaluation, "speaker_confusion", "speaker_confusion_percent"
    )
    der = _first_number(evaluation, "der", "der_percent")

    reference_duration = _first_number(
        evaluation,
        "reference_speech_total",
        "reference_speech_duration_seconds",
    )
    if reference_duration is None:
        reference_duration = _first_number(
            components, "reference_speech_total"
        )

    # Convert duration values to percentages only when the denominator
    # is known and positive.
    if missed is None:
        missed_duration = _first_number(
            evaluation, "missed_speech_duration_seconds"
        )
        if (
            missed_duration is not None
            and reference_duration is not None
            and reference_duration > 0
        ):
            missed = missed_duration / reference_duration * 100.0

    if false_alarm is None:
        false_alarm_duration = _first_number(
            evaluation, "false_alarm_duration_seconds"
        )
        if (
            false_alarm_duration is not None
            and reference_duration is not None
            and reference_duration > 0
        ):
            false_alarm = (
                false_alarm_duration / reference_duration * 100.0
            )

    if confusion is None:
        confusion_duration = _first_number(
            evaluation, "speaker_confusion_duration_seconds"
        )
        if (
            confusion_duration is not None
            and reference_duration is not None
            and reference_duration > 0
        ):
            confusion = (
                confusion_duration / reference_duration * 100.0
            )

    return {
        "missed_speech": _round(missed, 3),
        "false_alarm": _round(false_alarm, 3),
        "speaker_confusion": _round(confusion, 3),
        "der": _round(der, 3),
        "reference_status": "verified",
        "components_seconds": (
            {
                "missed_speech": _round(
                    components.get("missed_speech"), 3
                ),
                "false_alarm": _round(
                    components.get("false_alarm"), 3
                ),
                "speaker_confusion": _round(
                    components.get("speaker_confusion"), 3
                ),
                "reference_speech_total": _round(
                    components.get("reference_speech_total"), 3
                ),
            }
            if components
            else None
        ),
        "settings": (
            evaluation.get("evaluation_settings")
            or evaluation.get("settings")
        ),
        "note": evaluation.get("note"),
    }


# ---------------------------------------------------------------------
# Latency metrics
# ---------------------------------------------------------------------

def _get_latency_metrics(
    result: dict[str, Any],
    audio_duration: float | None,
) -> dict[str, Any]:
    """Return measured latencies and calculate RTF when possible."""
    cumulative_latency = _first_number(
        result,
        "cumulative_latency",
        "full_processing_latency_seconds",
        "overall_processing_latency_seconds",
        "cumulative_processing_latency_seconds",
    )

    speaker_detection_latency = _first_number(
        result,
        "speaker_detection_latency",
        "speaker_count_latency_seconds",
        "speaker_detection_latency_seconds",
        "speaker_count_detection_latency_seconds",
    )

    rtf = None
    if (
        cumulative_latency is not None
        and cumulative_latency >= 0
        and audio_duration is not None
        and audio_duration > 0
    ):
        rtf = cumulative_latency / audio_duration

    return {
        "speaker_detection_latency": _round(
            speaker_detection_latency, 3
        ),
        "cumulative_latency": _round(cumulative_latency, 3),
        "rtf": _round(rtf, 4),
        "conversion_latency": _round(
            result.get("conversion_latency_seconds"), 3
        ),
        "processing_started_at": result.get("processing_started_at"),
        "processing_completed_at": result.get("processing_completed_at"),
        "measurement_scope": PROCESSING_SCOPE,
    }


# ---------------------------------------------------------------------
# Structured report
# ---------------------------------------------------------------------

def build_report_data(
    result: dict[str, Any],
    job_id: str | None = None,
) -> dict[str, Any]:
    """Build a structured report for JSON, TXT, and CSV exports."""
    if not isinstance(result, dict):
        result = {}

    segments = normalize_segments(result)
    segments_by_speaker: dict[str, list[dict[str, Any]]] = {}

    for segment in segments:
        segments_by_speaker.setdefault(
            segment["speaker_id"], []
        ).append(segment)

    speaker_totals = speaking_times_from_segments(segments)
    total_speech_duration = sum(speaker_totals.values())

    speakers: list[dict[str, Any]] = []

    for speaker_id in sorted(segments_by_speaker):
        speaker_segments = segments_by_speaker[speaker_id]
        speaking_duration = speaker_totals.get(speaker_id, 0.0)
        turns = []

        for number, segment in enumerate(speaker_segments, start=1):
            turns.append(
                {
                    "turn_number": number,
                    "turn": _format_turn(
                        number,
                        segment["start_seconds"],
                        segment["end_seconds"],
                    ),
                    "speaker_id": speaker_id,
                    "start_seconds": _round(
                        segment["start_seconds"], 3
                    ),
                    "end_seconds": _round(
                        segment["end_seconds"], 3
                    ),
                    "duration_seconds": _round(
                        segment["duration_seconds"], 3
                    ),
                }
            )

        speakers.append(
            {
                "speaker_id": speaker_id,
                "total_turns": len(speaker_segments),
                "total_speaking_duration": _seconds(speaking_duration),
                "total_speaking_duration_seconds": _round(
                    speaking_duration, 3
                ),
                "speaking_time_percent": (
                    round(
                        speaking_duration / total_speech_duration * 100,
                        2,
                    )
                    if total_speech_duration > 0
                    else None
                ),
                "turns": turns,
            }
        )

    audio_duration = _first_number(
        result,
        "audio_duration_seconds",
        "total_duration_seconds",
        "duration_seconds",
    )

    duration_source = "measured"
    if audio_duration is None:
        audio_duration = max(
            (segment["end_seconds"] for segment in segments),
            default=None,
        )
        duration_source = (
            "estimated_from_last_segment"
            if audio_duration is not None
            else "unavailable"
        )

    evaluation_metrics = _get_evaluation_metrics(result)
    latency_metrics = _get_latency_metrics(result, audio_duration)

    reference_document = result.get("reference_document") or {}
    if not isinstance(reference_document, dict):
        reference_document = {}

    return {
        "job_id": job_id or result.get("job_id"),
        "filename": result.get("filename"),
        "status": result.get("status", "completed"),
        "total_duration": _seconds(audio_duration),
        "total_duration_seconds": _round(audio_duration, 3),
        "duration_source": duration_source,
        "speaker_count": len(speakers),
        "total_turns": len(segments),
        "total_speech_duration": _seconds(total_speech_duration),
        "reference_file": (
            result.get("reference_file")
            or reference_document.get("filename")
        ),
        "reference_status": evaluation_metrics["reference_status"],
        "turns": speakers,
        "evaluation_metrics": evaluation_metrics,
        "latency_metrics": latency_metrics,
    }


# ---------------------------------------------------------------------
# TXT report
# ---------------------------------------------------------------------

def build_report(
    result: dict[str, Any],
    job_id: str | None = None,
) -> str:
    """Generate a human-readable TXT report."""
    data = build_report_data(result, job_id)
    evaluation = data["evaluation_metrics"]
    latency = data["latency_metrics"]

    der_value = evaluation["der"]
    der_text = f"{der_value:.3f}%" if der_value is not None else "N/A"

    lines = [
        "SPEAKER DIARIZATION REPORT",
        "=" * 60,
        f"Filename: {data['filename'] or 'N/A'}",
        f"Job ID: {data['job_id'] or 'N/A'}",
        f"Total Duration: {data['total_duration']}",
        f"Speaker Count: {data['speaker_count']}",
        f"Total Turns: {data['total_turns']}",
        f"Total Speech Duration: {data['total_speech_duration']}",
        f"Reference File: {data['reference_file'] or 'N/A'}",
        f"Reference Status: {data['reference_status']}",
        "",
        "SPEAKER-GROUPED TURNS",
        "-" * 60,
    ]

    if not data["turns"]:
        lines.append("No speech turns were detected.")
        lines.append("")

    for speaker in data["turns"]:
        lines.append(f"Speaker: {speaker['speaker_id']}")

        for turn in speaker["turns"]:
            lines.append(
                f"  {turn['turn']} | "
                f"Duration: {_seconds(turn['duration_seconds'])}"
            )

        lines.append(
            f"  Total Speaking Duration: "
            f"{speaker['total_speaking_duration']}"
        )
        lines.append("")

    lines.extend(
        [
            "EVALUATION METRICS",
            "-" * 60,
            "Missed Speech: "
            + (
                f"{evaluation['missed_speech']:.3f}%"
                if evaluation["missed_speech"] is not None
                else "N/A"
            ),
            "False Alarm: "
            + (
                f"{evaluation['false_alarm']:.3f}%"
                if evaluation["false_alarm"] is not None
                else "N/A"
            ),
            "Speaker Confusion: "
            + (
                f"{evaluation['speaker_confusion']:.3f}%"
                if evaluation["speaker_confusion"] is not None
                else "N/A"
            ),
            f"DER: {der_text}",
            f"Reference Status: {evaluation['reference_status']}",
        ]
    )

    if evaluation.get("note"):
        lines.append(f"Evaluation Note: {evaluation['note']}")

    lines.extend(
        [
            "",
            "LATENCY METRICS",
            "-" * 60,
            "Speaker Detection Latency: "
            f"{_seconds(latency['speaker_detection_latency'])}",
            "Cumulative Latency: "
            f"{_seconds(latency['cumulative_latency'])}",
            "RTF: "
            f"{latency['rtf'] if latency['rtf'] is not None else 'N/A'}",
            f"Measurement Scope: {latency['measurement_scope']}",
            "=" * 60,
        ]
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------

def build_json_text(
    result: dict[str, Any],
    job_id: str | None = None,
) -> str:
    """Return the structured report as JSON text."""
    return json.dumps(
        build_report_data(result, job_id),
        indent=2,
        ensure_ascii=False,
        default=str,
    )


def write_json(
    result: dict[str, Any],
    output_path: str | Path,
) -> None:
    """Write the structured report to a JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_json_text(result), encoding="utf-8")


# ---------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------

def build_csv_text(
    result: dict[str, Any],
    job_id: str | None = None,
) -> str:
    """Return one CSV row per detected speaker turn."""
    data = build_report_data(result, job_id)

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=CSV_FIELDS,
        extrasaction="ignore",
    )
    writer.writeheader()

    for speaker in data["turns"]:
        for turn in speaker["turns"]:
            writer.writerow(
                {
                    "job_id": data["job_id"] or "",
                    "filename": data["filename"] or "",
                    "speaker_id": turn["speaker_id"],
                    "turn_number": turn["turn_number"],
                    "start_seconds": turn["start_seconds"],
                    "end_seconds": turn["end_seconds"],
                    "duration_seconds": turn["duration_seconds"],
                }
            )

    return buffer.getvalue()


def write_csv(
    result: dict[str, Any],
    output_path: str | Path,
) -> None:
    """Write the speaker-turn table to a CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_csv_text(result), encoding="utf-8-sig")
