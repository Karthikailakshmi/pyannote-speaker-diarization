
import time
from pathlib import Path

from .audio_loader import get_audio_duration
from .config import REPORT_DIR, SPEAKER_COUNT_HARD_LIMIT_SECONDS
from .diarization import diarize
from .metrics import snapshot_resources, real_time_factor
from .missed_speech import find_suspected_missed_speech
from .report_generator import write_json, write_text
from .vad import detect_speech_regions


TURN_GAP_SECONDS = 1.0


def clean_segments(segments, audio_duration):
    """Validate segments and clamp their end times to the audio duration."""
    cleaned = []

    for segment in segments:
        try:
            start = float(segment["start_seconds"])
            end = float(segment["end_seconds"])
            speaker_id = str(segment["speaker_id"])
        except (KeyError, TypeError, ValueError):
            continue

        start = max(0.0, start)
        end = min(audio_duration, end)

        if start >= audio_duration or end <= start:
            continue

        cleaned.append({
            **segment,
            "speaker_id": speaker_id,
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": end - start,
        })

    return sorted(cleaned, key=lambda item: item["start_seconds"])


def group_conversation_turns(segments):
    """
    Start a new conversation turn when the gap from the current
    group's latest ending segment exceeds one second.
    Overlapping segments are retained.
    """
    turns = []
    current = []
    current_end = None

    for segment in segments:
        start = segment["start_seconds"]
        end = segment["end_seconds"]

        if current and start - current_end > TURN_GAP_SECONDS:
            turns.append(current)
            current = []
            current_end = None

        current.append(segment)
        current_end = end if current_end is None else max(current_end, end)

    if current:
        turns.append(current)

    result = []

    for index, turn_segments in enumerate(turns, start=1):
        result.append({
            "turn_number": index,
            "start_seconds": min(s["start_seconds"] for s in turn_segments),
            "end_seconds": max(s["end_seconds"] for s in turn_segments),
            "segments": turn_segments,
        })

    return result


def calculate_der(reference_segments, hypothesis_segments, audio_duration):
    """
    Calculate DER with pyannote.metrics when reference RTTM segments
    are provided. Returns None if annotations or dependencies are missing.
    """
    if not reference_segments:
        return None

    try:
        from pyannote.core import Annotation, Segment
        from pyannote.metrics.diarization import DiarizationErrorRate

        reference = Annotation()
        hypothesis = Annotation()

        for index, item in enumerate(reference_segments):
            start = max(0.0, float(item["start_seconds"]))
            end = min(audio_duration, float(item["end_seconds"]))
            if end > start:
                reference[Segment(start, end), index] = str(item["speaker_id"])

        for index, item in enumerate(hypothesis_segments):
            start = max(0.0, float(item["start_seconds"]))
            end = min(audio_duration, float(item["end_seconds"]))
            if end > start:
                hypothesis[Segment(start, end), index] = str(item["speaker_id"])

        if len(reference) == 0:
            return None

        metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
        value = metric(reference, hypothesis)

        return max(0.0, float(value) * 100.0)

    except (ImportError, TypeError, ValueError, RuntimeError):
        return None


def run_analysis(job, reference_segments=None) -> dict:
    started = time.perf_counter()
    job.status = "processing"

    warnings = [
        "Conversation turns are grouped using a 1-second gap heuristic.",
        "Missed-speech intervals are suspected detections, not confirmed errors.",
    ]

    before = snapshot_resources()

    audio_duration = get_audio_duration(job.audio_path)
    raw_segments, speaker_count = diarize(job.audio_path)

    count_latency = time.perf_counter() - started
    segments = clean_segments(raw_segments, audio_duration)
    turns = group_conversation_turns(segments)

    try:
        vad_regions = detect_speech_regions(job.audio_path)
        missed = find_suspected_missed_speech(vad_regions, segments)
    except Exception as exc:
        missed = []
        warnings.append(f"Missed-speech detection failed: {exc}")

    der_value = calculate_der(
        reference_segments or [],
        segments,
        audio_duration,
    )

    if der_value is None:
        warnings.append(
            "DER is unavailable because valid reference annotations "
            "were not provided or could not be evaluated."
        )

    # Assign stable display names in first-seen order.
    speaker_ids = list(dict.fromkeys(s["speaker_id"] for s in segments))
    speaker_names = {
        speaker_id: f"Speaker {chr(65 + index)}"
        for index, speaker_id in enumerate(speaker_ids)
    }

    speakers = {}

    for segment in segments:
        speaker_id = segment["speaker_id"]
        info = speakers.setdefault(speaker_id, {
            "display_name": speaker_names[speaker_id],
            "speaking_duration_seconds": 0.0,
            "segments": [],
            "turn_count": 0,
        })
        info["speaking_duration_seconds"] += segment["duration_seconds"]
        info["segments"].append(segment)

    for turn in turns:
        for speaker_id in {s["speaker_id"] for s in turn["segments"]}:
            speakers[speaker_id]["turn_count"] += 1

    finished = time.perf_counter()
    after = snapshot_resources()
    total_latency = finished - started

    missed_duration = sum(
        max(0.0, float(item.get("end_seconds", 0))
            - float(item.get("start_seconds", 0)))
        for item in missed
    )

    result = {
        "job_id": job.job_id,
        "filename": job.filename,
        "status": "completed",
        "audio_duration_seconds": audio_duration,
        "speaker_count": speaker_count,
        "speaker_count_latency_seconds": count_latency,
        "full_processing_latency_seconds": total_latency,
        "rtf": real_time_factor(total_latency, audio_duration),
        "der_percent": der_value,
        "speakers": speakers,
        "speaker_names": speaker_names,
        "turns": turns,
        "segments": segments,
        "suspected_missed_speech": missed,
        "suspected_missed_speech_duration_seconds": missed_duration,
        "warnings": warnings,
    }

    report_dir = Path(REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)

    write_json(result, report_dir / f"{job.job_id}.json")
    write_text(result, report_dir / f"{job.job_id}.txt")

    job.result = result
    job.status = "completed"

    return result
