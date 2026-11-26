from typing import Iterable

def find_suspected_missed_speech(
    vad_regions: Iterable[tuple[float, float]],
    diarization_segments: list[dict],
    min_unassigned_seconds: float = 0.5,
    merge_gap_seconds: float = 0.25,
) -> list[dict]:
    """Find VAD speech not covered by diarization. Output is suspected, not verified.

    Uses interval subtraction; overlapping diarization segments are merged for coverage.
    """
    diar = sorted(
        [(float(s["start_seconds"]), float(s["end_seconds"])) for s in diarization_segments
         if float(s["end_seconds"]) > float(s["start_seconds"])],
        key=lambda x: x[0],
    )
    merged = []
    for start, end in diar:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    missing = []
    for vstart, vend in vad_regions:
        cursor = float(vstart)
        vend = float(vend)
        if vend <= cursor:
            continue
        for dstart, dend in merged:
            if dend <= cursor:
                continue
            if dstart >= vend:
                break
            if dstart > cursor:
                gap_end = min(dstart, vend)
                if gap_end - cursor >= min_unassigned_seconds:
                    missing.append([cursor, gap_end])
            cursor = max(cursor, dend)
            if cursor >= vend:
                break
        if cursor < vend and vend - cursor >= min_unassigned_seconds:
            missing.append([cursor, vend])

    # Merge nearby suspected gaps to avoid overly fragmented results.
    combined = []
    for start, end in sorted(missing):
        if combined and start - combined[-1][1] <= merge_gap_seconds:
            combined[-1][1] = max(combined[-1][1], end)
        else:
            combined.append([start, end])

    return [{
        "start_seconds": start,
        "end_seconds": end,
        "duration_seconds": end - start,
        "reason": "Silero VAD detected speech without corresponding diarization coverage",
        "status": "suspected",
    } for start, end in combined]
