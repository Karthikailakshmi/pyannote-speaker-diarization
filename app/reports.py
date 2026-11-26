"""Builds API payloads and the HTML / TXT / JSON / CSV reports from a finished job."""

from __future__ import annotations

import csv
import html
import io
import json
import re
from urllib.parse import quote

from .config import Settings
from .formatting import format_duration as fd
from .jobs import Job, Segment


def _speech_coverage(segments: list[Segment]) -> float:
    """Seconds of audio covered by at least one speaker (overlaps counted once)."""
    covered, cur_start, cur_end = 0.0, None, None
    for seg in sorted(segments, key=lambda s: s.start):
        if cur_end is None or seg.start > cur_end:
            if cur_end is not None:
                covered += cur_end - cur_start
            cur_start, cur_end = seg.start, seg.end
        else:
            cur_end = max(cur_end, seg.end)
    if cur_end is not None:
        covered += cur_end - cur_start
    return covered


def _missed_speech_seconds(job: Job) -> float:
    """Audio time in which no speech was detected = total audio - detected speech."""
    total = job.metrics.get("audio_seconds", job.audio.duration)
    return max(0.0, total - _speech_coverage(job.segments))


def rtf_message(rtf: float | None) -> str | None:
    if rtf is None:
        return None
    speed = "Faster" if rtf < 1 else "Slower"
    return f"{speed} than real time: 1 second of audio took {rtf:.2f}s to process."


def _perf(job: Job) -> dict:
    m = job.metrics
    rtf = m.get("real_time_factor")
    return {
        "conversion_latency": fd(m.get("conversion_seconds")),
        "conversion_skipped": not m.get("converted", False),
        "audio_load_latency": fd(m.get("audio_load_seconds")),
        "model_load_latency": fd(m.get("model_load_seconds")),
        "diarization_latency": fd(m.get("diarization_seconds")),
        "full_processing_latency": fd(m.get("full_seconds")),
        "real_time_factor": round(rtf, 2) if rtf is not None else None,
        "real_time_factor_message": rtf_message(round(rtf, 2) if rtf is not None else None),
        "speaker_detection_latency": fd(m.get("speaker_detection_seconds")),
        "speaker_detection_status": m.get("speaker_detection_status", "not_measured"),
    }


def _grouped(job: Job) -> dict[str, list[Segment]]:
    groups: dict[str, list[Segment]] = {}
    for seg in sorted(job.segments, key=lambda s: (s.start, s.end)):
        groups.setdefault(seg.speaker, []).append(seg)
    return dict(sorted(groups.items()))


def _speakers(job: Job) -> list[dict]:
    groups = _grouped(job)
    totals = {sp: sum(s.duration for s in segs) for sp, segs in groups.items()}
    grand = sum(totals.values()) or 1.0
    return [{"speaker": sp, "speaking_duration": fd(totals[sp]),
             "percentage": f"{100 * totals[sp] / grand:.1f}%", "turns": len(groups[sp])}
            for sp in groups]


def build_results(job: Job, settings: Settings) -> dict:
    speakers = _speakers(job)
    return {
        "job_id": job.job_id,
        "filename": job.original_filename,
        "status": job.status.value,
        "summary": {
            "total_audio_duration": fd(job.metrics.get("audio_seconds", job.audio.duration)),
            "missed_speech_duration": fd(_missed_speech_seconds(job)),
            "speaker_count": len(speakers),
            "total_turns": len(job.segments),
            "device": "cpu",
            "cpu_execution": True,
            "model": settings.model_id,
        },
        "speakers": speakers,
        "performance": _perf(job),
        "speaker_detection_target": {
            "target": fd(settings.speaker_count_target_seconds),
            "hard_limit": fd(settings.speaker_count_hard_limit_seconds),
        },
    }


def build_segments(job: Job) -> dict:
    """Segments grouped by speaker, numbered turn by turn (chronological within each speaker)."""
    return {
        "job_id": job.job_id,
        "total_segments": len(job.segments),
        "speakers": [
            {"speaker": sp, "total_turns": len(segs),
             "turns": [{"turn": i, "start": fd(s.start), "end": fd(s.end), "total_duration": fd(s.duration)}
                       for i, s in enumerate(segs, start=1)]}
            for sp, segs in _grouped(job).items()
        ],
    }


def build_full_report(job: Job, settings: Settings) -> dict:
    segs = build_segments(job)
    return {**build_results(job, settings),
            "segments": {"total_segments": segs["total_segments"], "speakers": segs["speakers"]}}


def write_json_report(job: Job, settings: Settings) -> None:
    settings.report_dir.mkdir(parents=True, exist_ok=True)
    path = settings.report_dir / f"{job.job_id}.json"
    path.write_text(json.dumps(build_full_report(job, settings), ensure_ascii=False, indent=2),
                    encoding="utf-8")


# ----------------------------------------------------------------- renderers
def render_json(job: Job, settings: Settings) -> str:
    return json.dumps(build_full_report(job, settings), ensure_ascii=False, indent=2)


def _csv_safe(value: str) -> str:
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def render_csv(job: Job, settings: Settings) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["job_id", "filename", "speaker", "turn", "start", "end", "total_duration"])
    for group in build_segments(job)["speakers"]:
        for t in group["turns"]:
            writer.writerow([job.job_id, _csv_safe(job.original_filename), group["speaker"],
                             t["turn"], t["start"], t["end"], t["total_duration"]])
    return "\ufeff" + buf.getvalue()  # BOM so Excel reads UTF-8 filenames correctly


def render_txt(job: Job, settings: Settings) -> str:
    r = build_results(job, settings)
    s, p = r["summary"], r["performance"]
    lines = [
        "SPEAKER DIARIZATION REPORT", "=" * 26,
        f"File:                  {job.original_filename}",
        f"Job ID:                {job.job_id}",
        f"Total audio duration:  {s['total_audio_duration']}",
        f"Missed speech:         {s['missed_speech_duration']} (audio time with no speech detected)",
        f"Speakers detected:     {s['speaker_count']}",
        f"Total turns:           {s['total_turns']}",
        f"CPU execution:         {'yes' if s['cpu_execution'] else 'no'} (device: {s['device']})",
        "", "SPEAKING TIME", "-" * 13,
    ]
    for sp in r["speakers"]:
        lines.append(f"{sp['speaker']}: {sp['speaking_duration']} ({sp['percentage']}), {sp['turns']} turns")
    lines += [
        "", "PERFORMANCE", "-" * 11,
        f"Conversion latency:      {p['conversion_latency']}" + (" (skipped, already 16 kHz mono WAV)" if p["conversion_skipped"] else ""),
        f"Diarization latency:     {p['diarization_latency']}",
        f"Full processing latency: {p['full_processing_latency']}",
        f"Real-time factor:        {p['real_time_factor']}",
        f"RTF message:             {p['real_time_factor_message']}",
        f"Speaker detection:       {p['speaker_detection_latency'] or 'not measured'} ({p['speaker_detection_status']})",
        "", "TURNS BY SPEAKER", "-" * 16,
    ]
    for group in build_segments(job)["speakers"]:
        lines.append(f"{group['speaker']} ({group['total_turns']} turns)")
        for t in group["turns"]:
            lines.append(f"  turn {t['turn']:>3}: {t['start']:>9} -> {t['end']:>9}  ({t['total_duration']})")
    return "\n".join(lines) + "\n"


def render_html(job: Job, settings: Settings) -> str:
    e = html.escape
    r = build_results(job, settings)
    s, p = r["summary"], r["performance"]
    jid = job.job_id
    speaker_rows = "".join(
        f"<tr><td>{e(sp['speaker'])}</td><td>{e(sp['speaking_duration'])}</td>"
        f"<td>{e(sp['percentage'])}</td><td>{sp['turns']}</td></tr>" for sp in r["speakers"])
    groups = build_segments(job)["speakers"]
    turn_tables = "".join(
        f"<details><summary>{e(g['speaker'])} · {g['total_turns']} turns</summary>"
        f"<table><tr><th>Turn</th><th>Start</th><th>End</th><th>Total duration</th></tr>"
        + "".join(f"<tr><td>{t['turn']}</td><td>{e(t['start'])}</td><td>{e(t['end'])}</td>"
                  f"<td>{e(t['total_duration'])}</td></tr>" for t in g["turns"])
        + "</table></details>" for g in groups)
    conv = e(p["conversion_latency"]) + (" (skipped)" if p["conversion_skipped"] else "")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Diarization report · {e(job.original_filename)}</title>
<style>
:root{{--bg:#f6f7f9;--card:#fff;--ink:#16202a;--mute:#5b6773;--line:#dfe3e8;--accent:#0b6e6e}}
@media(prefers-color-scheme:dark){{:root{{--bg:#11161b;--card:#1a2128;--ink:#e8edf2;--mute:#9aa6b2;--line:#2b353e;--accent:#4cc3c3}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Segoe UI",system-ui,sans-serif}}
main{{max-width:880px;margin:0 auto;padding:32px 20px 64px}}
h1{{font-size:1.6rem;margin:0 0 4px}} h2{{font-size:1.1rem;margin:32px 0 8px}}
.sub{{color:var(--mute);word-break:break-all}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line)}}
th,td{{text-align:left;padding:8px 12px;border-bottom:1px solid var(--line)}} th{{color:var(--mute);font-weight:600}}
.kv td:first-child{{color:var(--mute);width:42%}}
.actions{{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}}
.actions a{{padding:8px 14px;border:1px solid var(--accent);color:var(--accent);text-decoration:none;border-radius:6px}}
.actions a:focus-visible,summary:focus-visible{{outline:3px solid var(--accent);outline-offset:2px}}
details{{margin-top:8px}} summary{{cursor:pointer;color:var(--accent)}}
</style></head><body><main>
<h1>Speaker diarization report</h1>
<div class="sub">{e(job.original_filename)} · {jid}</div>
<div class="actions">
<a href="/report/{jid}?format=txt">Download TXT</a><a href="/report/{jid}?format=json">Download JSON</a>
<a href="/report/{jid}?format=csv">Download CSV</a><a href="/visualizations/{jid}">Open visualization</a></div>
<h2>Summary</h2>
<table class="kv"><tr><td>Total audio duration</td><td>{e(s['total_audio_duration'])}</td></tr>
<tr><td>Missed speech duration (no speech detected)</td><td>{e(s['missed_speech_duration'])}</td></tr>
<tr><td>Speakers detected</td><td>{s['speaker_count']}</td></tr>
<tr><td>Total speaker turns</td><td>{s['total_turns']}</td></tr>
<tr><td>CPU execution</td><td>{'Yes' if s['cpu_execution'] else 'No'} (device: {e(s['device'])})</td></tr></table>
<h2>Speaking duration per speaker</h2>
<table><tr><th>Speaker</th><th>Speaking time</th><th>Share</th><th>Turns</th></tr>{speaker_rows}</table>
<h2>Performance</h2>
<table class="kv"><tr><td>Conversion latency</td><td>{conv}</td></tr>
<tr><td>Diarization latency</td><td>{e(p['diarization_latency'])}</td></tr>
<tr><td>Full processing latency</td><td>{e(p['full_processing_latency'])}</td></tr>
<tr><td>Real-time factor</td><td>{p['real_time_factor']}</td></tr>
<tr><td>RTF message</td><td>{e(p['real_time_factor_message'] or '')}</td></tr>
<tr><td>Speaker detection latency</td><td>{e(p['speaker_detection_latency'] or 'not measured')} ({e(p['speaker_detection_status'])})</td></tr></table>
<h2>Turns by speaker</h2>
{turn_tables}
</main></body></html>"""


def attachment_headers(job: Job, extension: str) -> dict[str, str]:
    """Content-Disposition that survives Unicode filenames (RFC 5987)."""
    stem = re.sub(r"\.[^.]{1,5}$", "", job.original_filename) or "audio"
    utf8_name = f"{stem}_diarization.{extension}"
    ascii_name = re.sub(r"[^A-Za-z0-9._-]", "_", utf8_name.encode("ascii", "ignore").decode()) \
        or f"{job.job_id}.{extension}"
    return {"Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(utf8_name)}"}
