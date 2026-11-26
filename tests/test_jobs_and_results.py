import re

from app.formatting import format_duration
from tests.conftest import FakeEngine, upload, wait_for


def test_format_duration():
    assert format_duration(1.481) == "1.48s"
    assert format_duration(51.694) == "51.69s"
    assert format_duration(59.999) == "1.00 min"
    assert format_duration(132.6) == "2.21 min"
    assert format_duration(210) == "3.50 min"
    assert format_duration(None) is None


def test_unknown_and_malformed_job_ids(client):
    for path in ("status", "results", "segments", "report", "visualizations"):
        assert client.get(f"/{path}/{'0' * 32}").status_code == 404
        assert client.get(f"/{path}/../../etc").status_code in (404, 405)
    assert client.post(f"/analyze/{'0' * 32}").status_code == 404


def test_unfinished_job_returns_409(client, wav_file):
    job_id = upload(client, wav_file).json()["job_id"]
    assert client.get(f"/status/{job_id}").json()["status"] == "uploaded"
    for path in ("results", "segments", "report"):
        r = client.get(f"/{path}/{job_id}")
        assert r.status_code == 409
        assert r.json()["detail"]["status"] == "uploaded"


def test_full_lifecycle_and_no_double_start(client, done_job):
    status = client.get(f"/status/{done_job}").json()
    assert status["status"] == "completed" and status["error"] is None
    assert client.post(f"/analyze/{done_job}").status_code == 409  # already completed


def test_results_content(client, done_job):
    r = client.get(f"/results/{done_job}")
    assert r.status_code == 200
    body = r.json()
    assert "segments" not in body
    assert body["filename"] == "meeting ✓ café.wav"
    summ = body["summary"]
    assert summ["total_audio_duration"] == "2.00s"
    assert "audio_duration" not in summ and "audio_duration_seconds" not in summ
    assert summ["speaker_count"] == 2 and summ["total_turns"] == 3
    assert summ["cpu_execution"] is True and summ["device"] == "cpu"
    # speech covers 0-0.9 and 1.0-2.0 => 1.9s, so 0.1s of the 2.0s has no detected speech
    assert summ["missed_speech_duration"] == "0.10s"
    sp = {s["speaker"]: s for s in body["speakers"]}
    assert sp["SPEAKER_00"]["speaking_duration"] == "1.10s"
    assert sp["SPEAKER_00"]["percentage"] == "57.9%"
    assert sp["SPEAKER_01"]["turns"] == 1
    assert not any(k.endswith("_seconds") for s_ in body["speakers"] for k in s_)


def test_performance_format(client, done_job):
    perf = client.get(f"/results/{done_job}").json()["performance"]
    for key in ("conversion_latency", "diarization_latency", "full_processing_latency"):
        assert re.fullmatch(r"\d+\.\d{2}( min|s)", perf[key]), (key, perf[key])
    assert not any(k.endswith("_seconds") for k in perf)
    assert perf["real_time_factor_message"].startswith(("Faster than real time", "Slower than real time"))
    assert perf["conversion_skipped"] is True  # 16 kHz mono WAV needs no FFmpeg
    assert isinstance(perf["real_time_factor"], float)
    assert perf["speaker_detection_latency"] == "0.40s"
    assert perf["speaker_detection_status"] == "within_target"


def test_speaker_detection_not_measured(make_client, wav_file):
    c = make_client(engine=FakeEngine(detect=None))
    job_id = upload(c, wav_file).json()["job_id"]
    c.post(f"/analyze/{job_id}")
    wait_for(c, job_id)
    perf = c.get(f"/results/{job_id}").json()["performance"]
    assert perf["speaker_detection_latency"] is None
    assert perf["speaker_detection_status"] == "not_measured"


def test_speaker_detection_exceeds_limit_reported_honestly(make_client, wav_file):
    c = make_client(engine=FakeEngine(detect=2.7))
    job_id = upload(c, wav_file).json()["job_id"]
    c.post(f"/analyze/{job_id}")
    wait_for(c, job_id)
    perf = c.get(f"/results/{job_id}").json()["performance"]
    assert perf["speaker_detection_status"] == "exceeded_hard_limit"


def test_segments_grouped_by_speaker_turn_wise(client, done_job):
    body = client.get(f"/segments/{done_job}").json()
    assert body["total_segments"] == 3
    assert [g["speaker"] for g in body["speakers"]] == ["SPEAKER_00", "SPEAKER_01"]
    s0 = body["speakers"][0]
    assert s0["total_turns"] == 2
    assert s0["turns"][0] == {"turn": 1, "start": "0.00s", "end": "0.90s", "total_duration": "0.90s"}
    assert s0["turns"][1]["turn"] == 2 and s0["turns"][1]["start"] == "1.80s"  # chronological
    flat = str(body)
    assert "_seconds" not in flat and "'duration'" not in flat and "'index'" not in flat


def test_rtf_message():
    from app.reports import rtf_message
    assert rtf_message(0.85) == "Faster than real time: 1 second of audio took 0.85s to process."
    assert rtf_message(2.64).startswith("Slower than real time")
    assert rtf_message(None) is None


def test_failed_job(make_client, wav_file):
    c = make_client(engine=FakeEngine(fail=True))
    job_id = upload(c, wav_file).json()["job_id"]
    assert c.post(f"/analyze/{job_id}").status_code == 202
    status = wait_for(c, job_id)
    assert status["status"] == "failed"
    assert status["error"] and "Traceback" not in status["error"]
    for path in ("results", "segments", "report"):
        assert c.get(f"/{path}/{job_id}").status_code == 422
    assert c.post(f"/analyze/{job_id}").status_code == 202  # a failed job can be retried


def test_analyze_without_token_returns_503(make_client, wav_file):
    c = make_client(hf_token="your token")
    job_id = upload(c, wav_file).json()["job_id"]
    r = c.post(f"/analyze/{job_id}")
    assert r.status_code == 503 and "HF_TOKEN" in r.json()["detail"]
    assert c.get("/health").json()["model_configured"] is False
