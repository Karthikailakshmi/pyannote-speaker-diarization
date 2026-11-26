import csv
import io
import json
from urllib.parse import unquote


def test_html_preview_is_default(client, done_job):
    r = client.get(f"/report/{done_job}")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "content-disposition" not in r.headers
    for needle in ("meeting ✓ café.wav", done_job, "SPEAKER_00", "Real-time factor", "CPU execution",
                   "Conversion latency", "Missed speech duration", "RTF message", "Total audio duration", f"/report/{done_job}?format=csv", f"/visualizations/{done_job}"):
        assert needle in r.text


def test_html_escapes_filename(client, wav_file):
    from tests.conftest import upload, wait_for
    job_id = upload(client, wav_file, "<script>x</script>.wav").json()["job_id"]
    client.post(f"/analyze/{job_id}")
    wait_for(client, job_id)
    assert "<script>x</script>" not in client.get(f"/report/{job_id}").text


def test_txt_report(client, done_job):
    r = client.get(f"/report/{done_job}?format=txt")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert "attachment" in r.headers["content-disposition"]
    assert "SPEAKER_01" in r.text and "Real-time factor" in r.text and "Missed speech" in r.text and "57.9%" in r.text


def test_json_report(client, done_job):
    r = client.get(f"/report/{done_job}?format=json")
    assert r.headers["content-type"].startswith("application/json")
    body = json.loads(r.text)
    assert body["summary"]["speaker_count"] == 2 and body["segments"]["total_segments"] == 3
    assert body["segments"]["speakers"][0]["turns"][0]["turn"] == 1
    assert (client.app.state.settings.report_dir / f"{done_job}.json").exists()


def test_csv_report(client, done_job):
    r = client.get(f"/report/{done_job}?format=csv")
    assert r.headers["content-type"].startswith("text/csv")
    rows = list(csv.reader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert rows[0] == ["job_id", "filename", "speaker", "turn", "start", "end", "total_duration"]
    assert len(rows) == 4 and rows[1][2] == "SPEAKER_00" and rows[3][2] == "SPEAKER_01"


def test_unicode_download_filename(client, done_job):
    cd = client.get(f"/report/{done_job}?format=txt").headers["content-disposition"]
    assert "filename*=UTF-8''" in cd
    assert "café" in unquote(cd)


def test_invalid_format_rejected(client, done_job):
    assert client.get(f"/report/{done_job}?format=pdf").status_code == 422


def test_visualization_page_uses_correct_endpoints(client, done_job):
    r = client.get(f"/visualizations/{done_job}")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert done_job in r.text
    assert '"/results/"' in r.text and '"/segments/"' in r.text
    assert "/results/" + done_job + "/segments" not in r.text
    assert "/results/\" + JOB_ID + \"/segments" not in r.text
    assert "Plotly" in r.text
    # separate palettes per chart + a definition next to each chart
    assert "PAL_TIMELINE" in r.text and "PAL_DURATION" in r.text and "PAL_TURNS" in r.text
    assert r.text.count('class="def"') == 3


def test_visualization_page_available_before_analysis(client, wav_file):
    from tests.conftest import upload
    job_id = upload(client, wav_file).json()["job_id"]
    assert client.get(f"/visualizations/{job_id}").status_code == 200
