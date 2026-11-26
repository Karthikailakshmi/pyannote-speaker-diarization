import shutil

import pytest

from app.main import sanitize_filename
from tests.conftest import make_wav, upload


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["device"] == "cpu" and "version" in body
    assert "hf_dummy" not in str(body)  # token never exposed


def test_upload_ok(client, wav_file):
    r = upload(client, wav_file)
    assert r.status_code == 201
    body = r.json()
    assert len(body["job_id"]) == 32 and body["status"] == "uploaded"
    assert body["total_audio_duration"] == "2.00s"


def test_upload_unsupported_extension(client, tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    assert upload(client, bad).status_code == 415


def test_upload_empty_file(client, tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    assert upload(client, empty).status_code == 400


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_upload_corrupt_audio(client, tmp_path):
    bad = tmp_path / "broken.mp3"
    bad.write_bytes(b"this is definitely not audio" * 50)
    r = client.post("/upload", files={"file": ("broken.mp3", bad.read_bytes(), "audio/mpeg")})
    assert r.status_code == 400
    assert "Traceback" not in r.text


def test_upload_too_large(client, tmp_path):
    big = make_wav(tmp_path / "big.wav", seconds=40)  # ~1.28 MB > 1 MB limit
    assert upload(client, big).status_code == 413
    assert list(client.app.state.settings.upload_dir.glob("*.wav")) == []  # cleaned up


def test_unicode_filename_roundtrip(client, wav_file):
    r = upload(client, wav_file, "会議 録音 ✓.wav")
    assert r.status_code == 201
    assert r.json()["filename"] == "会議 録音 ✓.wav"


def test_sanitize_filename():
    assert sanitize_filename("../../etc/passwd.wav") == "passwd.wav"
    assert sanitize_filename("C:\\Users\\me\\a<b>c.WAV") == "a_b_c.wav"
    assert sanitize_filename("CON.wav") == "_CON.wav"
    assert sanitize_filename("") == "audio"
    assert sanitize_filename("café.mp3") == "café.mp3"
