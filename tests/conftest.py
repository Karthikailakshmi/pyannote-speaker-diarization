import math
import struct
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.diarization import DiarizationRun, ModelError
from app.jobs import Segment
from app.main import create_app


def make_wav(path: Path, seconds: float = 2.0, rate: int = 16000, channels: int = 1) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / rate))) * channels
            for i in range(int(seconds * rate))
        )
        w.writeframes(frames)
    return path


class FakeEngine:
    """Stands in for the pyannote pipeline so API behaviour can be tested without the model."""
    is_loaded = True

    def __init__(self, fail: bool = False, detect: float | None = 0.4):
        self.fail, self.detect = fail, detect

    def warm_up(self):
        pass

    def ensure_loaded(self):
        return 0.0

    def diarize(self, samples):
        if self.fail:
            raise ModelError("Diarization failed while processing this audio.")
        # deliberately unsorted: the API must return chronological order
        segs = [Segment("SPEAKER_01", 1.0, 1.8), Segment("SPEAKER_00", 0.0, 0.9),
                Segment("SPEAKER_00", 1.8, 2.0)]
        return DiarizationRun(sorted(segs, key=lambda s: s.start), 0.25, self.detect)


def make_settings(tmp_path, **kw) -> Settings:
    base = dict(hf_token="hf_dummy_token_for_tests", upload_dir=tmp_path / "uploads",
                report_dir=tmp_path / "reports", max_upload_mb=1)
    base.update(kw)
    return Settings(**base)


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def _make(engine=None, **settings_kw):
        c = TestClient(create_app(make_settings(tmp_path, **settings_kw), engine or FakeEngine()))
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


@pytest.fixture
def wav_file(tmp_path):
    return make_wav(tmp_path / "sample.wav")


def upload(client, path: Path, name: str | None = None):
    with open(path, "rb") as fh:
        return client.post("/upload", files={"file": (name or path.name, fh, "audio/wav")})


def wait_for(client, job_id, wanted=("completed", "failed"), timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/status/{job_id}").json()
        if body["status"] in wanted:
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


@pytest.fixture
def done_job(client, wav_file):
    job_id = upload(client, wav_file, "meeting ✓ café.wav").json()["job_id"]
    assert client.post(f"/analyze/{job_id}").status_code == 202
    assert wait_for(client, job_id)["status"] == "completed"
    return job_id
