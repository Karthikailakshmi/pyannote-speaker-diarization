import shutil
import subprocess

import pytest

from tests.conftest import upload, wait_for

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_mp3_is_converted_and_temp_files_cleaned(client, tmp_path):
    mp3 = tmp_path / "tone.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=3",
                    "-ac", "2", "-ar", "44100", str(mp3)], check=True)
    r = upload(client, mp3)
    assert r.status_code == 201, r.text
    job_id = r.json()["job_id"]
    client.post(f"/analyze/{job_id}")
    assert wait_for(client, job_id)["status"] == "completed"
    perf = client.get(f"/results/{job_id}").json()["performance"]
    assert perf["conversion_skipped"] is False
    assert list(client.app.state.settings.temp_dir.glob("conv_*")) == []


def test_44k_stereo_wav_is_converted(client, tmp_path):
    from tests.conftest import make_wav
    wav = make_wav(tmp_path / "stereo.wav", seconds=1.5, rate=44100, channels=2)
    job_id = upload(client, wav).json()["job_id"]
    client.post(f"/analyze/{job_id}")
    assert wait_for(client, job_id)["status"] == "completed"
    assert client.get(f"/results/{job_id}").json()["performance"]["conversion_skipped"] is False
