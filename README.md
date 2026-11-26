# Speaker Diarization Backend (CPU)

FastAPI service that runs `pyannote/speaker-diarization-community-1` on **CPU** (Windows-friendly) and returns
speaker turns, speaking time, performance metrics, downloadable reports and a Plotly visualization page.

## What was verified (and what was not)

| Item | Status |
|---|---|
| API, job lifecycle, reports, formatting, upload validation, FFmpeg conversion, visualization page HTML | **Tested** (31 pytest tests + a live Uvicorn smoke run, using a *fake* diarization engine) |
| Real `pyannote` model inference, model download, speaker-count latency, real-time factor | **Not executed** during development (no Hugging Face token / CPU torch install in the build environment). Run the benchmark below on your machine. |
| Visualization charts in a browser | **Not visually checked** (page loads and uses the correct endpoints; Plotly rendering was not viewed in a browser) |

## 1. Install (Windows, PowerShell)

```powershell
# 1) FFmpeg (needed for mp3/m4a/flac/etc.; 16 kHz mono WAV works without it)
winget install Gyan.FFmpeg          # then open a NEW terminal
ffmpeg -version

# 2) Python 3.10 - 3.12 environment
cd speaker_diarization_backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 3) Dependencies (PyPI torch wheels on Windows are CPU-only)
pip install -r requirements.txt
# for tests and the benchmark script:
pip install -r requirements-dev.txt
```

If you want the smallest CPU-only PyTorch, install it first from the CPU index, then the rest:
`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`

## 2. Hugging Face model access and token

1. Create/sign in to a free account at https://huggingface.co.
2. Open https://huggingface.co/pyannote/speaker-diarization-community-1 and **accept the user conditions**.
3. Create a **read** token at https://huggingface.co/settings/tokens.
4. Put it in `.env` (replace the placeholder, keep the quotes):
   ```dotenv
   HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxx"
   ```
5. Never commit `.env` (it is in `.gitignore`). The token is never returned by the API and is redacted in logs.

Optional `.env` tuning (not required): `TORCH_NUM_THREADS` (default = CPU count), `PIPELINE_BATCH_SIZE`
(default = pyannote default).

## 3. Start the server

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Run **one** worker (no `--workers N`): the model is loaded once per process and jobs are queued through a
single inference thread. The model downloads on first start (a few hundred MB) and loads in the background;
`GET /health` shows `"model_loaded": true` when ready.

## 4. Test in Swagger UI

Open http://127.0.0.1:8000/docs, then:

1. **GET /health** -> check `model_configured: true`.
2. **POST /upload** -> *Try it out*, choose an audio file, *Execute*. Copy `job_id`.
3. **POST /analyze/{job_id}** -> paste the id (returns `202 queued`).
4. **GET /status/{job_id}** -> repeat until `completed` (or `failed` with a safe error message).
5. **GET /results/{job_id}** (summary, no segments) and **GET /segments/{job_id}**.
6. **GET /report/{job_id}** -> `format=html` (default, open in browser), or `txt` / `json` / `csv` (downloads).
7. Open `http://127.0.0.1:8000/visualizations/{job_id}` in a browser. It can be opened right after upload; it
   waits for the job to finish.

## 5. Endpoints (exactly eight)

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | status, version, device, model configured/loaded |
| POST | `/upload` | 201 + `job_id`; 415 bad extension, 413 too large, 400 empty/corrupt |
| POST | `/analyze/{job_id}` | 202; 404 unknown, 409 already queued/running/completed, 503 token/model not configured |
| GET | `/status/{job_id}` | `uploaded, queued, converting, diarizing, completed, failed` + `error` |
| GET | `/results/{job_id}` | summary, speakers, performance (no segments). 409 unfinished, 422 failed |
| GET | `/segments/{job_id}` | chronological segments |
| GET | `/report/{job_id}?format=html\|txt\|json\|csv` | html = inline preview; others download; `download=true` forces html download |
| GET | `/visualizations/{job_id}` | Plotly page; calls `/status`, `/results`, `/segments` only |

Allowed extensions: `.wav .mp3 .m4a .aac .flac .ogg .opus .wma .webm`.

## 6. Example responses (illustrative values)

`POST /upload` -> `201`
```json
{"job_id": "3f1c9a0e5d7b4c2f8a6e1b9d0c4a7e52", "filename": "meeting.wav", "size_bytes": 5120044,
 "total_audio_duration": "2.67 min", "status": "uploaded", "analyze_url": "/analyze/3f1c9a0e5d7b4c2f8a6e1b9d0c4a7e52"}
```

`GET /results/{job_id}` -> `200`
```json
{
  "job_id": "3f1c9a0e5d7b4c2f8a6e1b9d0c4a7e52",
  "filename": "meeting.wav",
  "status": "completed",
  "summary": {"total_audio_duration": "51.69s", "missed_speech_duration": "4.10s", "speaker_count": 2,
              "total_turns": 25, "device": "cpu", "cpu_execution": true,
              "model": "pyannote/speaker-diarization-community-1"},
  "speakers": [
    {"speaker": "SPEAKER_00", "speaking_duration": "30.20s", "percentage": "63.5%", "turns": 14},
    {"speaker": "SPEAKER_01", "speaking_duration": "17.39s", "percentage": "36.5%", "turns": 11}
  ],
  "performance": {
    "conversion_latency": "1.48s", "conversion_skipped": false,
    "audio_load_latency": "0.05s", "model_load_latency": "0.00s",
    "diarization_latency": "2.21 min", "full_processing_latency": "2.27 min",
    "real_time_factor": 2.64,
    "real_time_factor_message": "Slower than real time: 1 second of audio took 2.64s to process.",
    "speaker_detection_latency": "2.19 min", "speaker_detection_status": "exceeded_hard_limit"
  },
  "speaker_detection_target": {"target": "1.00s", "hard_limit": "1.50s"}
}
```
`missed_speech_duration` = total audio minus the time covered by any detected speech (overlaps counted once).

`GET /segments/{job_id}` -> `200` (grouped by speaker, numbered turn by turn)
```json
{"job_id": "3f1c...", "total_segments": 25,
 "speakers": [
   {"speaker": "SPEAKER_00", "total_turns": 14,
    "turns": [{"turn": 1, "start": "0.55s", "end": "4.57s", "total_duration": "4.02s"}]},
   {"speaker": "SPEAKER_01", "total_turns": 11,
    "turns": [{"turn": 1, "start": "4.90s", "end": "8.12s", "total_duration": "3.22s"}]}
 ]}
```

Duration rule used everywhere: below 60 s -> `1.48s`; 60 s or more -> `2.21 min`. Each value appears once (no duplicate `_seconds` fields); percentages carry a `%` sign.

## 7. Tests

```powershell
pytest -q
```
Covers upload validation (extension, empty, corrupt, size, Unicode/unsafe names), job states (404/409/422/503,
no double start, retry after failure), results/segments content and ordering, duration formatting, all report
formats, HTML escaping, visualization endpoint URLs, and FFmpeg conversion + temp-file cleanup. Tests use a fake
engine, so they do **not** validate model accuracy or speed.

## 8. Speed: what the code does

- Model loaded **once** at startup (background) and reused; `model_load_latency` is reported separately.
- 16 kHz mono 16-bit WAV files skip FFmpeg and extra disk writes entirely; other formats use one FFmpeg pass.
- Audio is decoded with the standard library and passed to pyannote as an in-memory waveform (no second decode).
- `torch.set_num_threads` = CPU count (override with `TORCH_NUM_THREADS`); `torch.inference_mode()`.
- A single inference worker: extra jobs queue instead of competing for CPU/RAM.
- Upload is streamed in 1 MB chunks (size limit enforced while streaming).

Runtime grows roughly linearly with audio length. Long recordings are processed in the background, so the API
never blocks; poll `/status`.

## 9. Benchmark procedure

1. Start the server and wait for `model_loaded: true` on `/health`.
2. Prepare representative files (e.g. 1, 5, 30 minutes; 2 and 5+ speakers; one non-WAV format).
3. `python scripts/benchmark.py --runs 3 audio1.wav audio2.mp3`
4. Ignore run 1 for steady-state numbers (disk cache warm-up); compare `RTF` = full processing / audio duration.
   RTF < 1 means faster than real time.
5. Try `TORCH_NUM_THREADS` (e.g. physical cores vs logical) and `PIPELINE_BATCH_SIZE` (e.g. 8, 16, 32) and keep
   the fastest setting that gives identical segments on a reference file.

## 10. Honest limitations

- **Speaker-count latency target (1 s, hard limit 1.5 s) is very unlikely to be met on CPU for anything but
  very short clips.** pyannote must run segmentation over the whole file and then embeddings + clustering before
  the final speaker count exists, which is most of the total inference time. The API measures the time until
  clustering has finished (via a pipeline hook on the `discrete_diarization` step) and reports
  `speaker_detection_latency` plus a `speaker_detection_status`
  (`within_target | within_hard_limit | exceeded_hard_limit | not_measured`). If the installed pyannote version
  does not fire that hook, the value is `null` / `not_measured` rather than a guess. The hook step name was
  written from the pyannote source layout and was **not** confirmed against a live run.
- Total processing is **not** the speaker-detection latency and is never labelled as such. Real-time speed is not
  promised; measure it with the benchmark.
- Job state is **in memory**: restarting the server forgets all jobs (uploaded files remain in `data/uploads`;
  JSON copies of finished reports remain in `data/reports`, but are not reloaded).
- Uploaded audio is kept in `data/uploads` until you delete it.
- A 500 MB upload decoded to 16 kHz float32 needs RAM roughly `duration_seconds x 64 KB` (about 230 MB per hour).
- Diarization labels are anonymous (`SPEAKER_00`, ...); speakers are never identified. Overlapping speech can
  yield overlapping segments, so per-speaker totals can add up to more than the audio duration.
- The visualization page inlines Plotly.js (~4.5 MB) so it works offline.
