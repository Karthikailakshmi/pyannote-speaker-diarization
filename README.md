## Speaker Diarization Backend

A FastAPI-based backend that analyzes audio recordings and identifies **who spoke and when**. It provides speaker timestamps, speaking time, performance details, downloadable reports, and visualizations.

## Features

- Upload audio files for analysis
- Identify different speakers in a recording
- View speaker timestamps and speaking duration
- Track analysis progress and performance
- Generate downloadable reports in HTML, TXT, JSON, and CSV formats
- View speaker activity through visualizations

## Technologies Used

- Python
- FastAPI
- pyannote.audio
- PyTorch
- FFmpeg
- Plotly

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Karthikailakshmi/pyannote-speaker-diarization.git
cd pyannote-speaker-diarization
```

### 2. Create a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Hugging Face

- Create an account at [Hugging Face](https://huggingface.co/).
- Accept the conditions for the [speaker diarization model](https://huggingface.co/pyannote/speaker-diarization-community-1).
- Create a read-access token from [Hugging Face Settings](https://huggingface.co/settings/tokens).
- Create a `.env` file in the project root and add:

```dotenv
HF_TOKEN=your_hugging_face_token
```

Keep your token private and never upload your `.env` file to GitHub.

### 5. Start the server

```bash
uvicorn app.main:app --reload
```

Open the API documentation in your browser:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check service status |
| POST | `/upload` | Upload an audio file |
| POST | `/analyze/{job_id}` | Start audio analysis |
| GET | `/status/{job_id}` | Check analysis progress |
| GET | `/results/{job_id}` | Get analysis summary |
| GET | `/segments/{job_id}` | Get speaker timestamps |
| GET | `/report/{job_id}` | Generate a report |
| GET | `/visualizations/{job_id}` | View speaker visualizations |

## Run Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Notes

- Supported audio formats include WAV, MP3, M4A, AAC, FLAC, OGG, OPUS, WMA, and WEBM.
- FFmpeg is required for converting audio formats that need preprocessing.
- The first run may download the required model.
- Speaker labels are anonymous, such as `SPEAKER_00` and `SPEAKER_01`.
- Processing time depends on the audio length and system performance.

## About

This project demonstrates audio processing and speaker diarization using Python and FastAPI.
