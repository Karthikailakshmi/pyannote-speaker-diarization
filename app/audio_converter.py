"""Audio probing, FFmpeg conversion and waveform loading.

The model expects 16 kHz mono audio. Files that already are 16 kHz mono 16-bit
PCM WAV are used as-is (no FFmpeg process, no extra disk write).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGET_SAMPLE_RATE = 16_000
MIN_AUDIO_SECONDS = 0.1


class AudioError(Exception):
    """Raised with a message that is safe to show to API clients."""


class FFmpegNotFoundError(AudioError):
    """FFmpeg/FFprobe is not installed or not on PATH."""


@dataclass
class AudioInfo:
    duration: float
    sample_rate: int
    channels: int
    codec: str


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FFmpegNotFoundError(
            f"{name} was not found. Install FFmpeg and make sure it is on PATH."
        )
    return path


def _probe_wav_native(path: Path) -> AudioInfo | None:
    """Fast path for plain 16-bit PCM WAV files, without a subprocess."""
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                return None
            rate = wav.getframerate()
            return AudioInfo(wav.getnframes() / rate if rate else 0.0, rate, wav.getnchannels(), "pcm_s16le")
    except (wave.Error, EOFError, OSError):
        return None


def probe_audio(path: Path) -> AudioInfo:
    """Validate that the file is decodable audio and return its properties."""
    if path.suffix.lower() == ".wav":
        info = _probe_wav_native(path)
        if info is not None:
            if info.duration < MIN_AUDIO_SECONDS:
                raise AudioError("The audio file is empty or contains no audio.")
            return info

    ffprobe = _tool("ffprobe")
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_name,sample_rate,channels,duration:format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioError("Timed out while inspecting the audio file.") from exc

    try:
        data = json.loads(proc.stdout or "{}")
        stream = (data.get("streams") or [None])[0]
        if proc.returncode != 0 or not stream:
            raise ValueError
        raw_duration = stream.get("duration")
        if raw_duration in (None, "N/A"):
            raw_duration = (data.get("format") or {}).get("duration")
        duration = float(raw_duration)
        info = AudioInfo(duration, int(stream.get("sample_rate") or 0),
                         int(stream.get("channels") or 0), str(stream.get("codec_name") or ""))
    except (ValueError, TypeError, KeyError):
        raise AudioError("Unsupported, corrupted or empty audio file.") from None

    if info.duration < MIN_AUDIO_SECONDS:
        raise AudioError("The audio file is empty or contains no audio.")
    return info


def needs_conversion(info: AudioInfo, path: Path) -> bool:
    return not (
        path.suffix.lower() == ".wav"
        and info.codec == "pcm_s16le"
        and info.sample_rate == TARGET_SAMPLE_RATE
        and info.channels == 1
    )


def make_temp_wav(temp_dir: Path) -> Path:
    temp_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=".wav", prefix="conv_", dir=temp_dir)
    os.close(fd)  # Windows: ffmpeg cannot write while we hold the handle
    return Path(name)


def convert_to_wav(source: Path, destination: Path, duration: float) -> None:
    """Convert any supported audio to 16 kHz mono 16-bit PCM WAV."""
    ffmpeg = _tool("ffmpeg")
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source), "-vn",
           "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", str(destination)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120 + duration * 0.5)
    except subprocess.TimeoutExpired as exc:
        raise AudioError("Audio conversion timed out.") from exc
    if proc.returncode != 0 or not destination.exists() or destination.stat().st_size < 100:
        raise AudioError("Audio conversion failed. The file may be corrupted or unsupported.")


def load_samples(path: Path) -> np.ndarray:
    """Load a 16 kHz mono 16-bit PCM WAV as float32 samples in [-1, 1]."""
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate() != TARGET_SAMPLE_RATE or wav.getnchannels() != 1
                    or wav.getsampwidth() != 2):
                raise AudioError("Unexpected WAV format.")
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioError("Could not read the WAV data.") from exc
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size < TARGET_SAMPLE_RATE * MIN_AUDIO_SECONDS:
        raise AudioError("The audio file is empty or contains no audio.")
    return samples


def safe_unlink(path: Path | None) -> None:
    if path is not None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
