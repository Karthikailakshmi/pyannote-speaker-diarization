import wave
from pathlib import Path
from typing import Optional

def get_audio_duration(path: str | Path) -> Optional[float]:
    """Best-effort duration for WAV files. Other formats need ffprobe or decoding."""
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            return frames / float(rate) if rate else None
    except (wave.Error, EOFError, OSError):
        pass

    # Optional soundfile support for formats it can decode.
    try:
        import soundfile as sf
        info = sf.info(str(path))
        if info.samplerate:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        return None
    return None
