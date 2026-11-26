from pathlib import Path

def detect_speech_regions(path: str | Path) -> list[tuple[float, float]]:
    """Run Silero VAD and return speech intervals in seconds.

    This function uses the current Silero VAD utilities API. If your installed
    version changes its API, consult the official Silero VAD repository.
    """
    import torch
    import torchaudio
    from silero_vad import load_silero_vad, read_audio, get_speech_timestamps

    model = load_silero_vad()
    wav = read_audio(str(path))
    timestamps = get_speech_timestamps(
        wav,
        model,
        return_seconds=True,
    )
    regions = []
    for item in timestamps:
        start = float(item.get("start", 0.0))
        end = float(item.get("end", 0.0))
        if end > start:
            regions.append((start, end))
    return regions
