\"\"\"Optional faster-whisper transcription integration.\"\"\"

def transcribe_with_timestamps(audio_path: str):
    # Intentionally optional because transcription adds CPU cost and latency.
    # Install faster-whisper and implement this stage only if benchmarks show value.
    raise NotImplementedError(
        "Optional feature. Install faster-whisper and implement timestamped transcription."
    )
