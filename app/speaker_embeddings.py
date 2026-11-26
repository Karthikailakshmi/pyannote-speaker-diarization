\"\"\"Optional ECAPA-TDNN integration point.

The primary baseline is pyannote Community-1. Add ECAPA-TDNN only after
benchmarking demonstrates that it improves the required task.
\"\"\"

def extract_embedding(audio_path: str, start_seconds: float, end_seconds: float):
    raise NotImplementedError(
        "Optional integration: implement waveform cropping and SpeechBrain "
        "EncoderClassifier embeddings after the baseline has been benchmarked."
    )
