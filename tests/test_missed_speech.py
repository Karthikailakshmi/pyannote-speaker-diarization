from app.missed_speech import find_suspected_missed_speech

def test_finds_unassigned_vad_interval():
    vad = [(0.0, 10.0)]
    diar = [
        {"start_seconds": 0.0, "end_seconds": 3.0},
        {"start_seconds": 5.0, "end_seconds": 10.0},
    ]
    result = find_suspected_missed_speech(vad, diar, min_unassigned_seconds=0.5)
    assert len(result) == 1
    assert result[0]["start_seconds"] == 3.0
    assert result[0]["end_seconds"] == 5.0
    assert result[0]["status"] == "suspected"
