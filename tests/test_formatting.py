from app.formatting import format_duration, format_timestamp

def test_format_duration():
    assert format_duration(45) == "45s"
    assert format_duration(135) == "2m 15s"
    assert format_duration(3735) == "1h 2m 15s"

def test_format_timestamp():
    assert format_timestamp(12) == "00:12"
    assert format_timestamp(3723, long_recording=True) == "01:02:03"
