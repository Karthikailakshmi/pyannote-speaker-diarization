"""Duration formatting shared by the API, reports and visualization."""

from __future__ import annotations


def format_duration(seconds: float | None) -> str | None:
    """Format a duration: ``1.48s`` below one minute, ``2.21 min`` otherwise."""
    if seconds is None:
        return None
    value = max(0.0, float(seconds))
    if value < 59.995:  # would round to "60.00s" otherwise
        return f"{value:.2f}s"
    return f"{value / 60.0:.2f} min"
