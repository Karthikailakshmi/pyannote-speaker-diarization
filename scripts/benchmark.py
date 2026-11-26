"""Benchmark the running API with your own audio files.

    python scripts/benchmark.py --url http://127.0.0.1:8000 sample1.wav sample2.mp3 --runs 3

Reports per-run latencies exactly as the server measured them, so nothing is estimated.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import httpx


def run_once(client: httpx.Client, path: Path) -> dict:
    with open(path, "rb") as fh:
        up = client.post("/upload", files={"file": (path.name, fh)})
    up.raise_for_status()
    job_id = up.json()["job_id"]
    client.post(f"/analyze/{job_id}").raise_for_status()
    wall_start = time.perf_counter()
    while True:
        st = client.get(f"/status/{job_id}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    wall = time.perf_counter() - wall_start
    if st["status"] == "failed":
        raise RuntimeError(f"{path.name}: {st['error']}")
    res = client.get(f"/results/{job_id}").json()
    return {"wall": wall, **res["performance"], "audio": res["summary"]["total_audio_duration"],
            "speakers": res["summary"]["speaker_count"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--runs", type=int, default=3, help="repeat each file (first run may include model load)")
    args = ap.parse_args()

    with httpx.Client(base_url=args.url, timeout=60) as client:
        print("health:", client.get("/health").json())
        for path in args.files:
            print(f"\n== {path.name}")
            rtfs = []
            for i in range(1, args.runs + 1):
                r = run_once(client, path)
                rtfs.append(r["real_time_factor"])
                print(f" run {i}: audio={r['audio']} speakers={r['speakers']} "
                      f"conv={r['conversion_latency']} model_load={r['model_load_latency']} "
                      f"infer={r['diarization_latency']} full={r['full_processing_latency']} "
                      f"RTF={r['real_time_factor']} speaker_detect={r['speaker_detection_latency']} "
                      f"[{r['speaker_detection_status']}]")
            warm = rtfs[1:] or rtfs
            print(f" median RTF (excluding first run): {statistics.median(warm):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
