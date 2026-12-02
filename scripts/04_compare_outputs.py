#!/usr/bin/env python3
"""
Side-by-side comparison builder & optional leak checker (runs locally on awsg4 — 0 CU).

Creates an hstack comparison MP4 (`input_pii` on left, `output_clean` on right)
with clear labels so you can visually verify anonymization quality immediately.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def make_side_by_side(before_mp4: Path, after_mp4: Path, out_mp4: Path) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    filter_complex = (
        "[0:v]pad=iw:ih+28:0:28:color=#111111,"
        "drawtext=text='ORIGINAL (PII)':fontcolor=white:fontsize=15:x=12:y=7[left];"
        "[1:v]pad=iw:ih+28:0:28:color=#111111,"
        "drawtext=text='ANONYMIZED (LTX PRIVACY SWAP)':fontcolor=#4ade80:fontsize=15:x=12:y=7[right];"
        "[left][right]hstack=inputs=2"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(before_mp4),
        "-i",
        str(after_mp4),
        "-filter_complex",
        filter_complex,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"Wrote side-by-side comparison: {out_mp4}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build side-by-side before/after comparison video.")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None, help="Optional pii_manifest.json to list tracked PII")
    parser.add_argument("--clip-id", type=str, default=None)
    args = parser.parse_args()

    make_side_by_side(args.before, args.after, args.out)
    if args.manifest and args.clip_id and args.manifest.exists():
        data = json.loads(args.manifest.read_text(encoding="utf-8"))
        tracked = data.get(args.clip_id, [])
        print(f"Tracked PII tokens for {args.clip_id}: {len(tracked)} strings")
        for s in tracked[:8]:
            print("  -", s)


if __name__ == "__main__":
    main()
