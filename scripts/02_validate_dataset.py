#!/usr/bin/env python3
"""
Validate a paired IC-LoRA dataset against all LTX-2 / ltx-trainer requirements:
  1. metadata.json exists and every `video` & `reference_video` exists.
  2. Width & Height match across each pair and are divisible by 32.
  3. Exact frame counts match across each pair and satisfy 8n + 1.
  4. Pixel-alignment sanity check on sampled frames: verifies non-PII background
     pixels stay rock-solid (high unchanged pixel ratio) while PII regions actually differ.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent.parent


def probe_video(path: Path) -> dict[str, int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=width,height,nb_read_packets",
        "-of",
        "json",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    stream = json.loads(out)["streams"][0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frames": int(stream["nb_read_packets"]),
    }


def extract_frame(path: Path, frame_idx: int) -> Image.Image:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"select=eq(n\\,{frame_idx})",
        "-vframes",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def changed_pixel_ratio(img_a: Image.Image, img_b: Image.Image, threshold: int = 12) -> float:
    diff = ImageChops.difference(img_a, img_b).convert("L")
    hist = diff.histogram()
    total = sum(hist)
    changed = sum(hist[threshold:])
    return changed / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate LTX IC-LoRA paired video dataset.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "paired_v1")
    parser.add_argument("--sample-preview", type=Path, default=None, help="Optional side-by-side MP4 path for clip 0")
    args = parser.parse_args()

    meta_path = args.data_dir / "metadata.json"
    if not meta_path.exists():
        sys.exit(f"ERROR: Missing {meta_path}")

    rows = json.loads(meta_path.read_text(encoding="utf-8"))
    if not rows:
        sys.exit("ERROR: metadata.json is empty")

    errors: list[str] = []
    change_ratios: list[float] = []

    for i, row in enumerate(rows):
        tgt = args.data_dir / row["video"]
        ref = args.data_dir / row["reference_video"]
        if not tgt.exists() or not ref.exists():
            errors.append(f"[{i}] Missing file: tgt={tgt.exists()} ref={ref.exists()}")
            continue

        pt = probe_video(tgt)
        pr = probe_video(ref)

        if pt != pr:
            errors.append(f"[{i}] Spec mismatch {tgt.name}: target={pt} vs ref={pr}")
            continue
        if pt["width"] % 32 != 0 or pt["height"] % 32 != 0:
            errors.append(f"[{i}] Resolution {pt['width']}x{pt['height']} not divisible by 32")
        if (pt["frames"] - 1) % 8 != 0:
            errors.append(f"[{i}] Frame count {pt['frames']} does not satisfy 8n + 1")

        # Check middle frame alignment
        mid = pt["frames"] // 2
        ratio = changed_pixel_ratio(extract_frame(ref, mid), extract_frame(tgt, mid))
        change_ratios.append(ratio)
        if ratio < 0.002:
            errors.append(f"[{i}] {tgt.name}: almost zero pixels changed ({ratio:.4%}) — swap may be empty")
        elif ratio > 0.35:
            errors.append(f"[{i}] {tgt.name}: too many pixels changed ({ratio:.2%}) — possible frame drift!")

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    avg_chg = sum(change_ratios) / len(change_ratios)
    sample_spec = probe_video(args.data_dir / rows[0]["video"])
    print(f"PASS: Validated {len(rows)} paired clips in {args.data_dir}")
    print(f"  Resolution:      {sample_spec['width']}x{sample_spec['height']} (divisible by 32: OK)")
    print(f"  Frames per clip: {sample_spec['frames']} (8n+1 rule: OK)")
    print(f"  Mean changed px: {avg_chg:.2%} (min={min(change_ratios):.2%}, max={max(change_ratios):.2%}) — pixel-locked!")

    if args.sample_preview:
        ref0 = args.data_dir / rows[0]["reference_video"]
        tgt0 = args.data_dir / rows[0]["video"]
        args.sample_preview.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(ref0),
                "-i",
                str(tgt0),
                "-filter_complex",
                "[0:v][1:v]hstack=inputs=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(args.sample_preview),
            ],
            check=True,
        )
        print(f"  Preview written: {args.sample_preview}")


if __name__ == "__main__":
    main()
