#!/usr/bin/env python3
"""
Evaluate hybrid compositing (07) on held-out clips (local, 0 CU).

For each clip: composite in `render` and `ltx` modes, build side-by-side MP4s (04), and score
  - PII leak rate (manifest strings OCR-visible in the original that are still OCR-visible in the output)
  - non-PII legibility (fraction of non-PII words OCR-readable in the original that remain readable)

  uv run python scripts/08_eval_composite.py --ltx-dir outputs/heldout_v2_fullres --out-dir outputs/composite_v1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


a05 = _load("a05", "05_anonymize_colab.py")
c07 = _load("c07", "07_composite_anonymize.py")


def word_set(video: Path) -> set[str]:
    """OCR'd words (>=4 letters) from 5 sampled frames; dark frames are also OCR'd inverted."""
    import os
    import tempfile

    from PIL import Image, ImageOps

    out = []
    with tempfile.TemporaryDirectory() as td:
        for n in (0, 20, 40, 60, 80):
            p = f"{td}/f{n}.png"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf",
                            f"select=eq(n\\,{n}),scale=iw*2:ih*2:flags=lanczos", "-frames:v", "1", p], check=True)
            imgs = [p]
            im = Image.open(p)
            if sum(im.convert("L").resize((64, 64)).getdata()) / 4096 < 110:
                ImageOps.invert(im.convert("L")).save(f"{td}/f{n}_inv.png")
                imgs.append(f"{td}/f{n}_inv.png")
            for q in imgs:
                out.append(subprocess.run(["tesseract", q, "-", "--psm", "11"], capture_output=True, text=True,
                                          env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout)
    return {w.lower() for w in re.findall(r"[A-Za-z]{4,}", " ".join(out))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/heldout_v1")
    ap.add_argument("--ltx-dir", type=Path, default=ROOT / "outputs/heldout_v2_fullres")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/composite_v1")
    ap.add_argument("--modes", default="render,ltx")
    args = ap.parse_args()

    manifest = json.loads((args.data / "pii_manifest.json").read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    for ref in sorted((args.data / "references").glob("*_pii.mp4")):
        cid = ref.stem.replace("_pii", "")
        pii = manifest.get(cid, [])
        pii_words = {w.lower() for s in pii for w in re.findall(r"[A-Za-z]{4,}", s)}
        orig_words = word_set(ref) - pii_words
        ltx = args.ltx_dir / f"{cid}_pii_anon.mp4"
        for mode in args.modes.split(","):
            if mode == "ltx" and not ltx.exists():
                continue
            out = args.out_dir / f"{cid}_composite_{mode}.mp4"
            print(f"=== {cid} [{mode}] ===", flush=True)
            stats = c07.composite(ref, out, ltx if mode == "ltx" else None, mode, None)
            sbs = args.out_dir / f"{cid}_composite_{mode}_side_by_side.mp4"
            subprocess.run([sys.executable, str(ROOT / "scripts/04_compare_outputs.py"),
                            "--before", str(ref), "--after", str(out), "--out", str(sbs)], check=True)
            leak = a05.leak_check(ref, out, pii)
            kept = word_set(out)
            report[f"{cid}/{mode}"] = {
                "leak": leak,
                "non_pii_words": len(orig_words),
                "non_pii_legible": round(len(orig_words & kept) / len(orig_words), 3) if orig_words else None,
                "lost_non_pii_words": sorted(orig_words - kept),
                "composite_stats": stats,
                "side_by_side": str(sbs),
            }
            print(json.dumps({k: v for k, v in report[f"{cid}/{mode}"].items() if k != "composite_stats"}), flush=True)
    rp = args.out_dir / "composite_report.json"
    rp.write_text(json.dumps(report, indent=2))
    print(f"Wrote {rp}")


if __name__ == "__main__":
    main()
