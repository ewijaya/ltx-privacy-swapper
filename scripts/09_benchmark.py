#!/usr/bin/env python3
"""
Benchmark all anonymization methods on the held-out set with ONE scorer (local, 0 CU).

Methods:
  composite   hybrid OCR-detect + render (07), generated here
  lora_v2     LTX-2.5 IC-LoRA v2 outputs (pre-generated on Colab by 05), looked up in --lora-dirs

Metrics per clip (scorer: 05.leak_check + 08.word_set; dark frames also OCR'd inverted):
  pii_visible   manifest PII strings OCR-readable in the ORIGINAL
  leaked        of those, still readable in the output (exact or OCR-typo-tolerant fuzzy match)
  non_pii_kept  fraction of non-PII words readable in the original that stay readable

  uv run python scripts/09_benchmark.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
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
e08 = _load("e08", "08_eval_composite.py")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/heldout_v2")
    ap.add_argument("--lora-dirs", nargs="+", type=Path,
                    default=[ROOT / "outputs/heldout_v3_lora_v2", ROOT / "outputs/heldout5_lora_v2"])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/benchmark")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data / "pii_manifest.json").read_text())

    rows = []
    for ref in sorted((args.data / "references").glob("*_pii.mp4")):
        cid = ref.stem.replace("_pii", "")
        pii = manifest.get(cid, [])
        pii_words = {w.lower() for s in pii for w in re.findall(r"[A-Za-z]{4,}", s)}
        orig_words = e08.word_set(ref) - pii_words
        outputs = {}
        comp = args.out_dir / f"{cid}_composite.mp4"
        c07.composite(ref, comp, None, "render", args.out_dir / f"{cid}_composite_stats.json")
        outputs["composite"] = comp
        for d in args.lora_dirs:
            if (d / f"{cid}_pii_anon.mp4").exists():
                outputs["lora_v2"] = d / f"{cid}_pii_anon.mp4"
        for method, out in outputs.items():
            leak = a05.leak_check(ref, out, pii)
            kept = e08.word_set(out)
            leaked = sorted(set(leak["leaked_exact"]) | set(leak["leaked_near"]))
            row = {
                "clip": cid, "method": method, "pii_tracked": len(pii),
                "pii_visible": leak["ocr_visible_in_original"], "leaked": leaked,
                "non_pii_words": len(orig_words),
                "non_pii_kept": round(len(orig_words & kept) / len(orig_words), 3) if orig_words else None,
                "output": str(out.relative_to(ROOT)),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    (args.out_dir / "results.json").write_text(json.dumps(rows, indent=2))
    md = ["| UI | Method | PII visible | Leaked | Non-PII words kept |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['clip'].split('_', 2)[-1]} | {r['method']} | {r['pii_visible']} | "
                  f"{len(r['leaked'])}{' (' + ', '.join(r['leaked'][:3]) + ')' if r['leaked'] else ''} | "
                  f"{r['non_pii_kept']:.0%} |")
    for m in sorted({r["method"] for r in rows}):
        sel = [r for r in rows if r["method"] == m]
        vis, lk = sum(r["pii_visible"] for r in sel), sum(len(r["leaked"]) for r in sel)
        kept = sum(r["non_pii_kept"] for r in sel) / len(sel)
        md.append(f"| **all ({len(sel)})** | **{m}** | **{vis}** | **{lk} ({lk / vis:.1%})** | **{kept:.0%}** |")
    (args.out_dir / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
