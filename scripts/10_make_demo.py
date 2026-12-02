#!/usr/bin/env python3
"""
Build portfolio demo assets from benchmark outputs (local, 0 CU):

  docs/demo.mp4               3-panel (Original | LTX IC-LoRA v2 | Hybrid composite), all held-out UIs
  docs/demo.gif               compact 2-panel (Original | Hybrid) loop for the README
  docs/vae_legibility.png     the key diagnostic: text legibility vs. reference resolution
  docs/frames/<ui>.png        3-panel still per UI (mid-clip)

  uv run python scripts/10_make_demo.py
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
LORA_DIRS = [ROOT / "outputs/heldout_v3_lora_v2", ROOT / "outputs/heldout5_lora_v2"]
BENCH = ROOT / "outputs/benchmark"
DATA = ROOT / "data/heldout_v2"
PANEL_LABELS = [("ORIGINAL (contains PII)", "#f87171"), ("LTX-2.5 IC-LoRA v2 (generative)", "#fbbf24"),
                ("HYBRID - OCR detect + render fakes", "#4ade80")]
UI_TITLES = {"gmail": "Webmail", "slack": "Team chat", "dashboard": "Billing dashboard",
             "vscode": "Code editor + terminal", "support": "Support ticket"}


def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def lora_out(cid: str) -> Path:
    for d in LORA_DIRS:
        if (d / f"{cid}_pii_anon.mp4").exists():
            return d / f"{cid}_pii_anon.mp4"
    raise FileNotFoundError(cid)


def panel_filter(n: int, title: str, labels: list[tuple[str, str]]) -> str:
    parts = []
    for i, (lab, col) in enumerate(labels):
        parts.append(f"[{i}:v]scale=768:512,pad=iw+8:ih+34:4:30:color=#0b0b0f,"
                     f"drawtext=fontfile={FONT}:text='{lab}':fontcolor={col}:fontsize=17:x=10:y=7[p{i}]")
    stack = "".join(f"[p{i}]" for i in range(n)) + f"hstack=inputs={n}[s]"
    head = (f"[s]pad=iw:ih+40:0:40:color=#0b0b0f,"
            f"drawtext=fontfile={FONT}:text='{title}':fontcolor=white:fontsize=22:x=14:y=9[v]")
    return ";".join(parts + [stack, head])


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    (DOCS / "frames").mkdir(exist_ok=True)
    refs = sorted((DATA / "references").glob("*_pii.mp4"))
    with tempfile.TemporaryDirectory() as td:
        segs, gif_segs = [], []
        for ref in refs:
            cid = ref.stem.replace("_pii", "")
            ui = cid.split("_", 2)[-1]
            comp = BENCH / f"{cid}_composite.mp4"
            lora = lora_out(cid)
            title = f"{UI_TITLES.get(ui, ui)}  -  held-out clip (unseen PII)"
            seg = Path(td) / f"{cid}.mp4"
            ff("-i", str(ref), "-i", str(lora), "-i", str(comp), "-filter_complex",
               panel_filter(3, title, PANEL_LABELS), "-map", "[v]", "-r", "24",
               "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(seg))
            segs.append(seg)
            ff("-i", str(seg), "-vf", "select=eq(n\\,40)", "-frames:v", "1", str(DOCS / "frames" / f"{ui}.png"))
            g = Path(td) / f"{cid}_gif.mp4"
            ff("-i", str(ref), "-i", str(comp), "-filter_complex",
               panel_filter(2, UI_TITLES.get(ui, ui), [PANEL_LABELS[0], PANEL_LABELS[2]]), "-map", "[v]",
               "-r", "10", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(g))
            gif_segs.append(g)
            print(f"built {ui}", flush=True)

        lst = Path(td) / "list.txt"
        lst.write_text("".join(f"file '{s}'\n" for s in segs))
        ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(DOCS / "demo.mp4"))
        glst = Path(td) / "glist.txt"
        glst.write_text("".join(f"file '{s}'\n" for s in gif_segs[:3]))
        gmp4 = Path(td) / "g.mp4"
        ff("-f", "concat", "-safe", "0", "-i", str(glst), "-c", "copy", str(gmp4))
        ff("-i", str(gmp4), "-vf", "scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
           "[b][p]paletteuse=dither=bayer:bayer_scale=4", str(DOCS / "demo.gif"))

    # Diagnostic chart: legibility of non-PII words after a VAE encode->decode round trip.
    vae = json.loads((ROOT / "outputs/vae_roundtrip/vae_legibility.json").read_text())
    bars = []
    for cid, r in vae.items():
        ui = cid.split("_", 2)[-1]
        bars += [(f"{ui}\nsource", r["clean_source"], "#94a3b8"),
                 (f"{ui}\nVAE full-res", r["vae_roundtrip_scale1"], "#4ade80"),
                 (f"{ui}\nVAE half-res", r["vae_roundtrip_scale2"], "#f87171")]
    W, H, pad, bw = 900, 460, 70, 90
    img = Image.new("RGB", (W, H), "#0b0b0f")
    d = ImageDraw.Draw(img)
    f_t, f_s = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 13)
    d.text((pad, 16), "Why the first LoRA garbled all text: readable non-PII words after VAE round trip",
           font=f_t, fill="white")
    base, top = H - 80, 70
    for k, (lab, v, col) in enumerate(bars):
        x = pad + k * (bw + 30) + (40 if k >= 3 else 0)
        y = base - (base - top) * v
        d.rectangle([x, y, x + bw, base], fill=col)
        d.text((x + bw / 2, y - 18), f"{v:.0%}", font=f_s, fill="white", anchor="mm")
        for li, t in enumerate(lab.split("\n")):
            d.text((x + bw / 2, base + 14 + li * 16), t, font=f_s, fill="#cbd5e1", anchor="mm")
    d.line([pad - 10, base, W - 20, base], fill="#475569")
    img.save(DOCS / "vae_legibility.png")
    print("wrote", *sorted(p.name for p in DOCS.iterdir()))


if __name__ == "__main__":
    main()
