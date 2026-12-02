#!/usr/bin/env python3
"""
Hybrid privacy swap (runs locally on awsg4, 0 CU): keep ORIGINAL pixels everywhere except detected
PII boxes, which are replaced.

Detection (no manifest -- works on unseen recordings):
  tesseract word boxes on every frame (2x upscaled) -> per-line regexes for emails, phones, API keys /
  tokens / credentials, connection strings, IPs, card numbers, invoice/account ids, URLs with users,
  plus person names (consecutive Capitalized words where a word is a known first/last name).
  Boxes are dilated and unioned over neighbouring frames (+-TEMPORAL) to cover per-frame OCR misses.

Fill modes (--fill):
  render  draw a realistic fake (consistent per original string) on the box's background colour
  ltx     paste the LTX IC-LoRA output pixels for the box (requires --ltx); any box whose LTX pixels
          still OCR to the original string falls back to `render`
  auto    = render (default; `ltx` is experimental -- see composite())

  uv run python scripts/07_composite_anonymize.py --input in.mp4 --out out.mp4 [--ltx ltx_out.mp4]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz import fuzz

SANS = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
SANS_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
OCR_SCALE = 2
DILATE = 3
TEMPORAL = 2

# ----------------------------------------------------------------------------- detectors

PATTERNS: list[tuple[str, re.Pattern]] = [
    ("conn", re.compile(r"\b[a-z][a-z0-9+]{1,15}:\s?//\S+")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+\s?@\s?[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("url_user", re.compile(r"https?://\S*")),
    ("phone", re.compile(r"(?:\+\d{1,3}\s?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}")),
    ("card", re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b|\b\d{4}\s?\d{6}\s?\d{5}\b")),
    ("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("invoice", re.compile(r"\b(?:INV|ACCT|ACC|ORD|TKT|CUS|SUB)[-_ ]?\d{3,}\b", re.I)),
    ("key", re.compile(r"\b(?:sk|pk|rk|ghp|gho|ghs|xox[abp]|AKIA|ASIA|AIza|sk_live|rk_live|pk_live|sk_test|rk_test)"
                       r"[A-Za-z0-9_\-]{6,}")),
    ("token", re.compile(r"\b(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9_\-]{20,}\b")),
    ("handle", re.compile(r"(?<![\w.])@[A-Za-z0-9_.]{3,}")),
]
STOP_CAPS = {"Invoice", "Re", "From", "To", "Staging", "Client", "Rotated", "Try", "Signed", "Inbox", "Starred",
             "Sent", "Billing", "Clients", "Workspace", "Mail", "Direct", "Messages", "Sending", "Customer", "Total",
             "Revenue", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "AM", "PM"}


def _load_names() -> tuple[set[str], set[str]]:
    from faker.providers.person.en_US import Provider as P

    return set(P.first_names), set(P.last_names)


FIRST, LAST = _load_names()


@dataclass
class Word:
    text: str
    x0: int
    y0: int
    x1: int
    y1: int
    line: tuple


@dataclass
class Hit:
    kind: str
    text: str
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in frame pixels


def ocr_words(img: Image.Image) -> list[Word]:
    big = img.resize((img.width * OCR_SCALE, img.height * OCR_SCALE), Image.LANCZOS)
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        big.save(f.name)
        tsv = subprocess.run(["tesseract", f.name, "-", "--psm", "11", "tsv"], capture_output=True, text=True,
                             env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout
    words = []
    for row in tsv.splitlines()[1:]:
        c = row.split("\t")
        if len(c) < 12 or not c[11].strip() or float(c[10]) < 0:
            continue
        x, y, w, h = (int(v) // OCR_SCALE for v in c[6:10])
        words.append(Word(c[11], x, y, x + max(w, 1), y + max(h, 1), (c[2], c[3], c[4])))
    return words


def _lines(words: list[Word]) -> list[list[Word]]:
    """Group words into visual lines (psm 11 fragments lines, so cluster by vertical overlap)."""
    if not words:
        return []
    med_h = float(np.median([w.y1 - w.y0 for w in words]))
    rows: list[list[Word]] = []
    row_cy: list[float] = []
    for w in sorted(words, key=lambda w: ((w.y0 + w.y1) / 2, w.x0)):
        cy = (w.y0 + w.y1) / 2
        if (w.y1 - w.y0) > 1.6 * med_h:  # avatars/icons spanning two text rows: keep them on their own
            rows.append([w])
            row_cy.append(float("nan"))
            continue
        for k, r in enumerate(rows):
            if row_cy[k] == row_cy[k] and abs(cy - row_cy[k]) <= 0.45 * med_h:
                r.append(w)
                row_cy[k] = float(np.mean([(x.y0 + x.y1) / 2 for x in r]))
                break
        else:
            rows.append([w])
            row_cy.append(cy)
    out = []
    for r in rows:
        r.sort(key=lambda w: w.x0)
        seg = [r[0]]
        for w in r[1:]:  # split a row where there's a big horizontal gap (separate UI columns)
            if w.x0 - seg[-1].x1 > 40:
                out.append(seg)
                seg = []
            seg.append(w)
        out.append(seg)
    return out


def detect(words: list[Word]) -> list[Hit]:
    hits: list[Hit] = []
    for line in _lines(words):
        text, spans, pos = "", [], 0
        for w in line:
            if text:
                text += " "
                pos += 1
            spans.append((pos, pos + len(w.text), w))
            text += w.text
            pos += len(w.text)

        def words_in(a: int, b: int) -> list[Word]:
            return [w for s, e, w in spans if s < b and e > a]

        taken = [False] * len(text)
        for kind, pat in PATTERNS:
            for m in pat.finditer(text):
                if any(taken[m.start():m.end()]):
                    continue
                ws = words_in(m.start(), m.end())
                if not ws:
                    continue
                for i in range(m.start(), m.end()):
                    taken[i] = True
                hits.append(Hit(kind, m.group(0), _box(ws)))
        # Person names: runs of Capitalized words containing a known first or last name.
        i = 0
        toks = [(s, e, w) for s, e, w in spans]
        while i < len(toks):
            j = i
            run = []
            while j < len(toks):
                t = re.sub(r"[^A-Za-z'.-]", "", toks[j][2].text)
                if t[:1].isupper() and t not in STOP_CAPS and not any(taken[toks[j][0]:toks[j][1]]):
                    run.append(toks[j])
                    j += 1
                else:
                    break
            names = [re.sub(r"[^A-Za-z]", "", t[2].text) for t in run]
            if len(run) >= 2 and any(n in FIRST for n in names) and any(n in LAST or n in FIRST for n in names[1:]):
                hits.append(Hit("name", " ".join(t[2].text for t in run), _box([t[2] for t in run])))
            elif len(run) == 1 and names[0] in FIRST and names[0] not in STOP_CAPS:
                pass  # lone first names are too ambiguous ("Will", "Mark") -- skip
            i = max(j, i + 1)
    return hits


def _box(ws: list[Word]) -> tuple[int, int, int, int]:
    return min(w.x0 for w in ws), min(w.y0 for w in ws), max(w.x1 for w in ws), max(w.y1 for w in ws)


# ----------------------------------------------------------------------------- fakes + rendering


def fake_for(kind: str, original: str) -> str:
    rng = random.Random(int(hashlib.sha256(original.encode()).hexdigest()[:12], 16))
    from faker import Faker

    fk = Faker("en_US")
    fk.seed_instance(rng.randrange(1 << 30))
    if kind == "name":
        # Similar length to the original so the fake fits the same space at the same font size.
        n = min(len(original.split()), 3)
        cands = [" ".join([fk.first_name()] + [fk.last_name() for _ in range(max(n - 1, 1))]) for _ in range(40)]
        return min(cands, key=lambda c: (abs(len(c) - len(original)), c))
    if kind == "email":
        local, _, domain = original.replace(" ", "").partition("@")
        target = max(len(original) - len("@example.com"), 4)
        cands = [re.sub(r"[^a-z0-9._]", "", fk.user_name()) + str(rng.randrange(10, 99)) for _ in range(40)]
        return min(cands, key=lambda c: (abs(len(c) - target), c)) + "@example.com"
    if kind == "phone":
        return f"+1 (555) 01{rng.randrange(10)}-{rng.randrange(10000):04d}"
    if kind == "ip":
        return f"192.0.2.{rng.randrange(1, 255)}"
    if kind == "card":
        return "•••• •••• •••• " + f"{rng.randrange(10000):04d}"
    if kind == "handle":
        return "@" + fk.user_name()
    if kind == "conn":
        return re.sub(r"//[^@/\s]*@[^/\s:]+", "//user:REDACTED@db.example.local", original, count=1) \
            if "@" in original else "https://example.com/redacted"
    if kind == "url_user":
        return "https://example.com/" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6))
    # keys / tokens / invoice ids: keep prefix + shape, randomise the rest
    m = re.match(r"([A-Za-z]+[-_]+(?:[A-Za-z]+[-_])?|INV-|AKIA)", original)
    pre = m.group(1) if m else ""
    body = original[len(pre):]
    out = []
    for ch in body:
        if ch.isdigit():
            out.append(str(rng.randrange(10)))
        elif ch.isupper():
            out.append(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ"))
        elif ch.islower():
            out.append(rng.choice("abcdefghijkmnopqrstuvwxyz"))
        else:
            out.append(ch)
    return pre + "".join(out)


def _bg_fg(arr: np.ndarray, box: tuple[int, int, int, int]) -> tuple[tuple, tuple, bool]:
    x0, y0, x1, y1 = box
    h, w, _ = arr.shape
    ring = np.concatenate([
        arr[max(y0 - 2, 0):y0, x0:x1].reshape(-1, 3), arr[y1:min(y1 + 2, h), x0:x1].reshape(-1, 3),
        arr[y0:y1, max(x0 - 2, 0):x0].reshape(-1, 3), arr[y0:y1, x1:min(x1 + 2, w)].reshape(-1, 3),
    ])
    bg = np.median(ring, axis=0) if len(ring) else np.array([255, 255, 255])
    inner = arr[y0:y1, x0:x1].reshape(-1, 3).astype(int)
    d = np.abs(inner - bg).sum(1)
    fg = inner[d.argmax()] if len(inner) else np.array([0, 0, 0])
    bold = (d > 200).mean() > 0.18
    return tuple(int(v) for v in bg), tuple(int(v) for v in fg), bool(bold)


_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def render_fake(img: Image.Image, src: np.ndarray, clear_box, text_box, original: str, text: str, mono: bool) -> None:
    """Clear `clear_box` (dilated) and draw `text` sized to match how `original` filled `text_box`.

    Fitting the font on the ORIGINAL string (same glyphs -> same ascender/descender profile) against the
    OCR word box gives the true on-screen font size; the fake is then drawn at that size, left-aligned
    on the original's baseline, and shrunk only if it would overflow the cleared area.
    """
    cx0, cy0, cx1, cy1 = clear_box
    tx0, ty0, tx1, ty1 = text_box
    bg, fg, bold = _bg_fg(src, text_box)
    d = ImageDraw.Draw(img)
    d.rectangle([cx0, cy0, cx1, cy1], fill=bg)
    path = MONO if mono else (SANS_BOLD if bold else SANS)
    tw, th = max(tx1 - tx0, 1), max(ty1 - ty0, 1)
    size, top_off = 7, 0
    for s in range(7, 49):
        l, t, r, b = d.textbbox((0, 0), original, font=_font(path, s))
        if (b - t) > th + 1 or (r - l) > tw * 1.08 + 2:
            break
        size, top_off = s, t
    while size > 6:
        l, t, r, b = d.textbbox((0, 0), text, font=_font(path, size))
        if (r - l) <= (cx1 - tx0):
            break
        size -= 1
    font = _font(path, size)
    l, t, r, b = d.textbbox((0, 0), original, font=font)
    d.text((tx0 - l, ty0 - t), text, font=font, fill=fg)


# ----------------------------------------------------------------------------- video io


def read_frames(path: Path) -> list[Image.Image]:
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), f"{td}/%04d.png"], check=True)
        return [Image.open(p).convert("RGB") for p in sorted(Path(td).glob("*.png"))]


def write_frames(frames: list[Image.Image], path: Path, fps: int = 24) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(frames):
            f.save(f"{td}/{i:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{td}/%04d.png",
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(path)], check=True)


def _dilate(b, w, h):
    return max(b[0] - DILATE, 0), max(b[1] - DILATE, 0), min(b[2] + DILATE, w), min(b[3] + DILATE, h)


def _overlap_key(b) -> tuple:
    return tuple(v // 4 for v in b)


def _overlap(a, b) -> float:
    """Intersection over the smaller box's area."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) or 1
    return ix * iy / small


def _patch_text(img: Image.Image, box) -> str:
    x0, y0, x1, y1 = box
    crop = img.crop((x0, y0, x1, y1)).resize(((x1 - x0) * 3, (y1 - y0) * 3), Image.LANCZOS)
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        crop.save(f.name)
        return subprocess.run(["tesseract", f.name, "-", "--psm", "7"], capture_output=True, text=True,
                              env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def composite(inp: Path, out: Path, ltx: Path | None, fill: str, report: Path | None) -> dict:
    frames = read_frames(inp)
    lframes = read_frames(ltx) if ltx else None
    if lframes is not None:
        lframes = [f.resize(frames[0].size, Image.BICUBIC) for f in lframes[: len(frames)]]
    # auto = render: in held-out evals, LTX fills still leaked copied sidebar names that the single-crop
    # OCR check missed, while rendered fakes leaked nothing once detected. `ltx` stays opt-in/experimental.
    mode = "render" if fill == "auto" else fill
    w, h = frames[0].size

    per_frame: list[list[Hit]] = []
    frame_words: list[list[Word]] = []
    for i, f in enumerate(frames):
        frame_words.append(ocr_words(f))
        per_frame.append(detect(frame_words[-1]))
        if i % 20 == 0:
            print(f"  [detect] frame {i}/{len(frames)}: {len(per_frame[-1])} hits", flush=True)

    # Clip-level propagation: any string detected in ANY frame is searched (as an exact OCR token
    # sequence) in every frame, catching rows where the per-frame heuristics missed it.
    catalog: dict[str, tuple[str, str, list[str]]] = {}
    for hits in per_frame:
        for hh in hits:
            toks = [_norm(t) for t in hh.text.split() if _norm(t)]
            if toks and len("".join(toks)) >= 5:
                catalog.setdefault("".join(toks), (hh.kind, hh.text, toks))
    propagated = 0
    for i, words in enumerate(frame_words):
        have = {_overlap_key(x.box) for x in per_frame[i]}
        for line in _lines(words):
            norms = [_norm(w.text) for w in line]
            for kind, text, toks in catalog.values():
                n = len(toks)
                joined = "".join(toks)
                for s in range(len(norms) - n + 1):
                    window = "".join(norms[s:s + n])
                    # exact, or fuzzy for OCR confusions in the ORIGINAL (e.g. "Arnold" read as "Amold")
                    if window == joined or (len(joined) >= 8 and fuzz.ratio(window, joined) >= 85):
                        box = _box(line[s:s + n])
                        if _overlap_key(box) not in have and not any(
                                _overlap(box, x.box) > 0.5 for x in per_frame[i]):
                            per_frame[i].append(Hit(kind, text, box))
                            propagated += 1
    print(f"  [detect] clip-level propagation added {propagated} hits ({len(catalog)} unique strings)", flush=True)

    fakes: dict[str, str] = {}
    ltx_ok: dict[str, bool] = {}
    stats = {"frames": len(frames), "hits": 0, "ltx_fills": 0, "render_fills": 0, "ltx_rejected": 0, "by_kind": {}}
    out_frames = []
    for i, f in enumerate(frames):
        src = np.asarray(f)
        img = f.copy()
        own = per_frame[i]
        neigh = [hh for j in range(max(0, i - TEMPORAL), min(len(frames), i + TEMPORAL + 1)) if j != i
                 for hh in per_frame[j]]
        stats["hits"] += len(own)
        for hh in own:
            stats["by_kind"][hh.kind] = stats["by_kind"].get(hh.kind, 0) + 1
        own_boxes = [_dilate(x.box, w, h) for x in own]
        # Neighbour-frame boxes only cover OCR misses in this frame. Skip one if it overlaps a box detected
        # here, or if the same string was detected here NEARBY (a scrolled copy -> would double-draw). A
        # same string elsewhere on screen (e.g. header vs sidebar) must still be covered.
        def _scrolled_copy(x: Hit) -> bool:
            k = _norm(x.text)
            return any(_norm(o.text) == k and abs(o.box[0] - x.box[0]) < 40 and abs(o.box[1] - x.box[1]) < 80
                       for o in own)

        todo = [(x, True) for x in own] + [
            (x, False) for x in neigh
            if not _scrolled_copy(x) and not any(_overlap(_dilate(x.box, w, h), ob) > 0.2 for ob in own_boxes)]
        drawn: list[tuple] = []
        for hh, is_own in todo:
            box = _dilate(hh.box, w, h)
            if not is_own and any(_overlap(box, d) > 0.2 for d in drawn):
                continue
            drawn.append(box)
            key = _norm(hh.text)
            fake = fakes.setdefault(key, fake_for(hh.kind, hh.text))
            used_ltx = False
            if mode == "ltx" and lframes is not None and i < len(lframes):
                if key not in ltx_ok:  # judged once per PII string: does the LTX fill still show it?
                    ltx_ok[key] = bool(key) and key not in _norm(_patch_text(lframes[i], box))
                    if not ltx_ok[key]:
                        stats["ltx_rejected"] += 1
                if ltx_ok[key]:
                    img.paste(lframes[i].crop(box), box[:2])
                    used_ltx = True
                    stats["ltx_fills"] += 1
            if not used_ltx:
                render_fake(img, src, box, hh.box, hh.text, fake, mono=hh.kind in {"key", "token", "conn", "invoice"})
                stats["render_fills"] += 1
        out_frames.append(img)
    write_frames(out_frames, out)
    stats["unique_pii_strings"] = len(fakes)
    stats["mode"] = mode
    if report:
        report.write_text(json.dumps(stats, indent=2))
    print(f"Wrote {out}  {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="Original (PII) recording, 768x512")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ltx", type=Path, default=None, help="LTX IC-LoRA output for the same clip")
    ap.add_argument("--fill", choices=["auto", "render", "ltx"], default="auto")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    composite(args.input, args.out, args.ltx, args.fill, args.report)


if __name__ == "__main__":
    main()
