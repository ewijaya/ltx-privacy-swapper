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
    # local part may be split by OCR after a dot ("belinda. romero69@proton.me")
    ("email", re.compile(r"[A-Za-z0-9_%+-]+(?:\.\s?[A-Za-z0-9_%+-]+)*\.?\s?@\s?[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("url_user", re.compile(r"https?://\S*")),
    ("phone", re.compile(r"(?:\+\d{1,3}\s?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}")),
    # SSN / national id, incl. masked forms; OCR turns "-" into "." ("***.**.9809")
    ("ssn", re.compile(r"(?<![\w*])[*\dX]{3}[-.][*\dX]{2}[-.]\d{4}\b")),
    # Dates of birth / ISO dates (over-masks some timestamps; acceptable for a privacy tool)
    ("date", re.compile(r"\b(?:19|20)\d{2}[-/.]\d{2}[-/.]\d{2}\b")),
    # Cards incl. masked ones. OCR reads the "••••" groups as words like "sees"/"wees"/"eee".
    ("card", re.compile(r"\b\d{4}(?:\s+(?:\d{4}|[^\s\d]{3,5})){2}\s+\d{4}\b|\b\d{4}\s?\d{6}\s?\d{5}\b")),
    # Bank / account masks: "CHASE **** 3724"
    ("bank", re.compile(r"\b[A-Z]{3,}\s+(?:[^\sA-Za-z0-9]{2,}|[a-z]{3,5})\s+\d{4}\b")),
    ("money", re.compile(r"\$\s?\d{1,3}(?:,\d{3})+(?:\.\d{2})?\b|\$\s?\d+\.\d{2}\b")),
    ("ip", re.compile(r"\b(?:\d{1,3}\s?\.\s?){3}\d{1,3}\b")),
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


def _street_suffixes() -> list[str]:
    from faker.providers.address.en_US import Provider as A

    return sorted({s for s in A.street_suffixes}, key=len, reverse=True)


_SUFFIX = "|".join(re.escape(s) for s in _street_suffixes())
# "2287 Zachary Islands Suite 834, Andrewside"
PATTERNS.insert(0, ("address", re.compile(
    rf"\b\d{{1,5}}\s+(?:[A-Z][a-z]+\s+){{1,3}}(?:{_SUFFIX})\b(?:\.?\s+(?:Suite|Apt\.?)\s+\d+)?(?:,\s*[A-Z][a-z]+)?")))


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


OCR_SCALES = (2, 3)


def _ocr_at(img: Image.Image, scale: int, invert: bool = False) -> list[Word]:
    big = img.resize((img.width * scale, img.height * scale), Image.LANCZOS)
    if invert:  # tesseract reads dark-on-light far better than light-on-dark
        from PIL import ImageOps

        big = ImageOps.invert(big.convert("L"))
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        big.save(f.name)
        tsv = subprocess.run(["tesseract", f.name, "-", "--psm", "11", "tsv"], capture_output=True, text=True,
                             env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout
    words = []
    for row in tsv.splitlines()[1:]:
        c = row.split("\t")
        if len(c) < 12 or not c[11].strip() or float(c[10]) < 0:
            continue
        x, y, w, h = (int(v) // scale for v in c[6:10])
        words.append(Word(c[11], x, y, x + max(w, 1), y + max(h, 1), (c[2], c[3], c[4])))
    return words


def _split_kv(words: list[Word]) -> list[Word]:
    """Split OCR tokens like `SENTRY_OWNER=Belinda` / `ALLOWED_SSH_IP=155.242.52.203` after '=' into
    separate words with character-proportional boxes. Otherwise the value is invisible to the name
    detector, and replacing the value would also paint over the key."""
    out = []
    for wd in words:
        parts = [p for p in re.split(r"(?<==)", wd.text) if p]
        if len(parts) < 2:
            out.append(wd)
            continue
        n, x = len(wd.text), wd.x0
        for p in parts:
            x_end = x + round((wd.x1 - wd.x0) * len(p) / n)
            out.append(Word(p, x, wd.y0, max(x_end, x + 1), wd.y1, wd.line))
            x = x_end
    return out


def ocr_words(img: Image.Image) -> list[Word]:
    """Union of OCR at several upscales: single-pass tesseract misses whole strings on some frames
    (a different scale often reads them). Words overlapping an already-kept word are dropped."""
    out: list[Word] = []
    passes = [(s, False) for s in OCR_SCALES]
    if np.asarray(img.convert("L")).mean() < 110:  # dark theme: add inverted passes (first = preferred)
        passes = [(s, True) for s in OCR_SCALES] + passes
    for s, inv in passes:
        for wd in _split_kv(_ocr_at(img, s, inv)):
            b = (wd.x0, wd.y0, wd.x1, wd.y1)
            if not any(_overlap(b, (o.x0, o.y0, o.x1, o.y1)) > 0.5 for o in out):
                out.append(wd)
    return out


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
            # trim run edges that aren't name tokens ("Thanks Chad Rojas" -> "Chad Rojas")
            while run and names[0] not in FIRST and names[0] not in LAST and names[0] not in {"Mr", "Mrs", "Ms", "Dr"}:
                run, names = run[1:], names[1:]
            while run and names[-1] not in FIRST and names[-1] not in LAST:
                run, names = run[:-1], names[:-1]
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
    if kind == "email" and "@" not in original:
        # Fragment of a truncated email/handle ("lindsay.martin55" with the domain cut off): replace with a
        # same-length fragment, not a full address shrunk to fit.
        u = re.sub(r"[^a-z0-9._]", "", fk.user_name() + fk.user_name())
        return (u + str(rng.randrange(10, 99)))[: max(len(original), 3)]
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
    if kind == "bank":
        return f"{rng.choice(['ACME', 'UNITY', 'FIRSTB', 'NORTH'])} •••• {rng.randrange(10000):04d}"
    if kind == "ssn":
        return f"***-**-{rng.randrange(10000):04d}"
    if kind == "date":
        sep = next((c for c in original if c in "-/."), "-")
        return f"{rng.randrange(1950, 2005)}{sep}{rng.randrange(1, 13):02d}{sep}{rng.randrange(1, 29):02d}"
    if kind == "money":
        digits = sum(ch.isdigit() for ch in original)
        whole = rng.randrange(10 ** (max(digits, 2) - 1), 10 ** max(digits, 2))
        return f"${whole:,}"
    if kind == "address":
        cands = [fk.street_address() + (f", {fk.city()}" if "," in original else "") for _ in range(30)]
        return min(cands, key=lambda c: (abs(len(c) - len(original)), c))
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
    inner = arr[y0:y1, x0:x1].reshape(-1, 3).astype(int)
    if not len(inner):
        return (255, 255, 255), (0, 0, 0), False
    # Background = dominant colour INSIDE the text box (glyph pixels are a minority). Sampling a ring
    # outside picked up the page instead of e.g. a code chip's tinted background.
    q = (inner // 8) * 8
    vals, counts = np.unique(q, axis=0, return_counts=True)
    dom = vals[counts.argmax()]
    bg = inner[(np.abs(q - dom).sum(1) == 0)].mean(0)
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
    bg, fg, _ = _bg_fg(src, text_box)
    d = ImageDraw.Draw(img)
    tw, th = max(tx1 - tx0, 1), max(ty1 - ty0, 1)

    def _fit(path: str) -> int:
        size = 7
        for s in range(7, 49):
            l, t, r, b = d.textbbox((0, 0), original, font=_font(path, s))
            if (b - t) > th + 1 or (r - l) > tw * 1.08 + 2:
                break
            size = s
        return size

    def _ink(path: str, size: int) -> float:
        canvas = Image.new("L", (tw + 4, th + 4), 0)
        cd = ImageDraw.Draw(canvas)
        l, t, _, _ = cd.textbbox((0, 0), original, font=_font(path, size))
        cd.text((2 - l, 2 - t), original, font=_font(path, size), fill=255)
        return float((np.asarray(canvas) > 127).mean())

    # Regular vs bold: pick the weight whose rendering of the ORIGINAL string matches the source's ink
    # coverage (a contrast threshold misfires on dark themes, where every glyph looks "heavy").
    inner = src[ty0:ty1, tx0:tx1].reshape(-1, 3).astype(int)
    dist = np.abs(inner - np.array(bg)).sum(1) if len(inner) else np.zeros(1)
    src_ink = float((dist > 0.5 * max(dist.max(), 1)).mean())
    if mono:
        path = MONO
    else:
        cands = [(abs(_ink(p, _fit(p)) - src_ink), p) for p in (SANS, SANS_BOLD)]
        path = min(cands)[1]
    size = _fit(path)
    d.rectangle([cx0, cy0, cx1, cy1], fill=bg)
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
    # Name-derived aliases: an email/handle truncated by a narrow column ("lindsay.martinSS", no "@")
    # still exposes the name, so mask any word that starts with a detected full name.
    name_aliases = {"".join(t) for k, _, t in catalog.values() if k == "name" and len("".join(t)) >= 8}
    name_parts = [[t for t in toks if len(t) >= 3] for k, _, toks in catalog.values() if k == "name"]
    propagated = 0

    def _add(i: int, hit: Hit) -> None:
        nonlocal propagated
        if not any(_overlap(hit.box, x.box) > 0.5 for x in per_frame[i]):
            per_frame[i].append(hit)
            propagated += 1

    for i, words in enumerate(frame_words):
        have = {_overlap_key(x.box) for x in per_frame[i]}
        for wd in words:  # NB: not `w` -- that's the frame width used below
            nw = _norm(wd.text)
            wd_box = (wd.x0, wd.y0, wd.x1, wd.y1)
            # fuzzy prefix: "daisy.scow1" (OCR of a truncated "daisy.scott…") still matches "daisyscott"
            if any(len(nw) > len(a) - 1 and fuzz.ratio(nw[:len(a)], a) >= 80 for a in name_aliases):
                _add(i, Hit("email", wd.text, wd_box))
        # Names split across lines/cells ("Christie" / "Harrell", "christie." / "harrell45@…"): if two parts
        # of one detected name appear close together in this frame, mask both.
        for parts in name_parts:
            if len(parts) < 2:
                continue
            found = {p: [wd for wd in words if _norm(wd.text).startswith(p)] for p in parts}
            if sum(1 for v in found.values() if v) < 2:
                continue
            for a, b in zip(parts, parts[1:]):
                for wa in found[a]:
                    for wb in found[b]:
                        if abs(wa.y0 - wb.y0) <= 3 * max(wa.y1 - wa.y0, 1) and abs(wa.x0 - wb.x0) <= 200:
                            _add(i, Hit("name", wa.text, (wa.x0, wa.y0, wa.x1, wa.y1)))
                            _add(i, Hit("name", wb.text, (wb.x0, wb.y0, wb.x1, wb.y1)))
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

    # Static-region propagation: a box detected in any frame is applied to every other frame where that
    # screen region is (near) pixel-identical -- one good OCR read then covers frames where OCR missed it.
    arrs = [np.asarray(f, dtype=np.int16) for f in frames]
    seen: set = set()
    static_added = 0
    for j, hits in enumerate([list(x) for x in per_frame]):
        for hh in hits:
            sig = (_norm(hh.text), _overlap_key(hh.box))
            if sig in seen:
                continue
            seen.add(sig)
            x0, y0, x1, y1 = hh.box
            ref = arrs[j][y0:y1, x0:x1]
            if ref.size == 0:
                continue
            for i in range(len(frames)):
                if i == j or any(_overlap(hh.box, x.box) > 0.5 for x in per_frame[i]):
                    continue
                if np.abs(arrs[i][y0:y1, x0:x1] - ref).mean() < 3.0:
                    per_frame[i].append(Hit(hh.kind, hh.text, hh.box))
                    static_added += 1
    print(f"  [detect] static-region propagation added {static_added} hits", flush=True)

    fakes: dict[str, str] = {}
    ltx_ok: dict[str, bool] = {}
    stats = {"frames": len(frames), "hits": 0, "ltx_fills": 0, "render_fills": 0, "ltx_rejected": 0, "by_kind": {}}
    out_frames = []
    for i, f in enumerate(frames):
        src = np.asarray(f)
        img = f.copy()
        own = per_frame[i]
        # Neighbour-frame boxes, only where the content did NOT move: if that region's pixels differ from the
        # neighbour frame (scrolling), the string isn't there anymore and painting would create stray text.
        neigh = []
        for j in range(max(0, i - TEMPORAL), min(len(frames), i + TEMPORAL + 1)):
            if j == i:
                continue
            for hh in per_frame[j]:
                x0, y0, x1, y1 = hh.box
                a, b = arrs[i][y0:y1, x0:x1], arrs[j][y0:y1, x0:x1]
                if a.size and np.abs(a - b).mean() < 45.0:  # measured: typing <=43 (keep), scroll median 53 (drop)
                    neigh.append(hh)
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

        def _area(x: Hit) -> int:
            return (x.box[2] - x.box[0]) * (x.box[3] - x.box[1])

        # Largest boxes first: a hit mostly inside an already-cleared box (e.g. the email part of a
        # connection string) is skipped, so overlapping detections don't draw two fakes on top of each other.
        todo = [(x, True) for x in sorted(own, key=_area, reverse=True)] + [
            (x, False) for x in neigh
            if not _scrolled_copy(x) and not any(_overlap(_dilate(x.box, w, h), ob) > 0.2 for ob in own_boxes)]
        drawn: list[tuple] = []
        for hh, is_own in todo:
            box = _dilate(hh.box, w, h)
            if any(_overlap(box, d) > (0.6 if is_own else 0.2) for d in drawn):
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
                render_fake(img, src, box, hh.box, hh.text, fake, mono=hh.kind in {"key", "token", "conn", "invoice", "ssn"})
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
