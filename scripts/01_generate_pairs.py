#!/usr/bin/env python3
"""
Generate pixel-perfect paired screen-recording MP4 datasets for LTX IC-LoRA training.

For every frame i in 0..num_frames-1:
  - Captures `pii` (reference_video) and `clean` (target video) at the EXACT same
    deterministic scroll offset, hover row, typing progress, and cursor coordinate.
  - Encodes both to exact LTX-compliant MP4s:
      * Width & Height divisible by 32 (default 768x512)
      * Frame count strictly 8n + 1 (default 81 frames = 3.375s @ 24fps)
  - Writes `metadata.json` and `metadata.csv` compatible with `ltx-trainer` IC-LoRA,
    plus `pii_manifest.json` for automated leak verification.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from faker import Faker
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = ROOT / "templates" / "scenes.html"
AVATAR_COLORS = ["#2563eb", "#7c3aed", "#059669", "#d97706", "#dc2626", "#0891b2"]

ANON_NAMES = [
    "Alex Rivera",
    "Jordan Taylor",
    "Morgan Lee",
    "Casey Kim",
    "Riley Chen",
    "Samira Patel",
    "Devon Brooks",
    "Avery Morales",
    "Quinn Parker",
    "Taylor Nguyen",
]


def fake_secret(rng: random.Random, kind: str) -> tuple[str, str]:
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    if kind == "openai":
        tok = "sk-proj-" + "".join(rng.choices(chars, k=28))
        return tok, "sk-anon-REDACTED_OPENAI_KEY"
    if kind == "aws":
        tok = "AKIA" + "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=16))
        return tok, "AKIA_REDACTED_KEY_00"
    if kind == "stripe":
        tok = "rk_live_" + "".join(rng.choices(chars, k=24))
        return tok, "rk_test_REDACTED_STRIPE"
    if kind == "db":
        user = rng.choice(["admin", "prod_svc", "postgres", "billing_rw"])
        pw = "".join(rng.choices(chars, k=14))
        host = f"db-{rng.randint(10,99)}.internal.net"
        return f"postgres://{user}:{pw}@{host}:5432/app", "postgres://user:REDACTED@db.example.local:5432/app"
    tok = "ghp_" + "".join(rng.choices(chars, k=26))
    return tok, "ghp_REDACTED_GITHUB_TOKEN"


def make_person(fake: Faker, rng: random.Random, idx: int) -> dict[str, str]:
    name_pii = fake.name()
    handle = name_pii.lower().replace(" ", ".").replace("'", "")
    domain = rng.choice(["gmail.com", "outlook.com", "acmecorp.io", "fastmail.com", "proton.me"])
    email_pii = f"{handle}{rng.randint(1, 99)}@{domain}"
    phone_pii = f"+1 ({rng.randint(201, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
    ip_pii = f"{rng.randint(11, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    card_pii = f"4242 •••• •••• {rng.randint(1000, 9999)}"

    name_clean = ANON_NAMES[idx % len(ANON_NAMES)]
    email_clean = f"user_{idx + 1:03d}@example.com"
    phone_clean = "+1 (555) 010-0000"
    ip_clean = "192.0.2.10"
    card_clean = "•••• •••• •••• 0000"

    return {
        "name_pii": name_pii,
        "name_clean": name_clean,
        "email_pii": email_pii,
        "email_clean": email_clean,
        "phone_pii": phone_pii,
        "phone_clean": phone_clean,
        "ip_pii": ip_pii,
        "ip_clean": ip_clean,
        "card_pii": card_pii,
        "card_clean": card_clean,
        "init_pii": "".join(p[0] for p in name_pii.split()[:2]).upper(),
        "init_clean": "".join(p[0] for p in name_clean.split()[:2]).upper(),
    }


def build_scene(scene_type: str, seed: int) -> tuple[dict[str, Any], str, list[str]]:
    rng = random.Random(seed)
    fake = Faker()
    Faker.seed(seed)

    theme = rng.choice(["light", "dark"]) if scene_type != "vscode" else "dark"
    motion = {
        "x0": rng.randint(190, 340),
        "y0": rng.randint(95, 190),
        "x1": rng.randint(410, 660),
        "y1": rng.randint(260, 410),
        "wobble_x": rng.randint(18, 45),
        "wobble_y": rng.randint(12, 32),
    }
    pii_strings: list[str] = []

    if scene_type == "gmail":
        owner = make_person(fake, rng, seed)
        pii_strings.extend([owner["email_pii"], owner["name_pii"]])
        rows = []
        for i in range(12):
            p = make_person(fake, rng, seed + i + 1)
            inv = f"INV-{rng.randint(10000, 99999)}"
            pii_strings.extend([p["name_pii"], p["email_pii"], p["phone_pii"]])
            rows.append({
                "sender_pii": p["name_pii"],
                "sender_clean": p["name_clean"],
                "subject_pii": f"Invoice {inv} for {p['name_pii']}",
                "subject_clean": "Invoice INV-00000 for Customer",
                "snippet_pii": f"Confirming receipt to {p['email_pii']} / {p['phone_pii']}",
                "snippet_clean": f"Confirming receipt to {p['email_clean']} / {p['phone_clean']}",
                "time": f"{rng.randint(1, 11)}:{rng.randint(10, 59)} AM",
            })
        p0 = make_person(fake, rng, seed + 50)
        pii_strings.extend([p0["name_pii"], p0["email_pii"], p0["phone_pii"]])
        scene = {
            "type": "gmail",
            "theme": theme,
            "max_scroll": rng.randint(110, 175),
            "motion": motion,
            "data": {
                "account_pii": owner["email_pii"],
                "account_clean": owner["email_clean"],
                "rows": rows,
                "preview": {
                    "subject_pii": f"Re: Contract renewal for {p0['name_pii']}",
                    "subject_clean": f"Re: Contract renewal for {p0['name_clean']}",
                    "from_pii": f"{p0['name_pii']} <{p0['email_pii']}>",
                    "from_clean": f"{p0['name_clean']} <{p0['email_clean']}>",
                    "phone_pii": p0["phone_pii"],
                    "phone_clean": p0["phone_clean"],
                    "body_pii": f"Hi, please update my billing email to {p0['email_pii']} or call {p0['phone_pii']} before Friday.",
                    "body_clean": f"Hi, please update my billing email to {p0['email_clean']} or call {p0['phone_clean']} before Friday.",
                },
            },
        }
        caption = (
            f"PRIVACY_SWAP: Anonymize all personal names, email addresses, invoice numbers, and phone numbers "
            f"in this {theme}-mode webmail inbox screen recording while keeping exact layout, scrolling, and cursor motion."
        )
        return scene, caption, pii_strings

    if scene_type == "slack":
        dms = []
        for i in range(4):
            p = make_person(fake, rng, seed + i)
            pii_strings.append(p["name_pii"])
            dms.append({"pii": p["name_pii"], "clean": p["name_clean"]})

        messages = []
        kinds = ["openai", "aws", "stripe", "db", "github"]
        for i in range(9):
            p = make_person(fake, rng, seed + i + 10)
            sec_pii, sec_clean = fake_secret(rng, kinds[i % len(kinds)])
            pii_strings.extend([p["name_pii"], sec_pii])
            messages.append({
                "user_pii": p["name_pii"],
                "user_clean": p["name_clean"],
                "init_pii": p["init_pii"],
                "init_clean": p["init_clean"],
                "color": AVATAR_COLORS[i % len(AVATAR_COLORS)],
                "time": f"10:{10 + i * 4:02d} AM",
                "prefix": rng.choice(["Rotated temp credential:", "Try testing with", "Staging secret is", "Client token:"]),
                "secret_pii": sec_pii,
                "secret_clean": sec_clean,
                "suffix": rng.choice(["— let me know if it works.", "before deploy.", "in prod-east."]),
            })
        tp = make_person(fake, rng, seed + 99)
        pii_strings.append(tp["email_pii"])
        scene = {
            "type": "slack",
            "theme": theme,
            "max_scroll": rng.randint(120, 190),
            "motion": motion,
            "typed_pii": f"Sending access invite to {tp['email_pii']}",
            "typed_clean": f"Sending access invite to {tp['email_clean']}",
            "data": {
                "workspace": rng.choice(["Northstar Ops", "Kestrel Labs", "Vertex Core"]),
                "channel": rng.choice(["deploy-ops", "backend-team", "customer-escalations"]),
                "dms": dms,
                "messages": messages,
            },
        }
        caption = (
            f"PRIVACY_SWAP: Anonymize all user names, direct message handles, API keys, database URLs, and emails "
            f"in this {theme}-mode team chat screen recording while preserving exact layout, scrolling, typing, and cursor motion."
        )
        return scene, caption, pii_strings

    if scene_type == "dashboard":
        owner = make_person(fake, rng, seed)
        mrr_pii = f"${rng.randint(48, 380)},{rng.randint(100, 999)}"
        bank_pii = f"CHASE •••• {rng.randint(1000, 9999)}"
        pii_strings.extend([owner["name_pii"], mrr_pii, bank_pii])

        customers = []
        for i in range(14):
            p = make_person(fake, rng, seed + i + 5)
            pii_strings.extend([p["name_pii"], p["email_pii"], p["card_pii"], p["ip_pii"]])
            customers.append({
                "name_pii": p["name_pii"],
                "name_clean": p["name_clean"],
                "email_pii": p["email_pii"],
                "email_clean": p["email_clean"],
                "card_pii": p["card_pii"],
                "card_clean": p["card_clean"],
                "ip_pii": p["ip_pii"],
                "ip_clean": p["ip_clean"],
                "status": rng.choice(["Active", "Paid", "Trial"]),
            })
        scene = {
            "type": "dashboard",
            "theme": theme,
            "max_scroll": rng.randint(125, 190),
            "motion": motion,
            "data": {
                "kpis": {
                    "mrr_pii": mrr_pii,
                    "mrr_clean": "$***,***",
                    "owner_pii": owner["name_pii"],
                    "owner_clean": owner["name_clean"],
                    "bank_pii": bank_pii,
                    "bank_clean": "BANK •••• 0000",
                },
                "customers": customers,
            },
        }
        caption = (
            f"PRIVACY_SWAP: Anonymize customer names, emails, credit card numbers, IP addresses, revenue, and bank details "
            f"in this {theme}-mode SaaS billing dashboard screen recording while keeping exact layout, scrolling, and cursor motion."
        )
        return scene, caption, pii_strings

    if scene_type == "vscode":
        owner = make_person(fake, rng, seed)
        s_openai = fake_secret(rng, "openai")
        s_aws = fake_secret(rng, "aws")
        s_stripe = fake_secret(rng, "stripe")
        s_db = fake_secret(rng, "db")
        s_gh = fake_secret(rng, "github")
        pii_strings.extend([s_openai[0], s_aws[0], s_stripe[0], s_db[0], s_gh[0], owner["email_pii"], owner["ip_pii"],
                            # also swapped on screen (ADMIN_PHONE / SENTRY_OWNER); previously missing from the manifest
                            owner["phone_pii"], owner["name_pii"]])
        lines = [
            {"kind": "comment", "text": "# Production runtime secrets (DO NOT COMMIT)"},
            {"kind": "kv", "key": "OPENAI_API_KEY", "val_pii": s_openai[0], "val_clean": s_openai[1]},
            {"kind": "kv", "key": "AWS_ACCESS_KEY_ID", "val_pii": s_aws[0], "val_clean": s_aws[1]},
            {"kind": "kv", "key": "STRIPE_SECRET_KEY", "val_pii": s_stripe[0], "val_clean": s_stripe[1]},
            {"kind": "kv", "key": "DATABASE_URL", "val_pii": s_db[0], "val_clean": s_db[1]},
            {"kind": "kv", "key": "GITHUB_TOKEN", "val_pii": s_gh[0], "val_clean": s_gh[1]},
            {"kind": "kv", "key": "ADMIN_EMAIL", "val_pii": owner["email_pii"], "val_clean": owner["email_clean"]},
            {"kind": "kv", "key": "ADMIN_PHONE", "val_pii": owner["phone_pii"], "val_clean": owner["phone_clean"]},
            {"kind": "kv", "key": "ALLOWED_SSH_IP", "val_pii": owner["ip_pii"], "val_clean": owner["ip_clean"]},
            {"kind": "blank"},
            {"kind": "comment", "text": "# Webhook & telemetry endpoints"},
            {"kind": "kv", "key": "SENTRY_OWNER", "val_pii": owner["name_pii"], "val_clean": owner["name_clean"]},
            {"kind": "kv", "key": "BACKUP_KEY", "val_pii": fake_secret(rng, "openai")[0], "val_clean": "sk-anon-REDACTED_BACKUP_KEY"},
        ]
        pii_strings.append(lines[-1]["val_pii"])
        scene = {
            "type": "vscode",
            "theme": "dark",
            "max_scroll": rng.randint(60, 110),
            "motion": motion,
            "typed_pii": f"ssh ubuntu@{owner['ip_pii']} -i ~/.ssh/prod.pem",
            "typed_clean": f"ssh ubuntu@{owner['ip_clean']} -i ~/.ssh/prod.pem",
            "data": {
                "lines": lines,
                "terminal": {
                    "tok_pii": s_openai[0][:22],
                    "tok_clean": "sk-anon-REDACTED_TOK",
                    "email_pii": owner["email_pii"],
                    "email_clean": owner["email_clean"],
                    "ip_pii": owner["ip_pii"],
                    "ip_clean": owner["ip_clean"],
                },
            },
        }
        caption = (
            "PRIVACY_SWAP: Anonymize all API keys, access tokens, database credentials, emails, phone numbers, and IP addresses "
            "in this dark-mode VS Code editor and terminal screen recording while preserving syntax highlighting, scrolling, and cursor motion."
        )
        return scene, caption, pii_strings

    # support ticket portal
    cust = make_person(fake, rng, seed)
    agent = make_person(fake, rng, seed + 7)
    dob_pii = f"{rng.randint(1968, 2001)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} / ***-**-{rng.randint(1000, 9999)}"
    addr_pii = fake.street_address() + ", " + fake.city()
    pii_strings.extend([cust["name_pii"], cust["email_pii"], cust["phone_pii"], dob_pii, addr_pii, agent["name_pii"]])
    notes = [
        {
            "author_pii": cust["name_pii"],
            "author_clean": cust["name_clean"],
            "time": "09:12 AM",
            "internal": False,
            "body_pii": f"Hello, I need to verify my address at {addr_pii} and update my email to {cust['email_pii']}.",
            "body_clean": f"Hello, I need to verify my address at 100 Example St, Anytown and update my email to {cust['email_clean']}.",
        },
        {
            "author_pii": f"{agent['name_pii']} (Internal Note)",
            "author_clean": f"{agent['name_clean']} (Internal Note)",
            "time": "09:18 AM",
            "internal": True,
            "body_pii": f"Confirmed identity via phone {cust['phone_pii']} and ID {dob_pii}. Last login IP was {cust['ip_pii']}.",
            "body_clean": f"Confirmed identity via phone {cust['phone_clean']} and ID 1990-01-01 / ***-**-0000. Last login IP was {cust['ip_clean']}.",
        },
        {
            "author_pii": agent["name_pii"],
            "author_clean": agent["name_clean"],
            "time": "09:24 AM",
            "internal": False,
            "body_pii": f"Thanks {cust['name_pii']}, your card {cust['card_pii']} and profile details have been updated.",
            "body_clean": f"Thanks {cust['name_clean']}, your card {cust['card_clean']} and profile details have been updated.",
        },
        {
            "author_pii": cust["name_pii"],
            "author_clean": cust["name_clean"],
            "time": "09:31 AM",
            "internal": False,
            "body_pii": f"Appreciate it! Please send confirmation to {cust['email_pii']}.",
            "body_clean": f"Appreciate it! Please send confirmation to {cust['email_clean']}.",
        },
    ]
    scene = {
        "type": "support",
        "theme": theme,
        "max_scroll": rng.randint(80, 140),
        "motion": motion,
        "data": {
            "ticket_id": str(rng.randint(40000, 99999)),
            "profile": {
                "name_pii": cust["name_pii"],
                "name_clean": cust["name_clean"],
                "email_pii": cust["email_pii"],
                "email_clean": cust["email_clean"],
                "phone_pii": cust["phone_pii"],
                "phone_clean": cust["phone_clean"],
                "id_pii": dob_pii,
                "id_clean": "1990-01-01 / ***-**-0000",
                "addr_pii": addr_pii,
                "addr_clean": "100 Example St, Anytown",
            },
            "notes": notes,
        },
    }
    caption = (
        f"PRIVACY_SWAP: Anonymize customer name, email, phone number, date of birth, ID, street address, and payment details "
        f"in this {theme}-mode support portal screen recording while keeping exact layout, scrolling, and cursor motion."
    )
    return scene, caption, pii_strings


def encode_mp4(frames_dir: Path, out_mp4: Path, fps: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%04d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paired screen-recording MP4s for LTX IC-LoRA.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "paired_v1")
    parser.add_argument("--num-clips", type=int, default=40, help="Number of paired clips to generate")
    parser.add_argument("--frames", type=int, default=81, help="Frame count (must satisfy 8n + 1, e.g. 49 or 81)")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=768, help="Must be divisible by 32")
    parser.add_argument("--height", type=int, default=512, help="Must be divisible by 32")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.width % 32 != 0 or args.height % 32 != 0:
        raise ValueError(f"Width ({args.width}) and height ({args.height}) must be divisible by 32.")
    if (args.frames - 1) % 8 != 0:
        raise ValueError(f"Frame count ({args.frames}) must satisfy 8n + 1 (e.g., 49, 81, 121).")

    ref_dir = args.out_dir / "references"
    tgt_dir = args.out_dir / "videos"
    ref_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)

    scene_types = ["gmail", "slack", "dashboard", "vscode", "support"]
    metadata_rows: list[dict[str, str]] = []
    manifest: dict[str, list[str]] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": args.width, "height": args.height}, device_scale_factor=1)
        page = context.new_page()
        page.goto(TEMPLATE_PATH.as_uri())

        for idx in range(args.num_clips):
            stype = scene_types[idx % len(scene_types)]
            clip_id = f"clip_{idx:03d}_{stype}"
            scene, caption, pii_strings = build_scene(stype, args.seed + idx * 101)
            page.evaluate("window.__loadScene", scene)

            with tempfile.TemporaryDirectory(prefix=f"ltx_{clip_id}_") as tmp:
                tmp_path = Path(tmp)
                pii_frames = tmp_path / "pii"
                clean_frames = tmp_path / "clean"
                pii_frames.mkdir()
                clean_frames.mkdir()

                for f in range(args.frames):
                    page.evaluate("([i, n, m]) => window.__setFrame(i, n, m)", [f, args.frames, "pii"])
                    page.screenshot(path=str(pii_frames / f"frame_{f:04d}.png"))

                    page.evaluate("([i, n, m]) => window.__setFrame(i, n, m)", [f, args.frames, "clean"])
                    page.screenshot(path=str(clean_frames / f"frame_{f:04d}.png"))

                ref_mp4 = ref_dir / f"{clip_id}_pii.mp4"
                tgt_mp4 = tgt_dir / f"{clip_id}_clean.mp4"
                encode_mp4(pii_frames, ref_mp4, args.fps)
                encode_mp4(clean_frames, tgt_mp4, args.fps)

            metadata_rows.append({
                "caption": caption,
                "video": f"videos/{tgt_mp4.name}",
                "reference_video": f"references/{ref_mp4.name}",
            })
            manifest[clip_id] = sorted(set(pii_strings))
            print(f"[{idx + 1}/{args.num_clips}] Generated {clip_id} ({args.width}x{args.height}, {args.frames}f)")

        browser.close()

    with (args.out_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata_rows, fh, indent=2)

    with (args.out_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["caption", "video", "reference_video"])
        writer.writeheader()
        writer.writerows(metadata_rows)

    with (args.out_dir / "pii_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\nDone! Wrote {len(metadata_rows)} pairs to {args.out_dir}")


if __name__ == "__main__":
    main()
