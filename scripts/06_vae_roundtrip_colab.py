#!/usr/bin/env python3
"""
Diagnostic (awsg4 -> Colab L4): does LTX-2.5's video VAE preserve small UI text?

Uploads clean clips, runs 06_colab_vae_roundtrip_worker.py (encode->decode at ref_scale 1 and 2,
no transformer/LoRA), downloads the reconstructions and scores OCR legibility of non-PII words vs the
originals. Same safety model as 05: detached remote job, time-bounded CLI calls, watchdogs, and the
GPU session is always stopped.

  uv run python scripts/06_vae_roundtrip_colab.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("a05", ROOT / "scripts/05_anonymize_colab.py")
a05 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(a05)
a05.SESSION = SESSION = "ltx-vae-check"


def ocr_words(video: Path) -> set[str]:
    out = []
    with tempfile.TemporaryDirectory() as td:
        for n in (0, 20, 40, 60, 80):
            p = f"{td}/f{n}.png"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf",
                            f"select=eq(n\\,{n}),scale=768:512:flags=bicubic,scale=iw*2:ih*2:flags=lanczos",
                            "-frames:v", "1", p], check=True)
            out.append(subprocess.run(["tesseract", p, "-", "--psm", "11"], capture_output=True, text=True,
                                      env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout)
    return {w.lower() for w in re.findall(r"[A-Za-z]{4,}", " ".join(out))}


def run_remote(clips: list[Path], out_dir: Path, poll_sec: int, max_hours: float) -> None:
    def _stop(*_a):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)
    remote_log, remote_rc = "/content/vae_run.log", "/content/vae.rc"
    try:
        gpu = a05.provision(["L4"], 30)
        print(f"=== Provisioned {gpu} ===", flush=True)
        mk = 'import os\nfor d in ("/content/_upload_parts", "/content/vae_inputs"):\n    os.makedirs(d, exist_ok=True)\nprint("ok")\n'
        for _ in range(3):
            if a05.colab("exec", "-s", SESSION, "--timeout", "60", input_text=mk, timeout=150, check=False) == 0:
                break
            time.sleep(20)
        a05.upload(ROOT / "scripts/03_train_ic_lora_colab.py", "/content/03_train_ic_lora_colab.py")
        a05.upload(ROOT / "scripts/06_colab_vae_roundtrip_worker.py", "/content/06_colab_vae_roundtrip_worker.py")
        for c in clips:
            a05.upload(c, f"/content/vae_inputs/{c.name}")
        code = f"""
import os, subprocess, sys
from pathlib import Path
if not Path("{remote_log}").exists():
    cmd = f"{{sys.executable}} -u /content/06_colab_vae_roundtrip_worker.py > {remote_log} 2>&1; echo $? > {remote_rc}"
    subprocess.Popen(["bash", "-c", cmd], start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ))
print("started")
"""
        tok = a05.hf_token()
        env_flags = ["--env", f"HF_TOKEN={tok}"] if tok else []
        for _ in range(3):
            if a05.colab("exec", "-s", SESSION, "--timeout", "120", *env_flags, input_text=code, timeout=180, check=False) == 0:
                break
            time.sleep(20)
        time.sleep(30)

        def ls() -> str:
            try:
                return subprocess.run(["colab", "ls", "-s", SESSION, "/content"], capture_output=True, text=True,
                                      env=a05.colab_env(), timeout=120).stdout
            except subprocess.TimeoutExpired:
                return ""

        if "vae_run.log" not in ls():
            raise RuntimeError("VAE worker did not start")
        tmp = out_dir / ".vae_run.log.tmp"
        out_dir.mkdir(parents=True, exist_ok=True)
        start = last_growth = last_ok = time.time()
        size = 0
        while True:
            time.sleep(poll_sec)
            now = time.time()
            a05.colab("exec", "-s", SESSION, "--timeout", "60", input_text='print("keepalive")', timeout=150, check=False, quiet=True)
            if a05.colab("download", "-s", SESSION, remote_log, str(tmp), timeout=300, check=False, quiet=True) == 0:
                last_ok = now
                data = tmp.read_bytes()
                if len(data) > size:
                    for line in data[size:].decode(errors="replace").splitlines():
                        if not line.startswith("[mem]"):
                            print(line, flush=True)
                    size, last_growth = len(data), now
            if "vae.rc" in ls():
                a05.colab("download", "-s", SESSION, remote_rc, str(tmp), timeout=120, check=False, quiet=True)
                rc = tmp.read_text().strip()
                print(f"=== VAE worker finished with exit code {rc} ===", flush=True)
                if rc != "0":
                    raise RuntimeError(f"VAE worker failed (rc={rc})")
                break
            if now - last_growth > 30 * 60 or now - last_ok > 30 * 60 or now - start > max_hours * 3600:
                raise RuntimeError("WATCHDOG: stalled / unreachable / wall-clock cap")
    finally:
        for c in clips:
            for s in (1, 2):
                dst = out_dir / f"{c.stem}_vae_s{s}.mp4"
                if not dst.exists():
                    a05.colab("download", "-s", SESSION, f"/content/vae_outputs/{dst.name}", str(dst),
                              timeout=300, check=False, quiet=True)
        a05.colab("download", "-s", SESSION, remote_log, str(out_dir / "remote_vae_run.log"), timeout=300, check=False, quiet=True)
        print("\n=== Auto-Stop: releasing Colab GPU session ===", flush=True)
        a05.colab("stop", "-s", SESSION, check=False, timeout=180)
        a05.colab("sessions", check=False, timeout=120)
        a05.colab("usage", check=False, timeout=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/heldout_v1")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/vae_roundtrip")
    ap.add_argument("--poll-sec", type=int, default=90)
    ap.add_argument("--max-hours", type=float, default=1.5)
    ap.add_argument("--skip-colab", action="store_true")
    args = ap.parse_args()

    manifest = json.loads((args.data / "pii_manifest.json").read_text())
    clips = sorted((args.data / "videos").glob("*_clean.mp4"))
    if not args.skip_colab:
        run_remote(clips, args.out_dir, args.poll_sec, args.max_hours)

    report = {}
    for c in clips:
        cid = c.stem.replace("_clean", "")
        pii = {w.lower() for s in manifest.get(cid, []) for w in re.findall(r"[A-Za-z]{4,}", s)}
        orig = ocr_words(args.data / "references" / f"{cid}_pii.mp4") - pii
        row = {"non_pii_words": len(orig), "clean_source": round(len(orig & ocr_words(c)) / len(orig), 3)}
        for s in (1, 2):
            v = args.out_dir / f"{c.stem}_vae_s{s}.mp4"
            if v.exists():
                row[f"vae_roundtrip_scale{s}"] = round(len(orig & ocr_words(v)) / len(orig), 3)
        report[cid] = row
        print(cid, row, flush=True)
    (args.out_dir / "vae_legibility.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out_dir / 'vae_legibility.json'}")


if __name__ == "__main__":
    main()
