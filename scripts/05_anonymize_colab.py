#!/usr/bin/env python3
"""
End-to-end anonymization + leak verification (runs on awsg4; GPU work on Colab).

  1. Normalizes each input screen recording to the IC-LoRA geometry (768x512, 81 frames, 24 fps).
  2. Provisions a Colab GPU (L4 by default), uploads clips + LoRA + worker, runs
     05_colab_infer_worker.py (LTX-2.5 dev + IC-LoRA), downloads <name>_anon.mp4.
     The GPU session is ALWAYS stopped (finally + SIGINT/SIGTERM), then `colab sessions` / `colab usage`.
  3. Builds side-by-side before/after MP4s via 04_compare_outputs.py.
  4. OCR leak check (tesseract): every tracked PII string from pii_manifest.json is searched in
     OCR text of sampled frames of BOTH the original (baseline: what OCR can see at all) and the
     anonymized output (leaks). Writes a JSON report.

Example (held-out clips):
  uv run python scripts/05_anonymize_colab.py \
      data/heldout_v1/references/clip_000_gmail_pii.mp4 data/heldout_v1/references/clip_001_slack_pii.mp4 \
      --metadata data/heldout_v1/metadata.json --manifest data/heldout_v1/pii_manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSION = "ltx-pii-infer"
DEFAULT_PROMPT = (
    "PRIVACY_SWAP: Anonymize all personal names, email addresses, phone numbers, API keys, access tokens, "
    "credit card numbers, IP addresses, and account identifiers in this screen recording while keeping "
    "exact layout, scrolling, typing, and cursor motion."
)
W, H, FRAMES, FPS = 768, 512, 81, 24


def colab_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.local/bin'}:{env.get('PATH', '')}"
    return env


def colab(
    *args: str,
    check: bool = True,
    input_text: str | None = None,
    extra_env: dict | None = None,
    timeout: int = 600,
    quiet: bool = False,
) -> int:
    """Run a time-bounded colab CLI call (a dropped websocket must never hang us)."""
    cmd = ["colab", *args]
    if not quiet:
        print("+", " ".join(a if "HF_TOKEN=" not in a else "HF_TOKEN=***" for a in cmd), flush=True)
    env = colab_env()
    if extra_env:
        env.update(extra_env)
    try:
        out = subprocess.DEVNULL if quiet else None
        rc = subprocess.run(cmd, input=input_text, text=True, env=env, timeout=timeout, stdout=out, stderr=out).returncode
    except subprocess.TimeoutExpired:
        print(f"[colab] {args[0]} timed out after {timeout}s", flush=True)
        rc = 124
    if check and rc != 0:
        raise RuntimeError(f"colab {args[0]} failed (rc={rc})")
    return rc


def hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "")
    secrets = Path.home() / ".secrets"
    if not tok and secrets.exists():
        for line in secrets.read_text().splitlines():
            m = re.match(r"\s*(?:export\s+)?HF_TOKEN=['\"]?([^'\"\s]+)", line)
            if m:
                tok = m.group(1)
    return tok


# ----------------------------------------------------------------------------- video prep


def normalize_clip(src: Path, dst: Path) -> None:
    """Letterbox/scale to 768x512, resample to 24 fps, keep first 81 frames (pad by cloning last frame)."""
    vf = (
        f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,fps={FPS},"
        f"tpad=stop_mode=clone:stop={FRAMES}"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, "-frames:v", str(FRAMES),
         "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(dst)],
        check=True,
    )


# ----------------------------------------------------------------------------- leak check


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def ocr_text(video: Path, num_frames: int = 9) -> str:
    """OCR evenly spaced frames (2x upscaled) and return normalized concatenated text."""
    texts = []
    with tempfile.TemporaryDirectory() as td:
        for i in range(num_frames):
            n = round(i * (FRAMES - 1) / max(num_frames - 1, 1))
            png = Path(td) / f"f{n}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf",
                 f"select=eq(n\\,{n}),scale=iw*2:ih*2:flags=lanczos", "-frames:v", "1", str(png)],
                check=True,
            )
            if png.exists():
                imgs = [png]
                # Dark themes: tesseract misses light-on-dark text; also OCR an inverted grayscale copy.
                from PIL import Image, ImageOps

                im = Image.open(png)
                if sum(im.convert("L").resize((64, 64)).getdata()) / 4096 < 110:
                    inv = Path(td) / f"f{n}_inv.png"
                    ImageOps.invert(im.convert("L")).save(inv)
                    imgs.append(inv)
                for p in imgs:
                    # OMP_THREAD_LIMIT=1: tesseract's OpenMP threading is ~20x slower on this 4-vCPU host.
                    out = subprocess.run(["tesseract", str(p), "-", "--psm", "11"], capture_output=True, text=True,
                                         env={**os.environ, "OMP_THREAD_LIMIT": "1"})
                    texts.append(out.stdout)
    return _norm(" ".join(texts))


def match_kind(pii: str, text: str) -> str | None:
    p = _norm(pii)
    if len(p) < 4:
        return None
    if p in text:
        return "exact"
    if len(p) >= 8:
        # Edit-distance alignment tolerates OCR confusions (e.g. "Arnold" read as "Amold" scores ~85;
        # unrelated text scores <55). A longest-common-substring test missed these.
        from rapidfuzz import fuzz

        if fuzz.partial_ratio(p, text) >= 80:
            return "near"
    return None


def leak_check(before: Path, after: Path, pii: list[str]) -> dict:
    tb, ta = ocr_text(before), ocr_text(after)
    visible = [s for s in pii if match_kind(s, tb)]
    leaks = {s: match_kind(s, ta) for s in pii}
    leaks = {s: k for s, k in leaks.items() if k}
    exact = [s for s, k in leaks.items() if k == "exact"]
    return {
        "tracked_pii": len(pii),
        "ocr_visible_in_original": len(visible),
        "leaked_exact": exact,
        "leaked_near": [s for s, k in leaks.items() if k == "near"],
        "leak_rate_vs_visible": round(len(set(exact) & set(visible)) / len(visible), 4) if visible else None,
    }


# ----------------------------------------------------------------------------- colab run


def provision(gpus: list[str], rounds: int) -> str:
    for r in range(1, rounds + 1):
        for g in gpus:
            print(f"[Round {r}/{rounds}] Trying GPU {g}...", flush=True)
            env = {"COLAB_CLI_RETRIES": "1", "COLAB_CLI_RETRY_BACKOFF": "5"}
            if colab("new", "-s", SESSION, "--gpu", g, check=False, extra_env=env) == 0:
                return g
        if r < rounds:
            time.sleep(30)
    raise RuntimeError(f"No GPU from {gpus} available after {rounds} rounds")


def upload(local: Path, remote: str, chunk_mb: int = 40) -> None:
    """Upload with retries; files > ~48 MB go in chunks (the VM's Jupyter contents API returned
    HTTP 500 for a 157 MB file), reassembled on the VM and SHA-256 verified."""
    import hashlib

    def _put(src: Path, dst: str) -> None:
        for attempt in range(3):
            if colab("upload", "-s", SESSION, str(src), dst, timeout=900, check=False) == 0:
                return
            time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"upload failed after 3 attempts: {src} -> {dst}")

    size = local.stat().st_size
    if size <= 48 * 1024 * 1024:
        _put(local, remote)
        return
    digest = hashlib.sha256(local.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        parts = []
        with local.open("rb") as f:
            i = 0
            while chunk := f.read(chunk_mb * 1024 * 1024):
                p = Path(td) / f"{local.name}.part{i:03d}"
                p.write_bytes(chunk)
                parts.append(p)
                i += 1
        remote_parts = []
        for p in parts:
            rp = f"/content/_upload_parts/{p.name}"
            _put(p, rp)
            remote_parts.append(rp)
    # Idempotent: safe to re-run if a previous attempt executed but its output was lost.
    code = f"""
import hashlib, os
from pathlib import Path
parts = {remote_parts!r}
dst = Path({remote!r}); dst.parent.mkdir(parents=True, exist_ok=True)
want = {digest!r}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if not (dst.exists() and sha(dst) == want):
    with dst.open("wb") as out:
        for p in parts:
            out.write(Path(p).read_bytes())
h = sha(dst)
if h == want:
    for p in parts:
        if os.path.exists(p):
            os.remove(p)
print("SHA256_OK" if h == want else f"SHA256_MISMATCH {{h}}")
"""
    last = ""
    for attempt in range(3):
        try:
            res = subprocess.run(["colab", "exec", "-s", SESSION, "--timeout", "120"], input=code, text=True,
                                 capture_output=True, env=colab_env(), timeout=180)
            last = res.stdout[-300:] + res.stderr[-300:]
            if "SHA256_OK" in res.stdout:
                break
        except subprocess.TimeoutExpired:
            last = "exec timed out"
        print(f"[upload] reassembly attempt {attempt + 1} failed ({last.strip()[-120:]}); retrying...", flush=True)
        time.sleep(20)
    else:
        raise RuntimeError(f"chunked upload verification failed for {remote}: {last}")
    print(f"Uploaded {local.name} in {len(parts)} chunks (sha256 verified) -> {remote}", flush=True)


def run_colab(inputs: dict[str, Path], prompts: dict[str, str], lora: Path, out_dir: Path, args) -> None:
    def _stop(*_a):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)
    try:
        gpu = provision(args.gpu.split(), args.rounds)
        print(f"=== Provisioned {gpu} ===", flush=True)
        # Jupyter's contents API returns HTTP 500 when the parent directory doesn't exist.
        mk = 'import os\nfor d in ("/content/_upload_parts", "/content/infer_inputs"):\n    os.makedirs(d, exist_ok=True)\nprint("dirs ok")\n'
        for attempt in range(3):  # websocket drops are transient; retry the cheap setup cell
            if colab("exec", "-s", SESSION, "--timeout", "60", input_text=mk, timeout=150, check=False) == 0:
                break
            time.sleep(20)
        else:
            raise RuntimeError("Could not create remote upload directories after 3 attempts")
        with tempfile.TemporaryDirectory() as td:
            pj = Path(td) / "prompts.json"
            pj.write_text(json.dumps(prompts, indent=2))
            upload(ROOT / "scripts/03_train_ic_lora_colab.py", "/content/03_train_ic_lora_colab.py")
            upload(ROOT / "scripts/05_colab_infer_worker.py", "/content/05_colab_infer_worker.py")
            upload(lora, "/content/screen_pii_ic_lora.safetensors")
            upload(pj, "/content/infer_inputs/prompts.json")
            for name, p in inputs.items():
                upload(p, f"/content/infer_inputs/{name}")
        time.sleep(3)
        # Start the worker DETACHED on the VM; then only poll via short, time-bounded calls.
        remote_log, remote_rc = "/content/infer_run.log", "/content/infer.rc"
        code = f"""
import os, subprocess, sys
from pathlib import Path
if Path("{remote_log}").exists():
    print("Worker already started.")
else:
    cmd = f"{{sys.executable}} -u /content/05_colab_infer_worker.py --steps {args.steps} --seed {args.seed} > {remote_log} 2>&1; echo $? > {remote_rc}"
    p = subprocess.Popen(["bash", "-c", cmd], start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ))
    print(f"Detached inference worker started (pid {{p.pid}})")
"""
        tok = hf_token()
        env_flags = ["--env", f"HF_TOKEN={tok}"] if tok else []
        for attempt in range(3):
            if colab("exec", "-s", SESSION, "--timeout", "120", *env_flags, input_text=code, timeout=180, check=False) == 0:
                break
            time.sleep(20)
        time.sleep(30)

        def ls_content() -> str:
            try:
                return subprocess.run(["colab", "ls", "-s", SESSION, "/content"], capture_output=True, text=True,
                                      env=colab_env(), timeout=120).stdout
            except subprocess.TimeoutExpired:
                return ""

        if "infer_run.log" not in ls_content():
            raise RuntimeError("Inference worker did not start on the VM.")

        local_log = out_dir / "remote_infer_run.log"
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_log = out_dir / ".infer_run.log.tmp"
        start = last_growth = last_ok = time.time()
        last_size = 0
        while True:
            time.sleep(args.poll_sec)
            now = time.time()
            colab("exec", "-s", SESSION, "--timeout", "60", input_text='print("keepalive")', timeout=150,
                  check=False, quiet=True)
            if colab("download", "-s", SESSION, remote_log, str(tmp_log), timeout=300, check=False, quiet=True) == 0:
                last_ok = now
                data = tmp_log.read_bytes()
                if len(data) > last_size:
                    new = data[last_size:].decode(errors="replace")
                    with local_log.open("a") as f:
                        f.write(new)
                    for line in new.splitlines():
                        if not line.startswith("[mem]"):
                            print(line, flush=True)
                    mem = [ln for ln in new.splitlines() if ln.startswith("[mem]")]
                    if mem:
                        print(mem[-1], flush=True)
                    last_size = len(data)
                    last_growth = now
            if "infer.rc" in ls_content():
                colab("download", "-s", SESSION, remote_rc, str(tmp_log), timeout=120, check=False, quiet=True)
                rc = tmp_log.read_text().strip()
                print(f"=== Inference worker finished with exit code {rc} ===", flush=True)
                if rc != "0":
                    raise RuntimeError(f"Inference worker failed (rc={rc}); see {local_log}")
                break
            if now - last_growth > 30 * 60:
                raise RuntimeError("WATCHDOG: inference log stalled for 30 min")
            if now - last_ok > 30 * 60:
                raise RuntimeError("WATCHDOG: VM unreachable for 30 min")
            if now - start > args.max_hours * 3600:
                raise RuntimeError(f"WATCHDOG: wall-clock cap {args.max_hours}h reached")
        for name in inputs:
            stem = Path(name).stem
            colab("download", "-s", SESSION, f"/content/infer_outputs/{stem}_anon.mp4", str(out_dir / f"{stem}_anon.mp4"))
    finally:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Salvage any already-generated clips (the worker renames them only after ALL samples finish).
        for i, name in enumerate(sorted(inputs)):
            dst = out_dir / f"{Path(name).stem}_anon.mp4"
            if not dst.exists():
                colab("download", "-s", SESSION, f"/content/infer_outputs/samples/step_000000_{i + 1}.mp4", str(dst),
                      timeout=300, check=False, quiet=True)
                if dst.exists():
                    print(f"Salvaged {dst}", flush=True)
        colab("download", "-s", SESSION, "/content/infer_run.log", str(out_dir / "remote_infer_run.full.log"),
              timeout=300, check=False, quiet=True)
        print("\n=== Auto-Stop: releasing Colab GPU session ===", flush=True)
        colab("stop", "-s", SESSION, check=False)
        colab("sessions", check=False)
        colab("usage", check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Anonymize screen recordings with the Screen-PII IC-LoRA on Colab.")
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--lora", type=Path, default=ROOT / "checkpoints/screen_pii_ic_lora_v1.safetensors")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/anonymized")
    ap.add_argument("--metadata", type=Path, default=None, help="metadata.json to pull per-clip prompts from")
    ap.add_argument("--manifest", type=Path, default=None, help="pii_manifest.json for the leak check")
    ap.add_argument("--prompt", type=str, default=None, help="Override prompt for all clips")
    ap.add_argument("--gpu", type=str, default="L4", help='Space-separated candidates, e.g. "L4 A100"')
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--poll-sec", type=int, default=120)
    ap.add_argument("--max-hours", type=float, default=4.0, help="Hard wall-clock cap for the Colab run")
    ap.add_argument("--skip-colab", action="store_true", help="Reuse existing *_anon.mp4 (compare + leak check only)")
    args = ap.parse_args()

    if not args.skip_colab and not args.lora.exists():
        sys.exit(f"LoRA not found: {args.lora}")

    meta_prompts: dict[str, str] = {}
    if args.metadata and args.metadata.exists():
        for row in json.loads(args.metadata.read_text()):
            meta_prompts[Path(row["reference_video"]).name] = row["caption"]

    norm_dir = args.out_dir / "normalized_inputs"
    norm_dir.mkdir(parents=True, exist_ok=True)
    inputs: dict[str, Path] = {}
    prompts: dict[str, str] = {}
    for v in args.videos:
        dst = norm_dir / f"{v.stem}.mp4"
        normalize_clip(v, dst)
        inputs[dst.name] = dst
        prompts[dst.name] = args.prompt or meta_prompts.get(v.name, DEFAULT_PROMPT)

    if not args.skip_colab:
        run_colab(inputs, prompts, args.lora, args.out_dir, args)

    manifest = json.loads(args.manifest.read_text()) if args.manifest and args.manifest.exists() else {}
    report = {}
    for name, before in inputs.items():
        stem = Path(name).stem
        after = args.out_dir / f"{stem}_anon.mp4"
        if not after.exists():
            print(f"Missing output for {name}; skipping.")
            continue
        sbs = args.out_dir / f"{stem}_side_by_side.mp4"
        subprocess.run([sys.executable, str(ROOT / "scripts/04_compare_outputs.py"),
                        "--before", str(before), "--after", str(after), "--out", str(sbs)], check=True)
        clip_id = re.sub(r"_pii$", "", stem)
        pii = manifest.get(clip_id, [])
        entry: dict = {"before": str(before), "after": str(after), "side_by_side": str(sbs)}
        if pii:
            entry["leak_check"] = leak_check(before, after, pii)
        report[stem] = entry
        print(json.dumps({stem: entry}, indent=2))

    rp = args.out_dir / "leak_report.json"
    rp.write_text(json.dumps(report, indent=2))
    print(f"Wrote {rp}")


if __name__ == "__main__":
    main()
