#!/usr/bin/env python3
"""
Colab A100 training script for Screen-PII LTX-2.5 IC-LoRA.

Verified against upstream `Lightricks/LTX-2` (`packages/ltx-trainer/configs/v2v_ic_lora.yaml`)
and `Lightricks/LTX-2.5` split checkpoint packs on Hugging Face.

Features:
  - Auto-downloads the official LTX-2.5 dev transformer, video VAE, and packed Gemma-4
    text encoder from `Lightricks/LTX-2.5` (cached in Drive if mounted, else /content).
  - Auto-selects quantization based on GPU VRAM (`null`/bf16 on 80GB A100/H100,
    `int8-quanto` + 8-bit text encoder on 40GB A100 or 24GB L4).
  - Patches `v2v_ic_lora.yaml` cleanly with exact schema keys.
  - Runs `scripts/process_dataset.py` then `accelerate launch scripts/train.py`.
  - Exports newest `.safetensors` to `/content/latest_screen_pii_ic_lora.safetensors`
    for automatic `colab download` back to `awsg4`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get("LTX_DRIVE_ROOT", "/content/drive/MyDrive/ltx-privacy-swapper"))
LOCAL_WORK = Path("/content/ltx_work")
LTX_REPO_DIR = Path("/content/LTX-2")

LTX25_REPO = "Lightricks/LTX-2.5"
LTX25_FILES = {
    "model_path": "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
    "video_vae_path": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae_path": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "text_encoder_path": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
}


def sh(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def unpack_dataset(tar_path: Path, dest_dir: Path) -> Path:
    def _find() -> Path | None:
        if (dest_dir / "metadata.json").exists():
            return dest_dir
        hits = sorted(p.parent for p in dest_dir.glob("*/metadata.json"))
        return hits[0] if len(hits) == 1 else None

    found = _find() if dest_dir.exists() else None
    if found:
        return found
    if not tar_path.exists():
        raise FileNotFoundError(f"Dataset archive not found at {tar_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Unpacking {tar_path} -> {dest_dir} ...", flush=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(dest_dir)
    found = _find()
    if found is None:
        raise FileNotFoundError(f"Expected exactly one */metadata.json under {dest_dir}")
    return found


QUANT_CPU_ROUNDTRIP = '''        if blockwise:
            # Quanto repacks INT4 weights on CPU inside this transfer, so host data must be ready.
            group.to("cpu")
    model.to(source_device)
    return model'''

QUANT_KEEP_ON_GPU = '''        if blockwise and conversion_device.type == "cpu":
            group.to("cpu")
        # [screen-pii patch] Keep quantized blocks on CUDA: accelerator.prepare() moves the model
        # to GPU anyway, and the CPU round-trip accumulates int4 host copies on top of the
        # still-referenced 44 GB bf16 host buffers -> OOM-killer (SIGKILL 9) on 53 GB Colab L4.
        import gc as _gc
        _gc.collect()
    _screen_pii_bf16_input_hooks(model)
    model.to(conversion_device)
    _gc.collect()
    return model


def _screen_pii_bf16_input_hooks(model: torch.nn.Module) -> None:
    """[screen-pii patch] On-CUDA int4 weights use quanto's tinygemm kernel, which requires bf16
    activations. Cast any other floating input to bf16 (gradients flow through the cast)."""
    from optimum.quanto.nn import QModuleMixin  # noqa: PLC0415

    def _pre(_mod, args):
        if args and torch.is_tensor(args[0]) and args[0].is_floating_point() and args[0].dtype != torch.bfloat16:
            return (args[0].to(torch.bfloat16), *args[1:])
        return None

    n = 0
    for m in model.modules():
        if isinstance(m, QModuleMixin):
            m.register_forward_pre_hook(_pre)
            n += 1
    logger.debug(f"Registered bf16 input-cast hooks on {n} quantized modules")'''

# Root (non-block) modules hold the timestep/adaLN embedders and caption projection, which take
# fp32 inputs. Upstream's relative exclude globs miss them when they are their own groups, so
# leave ALL root children unquantized (bf16, a few hundred MB; covered by bf16 autocast).
QUANT_ROOT_SKIP_OLD = "        if name in SKIP_ROOT_MODULES:\n"
QUANT_ROOT_SKIP_NEW = "        if True:  # [screen-pii patch] keep all root modules bf16 (fp32 timestep inputs)\n"


def patch_quantization_keep_on_gpu(trainer_dir: Path) -> None:
    qfile = trainer_dir / "src" / "ltx_trainer" / "quantization.py"
    src = qfile.read_text(encoding="utf-8")
    if "[screen-pii patch]" in src:
        print("quantization.py already patched (keep-on-GPU).", flush=True)
        return
    if QUANT_CPU_ROUNDTRIP not in src or src.count(QUANT_ROOT_SKIP_OLD) != 1:
        raise RuntimeError(f"Upstream {qfile} changed; cannot apply keep-on-GPU quantization patch.")
    src = src.replace(QUANT_CPU_ROUNDTRIP, QUANT_KEEP_ON_GPU).replace(QUANT_ROOT_SKIP_OLD, QUANT_ROOT_SKIP_NEW)
    qfile.write_text(src, encoding="utf-8")
    print("Patched quantization.py: int4 blocks stay on CUDA, root modules bf16, bf16 input hooks.", flush=True)


CKPT_FULL_SD_OLD = "        full_state_dict = accelerator.get_state_dict(transformer)\n"
CKPT_FULL_SD_NEW = (
    "        # [screen-pii patch] Full state_dict is only needed for FSDP; on one GPU it unpacks the whole\n"
    "        # int4 base model on CUDA (CUDA OOM at checkpoint save on 24 GB L4).\n"
    "        full_state_dict = accelerator.get_state_dict(transformer) if is_fsdp else None\n"
)
CKPT_PEFT_OLD = "get_peft_model_state_dict(unwrapped, state_dict=full_state_dict if is_fsdp else None)"
CKPT_PEFT_NEW = (
    "get_peft_model_state_dict(unwrapped, state_dict=full_state_dict if is_fsdp else "
    '{k: p.detach() for k, p in unwrapped.named_parameters() if "lora_" in k})'
)


def patch_lora_only_checkpoint(trainer_dir: Path) -> None:
    sfile = trainer_dir / "src" / "ltx_trainer" / "training_strategies" / "flexible" / "strategy.py"
    src = sfile.read_text(encoding="utf-8")
    if "[screen-pii patch]" in src:
        return
    if src.count(CKPT_FULL_SD_OLD) != 1 or src.count(CKPT_PEFT_OLD) != 1:
        raise RuntimeError(f"Upstream {sfile} changed; cannot apply LoRA-only checkpoint patch.")
    sfile.write_text(src.replace(CKPT_FULL_SD_OLD, CKPT_FULL_SD_NEW).replace(CKPT_PEFT_OLD, CKPT_PEFT_NEW), encoding="utf-8")
    print("Patched strategy.py: LoRA-only checkpoint collection (no full int4 state_dict unpack).", flush=True)


def start_memory_monitor(interval_s: int = 60) -> None:
    """Background thread logging host RAM + GPU memory so OOMs are diagnosable."""
    import threading
    import time

    def _loop() -> None:
        while True:
            try:
                mem = {}
                for line in Path("/proc/meminfo").read_text().splitlines():
                    k, v = line.split(":", 1)
                    mem[k] = int(v.split()[0]) / 1024 / 1024
                gpu = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                print(
                    f"[mem] RAM used={mem['MemTotal'] - mem['MemAvailable']:.1f}/{mem['MemTotal']:.1f} GB | "
                    f"GPU used/total MiB={gpu}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[mem] monitor error: {e}", flush=True)
            time.sleep(interval_s)

    threading.Thread(target=_loop, daemon=True).start()


def precomputed_matches(precomputed_dir: Path, expected: dict) -> bool:
    import json

    manifest = precomputed_dir / "preprocess_manifest.json"
    if not manifest.exists():
        return False
    fp = json.loads(manifest.read_text()).get("fingerprint", {})
    diffs = {k: (fp.get(k), v) for k, v in expected.items() if fp.get(k) != v}
    if diffs:
        print(f"Precomputed cache fingerprint mismatch (saved, wanted): {diffs}", flush=True)
        return False
    return True


def gpu_vram_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0]) / 1024.0
    except Exception:
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Screen-PII LTX-2.5 IC-LoRA on Colab.")
    parser.add_argument("--dataset-tar", type=Path, default=Path("/content/paired_v1.tar.gz"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--val-interval", type=int, default=250)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--init-lora-dir", type=Path, default=None,
                        help="Dir containing checkpoints/step_NNNNN/weights.safetensors to initialize LoRA from "
                             "(weights only; fresh optimizer/schedule).")
    parser.add_argument("--ref-scale", type=int, default=None,
                        help="Force reference_spatial_scale_factor (1 = full-res reference). Default: by VRAM tier.")
    parser.add_argument("--dry-run", action="store_true", help="Setup & patch config only; skip HF download & training.")
    args = parser.parse_args()

    print("=== 1. Hardware Check ===", flush=True)
    sh(["nvidia-smi"])
    vram = gpu_vram_gb()
    print(f"Detected GPU VRAM: {vram:.1f} GB", flush=True)

    use_drive = Path("/content/drive/MyDrive").exists()
    storage_root = DRIVE_ROOT if use_drive else LOCAL_WORK
    print(f"Storage root: {storage_root} (Google Drive mounted={use_drive})", flush=True)

    output_dir = storage_root / "checkpoints" / "screen_pii_ic_lora_v1"
    cache_dir = storage_root / "hf_cache"
    dataset_root = LOCAL_WORK / "dataset"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    print("=== 2. Unpack Paired Dataset ===", flush=True)
    dataset_dir = unpack_dataset(args.dataset_tar, dataset_root)
    metadata_file = dataset_dir / "metadata.json"
    print(f"Dataset ready: {metadata_file}", flush=True)

    print("=== 3. Clone & Install Lightricks/LTX-2 (ltx-trainer) ===", flush=True)
    if not LTX_REPO_DIR.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/Lightricks/LTX-2.git", str(LTX_REPO_DIR)])

    trainer_dir = LTX_REPO_DIR / "packages" / "ltx-trainer"
    core_dir = LTX_REPO_DIR / "packages" / "ltx-core"
    sh([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "huggingface_hub", "hf_transfer"])
    # Colab ships torchao 0.10.0 which breaks newer peft (>=0.16.0 required); uninstall since we use quanto
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    if core_dir.exists():
        sh([sys.executable, "-m", "pip", "install", "-q", "-e", str(core_dir)])
    sh([sys.executable, "-m", "pip", "install", "-q", "-e", str(trainer_dir)])
    patch_quantization_keep_on_gpu(trainer_dir)
    patch_lora_only_checkpoint(trainer_dir)
    start_memory_monitor()

    import yaml
    from huggingface_hub import hf_hub_download

    # Download LTX-2.5 split checkpoint files (or use placeholder paths on --dry-run)
    resolved_paths: dict[str, str] = {}
    if args.dry_run:
        for k, rel in LTX25_FILES.items():
            resolved_paths[k] = str(cache_dir / rel)
    else:
        print("=== 4. Downloading LTX-2.5 Checkpoints from Hugging Face ===", flush=True)
        for k, rel in LTX25_FILES.items():
            print(f"Fetching {LTX25_REPO}/{rel} ...", flush=True)
            resolved_paths[k] = hf_hub_download(repo_id=LTX25_REPO, filename=rel, cache_dir=str(cache_dir))

    # Patch upstream `configs/v2v_ic_lora.yaml` directly
    template_yaml = trainer_dir / "configs" / "v2v_ic_lora.yaml"
    cfg = yaml.safe_load(template_yaml.read_text(encoding="utf-8"))

    precomputed_dir = dataset_dir / ".precomputed"
    refs = sorted((dataset_dir / "references").glob("*.mp4"))
    val_ref_gmail = next((p for p in refs if "gmail" in p.name), refs[0])
    val_ref_vscode = next((p for p in refs if "vscode" in p.name), refs[-1])

    very_low_vram = vram < 30.0   # e.g., 24GB L4
    mid_vram = 30.0 <= vram < 65.0  # e.g., 40GB A100
    low_vram = very_low_vram or mid_vram

    eff_rank = min(args.rank, 16) if very_low_vram else args.rank
    quant = "int4-quanto" if very_low_vram else ("int8-quanto" if mid_vram else None)
    # Default: 80GB+ GPUs use full-res references, L4/40GB A100 use ref_scale=2. --ref-scale overrides
    # (VAE round trip showed ref_scale=2 latents keep ~0% legible text vs ~45-58% at ref_scale=1).
    ref_scale = 2 if low_vram else 1
    if args.ref_scale is not None:
        if very_low_vram and args.ref_scale == 1:
            raise SystemExit("ref_scale=1 does not fit a 24 GB L4 (already 21/23 GB at ref_scale=2); use A100/G4.")
        ref_scale = args.ref_scale

    ts = cfg["training_strategy"]
    ts["model"]["model_path"] = resolved_paths["model_path"]
    ts["model"]["video_vae_path"] = resolved_paths["video_vae_path"]
    ts["model"]["audio_vae_path"] = resolved_paths["audio_vae_path"]
    ts["model"]["text_encoder_path"] = resolved_paths["text_encoder_path"]
    ts["model"]["load_text_encoder_in_8bit"] = low_vram

    ts["lora"]["rank"] = eff_rank
    ts["lora"]["alpha"] = eff_rank
    ts["quantization"] = quant

    ts["data"]["preprocessed_data_root"] = str(precomputed_dir)
    ts["data"]["dataset_file"] = str(metadata_file)
    ts["data"]["resolution_buckets"] = [[768, 512, 81]]
    ts["data"]["reference_spatial_scale_factor"] = ref_scale
    ts["data"]["reference_temporal_scale_factor"] = 1

    ts["optimizer"]["learning_rate"] = args.lr
    ts["optimizer"]["optimizer_type"] = "adamw8bit" if low_vram else "adamw"
    ts["optimizer"]["gradient_checkpointing"] = True

    ts["validation"]["video_dims"] = [768, 512, 81]
    ts["validation"]["frame_rate"] = 24.0
    ts["validation"]["generate_audio"] = False
    if low_vram or args.val_interval <= 0:
        # Must empty `samples` so strategy.py skips ValidationRunner (avoids loading 12B Gemma-4 on 22GB L4)
        ts["validation"]["samples"] = []
    else:
        ts["validation"]["samples"] = [
            {
                "prompt": (
                    "PRIVACY_SWAP: Anonymize all personal names, email addresses, invoice numbers, and phone numbers "
                    "in this webmail inbox screen recording while keeping exact layout, scrolling, and cursor motion."
                ),
                "conditions": [{"type": "reference", "video": str(val_ref_gmail), "include_in_output": True}],
            },
            {
                "prompt": (
                    "PRIVACY_SWAP: Anonymize all API keys, access tokens, database credentials, emails, phone numbers, "
                    "and IP addresses in this dark-mode VS Code editor and terminal screen recording while preserving "
                    "syntax highlighting, scrolling, and cursor motion."
                ),
                "conditions": [{"type": "reference", "video": str(val_ref_vscode), "include_in_output": True}],
            },
        ]

    cfg["optimization"]["steps"] = args.steps
    cfg["optimization"]["batch_size"] = 1
    cfg["optimization"]["gradient_accumulation_steps"] = args.grad_accum
    cfg["optimization"]["mixed_precision_mode"] = "bf16"
    cfg["optimization"]["offload_optimizer_during_validation"] = low_vram

    # On 24GB L4, disable in-training validation sampling so ValidationRunner does NOT
    # load 12B Gemma-4 onto the 22GB GPU during train.py (we run inference separately).
    cfg["validation"]["interval"] = None if (low_vram or args.val_interval <= 0) else args.val_interval
    cfg["validation"]["skip_initial_validation"] = True

    cfg["checkpoints"]["interval"] = args.save_steps
    cfg["checkpoints"]["keep_last_n"] = 3
    if args.init_lora_dir is not None:
        if not list(args.init_lora_dir.glob("checkpoints/step_*/weights.safetensors")):
            raise FileNotFoundError(f"No checkpoints/step_*/weights.safetensors under {args.init_lora_dir}")
        cfg["checkpoints"]["load_checkpoint"] = str(args.init_lora_dir)
        cfg["checkpoints"]["no_resume"] = True
        print(f"Initializing LoRA weights from {args.init_lora_dir} (fresh optimizer/schedule)", flush=True)
    cfg["output_dir"] = str(output_dir)

    patched_yaml = output_dir / "screen_pii_ic_lora.yaml"
    patched_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Wrote patched LTX-2.5 IC-LoRA config -> {patched_yaml}", flush=True)
    print(f"  VRAM mode: quant={quant}, rank={eff_rank}, ref_scale={ref_scale}, opt={'adamw8bit' if low_vram else 'adamw'}", flush=True)
    print(f"  Steps: {args.steps}, Bucket: 768x512x81", flush=True)

    if args.dry_run:
        print("=== DRY RUN COMPLETE ===", flush=True)
        return

    print("=== 5. Precomputing Paired Video & Reference Latents ===", flush=True)
    preprocess_script = trainer_dir / "scripts" / "preprocess.py"
    train_script = trainer_dir / "scripts" / "train.py"

    expected_fp = {
        "reference_spatial_scale_factor": ref_scale,
        "load_text_encoder_in_8bit": low_vram,
        "resolution_buckets": [[81, 512, 768]],
    }
    if not precomputed_matches(precomputed_dir, expected_fp):
        if precomputed_dir.exists():
            stale = precomputed_dir.with_name(".precomputed_stale")
            shutil.rmtree(stale, ignore_errors=True)
            precomputed_dir.rename(stale)
            print(f"Moved incompatible cache -> {stale}; re-preprocessing.", flush=True)
        if very_low_vram:
            print("24GB GPU detected: deduplicating captions on CPU (~9 unique) + VideoEncodeSteps on CUDA...", flush=True)
            split_preproc = """
import dataclasses, gc, json, shutil, sys
from pathlib import Path
import torch, yaml
from ltx_trainer.config import LtxTrainerConfig
from ltx_trainer.preprocessing.manifest import write_preprocess_manifest
from ltx_trainer.preprocessing.types import PreprocessContext
from ltx_trainer.training_strategies import get_training_strategy

cfg_path = Path(sys.argv[1])
cfg_dict = yaml.safe_load(cfg_path.read_text())
trainer_cfg = LtxTrainerConfig.from_dict(cfg_dict, mode="preprocess")
strategy = get_training_strategy(trainer_cfg.training_strategy)
fingerprint = strategy.preprocessing_fingerprint()
pipeline = strategy.build_preprocessing_pipeline()
pipeline.output_root.mkdir(parents=True, exist_ok=True)

meta_path = Path(pipeline.dataset_file)
rows = json.loads(meta_path.read_text())

for step in pipeline.steps:
    name = type(step).__name__
    is_caption = "Caption" in name
    if is_caption:
        if hasattr(step, "load_in_8bit"):
            step = dataclasses.replace(step, load_in_8bit=False) if dataclasses.is_dataclass(step) else step
            if not dataclasses.is_dataclass(step):
                step.load_in_8bit = False
        # Deduplicate identical caption strings so Gemma-4 CPU only encodes ~9 unique prompts instead of 40
        unique_rows = []
        cap_to_rep = {}
        for r in rows:
            c = r["caption"]
            if c not in cap_to_rep:
                cap_to_rep[c] = r["video"]
                unique_rows.append(r)
        uniq_meta = meta_path.parent / "_unique_captions.json"
        uniq_meta.write_text(json.dumps(unique_rows, indent=2))
        print(f"Running {name} on cpu for {len(unique_rows)} unique captions (deduped from {len(rows)})...", flush=True)
        ctx = PreprocessContext(
            dataset_file=str(uniq_meta),
            output_root=pipeline.output_root,
            device="cpu",
            overwrite=True,
        )
        step.run(ctx)
        # Copy each unique embedding .pt to all rows sharing the same caption
        cond_root = pipeline.output_root / "conditions"
        copied = 0
        for r in rows:
            rep_rel = Path(cap_to_rep[r["caption"]]).with_suffix(".pt")
            dst_rel = Path(r["video"]).with_suffix(".pt")
            if rep_rel != dst_rel:
                src_pt = cond_root / rep_rel
                dst_pt = cond_root / dst_rel
                dst_pt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_pt, dst_pt)
                copied += 1
        uniq_meta.unlink(missing_ok=True)
        print(f"Copied {copied} deduplicated caption embeddings -> {len(rows)} total ready!", flush=True)
    else:
        print(f"Running {name} on cuda...", flush=True)
        ctx = PreprocessContext(
            dataset_file=pipeline.dataset_file,
            output_root=pipeline.output_root,
            device="cuda",
            overwrite=True,
        )
        step.run(ctx)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if fingerprint is not None:
    write_preprocess_manifest(fingerprint.artifact_root, fingerprint.fields)
print("Split-device deduplicated preprocessing complete!", flush=True)
"""
            sh([sys.executable, "-c", split_preproc, str(patched_yaml)], cwd=trainer_dir)
        else:
            sh([sys.executable, str(preprocess_script), str(patched_yaml), "--overwrite"], cwd=trainer_dir)

        # Save portable tarball so awsg4 can download and reuse .precomputed on future runs
        cache_tar = Path("/content/precomputed_cache.tar.gz")
        with tarfile.open(cache_tar, "w:gz") as tf:
            tf.add(precomputed_dir, arcname=".precomputed")
        print(f"Packed reusable precomputed cache -> {cache_tar}", flush=True)
    else:
        print(f"Found cached precomputed artifacts at {precomputed_dir} — skipping preprocessing (0s)!", flush=True)

    print("=== 6. Launching LTX-2.5 IC-LoRA Training ===", flush=True)
    # --disable-progress-bars: rich bars don't render headless; this logs "Step N/M ... Time/Step" every 20 steps.
    sh([sys.executable, str(train_script), str(patched_yaml), "--disable-progress-bars"], cwd=trainer_dir)

    safes = sorted(output_dir.rglob("*.safetensors"), key=lambda p: p.stat().st_mtime)
    if safes:
        latest = safes[-1]
        dst = Path("/content/latest_screen_pii_ic_lora.safetensors")
        shutil.copy2(latest, dst)
        print(f"Exported latest LoRA: {latest} -> {dst}", flush=True)
    print("=== TRAINING COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
