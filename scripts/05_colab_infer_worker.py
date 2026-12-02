#!/usr/bin/env python3
"""
Colab-side inference worker for the Screen-PII IC-LoRA (launched by 05_anonymize_colab.py).

Runs the trained IC-LoRA on the SAME base it was trained on (LTX-2.5 22B dev, same quantization
and reference scale per GPU tier) through ltx-trainer's own ValidationRunner, so inference
matches training exactly (reference-video conditioning, CFG/STG sampling, video VAE decode).

Expects in /content:
  03_train_ic_lora_colab.py   (reused for install / patch / download helpers)
  infer_inputs/<name>.mp4     (768x512, 81 frames, 24 fps — normalized by the orchestrator)
  infer_inputs/prompts.json   ({"<name>.mp4": "PRIVACY_SWAP: ..."})
  screen_pii_ic_lora.safetensors
Writes /content/infer_outputs/<name>_anon.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

LTX_REPO_DIR = Path("/content/LTX-2")


def load_train_module():
    spec = importlib.util.spec_from_file_location("train03", "/content/03_train_ic_lora_colab.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def lora_rank(weights: dict) -> int:
    for k, v in weights.items():
        if "lora_A" in k and v.ndim == 2:
            return int(v.shape[0])
    raise ValueError("Could not infer LoRA rank (no lora_A tensors found).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("/content/infer_inputs"))
    ap.add_argument("--lora", type=Path, default=Path("/content/screen_pii_ic_lora.safetensors"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/infer_outputs"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--infer-stage", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    t = load_train_module()
    vram = t.gpu_vram_gb()
    print(f"Detected GPU VRAM: {vram:.1f} GB", flush=True)

    work = Path("/content/ltx_work")
    cache_dir = work / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    trainer_dir = LTX_REPO_DIR / "packages" / "ltx-trainer"
    core_dir = LTX_REPO_DIR / "packages" / "ltx-core"

    if not args.infer_stage:
        t.sh(["nvidia-smi"])
        print("=== Install Lightricks/LTX-2 ===", flush=True)
        if not LTX_REPO_DIR.exists():
            t.sh(["git", "clone", "--depth", "1", "https://github.com/Lightricks/LTX-2.git", str(LTX_REPO_DIR)])
        t.sh([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "huggingface_hub", "hf_transfer"])
        import subprocess

        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
        t.sh([sys.executable, "-m", "pip", "install", "-q", "-e", str(core_dir)])
        t.sh([sys.executable, "-m", "pip", "install", "-q", "-e", str(trainer_dir)])
        t.patch_quantization_keep_on_gpu(trainer_dir)
        t.start_memory_monitor()
        # Re-exec in a fresh interpreter so the just-installed editable packages load cleanly.
        print("=== Launching inference stage in fresh interpreter ===", flush=True)
        t.sh([sys.executable, "-u", __file__, "--infer-stage", *sys.argv[1:]])
        return

    import torch
    import yaml
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    print("=== Download LTX-2.5 checkpoints ===", flush=True)
    paths = {
        k: hf_hub_download(repo_id=t.LTX25_REPO, filename=rel, cache_dir=str(cache_dir))
        for k, rel in t.LTX25_FILES.items()
    }

    weights = load_file(str(args.lora))
    rank = lora_rank(weights)

    very_low_vram = vram < 30.0
    low_vram = vram < 65.0
    quant = "int4-quanto" if very_low_vram else ("int8-quanto" if low_vram else None)
    ref_scale = 2 if low_vram else 1
    # Prefer the scale baked into the LoRA by the trainer (must match training).
    try:
        from safetensors import safe_open

        with safe_open(str(args.lora), framework="pt") as f:
            meta = f.metadata() or {}
        # The trainer only writes this key when != 1; a missing key means full-res reference
        # (same default as upstream ltx_pipelines.iclora_utils.read_lora_reference_downscale_factor).
        ref_scale = int(meta.get("reference_downscale_factor", 1))
        print(f"LoRA metadata: {meta} -> ref_scale={ref_scale}", flush=True)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Could not read LoRA metadata: {e}") from e

    prompts: dict[str, str] = json.loads((args.inputs / "prompts.json").read_text())
    names = sorted(prompts)
    cfg = yaml.safe_load((trainer_dir / "configs" / "v2v_ic_lora.yaml").read_text())
    ts = cfg["training_strategy"]
    ts["model"].update(
        model_path=paths["model_path"],
        video_vae_path=paths["video_vae_path"],
        audio_vae_path=paths["audio_vae_path"],
        text_encoder_path=paths["text_encoder_path"],
        load_text_encoder_in_8bit=low_vram,
    )
    ts["lora"]["rank"] = rank
    ts["lora"]["alpha"] = rank
    ts["quantization"] = quant
    dummy_root = work / "empty_precomputed"
    dummy_root.mkdir(parents=True, exist_ok=True)
    ts["data"]["preprocessed_data_root"] = str(dummy_root)
    ts["data"]["dataset_file"] = None
    ts["data"]["resolution_buckets"] = [[768, 512, 81]]
    ts["data"]["reference_spatial_scale_factor"] = ref_scale
    ts["data"]["reference_temporal_scale_factor"] = 1
    v = ts["validation"]
    v["video_dims"] = [768, 512, 81]
    v["frame_rate"] = 24.0
    v["generate_audio"] = False
    v["inference_steps"] = args.steps
    v["seed"] = args.seed
    v["samples"] = [
        {
            "prompt": prompts[n],
            "conditions": [{"type": "reference", "video": str(args.inputs / n), "include_in_output": False}],
        }
        for n in names
    ]
    cfg["output_dir"] = str(args.out_dir)
    print(f"Inference: quant={quant}, rank={rank}, ref_scale={ref_scale}, steps={args.steps}, clips={names}", flush=True)

    from accelerate import Accelerator
    from ltx_trainer.config import LtxTrainerConfig
    from ltx_trainer.progress import TrainingProgress
    from ltx_trainer.training_strategies import get_training_strategy
    from ltx_trainer.training_strategies.types import ValidationContext

    if very_low_vram:
        # Gemma-4 12B (even 8-bit) OOMs the 22 GB L4 during prompt caching. Encode the few prompts on
        # CPU in bf16 (as preprocessing did); embeddings are cached on CPU and Gemma is freed before
        # the transformer loads. Only this step is moved; reference encoding/sampling stay on CUDA.
        import ltx_trainer.validation.runner as vr

        _orig_cache = vr.ValidationRunner._cache_prompt_embeddings

        def _cache_on_cpu(self, text_encoder_path, load_in_8bit):  # noqa: ARG001
            orig_dev = vr._local_rank_device
            vr._local_rank_device = lambda: torch.device("cpu")
            try:
                print("Encoding prompts with Gemma-4 on CPU (bf16)...", flush=True)
                return _orig_cache(self, text_encoder_path, False)
            finally:
                vr._local_rank_device = orig_dev
                import gc

                gc.collect()

        vr.ValidationRunner._cache_prompt_embeddings = _cache_on_cpu

    trainer_cfg = LtxTrainerConfig.from_dict(cfg, mode="train")
    strategy = get_training_strategy(trainer_cfg.training_strategy)
    # build_models() first builds the ValidationRunner (Gemma prompt caching + reference encoding,
    # then unloads Gemma), then loads + quantizes the transformer and attaches LoRA adapters.
    models = strategy.build_models()
    # Load adapter tensors directly. PEFT's set_peft_model_state_dict calls model.state_dict(), which
    # unpacks the whole int4 (tinygemm) base on CUDA -> OOM on 22 GB L4.
    peft_params = dict(models.models["transformer"].named_parameters())
    loaded = set()
    with torch.no_grad():
        for wk, wv in weights.items():
            stem = wk.replace("diffusion_model.", "", 1)
            for ab in ("lora_A", "lora_B"):
                stem = stem.replace(f".{ab}.weight", f".{ab}.default.weight")
            name = next((n for n in (f"base_model.model.{stem}", stem) if n in peft_params), None)
            if name is None:
                raise RuntimeError(f"No model parameter for LoRA key {wk} (stem {stem})")
            p = peft_params[name]
            if tuple(p.shape) != tuple(wv.shape):
                raise RuntimeError(f"Shape mismatch for {name}: model {tuple(p.shape)} vs file {tuple(wv.shape)}")
            p.copy_(wv.to(device=p.device, dtype=p.dtype))
            loaded.add(name)
    missing = [n for n in peft_params if "lora_" in n and n not in loaded]
    if missing:
        raise RuntimeError(f"{len(missing)} LoRA params not loaded, e.g. {missing[:3]}")
    print(f"Loaded {len(loaded)} LoRA tensors directly into the adapter.", flush=True)
    # Verify the adapter actually loaded (set_peft_model_state_dict can silently skip keys).
    params = dict(models.models["transformer"].named_parameters())
    checked = 0
    for wk, wv in weights.items():
        if "lora_A" not in wk:
            continue
        stem = wk.replace("diffusion_model.", "", 1).replace(".lora_A.weight", ".lora_A.")
        match = [n for n in params if stem in n]
        if len(match) != 1:
            raise RuntimeError(f"LoRA key {wk} matched {len(match)} model params")
        if not torch.allclose(params[match[0]].detach().float().cpu(), wv.float(), atol=1e-3):
            raise RuntimeError(f"LoRA weight {wk} did not load")
        checked += 1
        if checked >= 8:
            break
    n_lora = sum(1 for n in params if "lora_" in n)
    print(f"LoRA verified: {checked} sampled tensors match; {n_lora} lora params in model (file has {len(weights)})", flush=True)
    if n_lora != len(weights):
        raise RuntimeError("LoRA tensor count mismatch between file and model")
    device = torch.device("cuda")
    transformer = models.models["transformer"].to(device)
    runner = strategy._ensure_validation_runner()

    if low_vram:
        # The diffusion VAE decoder can't fit its minimum tile next to the ~14 GB int4 transformer on
        # a 22 GB L4 (failed on clip 2). Park the transformer on CPU during each decode.
        import gc

        import ltx_trainer.validation.runner as vr2

        _orig_decode = vr2.ValidationRunner._decode_video

        def _decode_offloaded(self, *a, **k):
            transformer.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[decode] transformer parked on CPU; GPU free={torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB", flush=True)
            try:
                return _orig_decode(self, *a, **k)
            finally:
                transformer.to(device)
                gc.collect()

        vr2.ValidationRunner._decode_video = _decode_offloaded
    ctx = ValidationContext(
        accelerator=Accelerator(),
        device=device,
        step=0,
        output_dir=args.out_dir,
        progress=TrainingProgress(enabled=False, total_steps=1),
    )
    result = runner.run(transformer, ctx)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(names):
        src = args.out_dir / "samples" / f"step_000000_{i + 1}.mp4"
        dst = args.out_dir / f"{Path(n).stem}_anon.mp4"
        shutil.move(str(src), dst)
        print(f"Wrote {dst}", flush=True)
    print(f"=== INFERENCE COMPLETE ({len(result.media)} clips) ===", flush=True)


if __name__ == "__main__":
    main()
