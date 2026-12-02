#!/usr/bin/env python3
"""
Colab-side diagnostic: LTX-2.5 video VAE encode -> decode round trip (no transformer, no LoRA).

Answers: "Can the VAE latent space even represent small UI text at 768x512?" Uses ltx-trainer's own
ValidationRunner encode/decode path (identical to inference), at reference_spatial_scale_factor
1 (full res) and 2 (half res, what the L4-trained IC-LoRA sees as reference).

Expects /content/03_train_ic_lora_colab.py and /content/vae_inputs/*.mp4 (768x512, 81f).
Writes /content/vae_outputs/<stem>_vae_s<scale>.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

LTX_REPO_DIR = Path("/content/LTX-2")


def load_train_module():
    spec = importlib.util.spec_from_file_location("train03", "/content/03_train_ic_lora_colab.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("/content/vae_inputs"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/vae_outputs"))
    ap.add_argument("--scales", type=str, default="1,2")
    ap.add_argument("--stage2", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    t = load_train_module()
    cache_dir = Path("/content/ltx_work/hf_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    trainer_dir = LTX_REPO_DIR / "packages" / "ltx-trainer"
    core_dir = LTX_REPO_DIR / "packages" / "ltx-core"

    if not args.stage2:
        t.sh(["nvidia-smi"])
        if not LTX_REPO_DIR.exists():
            t.sh(["git", "clone", "--depth", "1", "https://github.com/Lightricks/LTX-2.git", str(LTX_REPO_DIR)])
        t.sh([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "huggingface_hub", "hf_transfer"])
        import subprocess

        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
        t.sh([sys.executable, "-m", "pip", "install", "-q", "-e", str(core_dir)])
        t.sh([sys.executable, "-m", "pip", "install", "-q", "-e", str(trainer_dir)])
        t.start_memory_monitor()
        t.sh([sys.executable, "-u", __file__, "--stage2", *sys.argv[1:]])
        return

    import torch
    from huggingface_hub import hf_hub_download

    files = {k: t.LTX25_FILES[k] for k in ("model_path", "video_vae_path", "audio_vae_path", "text_encoder_path")}
    # The transformer checkpoint is only read for its header/config; no weights are loaded here.
    paths = {k: hf_hub_download(repo_id=t.LTX25_REPO, filename=rel, cache_dir=str(cache_dir)) for k, rel in files.items()}

    import ltx_trainer.validation.runner as vr
    from ltx_trainer.media_utils import save_video
    from ltx_trainer.validation.config import ValidationConfig

    # No prompts are needed for a VAE round trip: skip Gemma entirely.
    vr.ValidationRunner._cache_prompt_embeddings = lambda self, *_a, **_k: [None] * len(self._config.samples)

    vids = sorted(args.inputs.glob("*.mp4"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    for scale in [int(s) for s in args.scales.split(",")]:
        base = ValidationConfig.model_validate(
            {
                "samples": [
                    {"prompt": "x", "conditions": [{"type": "reference", "video": str(v), "include_in_output": False}]}
                    for v in vids
                ],
                "video_dims": [768, 512, 81],
                "frame_rate": 24.0,
                "generate_audio": False,
            }
        )
        cfg = base.model_copy(update={"reference_spatial_scale_factor": scale, "reference_temporal_scale_factor": 1})
        print(f"=== ref_scale={scale}: encoding {len(vids)} clips ===", flush=True)
        runner = vr.ValidationRunner(
            config=cfg,
            model_path=paths["model_path"],
            text_encoder_path=paths["text_encoder_path"],
            video_vae_path=paths["video_vae_path"],
            audio_vae_path=paths["audio_vae_path"],
            load_text_encoder_in_8bit=False,
        )
        for i, v in enumerate(vids):
            latent = runner._cached_media[i].conditions[0].latent
            if latent.ndim == 4:
                latent = latent.unsqueeze(0)
            latent = latent.to(device)  # cached on CPU; the sampling path hands the decoder a CUDA latent
            print(f"{v.name}: latent {tuple(latent.shape)}", flush=True)
            video = runner._decode_video(SimpleNamespace(latent=latent), device)
            out = args.out_dir / f"{v.stem}_vae_s{scale}.mp4"
            save_video(video_tensor=video, output_path=out, fps=24.0, video_format="CFHW")
            print(f"Wrote {out} {tuple(video.shape)}", flush=True)
        del runner
        torch.cuda.empty_cache()
    print("=== VAE ROUNDTRIP COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
