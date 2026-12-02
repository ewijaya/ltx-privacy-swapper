# LTX Privacy Swapper (Screen Recordings)

Train and run an **LTX-2.5 IC-LoRA** that cleanly swaps sensitive on-screen PII (emails, names, API keys, phone numbers, card numbers, IP addresses) with realistic fake stand-ins—without ugly blur boxes.

## Architecture
- **`awsg4` (`/home/ubuntu/projects/ltx-privacy-swapper`)**: Always-on controller, deterministic Playwright dataset generator, dataset validator, leak verifier, and `tmux` runner for `google-colab-cli`.
- **Google Colab (Google AI Pro — 200 CU/mo)**:
  - **CPU (~0.1 CU/hr)**: One-time download of LTX-2.5 weights to Google Drive.
  - **A100 (~5.4–7.5 CU/hr)**: `ltx-trainer` IC-LoRA training (~15–25 CU per run).
  - **L4 (~1.9 CU/hr)**: Fast video anonymization inference (~0.5–1.5 CU per clip).

> **Disk rule:** Never store 40 GB+ LTX weights on `awsg4` (41 GB free). Keep model weights strictly in Colab / Google Drive.

---

## Quick Start

### 1. One-Time Colab Auth on `awsg4`
Connect to `awsg4` using your Mac's `awsg4` alias (which forwards OAuth callback ports), then run:
```bash
export PATH="$HOME/.local/bin:$PATH"
colab usage
```
Complete the Google login once to link your Google AI Pro Compute Units.

### 2. Generate & Validate Paired Training Clips (0 CU — runs on `awsg4`)
```bash
cd /home/ubuntu/projects/ltx-privacy-swapper
uv run python scripts/01_generate_pairs.py --num-clips 40 --frames 81
uv run python scripts/02_validate_dataset.py --data-dir data/paired_v1 --sample-preview data/preview_pair0.mp4
```

### 3. Run Training in Background (`tmux` + `google-colab-cli`)
```bash
tmux new -s ltx-train
colab run --gpu A100 scripts/03_train_ic_lora_colab.py
# Detach with: Ctrl+b, then d
```

### 4. Golden Quota Safety Rule
After every manual Colab session, always verify zero leaked GPUs:
```bash
colab stop
colab sessions   # must report: No active sessions
```
