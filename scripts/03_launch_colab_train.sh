#!/usr/bin/env bash
# Turnkey awsg4 -> Google Colab IC-LoRA trainer with GUARANTEED auto-stop.
#
# Training runs DETACHED on the Colab VM (nohup/setsid -> /content/train_run.log, exit code ->
# /content/train.rc). awsg4 only polls through short, timeout-wrapped CLI calls, so a dropped
# `colab exec` websocket can neither kill the job nor hang this script (which previously left an
# idle L4 billing for 12h).
#
# Watchdogs (any one triggers the cleanup trap -> colab stop):
#   - remote log stops growing for STALL_MIN minutes (the memory monitor writes every 60s)
#   - VM unreachable for UNREACHABLE_MIN minutes
#   - wall-clock cap MAX_HOURS
#
# Run inside tmux on awsg4:
#   tmux new -s ltx-train
#   ./scripts/03_launch_colab_train.sh --steps 500 --save-steps 50

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

PROJECT_DIR="/home/ubuntu/projects/ltx-privacy-swapper"
DATASET="${DATASET:-paired_v1}"                 # dir under data/
DATA_DIR="$PROJECT_DIR/data/$DATASET"
TAR_FILE="$PROJECT_DIR/data/$DATASET.tar.gz"
RUN_NAME="${RUN_NAME:-screen_pii_ic_lora_v1}"   # names local checkpoint dir + final LoRA (no collisions)
INIT_LORA="${INIT_LORA:-}"                      # optional local .safetensors to initialize from
SESSION="ltx-pii-train"
EXTRA_ARGS=("$@")
POLL_SEC="${POLL_SEC:-300}"
STALL_MIN="${STALL_MIN:-30}"
UNREACHABLE_MIN="${UNREACHABLE_MIN:-30}"
MAX_HOURS="${MAX_HOURS:-20}"
STEP_STALL_MIN="${STEP_STALL_MIN:-90}"

REMOTE_LOG="/content/train_run.log"
REMOTE_RC="/content/train.rc"
CKPT_REMOTE="/content/ltx_work/checkpoints/screen_pii_ic_lora_v1/checkpoints"
CKPT_LOCAL="$PROJECT_DIR/checkpoints/intermediate_$RUN_NAME"
LOCAL_RUN_LOG="$PROJECT_DIR/checkpoints/remote_train_run.log"

cd "$PROJECT_DIR"

if [[ ! -f "$DATA_DIR/metadata.json" ]]; then
  echo "ERROR: $DATA_DIR/metadata.json not found. Run 01_generate_pairs.py first."
  exit 1
fi

# Every colab call is time-bounded so nothing can hang forever.
c() {  # c <timeout_sec> <colab args...>
  local t="$1"; shift
  timeout --kill-after=30 "$t" colab "$@"
}

echo "=== 1. Packing dataset archive ($TAR_FILE) ==="
tar -czf "$TAR_FILE" -C "$PROJECT_DIR/data" "$DATASET"
ls -lh "$TAR_FILE"

# Pull any not-yet-downloaded step_XXXXX/weights.safetensors via the file API.
backup_checkpoints() {
  local steps s
  steps="$(c 120 ls -s "$SESSION" "$CKPT_REMOTE" 2>/dev/null | grep -oE '^step_[0-9]+' | sort -u || true)"
  for s in $steps; do
    if [[ ! -s "$CKPT_LOCAL/$s.safetensors" ]]; then
      mkdir -p "$CKPT_LOCAL"
      if c 1200 download -s "$SESSION" "$CKPT_REMOTE/$s/weights.safetensors" "$CKPT_LOCAL/$s.safetensors.part" >/dev/null 2>&1; then
        mv "$CKPT_LOCAL/$s.safetensors.part" "$CKPT_LOCAL/$s.safetensors"
        echo "[backup] Saved $CKPT_LOCAL/$s.safetensors ($(du -h "$CKPT_LOCAL/$s.safetensors" | cut -f1))"
      fi
    fi
  done
}

PROVISIONED=""
cleanup() {
  local rc=$?
  set +e
  echo ""
  if [[ -n "$PROVISIONED" ]]; then
    echo "=== Final log + checkpoint backup before stopping ==="
    c 300 download -s "$SESSION" "$REMOTE_LOG" "$LOCAL_RUN_LOG" >/dev/null 2>&1
    backup_checkpoints
  fi
  echo "=== Auto-Stop: Releasing Colab GPU session ($SESSION) ==="
  c 180 stop -s "$SESSION" || c 180 stop -s "$SESSION"
  c 120 sessions
  c 120 usage
  echo "Launcher exit code: $rc"
}
trap cleanup EXIT
trap 'echo "Interrupted."; exit 130' INT TERM HUP

echo "=== 2. Provisioning Colab GPU (auto-retry loop, preferred: ${COLAB_GPU:-A100/G4/L4}) ==="
if [[ -n "${COLAB_GPU:-}" ]]; then
  read -r -a CANDIDATES <<< "$COLAB_GPU"
else
  CANDIDATES=("A100" "G4" "L4")
fi

MAX_ROUNDS="${COLAB_MAX_ROUNDS:-30}"
for (( round = 1; round <= MAX_ROUNDS; round++ )); do
  for g in "${CANDIDATES[@]}"; do
    echo "[Round $round/$MAX_ROUNDS] Trying GPU: $g..."
    if COLAB_CLI_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=5 c 600 new -s "$SESSION" --gpu "$g"; then
      PROVISIONED="$g"
      break 2
    fi
    echo "GPU $g unavailable right now, trying next candidate..."
  done
  if (( round < MAX_ROUNDS )); then
    echo "All candidate GPUs busy. Sleeping 30s before round $((round + 1))..."
    sleep 30
  fi
done

if [[ -z "$PROVISIONED" ]]; then
  echo "ERROR: Could not provision any GPU from (${CANDIDATES[*]}) after $MAX_ROUNDS rounds."
  exit 1
fi

echo "=== Provisioned GPU: $PROVISIONED ==="
c 60 url -s "$SESSION" || true

if [[ "${MOUNT_DRIVE:-0}" == "1" ]]; then
  echo "=== 3. Mounting Google Drive (interactive approval required) ==="
  colab drivemount -s "$SESSION" /content/drive || echo "Warning: Drive mount skipped; saving locally in /content."
else
  echo "=== 3. Skipping interactive Drive mount (headless mode; set MOUNT_DRIVE=1 to enable) ==="
fi

echo "=== 4. Uploading dataset + training script ==="
up() { timeout --kill-after=30 1800 uv run python "$PROJECT_DIR/scripts/colab_upload.py" "$SESSION" "$1" "$2"; }
up "$TAR_FILE" /content/dataset.tar.gz
EXTRA_ARGS+=(--dataset-tar /content/dataset.tar.gz)
if [[ -n "$INIT_LORA" ]]; then
  up "$INIT_LORA" /content/init_lora/checkpoints/step_00000/weights.safetensors
  EXTRA_ARGS+=(--init-lora-dir /content/init_lora)
fi
c 300 upload -s "$SESSION" "$PROJECT_DIR/scripts/03_train_ic_lora_colab.py" /content/03_train_ic_lora_colab.py

if [[ -f "$HOME/.secrets" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$HOME/.secrets"
  set +a
fi
HF_TOKEN_VAL="${HF_TOKEN:-${HUGGINGFACE_HUB_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
if [[ -z "$HF_TOKEN_VAL" && -f "$HOME/.cache/huggingface/token" ]]; then
  HF_TOKEN_VAL="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
fi
ENV_FLAGS=()
if [[ -n "$HF_TOKEN_VAL" ]]; then
  ENV_FLAGS+=(--env "HF_TOKEN=$HF_TOKEN_VAL")
fi

echo "=== 5. Starting DETACHED trainer on Colab ($PROVISIONED) ==="
sleep 3
ARGS_STR="${EXTRA_ARGS[*]:-}"
STARTED=0
for attempt in 1 2 3; do
  if c 180 exec -s "$SESSION" --timeout 120 "${ENV_FLAGS[@]}" <<PYEOF
import os, shlex, subprocess, sys
from pathlib import Path
if Path("$REMOTE_LOG").exists():
    print("Trainer already started; not launching twice.")
else:
    args = " ".join(shlex.quote(a) for a in "${ARGS_STR}".split() if a)
    cmd = f"{shlex.quote(sys.executable)} -u /content/03_train_ic_lora_colab.py {args} > $REMOTE_LOG 2>&1; echo \$? > $REMOTE_RC"
    p = subprocess.Popen(["bash", "-c", cmd], start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ))
    print(f"Detached trainer started (pid {p.pid})")
PYEOF
  then
    STARTED=1
    break
  fi
  echo "exec attempt $attempt failed; retrying in 20s..."
  sleep 20
done
# Confirm via file API that the job really exists (exec output can be lost even when the code ran).
sleep 30
if ! c 120 ls -s "$SESSION" /content 2>/dev/null | grep -q "train_run.log"; then
  echo "ERROR: trainer did not start on the VM (no $REMOTE_LOG; exec started=$STARTED)."
  exit 1
fi

echo "=== 6. Monitoring (poll ${POLL_SEC}s, stall ${STALL_MIN}m, unreachable ${UNREACHABLE_MIN}m, cap ${MAX_HOURS}h) ==="
START_TS=$(date +%s)
LAST_GROWTH_TS=$START_TS
LAST_OK_TS=$START_TS
LAST_SIZE=0
LAST_STEP_TS=$START_TS
TRAINING_STARTED=0
TMP_LOG="$(mktemp)"
: > "$LOCAL_RUN_LOG"
while true; do
  sleep "$POLL_SEC"
  NOW=$(date +%s)
  # Keep-alive: a trivial cell execution so the runtime never looks idle.
  c 150 exec -s "$SESSION" --timeout 60 <<<'print("keepalive")' >/dev/null 2>&1 || echo "[poll] keepalive exec failed (non-fatal)"

  if c 300 download -s "$SESSION" "$REMOTE_LOG" "$TMP_LOG" >/dev/null 2>&1; then
    LAST_OK_TS=$NOW
    SIZE=$(stat -c %s "$TMP_LOG")
    if (( SIZE > LAST_SIZE )); then
      if tail -c +$((LAST_SIZE + 1)) "$TMP_LOG" | grep -qE 'Starting training|Step [0-9]+/[0-9]+'; then
        LAST_STEP_TS=$NOW
        TRAINING_STARTED=1
      fi
      tail -c +$((LAST_SIZE + 1)) "$TMP_LOG" | tee -a "$LOCAL_RUN_LOG" | grep -vE '^\[mem\]' || true
      grep '^\[mem\]' "$TMP_LOG" | tail -1 || true
      LAST_SIZE=$SIZE
      LAST_GROWTH_TS=$NOW
    fi
  else
    echo "[poll] log download failed (VM unreachable for $(( (NOW - LAST_OK_TS) / 60 ))m)"
  fi

  backup_checkpoints || true

  if c 120 ls -s "$SESSION" /content 2>/dev/null | grep -q "train.rc"; then
    c 120 download -s "$SESSION" "$REMOTE_RC" "$TMP_LOG.rc" >/dev/null 2>&1 || true
    TRAIN_RC="$(tr -d '[:space:]' < "$TMP_LOG.rc" 2>/dev/null || echo '?')"
    echo "=== Trainer finished on VM with exit code: $TRAIN_RC ==="
    break
  fi
  if (( NOW - LAST_GROWTH_TS > STALL_MIN * 60 )); then
    echo "WATCHDOG: remote log has not grown for ${STALL_MIN}m -> stopping."
    exit 2
  fi
  if (( TRAINING_STARTED )) && (( NOW - LAST_STEP_TS > STEP_STALL_MIN * 60 )); then
    echo "WATCHDOG: no new 'Step N/M' line for ${STEP_STALL_MIN}m (train.py hung?) -> stopping."
    exit 5
  fi
  if (( NOW - LAST_OK_TS > UNREACHABLE_MIN * 60 )); then
    echo "WATCHDOG: VM unreachable for ${UNREACHABLE_MIN}m -> stopping."
    exit 3
  fi
  if (( NOW - START_TS > MAX_HOURS * 3600 )); then
    echo "WATCHDOG: wall-clock cap ${MAX_HOURS}h reached -> stopping (checkpoints are backed up)."
    exit 4
  fi
done

echo "=== 7. Downloading final LoRA back to awsg4 ==="
mkdir -p "$PROJECT_DIR/checkpoints"
c 300 download -s "$SESSION" /content/precomputed_cache.tar.gz "$PROJECT_DIR/data/precomputed_cache_${PROVISIONED}.tar.gz" >/dev/null 2>&1 || true
c 1200 download -s "$SESSION" /content/latest_screen_pii_ic_lora.safetensors "$PROJECT_DIR/checkpoints/$RUN_NAME.safetensors" \
  || echo "Note: no final export; use the newest checkpoints/intermediate/step_*.safetensors."

echo "=== Done! Cleanup trap will now stop the GPU. ==="
[[ "${TRAIN_RC:-1}" == "0" ]]
