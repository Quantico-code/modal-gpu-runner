#!/usr/bin/env bash
# Startup script for a Google Cloud GPU VM that continues QLoRA training.
#
# Attach it as the instance's "startup script" (metadata key: startup-script).
# Everything the run needs lives on the persistent disk mounted at /mnt/work,
# so a preempted/spot VM can be recreated and simply pick up where it stopped.
#
# What it does, in order:
#   1. mounts the persistent disk at /mnt/work (formats it on first boot)
#   2. installs the training stack into a venv on that disk (once)
#   3. fetches train_qlora.py from GitHub so the VM always runs the current code
#   4. fetches the dataset from the private HF dataset repo
#   5. trains, resuming from the newest checkpoint if there is one, otherwise
#      continuing from the already-trained BF16 model
#   6. merges to BF16, publishes to HF, and shuts the VM down
#
# Configure with instance metadata (only hf-token is required):
#   hf-token          Hugging Face token with read+write
#   dataset-repo      default quantilimited/qwen4-deep-coding-400k
#   base-model        default quantilimited/qwen4-35b-a3b-deep-coding
#   publish-repo      default quantilimited/qwen4-35b-a3b-deep-coding
#   subset-records    examples per pass (default 8000)
#   subset-offset     skip this many non-holdout records first (default 4000)
#   epochs            default 2
#   max-hours         hard stop for one training pass (default 20)
#   shutdown          "false" to leave the VM running (default true)
set -euo pipefail

# Log to the boot disk first: /mnt/work does not exist until the disk is mounted.
LOG=/var/log/train.log
exec > >(tee -a "$LOG") 2>&1
echo "=== startup $(date -u +%FT%TZ) ==="

meta() { curl -fsS -H 'Metadata-Flavor: Google' \
  "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" 2>/dev/null || true; }

HF_TOKEN=$(meta hf-token)
DATASET_REPO=$(meta dataset-repo); DATASET_REPO=${DATASET_REPO:-quantilimited/qwen4-deep-coding-400k}
BASE_MODEL=$(meta base-model);     BASE_MODEL=${BASE_MODEL:-quantilimited/qwen4-35b-a3b-deep-coding}
PUBLISH_REPO=$(meta publish-repo); PUBLISH_REPO=${PUBLISH_REPO:-quantilimited/qwen4-35b-a3b-deep-coding}
SUBSET_RECORDS=$(meta subset-records); SUBSET_RECORDS=${SUBSET_RECORDS:-8000}
SUBSET_OFFSET=$(meta subset-offset);   SUBSET_OFFSET=${SUBSET_OFFSET:-4000}
EPOCHS=$(meta epochs);                 EPOCHS=${EPOCHS:-2}
MAX_HOURS=$(meta max-hours);           MAX_HOURS=${MAX_HOURS:-20}
SHUTDOWN=$(meta shutdown);             SHUTDOWN=${SHUTDOWN:-true}

if [ -z "$HF_TOKEN" ]; then
  echo "FATAL: instance metadata 'hf-token' is not set" >&2
  exit 1
fi
export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=offline PYTHONUNBUFFERED=1

# --------------------------------------------------------------------------
# 1. Persistent disk at /mnt/work
# --------------------------------------------------------------------------
ROOT_DISK=$(lsblk -no PKNAME "$(findmnt -no SOURCE /)" 2>/dev/null | head -1)
DISK_DEV=""
for dev in $(lsblk -dpno NAME,TYPE | awk '$2=="disk"{print $1}'); do
  [ "$(basename "$dev")" = "$ROOT_DISK" ] && continue
  DISK_DEV="$dev"
done

if ! mountpoint -q /mnt/work; then
  mkdir -p /mnt/work
  if [ -n "$DISK_DEV" ]; then
    if ! blkid "$DISK_DEV" >/dev/null 2>&1; then
      echo "[disk] formatting $DISK_DEV"
      mkfs.ext4 -m 0 -F "$DISK_DEV"
    fi
    echo "[disk] mounting $DISK_DEV at /mnt/work"
    mount -o discard,defaults "$DISK_DEV" /mnt/work
    grep -q '/mnt/work' /etc/fstab || \
      echo "$DISK_DEV /mnt/work ext4 discard,defaults,nofail 0 2" >> /etc/fstab
  else
    echo "[disk] no extra disk found; keeping everything on the boot disk"
  fi
fi
mkdir -p /mnt/work/hf /mnt/work/torch /mnt/work/checkpoints /mnt/work/output /mnt/work/code
export HF_HOME=/mnt/work/hf TORCH_HOME=/mnt/work/torch
# Re-open the log on the persistent disk now that it exists.
LOG=/mnt/work/train.log
exec > >(tee -a "$LOG") 2>&1

# --------------------------------------------------------------------------
# 2. Python environment (built once, reused on every reboot)
# --------------------------------------------------------------------------
VENV=/mnt/work/venv
if [ ! -x "$VENV/bin/python" ]; then
  echo "[env] creating venv"
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip git curl >/dev/null
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip

if [ ! -f /mnt/work/.stack-installed ]; then
  echo "[env] installing the training stack (takes a while, once)"
  # Same order as the Modal image: unsloth first (it caps transformers), then
  # the transformers release that knows Qwen4-35B-A3B, then trl, then the git
  # builds of unsloth/unsloth-zoo.
  pip install -q unsloth
  pip install -q "transformers==5.27.0" tiktoken datasets
  pip install -q --no-deps "trl==1.15.0"
  pip install -q --no-deps --force-reinstall \
    "unsloth @ git+https://github.com/unslothai/unsloth" \
    "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo"
  pip install -q causal-conv1d || echo "[env] causal-conv1d unavailable; reference implementation will be used"
  pip install -q huggingface_hub
  touch /mnt/work/.stack-installed
fi
python -c "import torch; print('[env] torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi || true

# --------------------------------------------------------------------------
# 3. Current training code
# --------------------------------------------------------------------------
TRAIN_PY=/mnt/work/code/train_qlora.py
RAW=https://raw.githubusercontent.com/Quantico-code/modal-gpu-runner/main/train_qlora.py
if curl -fsS "$RAW" -o "$TRAIN_PY.new"; then
  mv "$TRAIN_PY.new" "$TRAIN_PY"
  echo "[code] fetched train_qlora.py from GitHub"
elif [ -f "$TRAIN_PY" ]; then
  echo "[code] GitHub fetch failed; using the cached copy"
else
  echo "FATAL: no train_qlora.py available" >&2
  exit 1
fi

# --------------------------------------------------------------------------
# 4. Dataset
# --------------------------------------------------------------------------
DATASET=/mnt/work/qwen4_35b_a3b_deep_coding_400k.jsonl.gz
if [ ! -s "$DATASET" ]; then
  echo "[data] downloading $DATASET_REPO"
  python - "$DATASET_REPO" "$DATASET" <<'PY'
import os, shutil, sys
from huggingface_hub import hf_hub_download, list_repo_files
repo, dest = sys.argv[1], sys.argv[2]
token = os.environ["HF_TOKEN"]
files = [f for f in list_repo_files(repo, repo_type="dataset", token=token)
         if f.endswith((".jsonl.gz", ".jsonl"))]
if not files:
    sys.exit(f"no .jsonl(.gz) file in {repo}")
src = hf_hub_download(repo_id=repo, filename=files[0], repo_type="dataset",
                      token=token, local_dir="/mnt/work/_dl")
shutil.move(src, dest)
print(f"[data] saved {dest} ({os.path.getsize(dest):,} bytes)")
PY
fi

# --------------------------------------------------------------------------
# 5. Train — resume a checkpoint if one exists, else continue from the BF16 model
# --------------------------------------------------------------------------
OUT=/mnt/work/checkpoints/pass1
mkdir -p "$OUT"
TIMEOUT_SECONDS=$(( MAX_HOURS * 3600 ))

if python - "$OUT" <<'PY'
import sys, pathlib
out = pathlib.Path(sys.argv[1])
found = any(p.is_dir() and (p / "trainer_state.json").exists() for p in out.glob("checkpoint-*"))
sys.exit(0 if found else 1)
PY
then
  echo "[train] resuming from the newest checkpoint in $OUT"
  MODEL_ARGS=(--model Qwen/Qwen4-35B-A3B)
else
  echo "[train] no checkpoint yet: continuing from the trained BF16 model $BASE_MODEL"
  MODEL_ARGS=(--model "$BASE_MODEL")
  # A fresh LoRA on the merged model needs its own output dir, otherwise the
  # script would try to resume from an unrelated checkpoint.
  OUT=/mnt/work/checkpoints/continue
  mkdir -p "$OUT"
fi

python "$TRAIN_PY" \
  --dataset "$DATASET" \
  "${MODEL_ARGS[@]}" \
  --output-dir "$OUT" \
  --artifact-dir /mnt/work/output \
  --split-file /mnt/work/holdout_split.json \
  --subset-records "$SUBSET_RECORDS" \
  --subset-offset "$SUBSET_OFFSET" \
  --epochs "$EPOCHS" \
  --timeout-seconds "$TIMEOUT_SECONDS" \
  --save-seconds 1500 \
  --merge-method merged_16bit \
  --merge-on-stop

# --------------------------------------------------------------------------
# 6. Publish, then stop paying for the GPU
# --------------------------------------------------------------------------
MERGED="$OUT/merged"
if [ -d "$MERGED" ]; then
  echo "[publish] uploading $MERGED -> $PUBLISH_REPO"
  python - "$MERGED" "$PUBLISH_REPO" <<'PY'
import os, sys
from huggingface_hub import HfApi, create_repo
src, repo = sys.argv[1], sys.argv[2]
token = os.environ["HF_TOKEN"]
create_repo(repo, repo_type="model", private=True, exist_ok=True, token=token)
HfApi(token=token).upload_folder(folder_path=src, repo_id=repo, repo_type="model",
                                 token=token, delete_patterns=["*"])
print(f"[publish] https://huggingface.co/{repo}")
PY
else
  echo "[publish] no merged model at $MERGED; nothing uploaded"
fi

echo "=== finished $(date -u +%FT%TZ) ==="
if [ "$SHUTDOWN" = "true" ]; then
  echo "[vm] shutting down"
  sync
  shutdown -h +1
fi
