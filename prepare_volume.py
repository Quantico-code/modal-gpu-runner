"""Prepare a fresh Modal workspace for Rune 1 benchmarking (CPU only, no GPU).

Downloads (once) onto the runner-work volume everything the GPU jobs expect:

  /work/checkpoints/pass1/merged               the 16-bit Rune 1 merge
                                               (quantilimited/rune-1-bf16)
  /work/qwen4_35b_a3b_deep_coding_400k.jsonl.gz  the 400k deep-coding dataset
  /work/holdout_split.json                     its 8k holdout split

Run with: modal run prepare_volume.py
"""

import modal

app = modal.App("prepare-rune")

volume = modal.Volume.from_name("runner-work", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub")

WORK = "/work"
MODEL_REPO = "quantilimited/rune-1-bf16"
DATASET_REPO = "quantilimited/qwen4-deep-coding-400k"
MODEL_DIR = f"{WORK}/checkpoints/pass1/merged"


@app.function(
    image=image,
    volumes={WORK: volume},
    secrets=[hf_secret],
    cpu=2,
    memory=8192,
    timeout=60 * 60 * 4,
)
def prepare() -> str:
    import os
    import shutil
    from pathlib import Path

    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not available in the container")

    target = Path(MODEL_DIR)
    if (target / "config.json").exists() and (target / "model.safetensors.index.json").exists():
        print(f"[prepare] model already present: {target}", flush=True)
    else:
        print(f"[prepare] downloading {MODEL_REPO} -> {target} ...", flush=True)
        snapshot_download(MODEL_REPO, local_dir=str(target), token=token)
        print(f"[prepare] model saved: {target}", flush=True)

    files = [
        f
        for f in list_repo_files(DATASET_REPO, repo_type="dataset", token=token)
        if not f.endswith(".gitattributes") and not f.endswith("/")
    ]
    for name in files:
        dest = Path(WORK) / name.split("/")[-1]
        if dest.exists():
            print(f"[prepare] dataset already present: {dest}", flush=True)
            continue
        print(f"[prepare] downloading {DATASET_REPO}/{name} ...", flush=True)
        local = hf_hub_download(
            repo_id=DATASET_REPO,
            filename=name,
            repo_type="dataset",
            token=token,
            local_dir=f"{WORK}/_dataset_dl",
        )
        shutil.move(local, dest)
        print(f"[prepare] saved {dest} ({dest.stat().st_size:,} bytes)", flush=True)

    volume.commit()
    return f"ready: {MODEL_DIR}, {', '.join(str(Path(WORK) / f.split('/')[-1]) for f in files)}"


@app.local_entrypoint()
def main():
    print(prepare.remote())
