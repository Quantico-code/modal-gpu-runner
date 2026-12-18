"""Train Rune 2 on the 400k deep-coding dataset with 8 x A100-80GB (DDP).

One Modal container holds all eight GPUs; torchrun launches 8 ranks of
train_qlora.py in DDP.  The run is time-boxed: train_qlora.py stops itself at
--timeout-seconds, saves the checkpoint on the volume, and exits; when the
function returns the container and all 8 GPUs stop.

After that, merge_rune2_cpu.py (CPU only) merges the adapter and pushes to the
new Hugging Face repo -- no GPU is used for the merge or the upload.
"""

import subprocess
import time

import modal

from runner import hf_secret, image as base_image, volume

# train_qlora.py is not mounted into the container automatically; runner.py
# sits next to this module locally but is imported inside the container too.
image = base_image.add_local_file("runner.py", "/root/runner.py").add_local_file(
    "train_qlora.py", "/root/train_qlora.py"
)

app = modal.App("train-rune2")

WORK = "/work"
OUTPUT_DIR = "/work/checkpoints/pass2"


@app.function(
    image=image,
    gpu="A100-80GB:4",
    volumes={WORK: volume},
    secrets=[hf_secret],
    cpu=16,
    memory=131072,
    timeout=60 * 60 * 2,
    env={
        "HF_HOME": "/work/hf",
        "TORCH_HOME": "/work/torch",
        "GRADIO_CACHE": "/work/gradio",
        "WANDB_MODE": "offline",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        # Skip the ~1h full token-stats pass: the time-boxed run needs the
        # budget for training steps, not tokenizing 392k records first.
        "SKIP_TOKEN_STATS": "1",
    },
)
def train(
    timeout_seconds: int = 2280,
    save_seconds: int = 600,
    smoke: bool = False,
    epochs: int = 1,
    warmup_ratio: float = 0.001,
) -> str:
    t0 = time.time()
    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "--master_addr=127.0.0.1",
        "--master_port=29500",
        "/root/train_qlora.py",
        "--model", "/work/checkpoints/pass1/merged",
        "--output-dir", OUTPUT_DIR if not smoke else "/work/checkpoints/pass2_smoke",
        "--timeout-seconds", str(timeout_seconds),
        "--save-seconds", str(save_seconds),
        "--epochs", str(epochs),
        "--warmup-ratio", str(warmup_ratio),
        "--stats-workers", "2",
    ]
    if smoke:
        cmd += ["--smoke", "--smoke-steps", "20", "--smoke-records", "32"]
    print("[train_rune2] " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    last_commit = time.time()
    while proc.poll() is None:
        time.sleep(5)
        if time.time() - last_commit >= 300:
            volume.commit()
            last_commit = time.time()
    proc.wait()
    volume.commit()
    elapsed = time.time() - t0
    print(
        f"[train_rune2] exit={proc.returncode} elapsed={elapsed:.0f}s "
        f"est_cost_usd={elapsed / 60 * 0.388:.2f}",
        flush=True,
    )
    return f"exit={proc.returncode} elapsed={elapsed:.0f}s"


@app.local_entrypoint()
def main(
    timeout_seconds: int = 2280,
    save_seconds: int = 600,
    smoke: bool = False,
):
    print(train.remote(timeout_seconds, save_seconds, smoke))
