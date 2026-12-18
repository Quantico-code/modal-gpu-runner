"""Train Rune 2 in 16-bit (bf16) on the 400k deep-coding dataset.

The user wants the model *trained* at bf16, not on a 4-bit quantized base.
The bf16 base of Rune 1 is ~107 GiB, which cannot fit on a single 80 GB A100,
so full DDP is impossible: instead ONE process loads the base with
device_map="auto", which shards it across every GPU in the container (model
parallel, single data stream).  More GPUs therefore do not add throughput,
only cost -- so this runs on 2 x A100-80GB, the cheapest configuration that
fits 107 GiB of weights plus activations and LoRA state.

train_qlora.py stops itself at --timeout-seconds, saves the resumable
checkpoint (adapter) on the volume, and exits; when the function returns the
container and both GPUs stop.  After that, merge_rune2_cpu.py (CPU only)
merges the adapter into the bf16 base and pushes to the new Hugging Face repo
-- no GPU is used for the merge or the upload.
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
OUTPUT_DIR = "/work/checkpoints/pass2b"


@app.function(
    image=image,
    gpu="A100-80GB:2",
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
        # Fewer fragmentation-driven OOMs when PEFT adds adapters on top of a
        # nearly full 80 GB card.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        # Rebalance the bf16 split.  The lm_head (and so the logits and the
        # loss) lands on whichever card the first-fit fill ends on: give the
        # tail card more room so the 4 GB logits + CE + dlogits fit there.
        "MAX_MEMORY_MAP": "0=50GiB,1=58GiB",
        # Skip the ~1h full token-stats pass: the time-boxed run needs the
        # budget for training steps, not tokenizing 392k records first.
        "SKIP_TOKEN_STATS": "1",
    },
)
def train(
    timeout_seconds: int = 2400,
    save_seconds: int = 600,
    smoke: bool = False,
    smoke_steps: int = 4,
    epochs: int = 1,
    warmup_ratio: float = 0.001,
    lr: float = 2e-5,
    lora_targets: str = "attention",
) -> str:
    t0 = time.time()
    # Single process (no torchrun): the bf16 base is sharded across both GPUs
    # by device_map="auto" inside one process.
    cmd = [
        "python",
        "/root/train_qlora.py",
        "--model", "/work/checkpoints/pass1/merged",
        "--output-dir", OUTPUT_DIR if not smoke else "/work/checkpoints/pass2_smoke",
        "--backend", "transformers",
        "--precision", "bf16",
        # Unpacked rows are single records; with sdpa (no flash-attn in this
        # image) keep the sequence length at 8192 so attention stays cheap.
        "--max-seq-len", "8192",
        # Smoke #14: even with zero-init LoRA (B=0) and lr 2e-5, step 1's loss
        # was 59606 -- the model outputs are garbage before any update, which
        # points at the LoRA wrapped around the fused MoE expert parameters
        # (target_parameters). attention-only skips that path.
        "--lora-targets", lora_targets,
        # Smoke #12 diverged (loss 2.5e8, entropy nan) at the cycle-1 lr of
        # 1e-4: bf16 adapters are far coarser than the fp32 ones the 4-bit
        # run used, so start 5x gentler and watch every step.
        "--lr", str(lr),
        "--logging-steps", "1",
        "--timeout-seconds", str(timeout_seconds),
        "--save-seconds", str(save_seconds),
        "--epochs", str(epochs),
        "--warmup-ratio", str(warmup_ratio),
        "--stats-workers", "2",
    ]
    if smoke:
        cmd += ["--smoke", "--smoke-steps", str(smoke_steps), "--smoke-records", "32"]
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
        f"est_cost_usd={elapsed / 60 * 0.113:.2f}",
        flush=True,
    )
    return f"exit={proc.returncode} elapsed={elapsed:.0f}s"


@app.local_entrypoint()
def main(
    timeout_seconds: int = 2400,
    save_seconds: int = 600,
    smoke: bool = False,
    smoke_steps: int = 4,
    lr: float = 2e-5,
    lora_targets: str = "attention",
):
    print(
        train.remote(
            timeout_seconds=timeout_seconds,
            save_seconds=save_seconds,
            smoke=smoke,
            smoke_steps=smoke_steps,
            epochs=1,
            warmup_ratio=0.001,
            lr=lr,
            lora_targets=lora_targets,
        )
    )
