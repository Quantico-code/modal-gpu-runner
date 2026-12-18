"""Merge Rune 2's LoRA into the Rune 1 BF16 merge on the CPU and push it to HF.

No GPU: runs on a CPU-only Modal container that loads the Rune 1 merge
(/work/checkpoints/pass1/merged, BF16) on the CPU, applies the LoRA adapter
saved by the 8-GPU training run, merges it into the weights, saves the merged
model to /work/checkpoints/pass2/merged_bf16, commits the volume, then creates
the new Hugging Face repo (default quantilimited/rune-2) and uploads it.

Run with: modal run merge_rune2_cpu.py --repo-id quantilimited/rune-2
"""

import modal

app = modal.App("merge-rune2-cpu")

volume = modal.Volume.from_name("runner-work", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers==5.27.0",
        "peft",
        "safetensors",
        "huggingface_hub",
        "tiktoken",
        "accelerate",
    )
)

BASE = "/work/checkpoints/pass1/merged"
TRAIN_OUT = "/work/checkpoints/pass2"
OUT = "/work/checkpoints/pass2/merged_bf16"


@app.function(
    image=image,
    volumes={"/work": volume},
    secrets=[hf_secret],
    cpu=32,
    memory=245760,
    timeout=60 * 60 * 3,
    env={"HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"},
)
def merge_and_push(adapter_dir: str = "", repo_id: str = "quantilimited/rune-2") -> str:
    import os
    import pathlib
    import time

    import torch
    from huggingface_hub import HfApi, create_repo
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:  # older transformers
        from transformers import AutoModelForVision2Seq as AutoVLM

    t0 = time.time()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not available in the container")

    def log(msg: str) -> None:
        print(f"[merge] {msg} t={time.time() - t0:.0f}s", flush=True)

    # Resolve the adapter directory: explicit path, or the newest checkpoint.
    if not adapter_dir:
        out = pathlib.Path(TRAIN_OUT)
        candidates = []
        final = out / "checkpoint-final"
        if final.exists():
            candidates.append(final)
        candidates += sorted(out.glob("checkpoint-*"))
        for cand in reversed(candidates):
            if (cand / "adapter_config.json").exists() or (cand / "adapter_model.safetensors").exists():
                adapter_dir = str(cand)
                break
    if not adapter_dir:
        raise RuntimeError("no adapter checkpoint found under /work/checkpoints/pass2")
    log(f"adapter: {adapter_dir}")
    if not pathlib.Path(adapter_dir).exists():
        # checkpoint-final may be a dangling symlink in the git-like volume.
        raise RuntimeError(f"adapter dir does not exist: {adapter_dir}")

    config = AutoConfig.from_pretrained(BASE, trust_remote_code=True)
    model_cls = AutoVLM if hasattr(config, "vision_config") else AutoModelForCausalLM
    log(f"loading base on CPU: {BASE} ({model_cls.__name__})")
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    model = model_cls.from_pretrained(BASE, dtype=torch.bfloat16, trust_remote_code=True)
    log("base loaded; attaching adapter")

    model = PeftModel.from_pretrained(model, adapter_dir)
    log("merging adapter into weights")
    model = model.merge_and_unload()
    log("saving merged model")
    out = pathlib.Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    try:
        tokenizer.save_pretrained(str(out))
    except Exception:  # noqa: BLE001
        pass
    volume.commit()
    log("merged saved; uploading to HF")

    api = HfApi(token=token)
    create_repo(repo_id, repo_type="model", private=False, exist_ok=True, token=token)
    api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="model", token=token)
    log(f"uploaded to https://huggingface.co/{repo_id}")
    return f"uploaded {out} -> {repo_id}"


@app.local_entrypoint()
def main(adapter_dir: str = "", repo_id: str = "quantilimited/rune-2"):
    print(merge_and_push.remote(adapter_dir, repo_id))
