"""Run a pasted Python script on an A100-80GB with a persistent volume.

Used by the "Run script on A100" GitHub Actions workflow: the script text is
written to a file, pip dependencies are installed at runtime, and the script
runs with its stdout/stderr streamed to the Actions logs.

Anything the script saves under /work/output is fetched back afterwards and
uploaded as a workflow artifact. The volume persists between runs, so it can
also be used as scratch space for large downloads (models, datasets...).
"""

import importlib.util
import os
import pathlib
import subprocess
import sys
import time

import modal

app = modal.App("script-runner")

volume = modal.Volume.from_name("runner-work", create_if_missing=True)
# Volumes grow as needed and cost $0.09/GiB/month; 1 TiB/month is free.

# Injects HF_TOKEN into the container (managed in the Modal dashboard),
# so scripts can authenticate with Hugging Face without any token in code.
hf_secret = modal.Secret.from_name("huggingface-secret")

# GPU count can be raised per dispatch (RUNNER_GPU_COUNT) for scripts that
# shard a >80 GB model across cards with device_map, e.g. the bf16 checks.
_gpu_count = max(1, int(os.environ.get("RUNNER_GPU_COUNT", "1") or 1))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    # Install order mirrors Unsloth's own Qwen4 notebooks: unsloth first (it
    # caps transformers at 5.18), then transformers 5.27, which is the first
    # release that knows Qwen4-35B-A3B's architecture (model_type qwen4_moe).
    .pip_install("unsloth")
    .pip_install("transformers==5.27.0", "tiktoken", "datasets")
    .run_commands(
        "pip install --no-deps trl==1.15.0",
        "pip install --no-deps --force-reinstall "
        "'unsloth @ git+https://github.com/unslothai/unsloth' "
        "'unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo'",
        # Qwen4's Gated DeltaNet layers fall back to a slow reference
        # implementation without causal_conv1d; a fast wheel may not exist for
        # this torch build, so keep it best-effort (the script falls back too).
        "pip install causal-conv1d || echo 'causal-conv1d unavailable; using reference implementation'",
    )
)

WORK = pathlib.Path("/work")
OUTPUT_DIR = WORK / "output"


def _fetch_dataset(repo_id: str) -> None:
    """Download every file of a HF dataset repo onto the volume (by basename)."""
    import shutil as _shutil

    from huggingface_hub import hf_hub_download, list_repo_files

    token = os.environ.get("HF_TOKEN")
    files = [
        f
        for f in list_repo_files(repo_id, repo_type="dataset", token=token)
        if not f.endswith(".gitattributes") and not f.endswith("/")
    ]
    for name in files:
        dest = WORK / name.split("/")[-1]
        if dest.exists():
            print(f"[dataset] already present: {dest}", flush=True)
            continue
        print(f"[dataset] downloading {repo_id}/{name} ...", flush=True)
        local = hf_hub_download(
            repo_id=repo_id,
            filename=name,
            repo_type="dataset",
            token=token,
            local_dir=str(WORK / "_dataset_dl"),
        )
        _shutil.move(local, dest)
        print(f"[dataset] saved {dest} ({dest.stat().st_size:,} bytes)", flush=True)


@app.function(
    image=image,
    gpu=f"A100-80GB:{_gpu_count}",
    volumes={str(WORK): volume},
    secrets=[hf_secret],
    timeout=60 * 60 * 6,  # hard cap of 6 hours per run
    # Extra CPU headroom: the training subprocess saturates the default cores
    # during engram-table gathers and checkpoint hashing, which starves the
    # runner's heartbeat thread and trips Modal's heartbeat deadline
    # (ServiceError: Deadline Exceeded killed two runs). The runner's
    # heartbeat thread needs a core that is never contended.
    cpu=8,
    # Qwen4-35B-A3B carries a ~90 GiB n-gram (engram) table that Unsloth
    # streams from host RAM/disk, so give the container plenty of it.
    memory=65536,
    env={
        # Keep model/data caches on the persistent volume so big downloads
        # (Hugging Face weights, torch caches...) survive between runs.
        "HF_HOME": "/work/hf",
        "TORCH_HOME": "/work/torch",
        "GRADIO_CACHE": "/work/gradio",
        # Never block on interactive logins or slow tokenizers.
        "WANDB_MODE": "offline",
        "TOKENIZERS_PARALLELISM": "false",
        # Cap BLAS/thread pools so the child never saturates all cores.
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    },
)
def run_script(
    script: str,
    packages: str = "",
    hf_token: str = "",
    extra_args: str = "",
    dataset_repo: str = "",
) -> str:
    WORK.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
    print("HF_TOKEN in container:", bool(os.environ.get("HF_TOKEN")))

    if dataset_repo:
        _fetch_dataset(dataset_repo)

    if packages:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", *packages.split()],
            check=True,
        )
    else:
        _auto_install(script)

    script_path = WORK / "script.py"
    script_path.write_text(script)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, str(script_path)]
    if extra_args:
        cmd.extend(extra_args.split())
    # Run the script while periodically committing the volume: without this,
    # a hard kill (credit exhaustion, preemption) would lose every checkpoint
    # the script saved, since uncommitted volume writes vanish with the
    # container.
    proc = subprocess.Popen(cmd, cwd=str(WORK), env=env)
    last_commit = time.time()
    while proc.poll() is None:
        # Poll often so a crashed script frees the GPU straight away, and only
        # commit the volume every 600 s.
        time.sleep(5)
        if time.time() - last_commit >= 600:
            volume.commit()
            last_commit = time.time()
    proc.wait()
    volume.commit()

    if proc.returncode != 0:
        raise RuntimeError(f"script exited with code {proc.returncode}")

    saved = sorted(p.relative_to(OUTPUT_DIR) for p in OUTPUT_DIR.rglob("*") if p.is_file())
    return "Saved to /work/output: " + (", ".join(map(str, saved)) or "(nothing)")


def _auto_install(script: str) -> None:
    """Detect the script's third-party imports and pip-install the missing ones."""
    import ast
    import sys as _sys

    try:
        tree = ast.parse(script)
    except SyntaxError:
        return
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    # flash-attn compiles from source (slow, failure-prone) and the training
    # script falls back to sdpa without it; never auto-install it.
    mods.discard("flash_attn")
    stdlib = set(_sys.stdlib_module_names)
    alias = {
        "sklearn": "scikit-learn",
        "cv2": "opencv-python-headless",
        "PIL": "pillow",
        "yaml": "pyyaml",
        "bs4": "beautifulsoup4",
        "dotenv": "python-dotenv",
        "dateutil": "python-dateutil",
    }
    missing = [
        alias.get(m, m)
        for m in sorted(mods)
        if m not in stdlib
        and m != "__future__"
        and not m.startswith("_")
        # Never reinstall anything the image already provides: pip would
        # happily "fix" transformers/unsloth pins and break the loading of
        # newer architectures.
        and importlib.util.find_spec(m) is None
    ]
    if missing:
        print("Auto-installing missing packages:", " ".join(missing), flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", *missing],
            check=True,
        )


@app.local_entrypoint()
def main(script_path: str, packages: str = "", extra_args: str = "", dataset_repo: str = ""):
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        print("Note: no HF_TOKEN from GitHub secrets (the Modal huggingface-secret still applies)")
    result = run_script.remote(
        pathlib.Path(script_path).read_text(), packages, hf_token, extra_args, dataset_repo
    )
    print(result)
