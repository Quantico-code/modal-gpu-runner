"""Run a pasted Python script on an A100-80GB with a persistent volume.

Used by the "Run script on A100" GitHub Actions workflow: the script text is
written to a file, pip dependencies are installed at runtime, and the script
runs with its stdout/stderr streamed to the Actions logs.

Anything the script saves under /work/output is fetched back afterwards and
uploaded as a workflow artifact. The volume persists between runs, so it can
also be used as scratch space for large downloads (models, datasets...).
"""

import os
import pathlib
import subprocess
import sys

import modal

app = modal.App("script-runner")

volume = modal.Volume.from_name("runner-work", create_if_missing=True)
# Volumes grow as needed and cost $0.09/GiB/month; 1 TiB/month is free.

# Injects HF_TOKEN into the container (managed in the Modal dashboard),
# so scripts can authenticate with Hugging Face without any token in code.
hf_secret = modal.Secret.from_name("huggingface-secret")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
    "huggingface_hub",
).pip_install("unsloth")

WORK = pathlib.Path("/work")
OUTPUT_DIR = WORK / "output"


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={str(WORK): volume},
    secrets=[hf_secret],
    timeout=60 * 60 * 6,  # hard cap of 6 hours per run
    memory=32768,
    env={
        # Keep model/data caches on the persistent volume so big downloads
        # (Hugging Face weights, torch caches...) survive between runs.
        "HF_HOME": "/work/hf",
        "TORCH_HOME": "/work/torch",
        "GRADIO_CACHE": "/work/gradio",
        # Never block on interactive logins or slow tokenizers.
        "WANDB_MODE": "offline",
        "TOKENIZERS_PARALLELISM": "false",
    },
)
def run_script(script: str, packages: str = "", hf_token: str = "", extra_args: str = "") -> str:
    WORK.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
    print("HF_TOKEN in container:", bool(os.environ.get("HF_TOKEN")))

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
    proc = subprocess.run(cmd, cwd=str(WORK), env=env)
    volume.commit()

    if proc.returncode != 0:
        raise RuntimeError(f"script exited with code {proc.returncode}")

    saved = sorted(p.relative_to(OUTPUT_DIR) for p in OUTPUT_DIR.rglob("*") if p.is_file())
    return "Saved to /work/output: " + (", ".join(map(str, saved)) or "(nothing)")


def _auto_install(script: str) -> None:
    """Detect the script's third-party imports and pip-install them."""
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
    names = sorted(
        alias.get(m, m)
        for m in mods
        if m not in stdlib and m != "__future__" and not m.startswith("_")
    )
    if names:
        print("Auto-installing detected packages:", " ".join(names), flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", *names],
            check=True,
        )


@app.local_entrypoint()
def main(script_path: str, packages: str = "", extra_args: str = ""):
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        print("Note: no HF_TOKEN from GitHub secrets (the Modal huggingface-secret still applies)")
    result = run_script.remote(
        pathlib.Path(script_path).read_text(), packages, hf_token, extra_args
    )
    print(result)
