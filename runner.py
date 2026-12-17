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

image = modal.Image.debian_slim(python_version="3.11")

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
    },
)
def run_script(script: str, packages: str = "", hf_token: str = "") -> str:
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

    script_path = WORK / "script.py"
    script_path.write_text(script)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run([sys.executable, str(script_path)], cwd=str(WORK), env=env)
    volume.commit()

    if proc.returncode != 0:
        raise RuntimeError(f"script exited with code {proc.returncode}")

    saved = sorted(p.relative_to(OUTPUT_DIR) for p in OUTPUT_DIR.rglob("*") if p.is_file())
    return "Saved to /work/output: " + (", ".join(map(str, saved)) or "(nothing)")


@app.local_entrypoint()
def main(script_path: str, packages: str = ""):
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        print("Note: no HF_TOKEN from GitHub secrets (the Modal huggingface-secret still applies)")
    result = run_script.remote(pathlib.Path(script_path).read_text(), packages, hf_token)
    print(result)
