"""Upload a directory from the runner volume to a Hugging Face repo.

Used by the "Publish to Hugging Face" workflow step: it runs a small CPU
container that mounts the persistent volume and pushes the trained model
with the workspace's huggingface-secret token (never a token in code).
"""

import modal

app = modal.App("hf-publisher")

volume = modal.Volume.from_name("runner-work", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub")


@app.function(image=image, volumes={"/work": volume}, secrets=[hf_secret], timeout=60 * 60 * 4)
def publish(source: str, repo_id: str, repo_type: str = "model", public: bool = False) -> str:
    import os
    from pathlib import Path

    from huggingface_hub import HfApi, create_repo

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not available in the container")
    api = HfApi(token=token)
    create_repo(repo_id, repo_type=repo_type, private=not public, exist_ok=True, token=token)
    src = Path(source)
    if not src.exists():
        return f"source not found on volume: {src} (nothing published)"
    print(f"[publish] uploading {src} -> {repo_id} ({repo_type}) ...", flush=True)
    # Wipe the remote first so each publish is a clean snapshot (stale files
    # from previous merges must not linger next to new shards).
    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type=repo_type,
        token=token,
        delete_patterns=["*"],
    )
    return f"uploaded {src} to https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}"


@app.local_entrypoint()
def main(source: str, repo_id: str, repo_type: str = "model", public: bool = False):
    result = publish.remote(source, repo_id, repo_type, public)
    print(result)
