"""Update quantilimited/rune-2's model card (README.md) from the repo copy."""

import urllib.request

SRC = "https://raw.githubusercontent.com/Quantico-code/modal-gpu-runner/main/rune2_card.md"
card = urllib.request.urlopen(SRC).read().decode("utf-8")

from huggingface_hub import HfApi
import os

api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_file(
    path_or_fileobj=card.encode("utf-8"),
    path_in_repo="README.md",
    repo_id="quantilimited/rune-2",
    repo_type="model",
)
print("[card] README.md updated on quantilimited/rune-2", flush=True)
