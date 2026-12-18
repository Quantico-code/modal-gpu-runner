"""Cheap diagnostic for the Rune 1 16-bit merge (no weights loaded).

Prints the tensor names and shapes that make up the big tables and the real
module tree of the model, so the eval script can target the right modules
for the device map. Runs in a few seconds on the A100.
"""

import json
import os
import pathlib

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
import transformers
import accelerate
import bitsandbytes

print(
    f"[diag] transformers={transformers.__version__} accelerate={accelerate.__version__} "
    f"bitsandbytes={bitsandbytes.__version__} torch={torch.__version__}",
    flush=True,
)

MODEL = pathlib.Path("/work/checkpoints/pass1/merged")
idx = json.loads((MODEL / "model.safetensors.index.json").read_text())
wm = idx["weight_map"]
ngram = [k for k in wm if "ngram" in k.lower()]
print(f"[diag] {len(wm)} tensors total, {len(ngram)} ngram tensors", flush=True)
print(f"[diag] ngram sample: {ngram[:2]}", flush=True)

from safetensors import safe_open


def shape_of(name):
    with safe_open(str(MODEL / wm[name]), framework="pt", device="cpu") as fh:
        return tuple(fh.get_slice(name).get_shape()), fh.get_slice(name).get_dtype()


for name in ngram[:1] + [
    "model.language_model.layers.1.mlp.experts.gate_up_proj",
    "model.language_model.layers.1.mlp.experts.down_proj",
    "model.language_model.embed_tokens.weight",
]:
    try:
        print(f"[diag] shape {name}: {shape_of(name)}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[diag] shape {name}: failed {type(exc).__name__}: {exc}", flush=True)

from transformers import AutoConfig, AutoModelForImageTextToText

config = AutoConfig.from_pretrained(str(MODEL), trust_remote_code=True)
print(f"[diag] config class {type(config).__name__} model_type={config.model_type}", flush=True)

with torch.device("meta"):
    model = AutoModelForImageTextToText.from_config(config)
print(f"[diag] model class {type(model).__name__}", flush=True)

names = [n for n, _ in model.named_modules()]
print(f"[diag] {len(names)} modules", flush=True)
print(f"[diag] top modules: {names[:25]}", flush=True)
hits = [n for n in names if "ngram" in n.lower()]
print(f"[diag] ngram modules ({len(hits)}): {hits[:6]}", flush=True)
ple = [n for n in names if ".ple" in n.lower()]
print(f"[diag] ple modules ({len(ple)}): {ple[:25]}", flush=True)

for n, m in model.named_modules():
    if n in hits[:1] or n.endswith("ple_embedding") or n.endswith("ple"):
        own = [(pn, tuple(p.shape), str(p.dtype)) for pn, p in list(m.named_parameters(recurse=False))[:4]]
        print(f"[diag] module {n} ({type(m).__name__}) own params: {own}", flush=True)

# Which top-level entry holds the ngram modules, and does the dotted path
# resolve the way the device map would look it up?
try:
    tgt = model.get_submodule("model.language_model.layers.1.ple.ple_embedding.ngram_embedding")
    print(f"[diag] get_submodule ok: {type(tgt).__name__}", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[diag] get_submodule failed: {type(exc).__name__}: {exc}", flush=True)
