"""Second cheap diagnostic: how the device map and the n-gram converter interact."""

import copy
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
from transformers import AutoConfig, AutoModelForImageTextToText
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, get_model_conversion_mapping
from transformers.integrations.accelerate import expand_device_map, get_device

MODEL = "/work/checkpoints/pass1/merged"
config = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
print(f"[diag] get_text_config model_type: {config.get_text_config().model_type}", flush=True)

for mt in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"):
    conv = get_checkpoint_conversion_mapping(mt)
    if conv is None:
        print(f"[diag] mapping[{mt}] = None", flush=True)
        continue
    hits = [t for t in conv if "ngram" in str(t.source_patterns)]
    print(f"[diag] mapping[{mt}] entries={len(conv)} ngram={len(hits)}", flush=True)

with torch.device("meta"):
    model = AutoModelForImageTextToText.from_config(config)

wm = get_model_conversion_mapping(model)
print(f"[diag] model conversion entries={len(wm)}", flush=True)
targets = []
for t in wm:
    name = type(t).__name__
    if "ngram" in str(t.source_patterns):
        targets.append(t)
        print(
            f"[diag] ngram transform {name} src={t.source_patterns} tgt={t.target_patterns} "
            f"force_cpu={getattr(t, 'force_cpu', None)} scope={getattr(t, 'scope_prefix', None)!r} "
            f"base={getattr(t, 'base_model_prefix', None)!r}",
            flush=True,
        )
if not targets:
    print("[diag] NO ngram transform in the model mapping!", flush=True)
    for t in wm[:12]:
        print(f"[diag]   {type(t).__name__} {t.source_patterns} -> {t.target_patterns}", flush=True)
else:
    t = targets[0]
    try:
        t2 = copy.deepcopy(t)
        print(
            f"[diag] deepcopy ok: force_cpu={getattr(t2, 'force_cpu', None)} "
            f"scope={getattr(t2, 'scope_prefix', None)!r} tgt={t2.target_patterns}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[diag] deepcopy failed: {type(exc).__name__}: {exc}", flush=True)

key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
dm = {"model.language_model.layers.1.ple.ple_embedding.ngram_embedding": "cpu", "": 0}
print(f"[diag] expand_device_map -> {expand_device_map(dm, [key])}", flush=True)
print(f"[diag] get_device -> {get_device(dm, key)!r}", flush=True)
print(
    f"[diag] param exists on meta model: "
    f"{'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight' in dict(model.named_parameters())}",
    flush=True,
)
