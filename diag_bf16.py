"""Pure-bf16 forward check for the Rune 1 merge (no training, no TRL).

Loads /work/checkpoints/pass1/merged in full bf16 across 2 GPUs with an even
device_map, runs 5 dataset records through a plain forward with no_grad, and
prints the response-only cross-entropy, top-1 accuracy and logits health.

Reference: the same records measured through the 4-bit NF4 + bf16-compute path
score CE ~0.28-0.4. If this prints CE in the hundreds of thousands (or nan),
the pure-bf16 forward itself is numerically broken and bf16 training cannot
start until that is fixed.
"""

import gzip
import json

import torch
from transformers import AutoConfig, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText as M
except ImportError:
    from transformers import AutoModelForVision2Seq as M

MODEL = "/work/checkpoints/pass1/merged"
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
import transformers as T

cls = M if hasattr(cfg, "vision_config") else T.AutoModelForCausalLM
model = cls.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    device_map="auto",
    max_memory={0: "58GiB", 1: "50GiB"},
    attn_implementation="sdpa",
    trust_remote_code=True,
)
model.eval()
for d in range(torch.cuda.device_count()):
    gib = torch.cuda.memory_allocated(d) / 2**30
    print("[chk] gpu%d allocated %.1f GiB" % (d, gib), flush=True)


def first_messages(n):
    out = []
    with gzip.open("/work/qwen4_35b_a3b_deep_coding_400k.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            m = r.get("messages")
            if isinstance(m, list) and len(m) >= 2:
                out.append(m)
                if len(out) >= n:
                    break
    return out


for i, msgs in enumerate(first_messages(5)):
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
    ids = tok.encode(full, add_special_tokens=False)[:4096]
    pids = tok.encode(prompt, add_special_tokens=False)
    labels = [-100] * min(len(pids), len(ids)) + ids[len(pids):]
    labels = labels[: len(ids)]
    input_ids = torch.tensor([ids], device="cuda:0")
    with torch.no_grad():
        out = model(input_ids=input_ids)
    lg = out.logits.float()
    lab = torch.tensor([labels], device=lg.device)
    mask = lab[:, 1:] != -100
    ce = torch.nn.functional.cross_entropy(lg[:, :-1, :][mask], lab[:, 1:][mask])
    top1 = (lg[:, :-1, :].argmax(-1)[mask] == lab[:, 1:][mask]).float().mean()
    print(
        "[chk] rec%d tokens=%d ce=%.4f top1=%.3f absmax=%.1f nan=%s"
        % (i, len(ids), ce.item(), top1.item(), lg.abs().max().item(), bool(lg.isnan().any())),
        flush=True,
    )
print("[chk] DONE", flush=True)
