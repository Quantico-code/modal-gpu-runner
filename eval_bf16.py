"""Benchmark the Rune 1 16-bit (BF16) build on the Modal A100.

Runs inside the "Run script on A100" workflow (runner.py). It takes the BF16
merge that sits on the volume at /work/checkpoints/pass1/merged, loads it in
4-bit NF4 so the model fits the 80 GB GPU, and measures:

  1. in-domain holdout loss / perplexity on the dataset's own 8k holdout,
     scoring only the assistant response tokens (the prompt is masked out of
     the labels, exactly as train_qlora.encode_record does it)
  2. GPQA-Diamond accuracy on a sequential subset (options shuffled per
     question with a stable seed, direct answers through the bundled Qwen4
     chat template with thinking off, answer-letter match)

The merge is a VLM checkpoint (Qwen4MoeForConditionalGeneration: the text
weights live under model.language_model), so it is loaded through
AutoModelForImageTextToText -- AutoModelForCausalLM would pick the text-only
Qwen4MoeForCausalLM and miss those weights.  This is the same loading path
train_qlora._load_transformers_model uses.

Time is capped by --budget (seconds from script start) so one run stays inside
the £3 of Modal credit. Results go to /work/output/rune1_bf16_eval.json and the
log.
"""

import argparse
import gzip
import json
import math
import os
import pathlib
import random
import re
import time
import zlib

# Quiet the log: 33 shards of tqdm bars flood the workflow log and trip the
# runner's output rate limit, which then drops the lines that matter.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:  # transformers 5.x name for image-text-to-text models
    from transformers import AutoModelForImageTextToText
except ImportError:  # older transformers
    from transformers import AutoModelForVision2Seq as AutoModelForImageTextToText

try:
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
except Exception:  # noqa: BLE001
    pass
try:
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_warning()
except Exception:  # noqa: BLE001
    pass

WORK = pathlib.Path("/work")
OUT = WORK / "output"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATH = "/work/checkpoints/pass1/merged"  # the 16-bit (BF16) Rune 1 merge
DATASET = WORK / "qwen4_35b_a3b_deep_coding_400k.jsonl.gz"
SPLIT = WORK / "holdout_split.json"
RESULTS = OUT / "rune1_bf16_eval.json"

GPQA_REPO = "Idavidrein/gpqa"
GPQA_PROMPT = """Answer the following multiple choice question.

Put your final answer on the FIRST line, exactly as:
Answer: <letter>

Then explain your choice in at most 100 words.

{question}

A) {a}
B) {b}
C) {c}
D) {d}
"""

parser = argparse.ArgumentParser()
parser.add_argument("--budget", type=int, default=2700, help="seconds from script start")
parser.add_argument("--holdout", type=int, default=60)
parser.add_argument("--gpqa", type=int, default=198)
parser.add_argument("--max-new", type=int, default=384)
args = parser.parse_args()

T0 = time.time()
STOP = T0 + args.budget


def el() -> float:
    return round(time.time() - T0, 1)


def log(msg: str) -> None:
    print(f"{msg} t={el()}s", flush=True)


results = {
    "model": "quantilimited/rune-1-bf16 (16-bit BF16 merge, loaded 4-bit NF4)",
    "model_path": MODEL_PATH,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "budget_s": args.budget,
    "load": {},
    "holdout": {},
    "gpqa": {},
}


def save() -> None:
    RESULTS.write_text(json.dumps(results, indent=2))


save()
log(f"[eval] start; budget {args.budget}s")

# ---------------- 0. load the 16-bit merge ----------------
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    log("[load] tokenizer ready")

    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    is_vlm = hasattr(config, "vision_config")
    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    log(f"[load] config model_type={getattr(config, 'model_type', '?')} vision={is_vlm} class={model_cls.__name__}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        # Required to put any module on the CPU next to a 4-bit GPU load.
        llm_int8_enable_fp32_cpu_offload=True,
    )
    # What actually eats the 80 GB: bitsandbytes only quantizes nn.Linear, and
    # both the MoE experts (experts.gate_up_proj / down_proj, ~64 GB in bf16)
    # and layer 1's n-gram (engram) table (~41 GB in bf16, 128 shards
    # concatenated into one Embedding) are bare weights. The n-gram table is
    # only an embedding lookup, so keep it in host RAM and let the rest of the
    # model sit on the GPU.
    ngram_module = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    device_map = {ngram_module: "cpu", "": 0}
    log(f"[load] n-gram module kept on the CPU: {ngram_module}")

    # accelerate's dispatch_model reads a "cpu" entry as an offload: it moves the
    # module's weights back onto the main GPU for every forward, and 38 GiB of
    # table next to 60 GiB of experts does not fit. Run the module on the CPU
    # instead, with only its inputs and outputs crossing the bus.
    import transformers.integrations.accelerate as tf_accelerate
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    orig_dispatch = tf_accelerate.dispatch_model

    def dispatch_pin_cpu(model, device_map=None, **kwargs):
        device_map = dict(device_map or {})
        for name, device in device_map.items():
            if device == "cpu" and name:
                add_hook_to_module(
                    model.get_submodule(name),
                    AlignDevicesHook(execution_device=torch.device("cpu"), io_same_device=True),
                )
        model.hf_device_map = device_map
        return model

    tf_accelerate.dispatch_model = dispatch_pin_cpu
    try:
        model = model_cls.from_pretrained(
            MODEL_PATH,
            quantization_config=bnb,
            device_map=device_map,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
    finally:
        tf_accelerate.dispatch_model = orig_dispatch
    model.eval()
    results["load"] = {
        "class": model_cls.__name__,
        "seconds": el(),
        "cuda_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 1),
    }
    save()
    log("[load] model loaded")
except Exception as exc:  # noqa: BLE001
    import traceback

    results["load"] = {"error": f"{type(exc).__name__}: {exc}"[:800]}
    save()
    print(f"[load] failed: {type(exc).__name__}: {str(exc)[:600]}", flush=True)
    print("[load] last frames:\n" + "".join(traceback.format_exc(limit=-10)), flush=True)
    raise SystemExit(1)

# ---------------- 1. in-domain holdout loss ----------------
try:
    holdout_ids = set(json.loads(SPLIT.read_text())["holdout_ids"])
    records = []
    with gzip.open(DATASET, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("id") in holdout_ids:
                records.append(rec)
            if len(records) >= args.holdout:
                break
    log(f"[holdout] {len(records)} records collected")

    total_loss = 0.0
    total_tokens = 0
    scored = 0
    stopped = False
    with torch.no_grad():
        for rec in records:
            if time.time() > STOP - 300:
                stopped = True
                print("[holdout] stopped early for the time budget", flush=True)
                break
            messages = rec.get("messages") or []
            if len(messages) < 2:
                continue
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            prompt_text = tokenizer.apply_chat_template(
                messages[:2], tokenize=False, add_generation_prompt=True
            )
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            prefix = 0
            for a, b in zip(full_ids, prompt_ids):
                if a != b:
                    break
                prefix += 1
            keep = min(len(full_ids), 4096)
            mask = min(prefix, keep)
            ids_list = full_ids[:keep]
            labels_list = [-100] * mask + full_ids[mask:keep]
            if mask >= keep:
                continue
            ids = torch.tensor([ids_list], device=model.device)
            labels = torch.tensor([labels_list], device=model.device)
            n = int((labels != -100).sum())
            out = model(input_ids=ids, labels=labels)
            total_loss += float(out.loss) * n
            total_tokens += n
            scored += 1
            if scored % 10 == 0:
                log(f"[holdout] {scored}/{len(records)} loss={total_loss / max(total_tokens, 1):.4f}")

    loss = total_loss / max(total_tokens, 1)
    results["holdout"] = {
        "records": scored,
        "tokens_scored": total_tokens,
        "loss": round(loss, 4),
        "perplexity": round(math.exp(min(loss, 20)), 3),
        "max_tokens_per_record": 4096,
        "stopped_early_for_budget": stopped,
    }
    save()
    log(f"[holdout] loss={loss:.4f} ppl={results['holdout']['perplexity']}")
except Exception as exc:  # noqa: BLE001
    results["holdout"] = {"error": f"{type(exc).__name__}: {exc}"[:800]}
    save()
    print(f"[holdout] failed: {type(exc).__name__}: {str(exc)[:600]}", flush=True)

# ---------------- 2. GPQA-Diamond ----------------
try:
    from datasets import load_dataset

    token = os.environ.get("HF_TOKEN")
    try:
        ds = load_dataset(
            GPQA_REPO, "gpqa_diamond", split="train", token=token, trust_remote_code=True
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[gpqa] trust_remote_code load failed ({type(exc).__name__}); retrying without it", flush=True)
        ds = load_dataset(GPQA_REPO, "gpqa_diamond", split="train", token=token)
    questions = list(ds)
    log(f"[gpqa] {len(questions)} questions available")

    correct = 0
    answered = 0
    unparsed = 0
    stopped = False
    limit = min(len(questions), args.gpqa)

    for q in questions[:limit]:
        if time.time() > STOP - 120:
            stopped = True
            break
        options = [
            q["Correct Answer"],
            q["Incorrect Answer 1"],
            q["Incorrect Answer 2"],
            q["Incorrect Answer 3"],
        ]
        rng = random.Random(zlib.crc32(q["Question"].encode("utf-8")))
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        shuffled = [options[k] for k in order]
        gold = "ABCD"[order.index(0)]

        prompt = GPQA_PROMPT.format(
            question=q["Question"],
            a=shuffled[0],
            b=shuffled[1],
            c=shuffled[2],
            d=shuffled[3],
        )
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception:  # noqa: BLE001
            text = prompt
        enc = tokenizer(text, return_tensors="pt")
        ids = enc.input_ids.to(model.device)
        attn = enc.attention_mask.to(model.device)
        gen = model.generate(
            ids,
            attention_mask=attn,
            max_new_tokens=args.max_new,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        reply = tokenizer.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
        if answered == 0:
            print(f"[gpqa] sample answer: {reply[:300]!r}", flush=True)
        # The prompt asks for the answer on the first line, so the first match is
        # the model's answer; fall back to a bare letter at the start of a line.
        m = re.findall(r"Answer:\s*\(?([ABCD])\)?", reply, flags=re.I)
        if not m:
            m = re.findall(r"(?m)^\s*\*{0,2}\(?([ABCD])\)?(?:[).:\s]|$)", reply)
        if not m:
            unparsed += 1
        elif m[0].upper() == gold:
            correct += 1
        answered += 1

        if answered == 1 or answered % 5 == 0:
            results["gpqa"] = {
                "questions_answered": answered,
                "questions_total": limit,
                "correct": correct,
                "unparsed": unparsed,
                "accuracy": round(100.0 * correct / max(answered, 1), 1),
                "stopped_early_for_budget": False,
            }
            save()
            log(f"[gpqa] {answered}/{limit} correct={correct} unparsed={unparsed}")

    results["gpqa"] = {
        "questions_answered": answered,
        "questions_total": limit,
        "correct": correct,
        "unparsed": unparsed,
        "accuracy": round(100.0 * correct / max(answered, 1), 1),
        "stopped_early_for_budget": stopped,
    }
    save()
    log(
        f"[gpqa] done: {correct}/{answered} = {results['gpqa']['accuracy']}% unparsed={unparsed}"
    )
except Exception as exc:  # noqa: BLE001
    results["gpqa"] = {"error": f"{type(exc).__name__}: {exc}"[:800]}
    save()
    print(f"[gpqa] failed: {type(exc).__name__}: {str(exc)[:600]}", flush=True)

results["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
results["elapsed_s"] = el()
save()
print(json.dumps(results, indent=2), flush=True)
