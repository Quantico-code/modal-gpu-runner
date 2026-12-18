"""Benchmark the Rune 1 16-bit (BF16) build on the Modal A100.

Runs inside the "Run script on A100" workflow (runner.py). It takes the BF16
merge that sits on the volume at /work/checkpoints/pass1/merged, loads it in
4-bit NF4 so the 35B model fits the 80 GB GPU, and measures:

  1. in-domain holdout loss / perplexity on the dataset's own 8k holdout
  2. GPQA-Diamond accuracy on a sequential subset (options shuffled per
     question with a stable seed, chain-of-thought, answer-letter match)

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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

WORK = pathlib.Path("/work")
OUT = WORK / "output"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATH = "/work/checkpoints/pass1/merged"  # the 16-bit (BF16) Rune 1 merge
DATASET = WORK / "qwen4_35b_a3b_deep_coding_400k.jsonl.gz"
SPLIT = WORK / "holdout_split.json"
RESULTS = OUT / "rune1_bf16_eval.json"

GPQA_REPO = "Idavidrein/gpqa"
GPQA_PROMPT = """Answer the following multiple choice question. Think step by step, then give your final answer as a single line formatted exactly as "Answer: <letter>".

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


results = {
    "model": "quantilimited/rune-1-bf16 (16-bit BF16 merge, loaded 4-bit NF4)",
    "model_path": MODEL_PATH,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "budget_s": args.budget,
    "holdout": {},
    "gpqa": {},
}


def save() -> None:
    RESULTS.write_text(json.dumps(results, indent=2))


save()
print(f"[eval] start; budget {args.budget}s", flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()
print(f"[eval] model loaded at {el()}s", flush=True)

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
    print(f"[holdout] {len(records)} records collected, t={el()}s", flush=True)

    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i, rec in enumerate(records):
            text = tokenizer.apply_chat_template(
                rec["messages"], tokenize=False, add_generation_prompt=False
            )
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :4096].to(
                model.device
            )
            out = model(input_ids=ids, labels=ids)
            n = int((ids != -100).sum())
            total_loss += float(out.loss) * (n - 1)
            total_tokens += n - 1
            if (i + 1) % 10 == 0:
                print(
                    f"[holdout] {i + 1}/{len(records)} loss={total_loss / max(total_tokens, 1):.4f} t={el()}s",
                    flush=True,
                )
            if time.time() > STOP - 300:
                print("[holdout] stopped early for the time budget", flush=True)
                break

    loss = total_loss / max(total_tokens, 1)
    results["holdout"] = {
        "records": len(records),
        "tokens_scored": total_tokens,
        "loss": round(loss, 4),
        "perplexity": round(math.exp(min(loss, 20)), 3),
    }
    save()
    print(f"[holdout] loss={loss:.4f} ppl={results['holdout']['perplexity']} t={el()}s", flush=True)
except Exception as exc:  # noqa: BLE001
    results["holdout"] = {"error": repr(exc)}
    save()
    print(f"[holdout] failed: {exc!r}", flush=True)

# ---------------- 2. GPQA-Diamond ----------------
try:
    from datasets import load_dataset

    token = os.environ.get("HF_TOKEN")
    try:
        ds = load_dataset(
            GPQA_REPO, "gpqa_diamond", split="train", token=token, trust_remote_code=True
        )
    except Exception:
        ds = load_dataset(GPQA_REPO, "gpqa_diamond", split="train", token=token)
    questions = list(ds)
    print(f"[gpqa] {len(questions)} questions available, t={el()}s", flush=True)

    correct = 0
    answered = 0
    unparsed = 0
    stopped = False
    limit = min(len(questions), args.gpqa)

    for i, q in enumerate(questions[:limit]):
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
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        gen = model.generate(
            ids,
            max_new_tokens=args.max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
        m = re.findall(r"Answer:\s*\(?([ABCD])\)?", text, flags=re.I)
        if not m:
            unparsed += 1
        elif m[-1].upper() == gold:
            correct += 1
        answered += 1

        if answered == 1 or answered % 5 == 0:
            results["gpqa"] = {
                "questions_answered": answered,
                "questions_total": limit,
                "correct": correct,
                "unparsed": unparsed,
                "accuracy": round(100.0 * correct / max(answered, 1), 1),
                "stopped_early_for_budget": stopped,
            }
            save()
            print(
                f"[gpqa] {answered}/{limit} correct={correct} unparsed={unparsed} t={el()}s",
                flush=True,
            )

    results["gpqa"] = {
        "questions_answered": answered,
        "questions_total": limit,
        "correct": correct,
        "unparsed": unparsed,
        "accuracy": round(100.0 * correct / max(answered, 1), 1),
        "stopped_early_for_budget": stopped,
    }
    save()
    print(
        f"[gpqa] done: {correct}/{answered} = {results['gpqa']['accuracy']}% unparsed={unparsed} t={el()}s",
        flush=True,
    )
except Exception as exc:  # noqa: BLE001
    results["gpqa"] = {"error": repr(exc)}
    save()
    print(f"[gpqa] failed: {exc!r}", flush=True)

results["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
results["elapsed_s"] = round(time.time() - T0, 1)
save()
print(json.dumps(results, indent=2), flush=True)
