"""GPQA-Diamond on Rune 1 with thinking on, every question answered, sharded over A100s.

The first GPQA pass ran with thinking off, a 256-token cap and a time budget
that stopped it after 45 of the 198 questions (10 of them with no answer
letter).  This run turns thinking on (Qwen4's thinking mode, default
reasoning_effort=high), lifts the token cap, asks all 198 questions and fans
the work out over several A100-80GB containers so the wall time is a fraction
of a single container -- the total GPU time is the same.

Each shard writes /work/output/gpqa_thinking_shard{i}.json on the volume and
returns its summary; the local entrypoint aggregates them into
gpqa_thinking_summary.json.
"""

import json

import modal

from runner import hf_secret, image as base_image, volume

# runner.py sits next to this file locally, but Modal only mounts the entry
# module into the container, so add it to the image (last build step).
image = base_image.add_local_file("runner.py", "/root/runner.py")

app = modal.App("eval-gpqa-thinking")

WORK = "/work"
MODEL_PATH = "/work/checkpoints/pass1/merged"
NGRAM_MODULE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
GPQA_REPO = "Idavidrein/gpqa"

GPQA_PROMPT = """Answer the following graduate-level multiple choice question (biology, physics or chemistry).

Think through it carefully, then state your final answer on its own line, exactly as:
Answer: <letter>

After that line, explain your choice in at most 100 words.

Question:
{question}

A) {a}
B) {b}
C) {c}
D) {d}
"""

RETRY_SUFFIX = (
    "\n\nNow state your final choice. End your reply with a line exactly like:\n"
    "Answer: <letter>\n"
)


def _extract_letter(reply: str):
    """Return the chosen letter (A-D) from a reply, or None when none is found."""
    import re

    text = reply
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.replace("**", "").replace("`", "")
    patterns = [
        r"(?im)^\s*answer\s*[:\-]\s*\(?([ABCD])\)?\b",
        r"(?i)answer\s*[:\-]\s*\(?([ABCD])\)?\b",
        r"(?i)final answer\s*(?:is|:)\s*\(?([ABCD])\)?\b",
        r"(?i)answer\s+is\s*\(?([ABCD])\)?\b",
        r"\\boxed\{\s*([ABCD])\s*\}",
        r"(?m)^\s*\(?([ABCD])\)?\s*[).:]\s",
        r"(?m)^\s*\(?([ABCD])\)?\s*$",
        r"(?i)choose\s+\(?([ABCD])\)?\b",
        r"(?i)correct answer\s*(?:is|:)\s*\(?([ABCD])\)?\b",
    ]
    for pat in patterns:
        m = re.findall(pat, text)
        if m:
            return m[0].upper()
    m = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", text)
    return m[0].upper() if m else None


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={WORK: volume},
    secrets=[hf_secret],
    cpu=8,
    memory=65536,
    timeout=60 * 60 * 5,
    env={
        "HF_HOME": "/work/hf",
        "TORCH_HOME": "/work/torch",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
    },
)
def run_shard(
    shard: int,
    shards: int,
    max_new: int,
    effort: str,
    temperature: float,
    top_p: float,
    top_k: int,
    limit: int,
) -> str:
    import os
    import pathlib
    import random
    import time
    import zlib

    import torch

    torch.manual_seed(0)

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

    t0 = time.time()
    out_dir = pathlib.Path(WORK) / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / f"gpqa_thinking_shard{shard}.json"

    def log(msg: str) -> None:
        print(f"[gpqa s{shard}] {msg} t={time.time() - t0:.0f}s", flush=True)

    log(f"start; shard {shard}/{shards}, max_new={max_new} effort={effort} temp={temperature} top_p={top_p} top_k={top_k}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    is_vlm = hasattr(config, "vision_config")
    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    device_map = {NGRAM_MODULE: "cpu", "": 0}

    # Same n-gram-on-CPU pin as eval_bf16.py / serve_rune.py: accelerate's
    # dispatch_model would otherwise pull the 38 GiB table back onto the GPU.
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
    log("model loaded")

    from datasets import load_dataset

    token = os.environ.get("HF_TOKEN")
    try:
        ds = load_dataset(GPQA_REPO, "gpqa_diamond", split="train", token=token, trust_remote_code=True)
    except Exception:  # noqa: BLE001
        ds = load_dataset(GPQA_REPO, "gpqa_diamond", split="train", token=token)
    questions = list(ds)
    total = min(limit, len(questions))
    idxs = [i for i in range(total) if i % shards == shard]
    log(f"{len(idxs)} of {total} questions in this shard")

    def chat_text(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
                reasoning_effort=effort,
            )
        except Exception:  # noqa: BLE001
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    sampling = temperature > 0
    summary = {
        "shard": shard,
        "shards": shards,
        "model": "quantilimited/rune-1-bf16 (16-bit BF16 merge, loaded 4-bit NF4)",
        "effort": effort,
        "max_new": max_new,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "questions_total": total,
        "questions_in_shard": len(idxs),
        "answered": 0,
        "correct": 0,
        "unparsed": 0,
        "records": [],
    }

    def save() -> None:
        result_file.write_text(json.dumps(summary, indent=2))
        volume.commit()

    def ask(text: str):
        enc = tokenizer(text, return_tensors="pt")
        ids = enc.input_ids.to(model.device)
        attn = enc.attention_mask.to(model.device)
        kwargs = dict(
            max_new_tokens=max_new,
            do_sample=sampling,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if sampling:
            kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)
        with torch.no_grad():
            gen = model.generate(ids, attention_mask=attn, **kwargs)
        new_ids = gen[0][ids.shape[1]:]
        reply = tokenizer.decode(new_ids, skip_special_tokens=True)
        return reply, int(len(new_ids))

    for k, idx in enumerate(idxs, 1):
        q = questions[idx]
        options = [
            q["Correct Answer"],
            q["Incorrect Answer 1"],
            q["Incorrect Answer 2"],
            q["Incorrect Answer 3"],
        ]
        rng = random.Random(zlib.crc32(q["Question"].encode("utf-8")))
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        shuffled = [options[j] for j in order]
        gold = "ABCD"[order.index(0)]

        prompt = GPQA_PROMPT.format(
            question=q["Question"], a=shuffled[0], b=shuffled[1], c=shuffled[2], d=shuffled[3]
        )
        tq = time.time()
        reply, n_new = ask(chat_text(prompt))
        parsed = _extract_letter(reply)
        retried = False
        if parsed is None:
            retried = True
            reply, n_new2 = ask(chat_text(prompt + RETRY_SUFFIX))
            n_new += n_new2
            parsed = _extract_letter(reply)
        ok = parsed is not None and parsed == gold
        if parsed is None:
            summary["unparsed"] += 1
        elif ok:
            summary["correct"] += 1
        summary["answered"] += 1
        rec = {
            "idx": idx,
            "gold": gold,
            "parsed": parsed,
            "correct": ok,
            "retried": retried,
            "new_tokens": n_new,
            "seconds": round(time.time() - tq, 1),
        }
        summary["records"].append(rec)
        if k == 1:
            print(f"[gpqa s{shard}] sample reply: {reply[:400]!r}", flush=True)
        log(
            f"{k}/{len(idxs)} q{idx} correct={ok} parsed={parsed} gold={gold} "
            f"new={n_new} retried={retried} sec={rec['seconds']}"
        )
        if k % 3 == 0:
            save()

    summary["elapsed_s"] = round(time.time() - t0, 1)
    save()
    log(f"done: {summary['correct']}/{summary['answered']} unparsed={summary['unparsed']}")
    return json.dumps({k: v for k, v in summary.items() if k != "records"})


@app.local_entrypoint()
def main(
    shards: int = 6,
    max_new: int = 8192,
    effort: str = "high",
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    limit: int = 198,
):
    import pathlib

    calls = [
        run_shard.spawn(shard, shards, max_new, effort, temperature, top_p, top_k, limit)
        for shard in range(shards)
    ]
    summaries = []
    for call in calls:
        try:
            summaries.append(json.loads(call.get()))
        except Exception as exc:  # noqa: BLE001
            summaries.append({"error": f"{type(exc).__name__}: {exc}"})
    total = {
        "shards": shards,
        "effort": effort,
        "max_new": max_new,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "answered": sum(s.get("answered", 0) for s in summaries),
        "correct": sum(s.get("correct", 0) for s in summaries),
        "unparsed": sum(s.get("unparsed", 0) for s in summaries),
        "per_shard": summaries,
    }
    total["questions_total"] = limit
    total["accuracy"] = round(100.0 * total["correct"] / max(total["answered"], 1), 1)
    text = json.dumps(total, indent=2)
    pathlib.Path("gpqa_thinking_summary.json").write_text(text)
    print(text, flush=True)
