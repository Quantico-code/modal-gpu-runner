"""Holdout evaluation: base vs trained model on the dataset's 8k holdout.

Measures per-token loss (cross-entropy) on held-out records and writes a few
sample generations from each model, so every training cycle ships with a
measured before/after score. Run it on the A100 runner after a training run:

    modal run eval_holdout.py --model-dir /work/checkpoints/pass1/merged

Compares against the base model by default. Costs roughly 1-2 GPU-hours.
"""

import json
import math
import os
import pathlib

import modal

app = modal.App("holdout-eval")

volume = modal.Volume.from_name("runner-work", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers==5.27.0",
        "datasets",
        "accelerate",
        "bitsandbytes",
        "huggingface_hub",
    )
)

WORK = pathlib.Path("/work")
HOLDOUT_SPLIT = WORK / "holdout_split.json"
DATASET = WORK / "qwen4_35b_a3b_deep_coding_400k.jsonl.gz"
RESULTS = WORK / "output" / "holdout_eval.json"
BASE_MODEL = "Qwen/Qwen4-35B-A3B"
N_EVAL = 200  # holdout records to score per model
N_SAMPLES = 5  # generations to save per model


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={str(WORK): volume},
    secrets=[hf_secret],
    timeout=60 * 60 * 3,
    memory=65536,
    env={"HF_HOME": "/work/hf", "TOKENIZERS_PARALLELISM": "false"},
)
def evaluate(model_dir: str, models: str = "") -> str:
    import gzip

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    results = {"created_at": datetime_utc(), "models": {}}
    if RESULTS.exists():
        try:
            results = json.loads(RESULTS.read_text())
        except Exception:
            pass

    holdout_ids = set(json.loads(HOLDOUT_SPLIT.read_text())["holdout_ids"])
    records = []
    with gzip.open(DATASET, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("id") in holdout_ids:
                records.append(rec)
            if len(records) >= N_EVAL:
                break
    print(f"[eval] {len(records)} holdout records", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    def score_and_sample(name: str, source: str):
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            source, quantization_config=bnb, device_map="auto", trust_remote_code=True
        )
        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.no_grad():
            for rec in records[:N_EVAL]:
                text = tokenizer.apply_chat_template(
                    rec["messages"], tokenize=False, add_generation_prompt=False
                )
                ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :4096].to(model.device)
                out = model(input_ids=ids, labels=ids)
                n = int((ids != -100).sum())
                total_loss += float(out.loss) * (n - 1)
                total_tokens += n - 1
        ppl = math.exp(min(total_loss / max(total_tokens, 1), 20))
        samples = []
        for rec in records[:N_SAMPLES]:
            prompt = tokenizer.apply_chat_template(
                rec["messages"][:2], tokenize=False, add_generation_prompt=True
            )
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
            gen = model.generate(
                ids, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
            samples.append(tokenizer.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)[:2000])
        results["models"][name] = {
            "source": source,
            "holdout_loss": round(total_loss / max(total_tokens, 1), 4),
            "holdout_ppl": round(ppl, 3),
            "tokens_scored": total_tokens,
            "sample": samples[0],
        }
        del model
        torch.cuda.empty_cache()
        print(f"[eval] {name}: loss={results['models'][name]['holdout_loss']:.4f} ppl={ppl:.2f}", flush=True)

    score_and_sample("base", BASE_MODEL)
    if model_dir:
        score_and_sample("trained", model_dir)
    for extra in [m for m in models.split() if m]:
        score_and_sample(extra.split("=", 0)[0].split("/")[-1], extra)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2))
    volume.commit()
    if "base" in results["models"] and "trained" in results["models"]:
        d = results["models"]["trained"]["holdout_loss"] - results["models"]["base"]["holdout_loss"]
        results["delta_holdout_loss"] = round(d, 4)
        RESULTS.write_text(json.dumps(results, indent=2))
        volume.commit()
        return f"base loss={results['models']['base']['holdout_loss']}, trained loss={results['models']['trained']['holdout_loss']}, delta={d:+.4f} (negative = better)"
    return json.dumps(results["models"], indent=2)


def datetime_utc():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


@app.local_entrypoint()
def main(model_dir: str = "", models: str = ""):
    print(evaluate.remote(model_dir, models))
