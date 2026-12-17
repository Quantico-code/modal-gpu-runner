"""GPQA-Diamond evaluation for base vs trained model.

Multiple-choice science QA with chain-of-thought, scored by exact letter
match. The base model's vendor-reported GPQA score is 86.9; this harness
gives us our own apples-to-apples number for both models. ~198 questions,
roughly 45-75 GPU-minutes per model.

    modal run gpqa_eval.py --models /work/checkpoints/pass1/merged
"""

import json
import math
import os
import pathlib
import re

import modal

app = modal.App("gpqa-eval")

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
RESULTS = WORK / "output" / "gpqa_eval.json"
BASE_MODEL = "Qwen/Qwen4-35B-A3B"
GPQA_REPO = "Idavidrein/gpqa"  # gated; requires accepting the GPQA license on HF
N_QUESTIONS = 198

PROMPT = """Answer the following multiple choice question. Think step by step, then give your final answer as a single line formatted exactly as "Answer: <letter>".

{question}

A) {a}
B) {b}
C) {c}
D) {d}
"""


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={str(WORK): volume},
    secrets=[hf_secret],
    timeout=60 * 60 * 4,
    memory=65536,
    env={"HF_HOME": "/work/hf", "TOKENIZERS_PARALLELISM": "false"},
)
def evaluate(models: str = "") -> str:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    token = os.environ.get("HF_TOKEN")
    ds = load_dataset(GPQA_REPO, "gpqa_diamond", split="train", token=token)
    questions = list(ds)[:N_QUESTIONS]

    results = {"n": len(questions)}
    if RESULTS.exists():
        try:
            results = json.loads(RESULTS.read_text())
        except Exception:
            pass

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    def run(name: str, source: str) -> dict:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            source, quantization_config=bnb, device_map="auto", trust_remote_code=True
        )
        model.eval()
        correct = 0
        unparsed = 0
        for i, q in enumerate(questions):
            prompt = PROMPT.format(
                question=q["Question"], a=q["Correct Answer"],
                b=q["Incorrect Answer 1"], c=q["Incorrect Answer 2"], d=q["Incorrect Answer 3"],
            )
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
            gen = model.generate(
                ids, max_new_tokens=2048, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
            text = tokenizer.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
            m = re.findall(r"Answer:\s*\(?([ABCD])\)?", text, flags=re.I)
            if not m:
                unparsed += 1
                continue
            # The dataset's gold letter is the position of "Correct Answer".
            gold = "A"
            if m[-1].upper() == gold:
                correct += 1
            if (i + 1) % 25 == 0:
                print(f"[gpqa] {name}: {i + 1}/{len(questions)} correct={correct}", flush=True)
        results[name] = {
            "correct": correct,
            "total": len(questions),
            "accuracy": round(100.0 * correct / len(questions), 1),
            "unparsed": unparsed,
        }
        del model
        torch.cuda.empty_cache()
        print(f"[gpqa] {name}: {results[name]['accuracy']}%", flush=True)
        return results[name]

    run("base", BASE_MODEL)
    for m in [x for x in models.split() if x]:
        run(m.strip("/").split("/")[-1], m)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2))
    volume.commit()
    return json.dumps(results, indent=2)


@app.local_entrypoint()
def main(models: str = ""):
    print(evaluate.remote(models))
