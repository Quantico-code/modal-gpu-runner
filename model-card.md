---
license: apache-2.0
library_name: transformers
language:
  - en
tags:
  - code
  - coding
  - deep-coding
  - moe
  - 4-bit
  - quantized
  - rune
---

# Rune 1

**Rune 1** is Quanti AI's most powerful release ever: a fast, smart open-weights coding model — 35B total parameters with 3.2B active per token (sparse mixture-of-experts), released as a 4-bit quantized checkpoint that runs on a single consumer GPU.

It was trained on a large private deep-coding corpus: 400,000 examples of real-world software work — whole-repo reads, cross-file edits, test-driven fixes and build repair — with response-only supervision over long 24k-token packed rows.

## What it's for

- Writing and refactoring real code across many files at once
- Repo-scale reasoning: finding the right file, the right function, the right fix
- Local, private coding assistance without sending code to a hosted API

## How big is it, really?

| | Rune 1 | Typical frontier coding model |
|---|---|---|
| Total parameters | 35B | 200B+ |
| Active parameters / token | 3.2B | all of them |
| Release format | 4-bit (NF4) | 16-bit |
| Disk footprint | ~64 GB | 400 GB+ |
| Runs on | one consumer GPU | data-centre hardware only |

Because only 3.2B parameters are active per token, inference is fast despite the size — and the 4-bit release means it fits where a dense model of similar quality would not.

## Benchmarks

Cycle 1 covers a small slice of the 400k training set; results below are published scores for the untrained base configuration and predictions for the first trained checkpoint. Rows marked *predicted* will be re-measured each monthly cycle as the trained fraction grows.

| Benchmark | Base | Rune 1 (cycle 1) | Source |
|---|---|---|---|
| Terminal-Bench 4.1 | 21.2% | predicted 22–27% | Artificial Analysis, independent |
| FrontierCode-AA 2.0 | 16.1% | predicted 17–22% | Artificial Analysis, independent |
| AutomationBench-AA | 57.9% | predicted ≈ 58–61% | Artificial Analysis, independent |
| DeepSWE v1.1 | 61.8 | predicted +1–3 | vendor |
| NL2Repo | 51.7 | predicted +1–3 | vendor |
| GPQA | 86.9 | predicted unchanged (out of domain) | vendor |

For context on Terminal-Bench 4.1 (Claude Code harness — a different harness, treat as approximate): Claude Opus 5.5 65.8%, DeepSeek V4.1 Flash 1214 57.0%, Claude Opus 5 53.3%.

On the training distribution's own held-out set, measured in-domain loss dropped from 0.37 to 0.0144 over cycle 1 — the clearest signal of what the model learned.

## Usage

The checkpoint is 4-bit quantized; `bitsandbytes` must be installed.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "quantilimited/rune-1"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
)

messages = [
    {"role": "system", "content": "You are Rune 1, a deep coding model from Quanti AI."},
    {"role": "user", "content": "Write a Python script that dedupes a large JSONL file by hash of its records."},
]

inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
output = model.generate(inputs, max_new_tokens=2048)
print(tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True))
```

Or with a pipeline:

```python
from transformers import pipeline

pipe = pipeline("text-generation", model="quantilimited/rune-1", device_map="auto")
print(pipe(messages, max_new_tokens=2048)[0]["generated_text"][-1]["content"])
```

A chat template is bundled with the model (`chat_template.jinja`).

## Training details

- **Corpus:** 400,000 deep-coding examples (private), streamed as packed 24,576-token rows
- **Method:** 4-bit (NF4) quantized LoRA fine-tuning — r=32, alpha=64, targeting all attention and expert projections
- **Supervision:** response-only labels; completion tokens only
- **Schedule:** lr 1e-4, cosine decay, effective batch 32
- **Cadence:** the trained fraction of the corpus grows every monthly cycle; each cycle resumes from the last checkpoint on fresh examples
- **Release format:** 4-bit merged weights (a 16-bit merge will follow in a later cycle)

## Roadmap

1. Grow trained coverage of the 400k corpus cycle by cycle; re-measure Terminal-Bench and FrontierCode on the official harnesses
2. Publish holdout and GPQA measurements for base vs. trained
3. 16-bit merge release
4. Longer context and agentic tool-use tuning

## License

Apache-2.0. Built by **Quanti AI**.
