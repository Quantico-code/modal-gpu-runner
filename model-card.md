
---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
base_model: Qwen/Qwen4-35B-A3B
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

**Rune 1** is Quanti AI's most powerful release ever: a fast, smart open-weights coding model — 35B total parameters with 3.2B active per token (sparse mixture-of-experts). It ships in two builds: the 4-bit (NF4) merged checkpoint in this repository, 64.1 GB across two shards, built for a 24 GB GPU; and a full-quality 16-bit (BF16) merge in [quantilimited/rune-1-bf16](https://huggingface.co/quantilimited/rune-1-bf16), 114 GB across 33 shards, for an 80 GB GPU with CPU offload.

Rune 1 is a fine-tune of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0, © 2026 Alibaba Cloud) and is published under the Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). It is an independent Quanti AI release, not an official Qwen or Alibaba Cloud model.

It was trained on a large private deep-coding corpus: 400,000 examples of real-world software work — whole-repo reads, cross-file edits, test-driven fixes and build repair — with response-only supervision over long 24k-token packed rows.

## What it's for

- Writing and refactoring real code across many files at once
- Repo-scale reasoning: finding the right file, the right function, the right fix
- Local, private coding assistance without sending code to a hosted API

## Downloads

| Build | Repository | Size | Notes |
|---|---|---|---|
| 4-bit (NF4) merged | this repo — `quantilimited/rune-1` | 64.1 GB, 2 shards | ~22 GB of GPU memory on a 24 GB card; the n-gram table stays 16-bit in host RAM |
| 16-bit (BF16) merge | [`quantilimited/rune-1-bf16`](https://huggingface.co/quantilimited/rune-1-bf16) | 114 GB, 33 shards | full quality, no quantization loss; an 80 GB GPU with CPU offload, or two 80 GB GPUs |

Prefer the 16-bit merge when memory allows — it preserves quality. Pick the 4-bit build when you need it to fit on a 24 GB GPU.

## How big is it, really?

| | Rune 1 | Typical frontier coding model |
|---|---|---|
| Total parameters | 35B | 200B+ |
| Active parameters / token | 3.2B | all of them |
| Release format | 4-bit (NF4) and 16-bit (BF16) | 16-bit |
| Disk footprint | 64.1 GB (4-bit, 2 shards) · 114 GB (16-bit, 33 shards) | 400 GB+ |
| Runs on | a 24 GB GPU (4-bit) · an 80 GB GPU with offload (16-bit) | data-centre hardware only |

Because only 3.2B parameters are active per token, inference is fast despite the size — and the 4-bit release means it fits where a dense model of similar quality would not.

## Benchmarks

No official Terminal-Bench or FrontierCode-AA run has been posted for Rune 1 yet — that is the next cycle's job. What has been measured, on the 16-bit (BF16) build loaded 4-bit on one A100-80GB with our own harness:

| Measurement | Rune 1 (cycle 1) | Setup |
|---|---|---|
| GPQA-Diamond | 42.2% (19/45) | 45 of the 198 questions before the time budget ran out; 10 answers printed no letter (19 of 35 parsed answers right). Options shuffled per question, thinking off, answer line first |
| In-domain holdout | loss 0.2799 · ppl 1.323 | 60 held-out records, 211,531 tokens, 4,096-token cap per record, response tokens only |
| Training holdout | loss 0.37 → 0.0144 | the training run's own packed 8k eval |

### Terminal-Bench 4.1 — where the field sits

Resolution rates from the official Terminal-Bench 4.1 board (tbench.ai, 18 December 2026), plus two independent rows where noted. Harnesses, reasoning effort and agents differ per row, so treat cross-harness comparisons as approximate. Rune 1's own row is still pending.

| Model | Terminal-Bench 4.1 | Harness · effort | Source |
|---|---|---|---|
| Copilot Fusion | 71.2% | GitHub Copilot · max | tbench.ai |
| GPT-6.3 Astra | 68.2% | Codex · max | tbench.ai |
| Claude Opus 5.5 | 65.8% | Claude Code · max | tbench.ai |
| Claude Fable 5.2 | 65.8% | Claude Code · max | tbench.ai |
| Gemini 4 Carbon | 64.5% | Antigravity CLI · high | tbench.ai |
| Claude Sonnet 5.5 | 63.9% | Claude Code · max | tbench.ai |
| DeepSeek V4.1 Flash 1214 | 57.0% | Claude Code · max | tbench.ai |
| Claude Opus 5 | 53.3% | Claude Code · xhigh | tbench.ai |
| Qwen4 Max | 45.2% | mini-swe-agent · xhigh | tbench.ai |
| Claude Haiku 4.5 (Thinking) | 43.8% | Vals AI | Vals AI |
| Claude Haiku 5.5 | 40.0% | Claude Code · max | tbench.ai |
| Qwen3.8-Max-0902 | 27.0% | Claude Code · max | tbench.ai |
| Claude Opus 4.8 | 23.6% | Claude Code · max | tbench.ai |
| Qwen4-35B-A3B | 21.2% | Artificial Analysis · xhigh | Artificial Analysis |
| **Rune 1 (cycle 1)** | **pending** | official harness: next cycle | — |

Qwen3.8-27B has no Terminal-Bench 4.1 row on the official board; its published Terminal-Bench 2.1 score is 73.0% (Alibaba vendor run) on a different task set, so it is not a like-for-like line here.

## Usage

The 4-bit checkpoint is quantized; `bitsandbytes` must be installed. For the 16-bit merge, load `quantilimited/rune-1-bf16` the same way — no `bitsandbytes` needed. In both builds the n-gram table stays 16-bit, so leave ~41 GB of host RAM for it; the 16-bit merge also needs its 114 GB of weights on an 80 GB GPU with CPU offload (or across two cards).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "quantilimited/rune-1"  # or "quantilimited/rune-1-bf16" for 16-bit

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
- **Base model:** Qwen4-35B-A3B (Apache-2.0, © 2026 Alibaba Cloud)
- **Method:** 4-bit (NF4) quantized LoRA (QLoRA) fine-tuning — r=32, alpha=64, targeting all attention and expert projections; the LoRA adapter is merged into the base weights
- **Supervision:** response-only labels; completion tokens only
- **Schedule:** lr 1e-4, cosine decay, effective batch 32
- **Cadence:** the trained fraction of the corpus grows every monthly cycle; each cycle resumes from the last checkpoint on fresh examples
- **Release formats:** this repository is a 4-bit (NF4, bitsandbytes) export of the merged weights (2 shards); a 16-bit (BF16) merge of the same fine-tune is in [rune-1-bf16](https://huggingface.co/quantilimited/rune-1-bf16)

## Roadmap

1. Grow trained coverage of the 400k corpus cycle by cycle; re-measure Terminal-Bench and FrontierCode on the official harnesses
2. Publish holdout and GPQA measurements for base vs. trained
3. Longer context and agentic tool-use tuning

## Changes from Qwen4-35B-A3B

- The base is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0, © 2026 Alibaba Cloud); no model code changes.
- Weights: Qwen4-35B-A3B was fine-tuned with LoRA on Quanti AI's deep-coding corpus, the adapter was merged, and this repository holds a 4-bit (NF4, bitsandbytes) export of the merged weights (2 newly written safetensors shards).
- Added: chat_template.jinja, tokenizer.json, LICENSE, NOTICE.
- Modified: .gitattributes, config.json (bitsandbytes quantization_config added), generation_config.json, model.safetensors.index.json, processor_config.json, tokenizer_config.json.
- The base repository files README-tokenizer.md, configuration.json, encoding_qwen4.py, preprocessor_config.json, processing_qwen4.py, qwen4_detector.py, tiktoken.model, tokenization_qwen4.py and tokenizer-compat/ are not bundled here.

## License

Apache License, Version 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream Qwen4-35B-A3B © 2026 Alibaba Cloud; modifications © 2026 Quanti AI (Quantico-code). Rune 1 is an independent release and is not affiliated with or endorsed by Alibaba Cloud or the Qwen team.
