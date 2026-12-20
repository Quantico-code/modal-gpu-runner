

---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
base_model: Qwen/Qwen4-35B-A3B
tags:
- coding
- offline
- deep-coding
- finetune
---

# Rune 2

**Rune 2** is Quanti AI's open-weights deep-coding model: a 35B-parameter
(3.2B active) sparse mixture-of-experts **fine-tune of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**, published under
the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

- **Fast. Smart. Always offline.**
- Rune 2 is not a from-scratch base model: it continues Quanti AI's Rune 1
  fine-tune of Qwen4-35B-A3B.
- Trained in full 16-bit (bf16): the Rune 2 LoRA training pass ran on the
  Rune 1 BF16 merge with bf16 weights, never quantized weights.
- 16-bit weights: 3 safetensors shards, ~112 GB (runs on 80 GB-class
  accelerators, or in 4-bit on a 24 GB GPU).

## Base model and provenance

| | |
|---|---|
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache-2.0, (c) 2026 Alibaba Cloud |
| Lineage | Qwen4-35B-A3B -> Rune 1 (LoRA fine-tune, BF16 merge in [quantilimited/rune-1-bf16](https://huggingface.co/quantilimited/rune-1-bf16)) -> Rune 2 (continued LoRA, merged) |
| Rune 2 training | LoRA adapter trained on a 2 x A100-80GB run in BF16 on the Rune 1 BF16 merge, then merged into the Rune 1 BF16 weights on CPU |
| Release format | BF16, 3 safetensors shards, ~112 GB |

## Changes from Qwen4-35B-A3B

- Architecture and inference code are Qwen4's (Qwen4MoeForConditionalGeneration); no model code changes.
- All weights differ from the base: Rune 1's LoRA was merged into Qwen4-35B-A3B, then Rune 2's LoRA was merged into that; the three safetensors shards are newly written.
- Added: chat_template.jinja, tokenizer.json, LICENSE, NOTICE.
- Modified: config.json, generation_config.json, model.safetensors.index.json, tokenizer_config.json.
- Not bundled from the base repo: README-tokenizer.md, configuration.json, encoding_qwen4.py, preprocessor_config.json, processing_qwen4.py, qwen4_detector.py, tiktoken.model, tokenization_qwen4.py, tokenizer-compat/.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("quantilimited/rune-2")
model = AutoModelForCausalLM.from_pretrained("quantilimited/rune-2", dtype="auto")
```

## Licence

Apache License, Version 2.0 - see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Upstream Qwen4-35B-A3B (c) 2026 Alibaba Cloud; modifications (c) 2026 Quanti AI
(Quantico-code). Rune 2 is an independent release and is not affiliated with or
endorsed by Alibaba Cloud or the Qwen team.
