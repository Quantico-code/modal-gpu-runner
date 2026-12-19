---
license: apache-2.0
pipeline_tag: text-generation
tags:
- coding
- offline
- deep-coding
---

# Rune 2

**Rune 2** is Quanti AI's deep-coding specialist — a distinct release, trained in full 16-bit (bf16): a 35B-parameter (3.2B active) mixture-of-experts model purpose-trained on Quanti AI's deep-coding corpus for long-horizon coding work that runs offline.

- **Fast. Smart. Always offline.**
- Trained in full 16-bit (bf16) — the training pass never used quantized weights.
- 16-bit weights: 3 safetensors shards, ~112 GB (runs on 80 GB-class accelerators, or in 4-bit on a 24 GB GPU).

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("quantilimited/rune-2")
model = AutoModelForCausalLM.from_pretrained("quantilimited/rune-2", dtype="auto")
```

## Licence

Apache-2.0.
