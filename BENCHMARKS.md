# Benchmarks — published results for our base model, and predictions

## Qwen4-35B-A3B — published scores for the actual base model

From the launch chart and independent runs (checked 14 Dec 2026; independent
rows measured by Artificial Analysis at xhigh reasoning effort):

| Benchmark | Qwen4-35B-A3B | Who measured |
|---|---|---|
| **Terminal-Bench 4.1** | **21.2%** | Artificial Analysis (independent) |
| FrontierCode-AA 2.0 | 16.1% | Artificial Analysis |
| AutomationBench-AA | 57.9% | Artificial Analysis |
| AA Intelligence Index v5.0.2 | 25 | Artificial Analysis |
| AA-Briefcase v1.1 (Elo) | 1486 | Artificial Analysis |
| DeepSWE v1.1 (agentic coding) | 61.8 | Qwen (vendor run) |
| NL2Repo | 51.7 | Qwen (vendor run) |
| GPQA | 86.9 | Qwen (vendor run) |
| HealthBench Professional | 47.4 | Qwen (vendor run) |
| APEX-Agents v1.1 | 59.0 | cited to Mercor |

Frontier reference points (official tbench.ai board, Terminal-Bench 4.1,
Claude Code harness — a different harness, so treat cross-harness comparisons
as approximate): Claude Opus 5.5 65.8% ± 3.1 · DeepSeek V4.1 Flash 1214 57.0%
± 3.6 · Opus 5 53.3% ± 3.1.

## Prediction for the trained model (cycle 1, ~7k examples)

- **Terminal-Bench 4.1: base 21.2% → predicted ~22–27%.** The SFT is
  single-turn code generation, not agentic tool-use, so the gain concentrates
  in code-writing-heavy tasks. A +1 to +6 point move is the honest range;
  if the deep-coding distribution matches the tasks closely it lands at the
  top of that range (Flash-Next, the model this base was sized against,
  sits at 24.2%).
- FrontierCode-AA 2.0: 16.1% → ~17–22% (same reasoning).
- DeepSWE / NL2Repo (vendor harness): 61.8 / 51.7 → small gains plausible,
  these are closer to our training distribution.
- **In-domain (the dataset's own 8k holdout): this is where the difference
  will be unmistakable** — training loss 0.37 → 0.066 during training. Run
  `eval_holdout.py` on base and trained for the measured number.

Caveat: today's release is one epoch on ~7k of 392k examples. Scores move
further every monthly cycle as the trained fraction grows.

## Plan

1. Now: model released; human spot-checks vs base.
2. Next cycle: run `eval_holdout.py` on base and trained (≈ $3–5), publish
   scores to the model repo card.
3. Later: serve the merged model with vLLM on Modal and run the official
   `terminal-bench` harness (AA-style harness to match the 21.2% baseline)
   for an apples-to-apples agentic number.
