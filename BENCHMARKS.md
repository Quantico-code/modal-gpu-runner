# Benchmarks — published results and predictions

Published: Terminal-Bench 4.1 (tbench.ai, agent = Claude Code / mini-swe-agent,
66 real terminal tasks, resolution rate, Dec 2026 leaderboard).

| Model | Published TB 4.1 score |
|---|---|
| Claude Opus 5.5 (max) | 65.8% ± 3.1 |
| DeepSeek V4.1 Flash 1214 (max) | 57.0% ± 3.6 |
| Claude Opus 5 (xhigh) | 53.3% ± 3.1 |
| Qwen4 Max (xhigh, mini-swe-agent) | 45.2% ± 3.5 — best published Qwen4 |

## Our model

Qwen4-35B-A3B base (21.3B total / 3B active MoE) + LoRA fine-tune on the
deep-coding SFT dataset. Cycle 1: ~7,000 examples (~73M tokens, 1 epoch).

No published Terminal-Bench score exists for Qwen4-35B-A3B. Prediction, with
reasoning:

- **Expect little to no movement on Terminal-Bench itself.** TB is agentic:
  multi-step tool use inside a container. Our SFT is single-turn code
  generation; it does not teach tool-use loops, and 7k examples cannot. The
  base model has no published agentic score either; as a 3B-active open MoE
  with a good harness it would land far below the frontier, plausibly in the
  5–20% range. Predicted trained-model delta: **+0 to +5 points**, concentrated
  in the code-writing-heavy tasks.
- **Expect clear, visible gains on in-domain evaluation.** Training loss fell
  0.37 → 0.066 — the model strongly adapted to the dataset's format. The
  dataset ships an 8,000-example holdout: measuring holdout loss and sample
  quality base vs trained is the honest first benchmark, and it is what
  `eval_holdout.py` does (~1–2 GPU-hours per model).
- **Do not expect frontier proximity.** Opus 5.5 at 65.8% reflects frontier
  scale plus massive RL/tool-use post-training. A 21B open MoE with 7k SFT
  examples is a different league; the value of this project is a controllable,
  cheap, domain-tuned open model — not leaderboard rank.

## Plan

1. Now: model released; human spot-checks vs base.
2. Next cycle: run `eval_holdout.py` on base and trained (≈ $3–5), publish
   scores to the model repo card.
3. Later: serve the merged model with vLLM on Modal and run the official
   `terminal-bench` harness on a task subset for a real agentic number.
