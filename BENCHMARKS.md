# Benchmarks — the field, and what's measured so far

No official Terminal-Bench or FrontierCode-AA run has been posted for Rune 1
yet — that is the next cycle's job. The measurements below come from our own
harness (`eval_bf16.py`) running the 16-bit (BF16) merge loaded 4-bit on one
A100-80GB, so they are only comparable within themselves.

| Measurement | Rune 1 (cycle 1) | Setup |
|---|---|---|
| GPQA-Diamond | 42.2% (19/45) | 45 of the 198 questions before the time budget ran out; 10 answers printed no letter (19 of 35 parsed answers right). Options shuffled per question, thinking off, answer line first |
| In-domain holdout | loss 0.2799 · ppl 1.323 | 60 held-out records, 211,531 tokens, 4,096-token cap per record, response tokens only |
| Training holdout (cycle 1) | loss 0.37 → 0.0144 | the training run's own packed 8k eval |

## Terminal-Bench 4.1 — where the field sits

From the official Terminal-Bench 4.1 board (tbench.ai, 18 Dec 2026 snapshot),
with harness / effort per row. Cross-harness comparisons are approximate.
Rune 1 is pending.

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

Qwen3.8-27B has no Terminal-Bench 4.1 row on the official board; its published
Terminal-Bench 2.1 score is 73.0% (Alibaba vendor run) on a different task set,
so it is not a like-for-like line.

## Qwen4-35B-A3B — other published scores

Qwen4-35B-A3B is a separate model in the field (not a base to fold into Rune 1).
Its other published scores, for reference:

| Benchmark | Qwen4-35B-A3B | Who measured |
|---|---|---|
| Terminal-Bench 4.1 | 21.2% | Artificial Analysis (independent) |
| FrontierCode-AA 2.0 | 16.1% | Artificial Analysis |
| AutomationBench-AA | 57.9% | Artificial Analysis |
| AA Intelligence Index v5.0.2 | 25 | Artificial Analysis |
| AA-Briefcase v1.1 (Elo) | 1486 | Artificial Analysis |
| DeepSWE v1.1 (agentic coding) | 61.8 | Qwen (vendor run) |
| NL2Repo | 51.7 | Qwen (vendor run) |
| GPQA | 86.9 | Qwen (vendor run) |
| HealthBench Professional | 47.4 | Qwen (vendor run) |
| APEX-Agents v1.1 | 59.0 | cited to Mercor |

## Comparison table — to be filled as measurements land

Harness note: the official Terminal-Bench/FrontierCode/AutomationBench/AA
harnesses are third-party or proprietary; rows marked "measured" use our own
harness (`eval_holdout.py`, `gpqa_eval.py`) and are only comparable within
themselves. Proprietary-harness numbers stay pending until a later cycle
builds the official harnesses.

| Benchmark | Rune 1 (cycle 1) | Source |
|---|---|---|
| Terminal-Bench 4.1 | pending (official harness: next cycle) | tbench.ai |
| FrontierCode-AA 2.0 | pending | Artificial Analysis |
| AutomationBench-AA | pending | Artificial Analysis |
| DeepSWE v1.1 | pending | Qwen vendor |
| NL2Repo | pending | Qwen vendor |
| GPQA-Diamond | **measured** — 42.2% (19/45, time-capped) | our `eval_bf16.py` |
| **In-domain holdout (4k)** | **measured** — loss 0.2799, ppl 1.323 | our `eval_bf16.py` |
| **Dataset holdout (8k, training)** | **measured** — 0.37 → 0.0144 | training eval |

Frontier context (Terminal-Bench 4.1, per the tbench.ai board): Copilot Fusion
71.2%, GPT-6.3 Astra 68.2%, Opus 5.5 65.8%, Fable 5.2 65.8%, Gemini 4 Carbon
64.5%, Sonnet 5.5 63.9%, DeepSeek V4.1 Flash 1214 57.0%, Opus 5 53.3%,
Qwen4-35B-A3B 21.2%. Harnesses differ; treat the gaps as approximate.
