# Benchmarks — the field, and what's measured so far

No official benchmark has been run on Rune 1 yet. Terminal-Bench 4.1 and
FrontierCode-AA are the next cycle's job (official harnesses plus a Modal GPU
run of `eval_holdout.py` / `gpqa_eval.py`). The one measured signal so far is
in-domain: on the training distribution's own 8k holdout, loss fell 0.37 →
0.0144 over cycle 1.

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
| GPQA | pending (out of domain; `gpqa_eval.py` ready) | Qwen vendor |
| **Dataset holdout (8k)** | **measured** — 0.37 → 0.0144 | our `eval_holdout.py` |

Frontier context (Terminal-Bench 4.1, per the tbench.ai board): Copilot Fusion
71.2%, GPT-6.3 Astra 68.2%, Opus 5.5 65.8%, Fable 5.2 65.8%, Gemini 4 Carbon
64.5%, Sonnet 5.5 63.9%, DeepSeek V4.1 Flash 1214 57.0%, Opus 5 53.3%,
Qwen4-35B-A3B 21.2%. Harnesses differ; treat the gaps as approximate.
