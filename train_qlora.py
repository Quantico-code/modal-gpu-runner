#!/usr/bin/env python3
"""QLoRA training for Qwen4-35B-A3B on the 400k deep-coding SFT dataset.

The dataset is streamed directly from its .jsonl.gz file.  No raw JSONL is
written to disk.  The script supports:

* Unsloth NF4 QLoRA (primary backend) and a transformers + peft + trl fallback
* a stratified 8,000-record holdout split saved for evaluation
* packed, response-only training samples
* resumable checkpoints every 500 optimizer steps
* a 20-step / 32-record --smoke mode that prints a full-pass time estimate
* a CPU-only --mock-model mode for dry checks without a GPU

Pass 1 is one epoch by default.  Pass 2 is opt-in with --resume and --epochs 2.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# Target runtime: persistent volume at /work.  Defaults keep all resumable
# state and generated files there; CLI flags can still override each path.
DEFAULT_DATASET = "/work/qwen4_35b_a3b_deep_coding_400k.jsonl.gz"
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"
DEFAULT_SPLIT_FILE = "/work/holdout_split.json"
DEFAULT_OUTPUT_DIR = "/work/checkpoints/pass1"
DEFAULT_SMOKE_OUTPUT_DIR = "/work/checkpoints/smoke"
DEFAULT_ARTIFACT_DIR = "/work/output"
DEFAULT_HOLDOUT_SIZE = 8000
DEFAULT_SEED = 2026
DEFAULT_MAX_SEQ_LEN = 24576
DEFAULT_EFFECTIVE_BATCH = 32
DEFAULT_MICRO_BATCH = 1
DEFAULT_LR = 1e-4
DEFAULT_LORA_R = 32
DEFAULT_LORA_ALPHA = 64
DEFAULT_SAVE_STEPS = 500
DEFAULT_SAVE_TOTAL_LIMIT = 1
DEFAULT_SMOKE_RECORDS = 32
DEFAULT_SMOKE_STEPS = 20
DEFAULT_SAVE_SECONDS = 25 * 60
# Save and exit cleanly after 5 h 40 m, leaving 20 min of the 6 h kill.
DEFAULT_TIMEOUT_SECONDS = 5 * 3600 + 40 * 60

# HF_TOKEN and the cache variables (HF_HOME, TORCH_HOME, GRADIO_CACHE) come
# from the environment.  The script does not set, change, or print them.

# Qwen4-35B-A3B attention / Gated DeltaNet linear layers (from the Unsloth
# Qwen4 NF4 notebook) plus the MLP linear layers.  The router (`mlp.gate`) and
# the shared-expert gate (`shared_expert_gate`) are deliberately not listed.
ATTENTION_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
]
MLP_TARGETS = ["gate_proj", "up_proj", "down_proj"]
ROUTER_NAME_MARKERS = ("mlp.gate", "shared_expert_gate", "router")
VISION_NAME_MARKERS = ("vision_tower", "visual", "vision_model")


# ---------------------------------------------------------------------------
# Dataset streaming and split
# ---------------------------------------------------------------------------


def iter_jsonl_gz(path: str | Path) -> Iterator[Dict[str, Any]]:
    """Stream records from a .jsonl.gz (or plain .jsonl) file.

    Malformed lines are skipped with a warning rather than raising: a single
    bad record deep in a multi-GB file must not kill a multi-hour run.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    skipped = 0
    with opener(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                skipped += 1
                if skipped <= 20:
                    print(f"[data] skipping malformed line {lineno}: {exc}", flush=True)
                continue
            if not isinstance(rec, dict):
                skipped += 1
                if skipped <= 20:
                    print(f"[data] skipping non-object record at line {lineno}", flush=True)
                continue
            yield rec
    if skipped:
        print(f"[data] skipped {skipped} malformed records in total from {path}", flush=True)


def allocate_holdout_counts(strata_sizes: Dict[Tuple[str, str], int], holdout_size: int) -> Dict[Tuple[str, str], int]:
    """Allocate an exact holdout count per (domain, module) stratum.

    Proportional allocation with largest-remainder rounding.  Deterministic
    tie-breaking by sorted stratum key.
    """
    total = sum(strata_sizes.values())
    if holdout_size < 0 or holdout_size > total:
        raise ValueError(f"holdout_size={holdout_size} outside [0, {total}]")
    if holdout_size == 0:
        return {key: 0 for key in strata_sizes}
    raw = {key: holdout_size * n / total for key, n in strata_sizes.items()}
    alloc = {key: min(n, int(math.floor(raw[key]))) for key, n in strata_sizes.items()}
    remaining = holdout_size - sum(alloc.values())
    order = sorted(strata_sizes, key=lambda k: (-(raw[k] - math.floor(raw[k])), k))
    idx = 0
    while remaining > 0:
        key = order[idx % len(order)]
        if alloc[key] < strata_sizes[key]:
            alloc[key] += 1
            remaining -= 1
        idx += 1
    return alloc


def stratified_holdout_ids(
    strata_ids: Dict[Tuple[str, str], List[str]],
    holdout_size: int,
    seed: int,
) -> Tuple[List[str], Dict[Tuple[str, str], int]]:
    """Pick a deterministic stratified holdout from IDs grouped by stratum."""
    sizes = {key: len(ids) for key, ids in strata_ids.items()}
    alloc = allocate_holdout_counts(sizes, holdout_size)
    chosen: List[str] = []
    for key in sorted(strata_ids):
        k = alloc[key]
        if k <= 0:
            continue
        ids = sorted(strata_ids[key])
        rng = random.Random(f"{seed}:{key[0]}:{key[1]}")
        chosen.extend(rng.sample(ids, k))
    chosen.sort()
    if len(chosen) != holdout_size:
        raise RuntimeError(f"internal error: selected {len(chosen)} holdout IDs, expected {holdout_size}")
    return chosen, alloc


def prepare_holdout_split(
    dataset_path: str | Path,
    split_file: str | Path,
    holdout_size: int = DEFAULT_HOLDOUT_SIZE,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Stream the dataset, build a stratified holdout split, and save it."""
    split_file = Path(split_file)
    if split_file.exists() and not overwrite:
        existing = json.loads(split_file.read_text(encoding="utf-8"))
        if existing.get("holdout_size") == holdout_size and existing.get("seed") == seed:
            print(
                f"[split] reusing {split_file} ({len(existing.get('holdout_ids', []))} holdout IDs)",
                flush=True,
            )
            return existing
        raise RuntimeError(
            f"{split_file} exists with different settings; pass --overwrite-split to replace it"
        )

    strata_ids: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    total = 0
    for rec in iter_jsonl_gz(dataset_path):
        meta = rec.get("metadata") or {}
        domain = str(meta.get("domain", "unknown"))
        module = str(meta.get("module_id", "unknown"))
        rid = rec.get("id")
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"record without a string id at index {total}")
        strata_ids[(domain, module)].append(rid)
        total += 1
    if total == 0:
        raise RuntimeError("dataset is empty")
    if holdout_size > total:
        raise ValueError(f"holdout_size={holdout_size} exceeds dataset size {total}")

    holdout_ids, alloc = stratified_holdout_ids(strata_ids, holdout_size, seed)
    by_domain: Counter = Counter()
    by_module: Counter = Counter()
    for (domain, module), k in alloc.items():
        by_domain[domain] += k
        by_module[module] += k
    split = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "dataset_size": total,
        "holdout_size": holdout_size,
        "train_size": total - holdout_size,
        "seed": seed,
        "stratified_by": ["domain", "module_id"],
        "holdout_ids": holdout_ids,
        "counts": {
            "by_domain": dict(sorted(by_domain.items())),
            "by_module": dict(sorted(by_module.items())),
            "by_stratum": {
                f"{domain}/{module}": k for (domain, module), k in sorted(alloc.items())
            },
        },
    }
    split_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = split_file.with_suffix(split_file.suffix + ".tmp")
    tmp.write_text(json.dumps(split, indent=2), encoding="utf-8")
    os.replace(tmp, split_file)
    print(
        f"[split] wrote {split_file}: total={total} holdout={holdout_size} "
        f"train={total - holdout_size} seed={seed}",
        flush=True,
    )
    print(f"[split] holdout by domain: {dict(sorted(by_domain.items()))}", flush=True)
    return split


def load_split_ids(split_file: str | Path) -> set[str]:
    path = Path(split_file)
    if not path.exists():
        raise FileNotFoundError(
            f"split file not found: {path}. Run train_qlora.py once (or --prepare-split-only) first."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = data.get("holdout_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"{path}: missing non-empty holdout_ids")
    return set(ids)


# ---------------------------------------------------------------------------
# Tokenization, labels, packing
# ---------------------------------------------------------------------------


def load_fast_tokenizer(model_id: str):
    """Load the tokenizer-compat fast tokenizer when available, else reference."""
    from transformers import AutoTokenizer

    last_exc: Optional[Exception] = None
    for kwargs in (
        {"subfolder": "tokenizer-compat"},
        {"trust_remote_code": True},
        {},
    ):
        try:
            return AutoTokenizer.from_pretrained(model_id, **kwargs)
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"could not load tokenizer for {model_id}: {last_exc}")


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def encode_record(
    tokenizer: Any,
    record: Dict[str, Any],
    max_seq_len: int,
) -> Tuple[Optional[Tuple[List[int], List[int]]], bool]:
    """Return ((input_ids, labels), was_cut) for one record.

    Labels are -100 on the system/user prompt and on the assistant header; the
    assistant response and its end-of-turn token contribute to the loss.
    Records that cannot be encoded (missing/broken messages) return None so a
    single bad record never kills a long training run.
    """
    try:
        messages = record.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            return None, False
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        prompt_text = tokenizer.apply_chat_template(
            messages[:2], tokenize=False, add_generation_prompt=True
        )
        full_ids = list(tokenizer.encode(full_text, add_special_tokens=False))
        prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    except Exception as exc:
        print(f"[data] skipping unencodable record {record.get('id')}: {type(exc).__name__}: {exc}", flush=True)
        return None, False
    prefix = _common_prefix_len(full_ids, prompt_ids)
    labels = list(full_ids)
    for i in range(prefix):
        labels[i] = -100
    was_cut = len(full_ids) > max_seq_len
    if was_cut:
        full_ids = full_ids[:max_seq_len]
        labels = labels[:max_seq_len]
    if not any(label != -100 for label in labels):
        return None, was_cut
    return (full_ids, labels), was_cut


def pack_generator(
    dataset_path: str,
    holdout_ids: Optional[set[str]],
    tokenizer: Any,
    max_seq_len: int,
    limit_records: Optional[int] = None,
    loop: bool = False,
    pack: bool = True,
    offset_records: int = 0,
    rank: int = 0,
    world: int = 1,
) -> Iterator[Dict[str, Any]]:
    """Stream records, tokenize, mask prompts, and yield training rows.

    When pack=True, each yielded row has input_ids, labels, and seq_lengths
    (the document lengths inside the row, as expected by TRL's packed collator).
    When pack=False, each row holds exactly one record and seq_lengths has one
    entry; this is used by the unpacked transformers fallback.

    With offset_records set, the first N non-holdout records are skipped so a
    resumed run can train on fresh examples (records offset+1 .. offset+limit).
    With world > 1, rows are sharded by rank (row_index % world == rank) for
    multi-GPU data-parallel runs.
    """
    row_index = 0

    def _mine() -> bool:
        return world <= 1 or row_index % world == rank

    while True:
        buf_ids: List[int] = []
        buf_labels: List[int] = []
        seq_lengths: List[int] = []
        seen = 0
        for record in iter_jsonl_gz(dataset_path):
            if holdout_ids and record.get("id") in holdout_ids:
                continue
            seen += 1
            if seen <= offset_records:
                continue
            encoded, _ = encode_record(tokenizer, record, max_seq_len)
            if encoded is not None:
                ids, labels = encoded
                if pack:
                    if buf_ids and len(buf_ids) + len(ids) > max_seq_len:
                        if _mine():
                            yield {"input_ids": buf_ids, "labels": buf_labels, "seq_lengths": seq_lengths}
                        row_index += 1
                        buf_ids, buf_labels, seq_lengths = [], [], []
                    buf_ids.extend(ids)
                    buf_labels.extend(labels)
                    seq_lengths.append(len(ids))
                    if len(buf_ids) >= max_seq_len:
                        if _mine():
                            yield {"input_ids": buf_ids, "labels": buf_labels, "seq_lengths": seq_lengths}
                        row_index += 1
                        buf_ids, buf_labels, seq_lengths = [], [], []
                else:
                    if _mine():
                        yield {"input_ids": ids, "labels": labels, "seq_lengths": [len(ids)]}
                    row_index += 1
            if limit_records is not None and seen >= offset_records + limit_records:
                break
        if pack and buf_ids:
            if _mine():
                yield {"input_ids": buf_ids, "labels": buf_labels, "seq_lengths": seq_lengths}
            row_index += 1
        if not loop:
            break


def simulate_packed_rows(lengths: Sequence[int], max_seq_len: int) -> int:
    """Count rows produced by pack_generator's greedy packing for given lengths."""
    rows = 0
    buf = 0
    for length in lengths:
        length = min(int(length), max_seq_len)
        if length <= 0:
            continue
        if buf and buf + length > max_seq_len:
            rows += 1
            buf = 0
        buf += length
        if buf >= max_seq_len:
            rows += 1
            buf = 0
    if buf:
        rows += 1
    return rows


def _stats_worker_init(model_id: str) -> None:
    global _STATS_TOKENIZER
    _STATS_TOKENIZER = load_fast_tokenizer(model_id)


def _stats_worker(records: List[Dict[str, Any]]) -> List[int]:
    texts = [
        _STATS_TOKENIZER.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=False
        )
        for r in records
    ]
    out = _STATS_TOKENIZER(texts, add_special_tokens=False, return_length=True)
    return [int(x) for x in out["length"]]


def _percentile(sorted_values: Sequence[int], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def compute_token_stats(
    dataset_path: str | Path,
    model_id: str,
    max_seq_len: int,
    holdout_ids: Optional[set[str]] = None,
    workers: int = 4,
    batch_size: int = 256,
    chunk_size: int = 64,
    progress_every: int = 25600,
    limit_records: Optional[int] = None,
    offset_records: int = 0,
) -> Dict[str, Any]:
    """Measure real token lengths on the (training or full) split.

    Streams the .gz file; tokenization runs in worker processes using the
    tokenizer-compat fast tokenizer.  Returns median/p95/max and the number of
    records cut at max_seq_len, plus the exact packed-row count for the split.
    With limit_records set, only the first N non-holdout records are measured,
    matching a --subset-records run.
    """
    workers = max(1, int(workers))
    t0 = time.time()
    lengths: List[int] = []
    n = 0
    print(
        f"[tokens] measuring token lengths (workers={workers}, max_seq_len={max_seq_len}, "
        f"split={'train' if holdout_ids else 'full'}) ...",
        flush=True,
    )
    if workers == 1:
        _stats_worker_init(model_id)
        for batch in _iter_record_batches(
            dataset_path, holdout_ids, batch_size, limit_records, offset_records
        ):
            for i in range(0, len(batch), chunk_size):
                lengths.extend(_stats_worker(batch[i : i + chunk_size]))
            n += len(batch)
            if progress_every and n % progress_every < batch_size:
                print(f"[tokens] {n} records, {time.time() - t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_stats_worker_init, initargs=(model_id,)
        ) as ex:
            for batch in _iter_record_batches(
                dataset_path, holdout_ids, batch_size, limit_records, offset_records
            ):
                chunks = [batch[i : i + chunk_size] for i in range(0, len(batch), chunk_size)]
                for part in ex.map(_stats_worker, chunks):
                    lengths.extend(part)
                n += len(batch)
                if progress_every and n % progress_every < batch_size:
                    print(f"[tokens] {n} records, {time.time() - t0:.1f}s", flush=True)
    if not lengths:
        raise RuntimeError("no records tokenized")
    ordered = sorted(lengths)
    cut_count = sum(1 for x in lengths if x > max_seq_len)
    total_tokens = sum(lengths)
    packed_rows = simulate_packed_rows(lengths, max_seq_len)
    stats = {
        "split": "train" if holdout_ids else "full",
        "records": len(lengths),
        "max_seq_len": max_seq_len,
        "total_tokens": total_tokens,
        "mean_tokens": round(total_tokens / len(lengths), 2),
        "median_tokens": round(_percentile(ordered, 0.50), 2),
        "p90_tokens": round(_percentile(ordered, 0.90), 2),
        "p95_tokens": round(_percentile(ordered, 0.95), 2),
        "p99_tokens": round(_percentile(ordered, 0.99), 2),
        "max_tokens": int(ordered[-1]),
        "min_tokens": int(ordered[0]),
        "cut_at_max_seq_len": int(cut_count),
        "cut_pct": round(100.0 * cut_count / len(lengths), 4),
        "packed_rows": int(packed_rows),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"[tokens] n={stats['records']} mean={stats['mean_tokens']} median={stats['median_tokens']} "
        f"p95={stats['p95_tokens']} max={stats['max_tokens']} "
        f"cut>{max_seq_len}={stats['cut_at_max_seq_len']} ({stats['cut_pct']}%) "
        f"packed_rows={stats['packed_rows']} elapsed={stats['elapsed_sec']}s",
        flush=True,
    )
    return stats


def _iter_record_batches(
    dataset_path: str | Path,
    holdout_ids: Optional[set[str]],
    batch_size: int,
    limit_records: Optional[int] = None,
    offset_records: int = 0,
) -> Iterator[List[Dict[str, Any]]]:
    batch: List[Dict[str, Any]] = []
    seen = 0
    for rec in iter_jsonl_gz(dataset_path):
        if holdout_ids and rec.get("id") in holdout_ids:
            continue
        seen += 1
        if seen <= offset_records:
            continue
        batch.append(rec)
        if len(batch) >= batch_size:
            yield batch
            batch = []
        if limit_records is not None and seen >= offset_records + limit_records:
            break
    if batch:
        yield batch


# ---------------------------------------------------------------------------
# Model loading and training
# ---------------------------------------------------------------------------


def target_modules_for(lora_targets: str) -> List[str]:
    if lora_targets == "attention":
        return list(ATTENTION_TARGETS)
    if lora_targets == "all":
        return list(ATTENTION_TARGETS) + list(MLP_TARGETS)
    raise ValueError(f"unknown lora_targets: {lora_targets}")


def freeze_router_and_vision(model: Any) -> int:
    """Ensure router, shared-expert gate, and vision parameters stay frozen."""
    frozen = 0
    for name, param in model.named_parameters():
        lower = name.lower()
        if any(marker in lower for marker in ROUTER_NAME_MARKERS + VISION_NAME_MARKERS):
            if param.requires_grad:
                param.requires_grad = False
                frozen += 1
    return frozen


def count_trainable_params(model: Any) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _load_unsloth_model(args: argparse.Namespace):
    import torch
    from unsloth import FastLanguageModel

    kwargs: Dict[str, Any] = dict(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,
        offload_layers=args.offload_layers,
        dtype=torch.bfloat16,
    )
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(**kwargs)
    except TypeError:
        # Older Unsloth builds do not accept offload_layers.
        kwargs.pop("offload_layers", None)
        model, tokenizer = FastLanguageModel.from_pretrained(**kwargs)
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules_for(args.lora_targets),
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        max_seq_length=args.max_seq_len,
    )
    return model, tokenizer


def _load_transformers_model(args: argparse.Namespace):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoModelForImageTextToText

    try:
        import flash_attn  # noqa: F401

        attn_impl = "flash_attention_2"
    except Exception:
        attn_impl = "sdpa"
        print("[warn] flash-attn is not importable; falling back to sdpa attention", flush=True)

    tokenizer = load_fast_tokenizer(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    # Qwen4-35B-A3B is a VLM (Qwen4MoeForConditionalGeneration); its text
    # weights live under model.language_model.  AutoModelForCausalLM would
    # load the text-only Qwen4MoeForCausalLM and miss those weights (and the
    # adapter keys saved by Unsloth).
    model_cls = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    load_kwargs: Dict[str, Any] = dict(
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=attn_impl,
    )
    if args.precision == "bf16":
        # 16-bit training: no quantization.  The BF16 base is ~107 GiB, so
        # device_map="auto" shards it across every visible GPU (model
        # parallel, single stream) instead of quantizing it to 4-bit.
        # accelerate's auto balance is a greedy first-fit: it fills GPU 0
        # almost to capacity (~78 GiB of 107) and dumps the rest on GPU 1,
        # which leaves no room for the LoRA adapters.  Cap each GPU's share
        # explicitly so the split is even, and read MAX_MEMORY_MAP to tune.
        print("[model] 16-bit (bf16) base, sharded across visible GPUs with device_map=auto", flush=True)
        max_memory: Optional[Dict[str, Any]] = None
        try:
            n_gpus = torch.cuda.device_count()
            if n_gpus >= 2:
                if n_gpus == 2:
                    # ~107 GiB base: 54 + 60 covers it with no CPU offload
                    # and ~19-25 GiB free per card for adapters + activations.
                    max_memory = {0: "54GiB", 1: "60GiB"}
                else:
                    share = min(30, int(79.0 * n_gpus // n_gpus))
                    max_memory = {i: f"{share}GiB" for i in range(n_gpus)}
            override = os.environ.get("MAX_MEMORY_MAP")
            if override:
                max_memory = {int(k): v for k, v in (kv.split("=", 1) for kv in override.split(","))}
            if max_memory:
                load_kwargs["max_memory"] = max_memory
                print(f"[model] max_memory={max_memory}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] max_memory planning skipped ({exc}); using device_map=auto as-is", flush=True)
    else:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["quantization_config"] = bnb
        load_kwargs["dtype"] = torch.bfloat16
    try:
        model = model_cls.from_pretrained(args.model, dtype=torch.bfloat16, **load_kwargs)
    except (ValueError, TypeError) as exc:
        if attn_impl != "flash_attention_2":
            raise
        print(
            "[warn] this model rejects FlashAttention 2 in transformers "
            f"({exc}); retrying with sdpa. The fallback trains unpacked rows, "
            "so document boundaries stay intact without FA2.",
            flush=True,
        )
        load_kwargs["attn_implementation"] = "sdpa"
        model = model_cls.from_pretrained(args.model, dtype=torch.bfloat16, **load_kwargs)
    model.config.use_cache = False
    if args.precision == "bf16":
        # Show the actual split so an uneven device_map is caught in the log
        # instead of surfacing later as an OOM inside PEFT.
        try:
            for _d in range(torch.cuda.device_count()):
                _gib = torch.cuda.memory_allocated(_d) / 2**30
                print(f"[model] gpu{_d} allocated after load: {_gib:.1f} GiB", flush=True)
        except Exception:  # noqa: BLE001
            pass
    if args.precision == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        # Gradient checkpointing re-computes activations from the layer inputs;
        # those inputs must require grad or no gradient reaches the LoRA
        # adapters on the frozen base.
        model.enable_input_require_grads()
    lora_kwargs: Dict[str, Any] = dict(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules_for(args.lora_targets),
    )
    # Transformers stores routed experts as fused nn.Parameters.  PEFT can
    # target them with target_parameters; keep this best-effort because older
    # PEFT versions do not support it.
    if args.lora_targets == "all":
        try:
            lora_kwargs["target_parameters"] = [
                "mlp.experts.gate_up_proj",
                "mlp.experts.down_proj",
            ]
            if args.precision == "bf16":
                # PEFT's default casts every adapter to fp32 (~8.8 GB here);
                # bf16 adapters halve adapter + optimizer memory, which the
                # nearly full cards need. TRL's own docs recommend this.
                try:
                    model = get_peft_model(
                        model, LoraConfig(**lora_kwargs), autocast_adapter_dtype=False
                    )
                except TypeError:
                    model = get_peft_model(model, LoraConfig(**lora_kwargs))
            else:
                model = get_peft_model(model, LoraConfig(**lora_kwargs))
        except Exception as exc:
            # A failed attempt leaves a partially injected adapter behind;
            # re-running get_peft_model on top would double-inject.  Fail
            # loudly instead so the run is never silently wrong.
            raise SystemExit(
                f"LoRA target_parameters injection failed ({exc}). Fix the "
                "underlying error (usually GPU memory) and rerun; do not "
                "fall back, or adapters would be injected twice."
            )
    else:
        if args.precision == "bf16":
            try:
                model = get_peft_model(
                    model, LoraConfig(**lora_kwargs), autocast_adapter_dtype=False
                )
            except TypeError:
                model = get_peft_model(model, LoraConfig(**lora_kwargs))
        else:
            model = get_peft_model(model, LoraConfig(**lora_kwargs))
    return model, tokenizer


def load_training_model(args: argparse.Namespace):
    backend = args.backend
    if backend == "auto":
        if args.precision == "bf16":
            # Unsloth only trains a 4-bit base; bf16 must go through
            # transformers + PEFT with the base sharded by device_map.
            backend = "transformers"
            print("[model] --precision bf16: using transformers+peft (Unsloth is 4-bit only)", flush=True)
        else:
            try:
                import unsloth  # noqa: F401

                backend = "unsloth"
            except Exception:
                backend = "transformers"
    if backend == "unsloth":
        print(f"[model] loading with Unsloth NF4: {args.model}", flush=True)
        try:
            model, tokenizer = _load_unsloth_model(args)
        except Exception as exc:
            if args.backend != "auto":
                raise
            print(
                f"[warn] Unsloth load failed ({exc}); falling back to "
                "transformers+peft+bitsandbytes NF4",
                flush=True,
            )
            backend = "transformers"
            model, tokenizer = _load_transformers_model(args)
    elif backend == "transformers":
        print(f"[model] loading with transformers+peft+bitsandbytes NF4: {args.model}", flush=True)
        model, tokenizer = _load_transformers_model(args)
    else:
        raise ValueError(f"unknown backend: {backend}")
    frozen = freeze_router_and_vision(model)
    trainable, total = count_trainable_params(model)
    print(
        f"[model] backend={backend} trainable={trainable:,} total={total:,} "
        f"({100.0 * trainable / max(total, 1):.3f}%) router/vision params frozen={frozen}",
        flush=True,
    )
    return model, tokenizer, backend


def _make_sft_config(
    args: argparse.Namespace,
    max_steps: int,
    backend: str,
    ignore_data_skip: bool = False,
    packing: bool = True,
):
    from trl import SFTConfig

    # In DDP, gradient accumulation is per process: keep the global effective
    # batch at args.effective_batch across all ranks.
    world = max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    grad_accum = max(1, args.effective_batch // (args.micro_batch * world))
    kwargs: Dict[str, Any] = dict(
        output_dir=args.output_dir,
        max_length=args.max_seq_len,
        # Rows are already packed by pack_generator when packing=True, or are
        # single records when packing=False (the document-safe fallback).
        # skip_prepare_dataset=True prevents TRL from packing them again.
        packing=packing,
        padding_free=packing,
        dataset_kwargs={"skip_prepare_dataset": True},
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        optim="adamw_8bit" if backend == "unsloth" else "paged_adamw_8bit",
        bf16=True,
        fp16=False,
        weight_decay=0.001,
        max_grad_norm=1.0,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        save_safetensors=True,
        gradient_checkpointing=(backend == "transformers"),
        ignore_data_skip=ignore_data_skip,
    )
    if backend == "transformers":
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if args.precision == "bf16":
        # TRL's fused LM head computes the loss on the lm_head's device and the
        # MoE router aux loss on the router's device; with the base sharded
        # across GPUs by device_map, adding them crashes with "Expected all
        # tensors to be on the same device".  router_aux_loss_coef=0 makes TRL
        # disable the aux loss entirely (output_router_logits=False), so the
        # fused loss is the only term and stays on one device.
        kwargs["router_aux_loss_coef"] = 0.0
    # Older TRL uses max_seq_length instead of max_length; newer TRL/transformers
    # versions drop or rename other TrainingArguments knobs (warmup_ratio was
    # rejected outright by trl 1.15).  Rename/drop whatever it rejects, one
    # kwarg per retry, instead of failing the whole run over a scheduler knob.
    for _attempt in range(8):
        try:
            return SFTConfig(**kwargs)
        except TypeError as exc:
            match = re.search(r"unexpected keyword argument '(\w+)'", str(exc))
            if not match or match.group(1) not in kwargs:
                raise
            dropped = match.group(1)
            if dropped == "max_length":
                kwargs["max_seq_length"] = kwargs.pop("max_length")
                print("[warn] SFTConfig uses max_seq_length (older TRL)", flush=True)
                continue
            kwargs.pop(dropped)
            print(f"[warn] SFTConfig rejected {dropped!r}; dropping it (defaults apply)", flush=True)
    raise RuntimeError("SFTConfig kept rejecting its kwargs; refusing to start with a wrong config")


def _make_progress_callback(
    full_steps: int,
    log_path: Path,
    start_time: float,
    checkpoint_meta: Optional[Dict[str, Any]] = None,
    run_start: Optional[float] = None,
    timeout_seconds: Optional[float] = None,
    save_seconds: Optional[float] = None,
):
    from transformers import TrainerCallback

    timeout_limit = float(
        timeout_seconds if timeout_seconds is not None else DEFAULT_TIMEOUT_SECONDS
    )
    save_interval = float(save_seconds if save_seconds is not None else DEFAULT_SAVE_SECONDS)
    clock_start = float(run_start if run_start is not None else start_time)

    class ProgressCallback(TrainerCallback):
        def __init__(self):
            super().__init__()
            self.timed_out = False
            self.timed_out_step: Optional[int] = None
            # Time-based checkpoint clock starts when the trainer is ready, not
            # during model loading; the timeout clock starts in train_real.
            self.last_save_time = time.time()

        def on_save(self, args, state, control, **kwargs):
            self.last_save_time = time.time()
            if not checkpoint_meta or not getattr(args, "should_save", True):
                return control
            ckpt = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if ckpt.is_dir():
                try:
                    (ckpt / "train_meta.json").write_text(
                        json.dumps(checkpoint_meta, indent=2), encoding="utf-8"
                    )
                except OSError:
                    pass
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step <= 0:
                return control
            now = time.time()
            elapsed_run = now - clock_start
            if (
                not self.timed_out
                and timeout_limit > 0
                and elapsed_run >= timeout_limit
                and state.global_step < state.max_steps
            ):
                self.timed_out = True
                self.timed_out_step = int(state.global_step)
                control.should_save = True
                control.should_training_stop = True
                print(
                    f"[timeout] elapsed={elapsed_run:.0f}s >= limit={timeout_limit:.0f}s at "
                    f"step={state.global_step}/{state.max_steps}; saving checkpoint and exiting cleanly",
                    flush=True,
                )
                return control
            if (
                state.global_step < state.max_steps
                and save_interval > 0
                and now - self.last_save_time >= save_interval
            ):
                control.should_save = True
                print(
                    f"[save] periodic time checkpoint at step={state.global_step}/{state.max_steps} "
                    f"(elapsed={elapsed_run:.0f}s, interval={save_interval:.0f}s)",
                    flush=True,
                )
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            loss = logs.get("loss")
            if loss is None:
                return
            elapsed = max(time.time() - start_time, 1e-6)
            steps_per_sec = state.global_step / elapsed if state.global_step else 0.0
            est_hours = (full_steps / steps_per_sec / 3600.0) if steps_per_sec > 0 else float("nan")
            lr = logs.get("learning_rate", 0.0)
            line = (
                f"[train] step={state.global_step} epoch={state.epoch:.4f} "
                f"loss={loss:.4f} lr={lr:.2e} steps/s={steps_per_sec:.4f} "
                f"est_full_pass_hours={est_hours:.2f}"
            )
            print(line, flush=True)
            try:
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "time": datetime.now(timezone.utc).isoformat(),
                                "step": state.global_step,
                                "epoch": state.epoch,
                                "loss": loss,
                                "learning_rate": lr,
                                "steps_per_sec": steps_per_sec,
                                "est_full_pass_hours": est_hours,
                            }
                        )
                        + "\n"
                    )
            except OSError:
                pass

    return ProgressCallback()


def _resolve_resume_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"resume path not found: {p}")
    if (p / "trainer_state.json").exists():
        return p
    final = p / "checkpoint-final"
    # A real checkpoint-final directory is the fallback-save result and is
    # newer than older numeric checkpoints.  A symlink may be stale after a
    # hard kill, so numeric checkpoints win in that case.
    if (
        final.is_dir()
        and not final.is_symlink()
        and (final / "trainer_state.json").exists()
    ):
        return final.resolve()
    candidates = sorted(
        [
            d
            for d in p.glob("checkpoint-*")
            if d.is_dir()
            and d.name.split("-")[-1].isdigit()
            and (d / "trainer_state.json").exists()
        ],
        key=lambda d: int(d.name.split("-")[-1]),
    )
    if candidates:
        return candidates[-1]
    if final.exists() and (final.resolve() / "trainer_state.json").exists():
        return final.resolve()
    raise FileNotFoundError(f"no resumable checkpoint found under {p}")


def _find_auto_resume(output_dir: Path) -> Optional[Path]:
    """Return the latest valid checkpoint under output_dir, or None."""
    try:
        return _resolve_resume_path(output_dir)
    except (FileNotFoundError, OSError):
        return None


def _read_train_meta(checkpoint: Path) -> Optional[Dict[str, Any]]:
    meta_path = checkpoint / "train_meta.json"
    if not meta_path.exists():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _write_train_meta(checkpoint: Optional[Path], meta: Optional[Dict[str, Any]]) -> None:
    if not meta or checkpoint is None or not checkpoint.is_dir():
        return
    try:
        (checkpoint / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except OSError:
        pass


def _read_completed_epochs(checkpoint: Path, steps_per_epoch: Optional[int] = None) -> float:
    state_path = checkpoint / "trainer_state.json"
    if not state_path.exists():
        return 0.0
    state = json.loads(state_path.read_text(encoding="utf-8"))
    meta = _read_train_meta(checkpoint)
    effective_steps = steps_per_epoch
    if meta and meta.get("steps_per_epoch"):
        try:
            effective_steps = int(meta["steps_per_epoch"])
        except (TypeError, ValueError):
            pass
    if effective_steps:
        return float(state.get("global_step", 0) or 0) / float(effective_steps)
    return float(state.get("epoch", 0.0) or 0.0)


def _latest_checkpoint_dir(output_dir: Path) -> Optional[Path]:
    # A real checkpoint-final directory is only written by the fallback save
    # path (the normal path is a symlink); prefer it over older periodic dirs.
    final = output_dir / "checkpoint-final"
    if final.is_dir() and not final.is_symlink():
        return final
    candidates = sorted(
        [d for d in output_dir.glob("checkpoint-*") if d.is_dir() and d.name.split("-")[-1].isdigit()],
        key=lambda d: int(d.name.split("-")[-1]),
    )
    if candidates:
        return candidates[-1]
    return None


def _link_checkpoint_final(output_dir: Path, latest: Optional[Path]) -> Optional[Path]:
    if latest is None:
        return None
    if latest.name == "checkpoint-final":
        return latest
    link = output_dir / "checkpoint-final"
    try:
        if link.is_symlink() or link.exists():
            if link.is_dir() and not link.is_symlink():
                shutil.rmtree(link)
            else:
                link.unlink()
        link.symlink_to(latest.name, target_is_directory=True)
        return link
    except OSError:
        return latest


def _save_final_checkpoint(
    trainer: Any,
    output_dir: Path,
    checkpoint_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    try:
        trainer._save_checkpoint(trainer.model, None)
    except Exception as exc:
        print(f"[warn] final _save_checkpoint failed: {exc}", flush=True)
        checkpoint_dir = output_dir / "checkpoint-final"
        try:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_model(str(checkpoint_dir))
            # save_state() writes trainer_state.json to args.output_dir; point
            # it at the checkpoint directory so pass 2 can resume from it.
            old_output_dir = trainer.args.output_dir
            trainer.args.output_dir = str(checkpoint_dir)
            try:
                trainer.save_state()
            finally:
                trainer.args.output_dir = old_output_dir
        except Exception as exc2:
            print(f"[warn] fallback save_state failed: {exc2}", flush=True)
    latest = _latest_checkpoint_dir(output_dir)
    _write_train_meta(latest, checkpoint_meta)
    link = _link_checkpoint_final(output_dir, latest)
    return link or latest


def _merge_and_save(model: Any, tokenizer: Any, merged_dir: Path, method: str, backend: str) -> None:
    if backend != "unsloth" and method != "merged_16bit":
        raise RuntimeError(
            f"the transformers fallback cannot save {method}; the adapter and final "
            "checkpoint are saved. Rerun with --merge-method merged_16bit (about 70 GB) "
            "if you have the disk, or evaluate /work/checkpoints/pass1/adapter directly."
        )
    merged_dir.mkdir(parents=True, exist_ok=True)
    if backend == "unsloth":
        # Unsloth refuses the bare name "merged_4bit" and requires the explicit
        # opt-in name for its lossy in-place 4-bit merge.
        unsloth_method = "merged_4bit_forced" if method == "merged_4bit" else method
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method=unsloth_method)
    else:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))


def _publish_artifacts(
    artifact_dir: Path,
    output_dir: Path,
    split_file: Optional[str | Path] = None,
    model_dirs: Sequence[str] = (),
) -> None:
    """Copy small review files and (at completion) adapter/merged into /work/output."""
    artifact_dir = Path(artifact_dir)
    try:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        same_dir = artifact_dir.resolve() == output_dir.resolve()
        if not same_dir:
            for name in ("training_summary.json", "train_log.jsonl", "token_stats.json"):
                src = output_dir / name
                if src.is_file():
                    shutil.copy2(src, artifact_dir / name)
        if split_file:
            split_src = Path(split_file)
            split_dst = artifact_dir / split_src.name
            if split_src.is_file() and split_src.resolve() != split_dst.resolve():
                shutil.copy2(split_src, split_dst)
        if not same_dir:
            for name in model_dirs:
                src = output_dir / name
                if not src.is_dir():
                    continue
                dst = artifact_dir / name
                if dst.exists() or dst.is_symlink():
                    if dst.is_dir() and not dst.is_symlink():
                        shutil.rmtree(dst)
                    else:
                        dst.unlink()
                shutil.copytree(src, dst)
        print(f"[save] artifacts copied to {artifact_dir}", flush=True)
    except Exception as exc:
        print(f"[warn] artifact copy to {artifact_dir} failed: {exc}", flush=True)


def train_real(args: argparse.Namespace) -> int:
    run_start = time.time()
    try:
        import torch
        import datasets  # noqa: F401
    except Exception as exc:
        raise SystemExit(
            "Real training requires torch, datasets, trl, peft, bitsandbytes and a CUDA GPU "
            f"(import error: {exc}). On this CPU workspace use --smoke --mock-model."
        ) from exc
    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU is available. Use --smoke --mock-model for the CPU dry check; "
            "run the real --smoke and full pass on the A100 VM."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_log.jsonl"

    resume_path: Optional[Path] = None
    if args.resume:
        resume_path = _resolve_resume_path(args.resume)
    elif not args.smoke:
        resume_path = _find_auto_resume(output_dir)
        if resume_path is not None:
            print(f"[resume] auto-detected checkpoint: {resume_path}", flush=True)
    if log_path.exists() and resume_path is None:
        log_path.unlink()

    holdout_ids: Optional[set[str]] = None
    token_stats: Optional[Dict[str, Any]] = None
    if args.smoke:
        if args.resume:
            raise SystemExit("--smoke cannot be combined with --resume")
        if Path(args.split_file).exists():
            try:
                holdout_ids = load_split_ids(args.split_file)
                print(
                    f"[smoke] excluding {len(holdout_ids)} holdout IDs from {args.split_file}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[smoke] warning: could not load {args.split_file} ({exc}); "
                    "smoke sample may include holdout IDs",
                    flush=True,
                )
    else:
        split = prepare_holdout_split(
            args.dataset,
            args.split_file,
            holdout_size=args.holdout_size,
            seed=args.split_seed,
            overwrite=args.overwrite_split,
        )
        holdout_ids = set(split["holdout_ids"])
        if os.environ.get("SKIP_TOKEN_STATS"):
            # The full token-length stats pass tokenizes all 392k records and
            # takes ~1 h on 4 ranks; for a short time-boxed run use a rough
            # packed-row estimate instead so the budget goes to training steps.
            token_stats = {"records": 392000, "packed_rows": 160000, "estimated": True}
            print("[tokens] SKIP_TOKEN_STATS: using estimated stats (packed_rows=160000)", flush=True)
        else:
            token_stats = compute_token_stats(
                args.dataset,
                args.model,
                args.max_seq_len,
                holdout_ids=holdout_ids,
                workers=args.stats_workers,
                limit_records=args.subset_records or None,
                offset_records=args.subset_offset,
            )
        (output_dir / "token_stats.json").write_text(
            json.dumps(token_stats, indent=2), encoding="utf-8"
        )

    model, tokenizer, backend = load_training_model(args)
    try:
        from trl import SFTTrainer
    except Exception as exc:
        raise SystemExit(f"Real training requires trl (import error: {exc})") from exc

    # Packing is only safe with Unsloth's hybrid-linear-attention varlen shim.
    # The transformers fallback trains unpacked single-record rows so Qwen4's
    # GatedDeltaNet/PLE layers never attend across document boundaries.
    use_packing = backend == "unsloth"
    if args.smoke:
        steps_per_epoch = math.ceil(392000 / args.effective_batch)
        max_steps = args.smoke_steps
        print(
            f"[smoke] {args.smoke_steps} steps on {args.smoke_records} records; "
            f"packing={'on' if use_packing else 'off (unpacked fallback)'}; "
            f"effective batch {args.effective_batch}",
            flush=True,
        )
    else:
        assert token_stats is not None
        rows_per_epoch = int(token_stats["packed_rows"] if use_packing else token_stats["records"])
        steps_per_epoch = math.ceil(rows_per_epoch / args.effective_batch)
        max_steps = steps_per_epoch * args.epochs
        print(
            f"[plan] train_records={token_stats['records']} rows_per_epoch={rows_per_epoch} "
            f"packing={use_packing} steps_per_epoch={steps_per_epoch} "
            f"epochs={args.epochs} max_steps={max_steps}",
            flush=True,
        )

    resume_ignore_data_skip = False
    if resume_path is not None:
        ckpt_meta = _read_train_meta(resume_path)
        if ckpt_meta:
            prev_packing = bool(ckpt_meta.get("use_packing", use_packing))
            if prev_packing != use_packing:
                raise SystemExit(
                    f"resume checkpoint was saved with packing={prev_packing}, but the current "
                    f"backend ({backend!r}) uses packing={use_packing}. Resume with the same "
                    "backend/settings or start a fresh output directory."
                )
            meta_spe = ckpt_meta.get("steps_per_epoch")
            try:
                meta_spe_int = int(meta_spe) if meta_spe is not None else None
            except (TypeError, ValueError):
                meta_spe_int = None
            if meta_spe_int is not None and meta_spe_int != steps_per_epoch:
                if args.subset_records:
                    # Continuation runs intentionally change the record window
                    # (--subset-offset), so a different steps_per_epoch is
                    # expected; the scheduler re-anchors at the resume step.
                    print(
                        f"[resume] note: checkpoint steps_per_epoch={meta_spe_int}, current "
                        f"run has {steps_per_epoch} (continuation window changed)",
                        flush=True,
                    )
                else:
                    raise SystemExit(
                        f"resume checkpoint was saved with steps_per_epoch={meta_spe_int}, but "
                        f"the current run has steps_per_epoch={steps_per_epoch}. Keep the same "
                        "dataset/split/max_seq_len/effective_batch/backend or start fresh."
                    )
            meta_subset = ckpt_meta.get("subset_records")
            try:
                meta_subset_int = int(meta_subset) if meta_subset is not None else 0
            except (TypeError, ValueError):
                meta_subset_int = 0
            if meta_subset_int and args.subset_records and meta_subset_int != args.subset_records:
                print(
                    f"[resume] note: checkpoint subset_records={meta_subset_int}, current run has "
                    f"{args.subset_records} (continuation window changed)",
                    flush=True,
                )
            elif meta_subset_int != args.subset_records and not args.subset_records:
                raise SystemExit(
                    f"resume checkpoint was saved with subset_records={meta_subset_int}, but the "
                    "current run trains the full dataset. Pass --subset-records to continue a "
                    "subset run, or start a fresh output directory."
                )
        completed = _read_completed_epochs(resume_path, steps_per_epoch)
        print(
            f"[resume] checkpoint={resume_path} completed_epoch={completed:.4f} "
            f"target_epochs={args.epochs}",
            flush=True,
        )
        if args.epochs <= math.floor(completed + 1e-6):
            raise SystemExit(
                f"checkpoint already completed {completed:.4f} epochs; "
                f"pass --epochs {math.floor(completed) + 1} (or more) to train another pass"
            )
        try:
            state = json.loads((resume_path / "trainer_state.json").read_text(encoding="utf-8"))
            global_step = int(state.get("global_step", 0) or 0)
        except Exception:
            global_step = 0
        if steps_per_epoch > 0 and global_step > 0 and global_step % steps_per_epoch == 0:
            # Pass 2 starts at an epoch boundary.  The streaming IterableDataset
            # restarts from the beginning of the dataset for the new epoch; do
            # not ask Trainer to fast-forward through a whole epoch of rows.
            resume_ignore_data_skip = True
            print(
                "[resume] epoch-boundary checkpoint: starting the next pass from the "
                "beginning of the dataset (optimizer/scheduler/step state are restored)",
                flush=True,
            )

    # Use a real tokenizer for data even if Unsloth returned a VLM processor.
    model_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    data_tokenizer = model_tokenizer
    try:
        fast_tok = load_fast_tokenizer(args.model)
        probe = next(iter_jsonl_gz(args.dataset))
        chat_source = tokenizer if hasattr(tokenizer, "apply_chat_template") else model_tokenizer
        probe_text = chat_source.apply_chat_template(
            probe["messages"], tokenize=False, add_generation_prompt=False
        )
        a = list(model_tokenizer.encode(probe_text, add_special_tokens=False))
        fast_text = fast_tok.apply_chat_template(
            probe["messages"], tokenize=False, add_generation_prompt=False
        )
        b = list(fast_tok.encode(fast_text, add_special_tokens=False))
        if a == b:
            data_tokenizer = fast_tok
            print("[data] using tokenizer-compat fast tokenizer (token IDs match model tokenizer)", flush=True)
        else:
            print("[data] fast tokenizer IDs differ; using model tokenizer", flush=True)
    except Exception as exc:
        print(f"[data] fast tokenizer check skipped ({exc}); using model tokenizer", flush=True)
    if getattr(data_tokenizer, "chat_template", None) is None:
        tmpl = getattr(tokenizer, "chat_template", None)
        if tmpl is None:
            tmpl = getattr(model_tokenizer, "chat_template", None)
        if tmpl is not None:
            data_tokenizer.chat_template = tmpl

    if args.smoke:
        sample_lengths: List[int] = []
        for rec in iter_jsonl_gz(args.dataset):
            if holdout_ids and rec.get("id") in holdout_ids:
                continue
            text = data_tokenizer.apply_chat_template(
                rec["messages"], tokenize=False, add_generation_prompt=False
            )
            sample_lengths.append(len(data_tokenizer.encode(text, add_special_tokens=False)))
            if len(sample_lengths) >= args.smoke_records:
                break
        if sample_lengths:
            avg_tokens = sum(sample_lengths) / len(sample_lengths)
            if use_packing:
                # Estimate packed full-pass steps from the 32-record smoke sample
                # so the smoke time estimate matches the packed Unsloth run.
                sample_rows = simulate_packed_rows(sample_lengths, args.max_seq_len)
                est_rows = math.ceil(sample_rows * 392000 / len(sample_lengths))
                steps_per_epoch = max(1, math.ceil(est_rows / args.effective_batch))
                print(
                    f"[smoke] sample avg={avg_tokens:.1f} tokens, {sample_rows} packed rows "
                    f"for {len(sample_lengths)} records; estimated full pass "
                    f"~{est_rows} packed rows / {steps_per_epoch} steps",
                    flush=True,
                )
            else:
                steps_per_epoch = max(1, math.ceil(392000 / args.effective_batch))
                print(
                    f"[smoke] sample avg={avg_tokens:.1f} tokens; unpacked fallback "
                    f"estimated full pass ~392000 rows / {steps_per_epoch} steps",
                    flush=True,
                )

    from datasets import Features, IterableDataset, Sequence as DatasetSequence, Value

    features = Features(
        {
            "input_ids": DatasetSequence(Value("int64")),
            "labels": DatasetSequence(Value("int64")),
            "seq_lengths": DatasetSequence(Value("int64")),
        }
    )
    gen_kwargs = dict(
        dataset_path=args.dataset,
        holdout_ids=holdout_ids,
        tokenizer=data_tokenizer,
        max_seq_len=args.max_seq_len,
        limit_records=args.smoke_records if args.smoke else (args.subset_records or None),
        offset_records=0 if args.smoke else args.subset_offset,
        # The generator repeats the dataset; max_steps bounds the run.  This
        # keeps mid-epoch resume (skip_first_batches) working across epochs.
        loop=True,
        pack=use_packing,
        # accelerate already shards an IterableDataset across DDP ranks by
        # default; only do it in the generator too when asked (SHARD_BY_RANK=1),
        # otherwise rows would be sharded twice.
        rank=int(os.environ.get("RANK", "0") or 0) if os.environ.get("SHARD_BY_RANK") else 0,
        world=max(1, int(os.environ.get("WORLD_SIZE", "1") or 1)) if os.environ.get("SHARD_BY_RANK") else 1,
    )
    train_dataset = IterableDataset.from_generator(
        pack_generator, gen_kwargs=gen_kwargs, features=features
    )

    checkpoint_meta = {
        "backend": backend,
        "precision": args.precision,
        "use_packing": use_packing,
        "steps_per_epoch": steps_per_epoch,
        "max_seq_len": args.max_seq_len,
        "effective_batch": args.effective_batch,
        "lora_targets": args.lora_targets,
        "dataset": args.dataset,
        "subset_records": args.subset_records or None,
        "subset_offset": args.subset_offset,
        "split_file": None if args.smoke else str(args.split_file),
    }
    sft_config = _make_sft_config(
        args,
        max_steps=max_steps,
        backend=backend,
        ignore_data_skip=resume_ignore_data_skip,
        packing=use_packing,
    )
    start_time = time.time()
    callback = _make_progress_callback(
        steps_per_epoch,
        log_path,
        start_time,
        checkpoint_meta,
        run_start=run_start,
        timeout_seconds=args.timeout_seconds,
        save_seconds=args.save_seconds,
    )
    trainer_kwargs: Dict[str, Any] = dict(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        callbacks=[callback],
    )
    if args.precision == "bf16":
        # Smoke #14/#15 proved the pure-bf16 forward is healthy (CE 0.015,
        # top-1 99.6% on the same 2-GPU split) while TRL's fused LM-head loss
        # returns garbage (loss 4.6e8, grad_norm nan, entropy nan) even with
        # zero-init LoRA.  So compute the loss the plain way: a normal forward
        # with labels, letting the model's own loss function handle the shift
        # and masking, and drop seq_lengths (they only matter for packed rows,
        # and the bf16 path trains unpacked single records).
        class _PlainForwardSFT(SFTTrainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                inputs = dict(inputs)
                labels = inputs.pop("labels", None)
                inputs.pop("seq_lengths", None)
                inputs["use_cache"] = False
                outputs = model(**inputs)
                logits = outputs.logits
                if labels is not None:
                    # Cross-entropy over the response tokens only, computed in
                    # 1024-token chunks: the vocab is ~248k wide, so even the
                    # masked fp32 logits of one 8k-token row are ~7 GB and
                    # OOM'd both GPUs.  Chunking keeps the loss buffers at
                    # ~1 GB while the sum/count reduction stays exact.
                    lab = labels.to(logits.device)
                    shift_labels = lab[:, 1:]
                    shift_logits = logits[:, :-1, :]
                    ce_sum = logits.new_zeros((), dtype=torch.float32)
                    n_tok = 0
                    for b in range(shift_labels.size(0)):
                        pos = (shift_labels[b] != -100).nonzero(as_tuple=True)[0]
                        for start in range(0, pos.numel(), 1024):
                            idx = pos[start : start + 1024]
                            ce_sum = ce_sum + torch.nn.functional.cross_entropy(
                                shift_logits[b, idx].float(),
                                shift_labels[b, idx],
                                reduction="sum",
                            )
                            n_tok += int(idx.numel())
                    if n_tok > 0:
                        loss = ce_sum / max(n_tok, 1)
                    else:
                        loss = logits.sum() * 0.0
                else:
                    loss = outputs.loss
                if (
                    isinstance(loss, torch.Tensor)
                    and loss.device.type == "cuda"
                    and loss.device.index not in (None, 0)
                ):
                    loss = loss.to("cuda:0")
                return (loss, outputs) if return_outputs else loss

        trainer_cls: Any = _PlainForwardSFT
        print("[fix] bf16: plain forward + model loss (TRL fused kernel produces garbage)", flush=True)
    else:
        trainer_cls = SFTTrainer
    try:
        trainer = trainer_cls(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = trainer_cls(tokenizer=tokenizer, **trainer_kwargs)

    # torch.compile + gradient-checkpointing recomputation can select a
    # different compiled graph when a new tensor shape appears mid-run
    # (pytorch/pytorch#166926) — this killed two runs ~30 min after resume.
    # The upstream error message prescribes disabling Dynamo's LRU cache.
    try:
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = 64
        torch._C._dynamo.eval_frame._set_lru_cache(False)
        print("[fix] dynamo LRU cache disabled, cache_size_limit=64", flush=True)
    except Exception as exc:
        print(f"[fix] dynamo adjustments skipped: {type(exc).__name__}: {exc}", flush=True)

    trainer_args = getattr(trainer, "args", sft_config)
    actual_packing = bool(getattr(trainer_args, "packing", False))
    actual_padding_free = bool(getattr(trainer_args, "padding_free", False)) or bool(
        getattr(trainer, "padding_free", False)
    )
    collator = getattr(trainer, "data_collator", None)
    collator_padding_free = bool(getattr(collator, "padding_free", False))
    if use_packing:
        collator_wrapped = bool(getattr(collator, "_unsloth_packing_wrapped", False))
        if not (actual_packing and actual_padding_free and collator_padding_free and collator_wrapped):
            raise SystemExit(
                "Unsloth did not keep sample packing active for this run "
                f"(args.packing={actual_packing}, args.padding_free={actual_padding_free}, "
                f"collator.padding_free={collator_padding_free}, packed_collator={collator_wrapped}). "
                "The dataset contains pre-packed rows, so training without document-boundary "
                "packing would mix documents. Fix the Unsloth warning above, or use "
                "--backend transformers (unpacked fallback)."
            )
    elif actual_packing or actual_padding_free or collator_padding_free:
        raise SystemExit(
            "The transformers fallback unexpectedly enabled packing or padding-free batching "
            f"(packing={actual_packing}, padding_free={actual_padding_free or collator_padding_free}); "
            "refusing to train packed rows without document-boundary support."
        )

    # transformers' Trainer asserts the loss sits on args.device (cuda:0), but
    # TRL's fused LM head computes it on the lm_head's device (cuda:1 when the
    # base is sharded).  Move the scalar loss back before Trainer checks it --
    # .to() is differentiable, so gradients still flow to every device.
    if args.precision == "bf16":
        try:
            import torch as _torch

            _root_dev = _torch.device("cuda:0")

            _orig_compute_loss = trainer.compute_loss

            def _compute_loss_on_root(model, inputs, return_outputs=False, num_items_in_batch=None):
                if return_outputs:
                    loss, outputs = _orig_compute_loss(
                        model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                    )
                    if isinstance(loss, _torch.Tensor) and loss.device != _root_dev:
                        loss = loss.to(_root_dev)
                    return loss, outputs
                loss = _orig_compute_loss(
                    model, inputs, return_outputs=False, num_items_in_batch=num_items_in_batch
                )
                if isinstance(loss, _torch.Tensor) and loss.device != _root_dev:
                    loss = loss.to(_root_dev)
                return loss

            trainer.compute_loss = _compute_loss_on_root
            print("[fix] compute_loss moves the fused loss to cuda:0 (model parallel)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] compute_loss device fix skipped: {exc}", flush=True)

    train_result = trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)
    elapsed = time.time() - start_time
    global_step = int(trainer.state.global_step)
    steps_per_sec = global_step / elapsed if elapsed > 0 else 0.0
    full_steps = steps_per_epoch
    est_hours = full_steps / steps_per_sec / 3600.0 if steps_per_sec > 0 else float("nan")
    timed_out = bool(getattr(callback, "timed_out", False))
    completed = global_step >= max_steps
    print(
        f"[train] {'done' if completed else 'stopped'} step={global_step}/{max_steps} "
        f"elapsed={elapsed:.1f}s steps/s={steps_per_sec:.4f} "
        f"estimated_full_pass_hours={est_hours:.2f}",
        flush=True,
    )

    summary: Dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if args.smoke else "full",
        "backend": backend,
        "precision": args.precision,
        "packing": use_packing,
        "model": args.model,
        "dataset": args.dataset,
        "output_dir": str(output_dir),
        "artifact_dir": str(args.artifact_dir),
        "max_seq_len": args.max_seq_len,
        "epochs": args.epochs,
        "effective_batch": args.effective_batch,
        "micro_batch": args.micro_batch,
        "gradient_accumulation_steps": args.effective_batch // args.micro_batch,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_targets": args.lora_targets,
        "learning_rate": args.lr,
        "lr_scheduler": "cosine",
        "warmup_ratio": args.warmup_ratio,
        "steps_per_epoch": steps_per_epoch,
        "max_steps": max_steps,
        "global_step": global_step,
        "elapsed_sec": round(elapsed, 2),
        "steps_per_sec": round(steps_per_sec, 6),
        "estimated_full_pass_hours": round(est_hours, 3),
        "timeout_seconds": args.timeout_seconds,
        "save_seconds": args.save_seconds,
        "train_loss": train_result.training_loss if hasattr(train_result, "training_loss") else None,
        "token_stats": token_stats,
        "holdout_split_file": None if args.smoke else str(args.split_file),
        "resume_from": str(resume_path) if resume_path else None,
    }

    if not completed:
        # Graceful timeout (or another early stop): the Trainer callback saved
        # the latest checkpoint at this step and stopped the loop.  Keep that
        # checkpoint resumable, copy the small progress files, and exit cleanly
        # so the next 6-hour run can auto-resume.
        latest = _latest_checkpoint_dir(output_dir)
        latest_step: Optional[int] = None
        if latest is not None and latest.name.startswith("checkpoint-"):
            suffix = latest.name.split("-")[-1]
            if suffix.isdigit():
                latest_step = int(suffix)
        if latest is not None and latest_step == global_step:
            _write_train_meta(latest, checkpoint_meta)
            final_checkpoint = _link_checkpoint_final(output_dir, latest) or latest
        else:
            final_checkpoint = _save_final_checkpoint(trainer, output_dir, checkpoint_meta)
        summary.update(
            {
                "status": "timeout_checkpoint_saved" if timed_out else "stopped_early",
                "adapter_dir": None,
                "checkpoint_final": str(final_checkpoint) if final_checkpoint else None,
                "merged_dir": None,
                "merge_method": None,
                "merge_error": None,
            }
        )
        (output_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"[save] final checkpoint: {final_checkpoint}", flush=True)
        print(f"[save] summary: {output_dir / 'training_summary.json'}", flush=True)
        if args.merge_on_stop:
            # Strict-timing runs: even when the clock stops training early,
            # merge what was learned so a usable model is always produced.
            merged_dir = output_dir / "merged"
            try:
                _merge_and_save(model, tokenizer, merged_dir, args.merge_method, backend)
                print(f"[save] merged model saved to {merged_dir} ({args.merge_method})", flush=True)
                summary.update(
                    {
                        "merged_dir": str(merged_dir),
                        "merge_method": args.merge_method,
                        "status": "timeout_merged",
                    }
                )
                (output_dir / "training_summary.json").write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
            except Exception as exc:
                print(f"[error] merge-on-stop failed: {exc}", flush=True)
        _publish_artifacts(Path(args.artifact_dir), output_dir, args.split_file, ())
        print(
            f"[{'timeout' if timed_out else 'stop'}] saved checkpoint at step={global_step}/{max_steps} "
            f"and exiting cleanly; run the same command again to auto-resume "
            f"(total elapsed={time.time() - run_start:.0f}s)",
            flush=True,
        )
        return 0

    final_checkpoint = _save_final_checkpoint(trainer, output_dir, checkpoint_meta)
    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    try:
        tokenizer.save_pretrained(str(adapter_dir))
    except Exception:
        pass

    merged_dir = output_dir / "merged"
    merge_error: Optional[str] = None
    if args.smoke:
        print("[smoke] skipping merge (smoke checks training/save path only)", flush=True)
    else:
        try:
            _merge_and_save(model, tokenizer, merged_dir, args.merge_method, backend)
            print(f"[save] merged model saved to {merged_dir} ({args.merge_method})", flush=True)
        except Exception as exc:
            merge_error = str(exc)
            print(f"[error] merge failed: {exc}", flush=True)

    summary.update(
        {
            "status": "completed_merge_failed" if merge_error else "completed",
            "adapter_dir": str(adapter_dir),
            "checkpoint_final": str(final_checkpoint) if final_checkpoint else None,
            "merged_dir": None if args.smoke else str(merged_dir),
            "merge_method": None if args.smoke else args.merge_method,
            "merge_error": merge_error,
        }
    )
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[save] adapter: {adapter_dir}", flush=True)
    print(f"[save] final checkpoint: {final_checkpoint}", flush=True)
    print(f"[save] summary: {output_dir / 'training_summary.json'}", flush=True)
    _publish_artifacts(
        Path(args.artifact_dir),
        output_dir,
        args.split_file,
        ("adapter", "merged"),
    )
    if args.smoke:
        print(
            f"[smoke] measured {steps_per_sec:.4f} steps/sec; estimated full pass "
            f"({full_steps} steps at effective batch {args.effective_batch}): {est_hours:.2f} hours",
            flush=True,
        )
    if merge_error:
        raise SystemExit(f"training finished but merge failed: {merge_error}")
    return 0


# ---------------------------------------------------------------------------
# CPU mock smoke
# ---------------------------------------------------------------------------


def mock_train(args: argparse.Namespace) -> int:
    """CPU-only stand-in for --smoke: exercises streaming, 20 steps, and saves."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for rec in iter_jsonl_gz(args.dataset):
        records.append(rec)
        if len(records) >= args.smoke_records:
            break
    if not records:
        raise SystemExit("dataset is empty")
    tokenizer = None
    token_lengths: List[int] = []
    try:
        tokenizer = load_fast_tokenizer(args.model)
        for rec in records:
            text = tokenizer.apply_chat_template(
                rec["messages"], tokenize=False, add_generation_prompt=False
            )
            token_lengths.append(len(tokenizer.encode(text, add_special_tokens=False)))
    except Exception as exc:
        print(f"[mock] tokenizer unavailable ({exc}); using character-length estimate", flush=True)
        token_lengths = [max(1, len(json.dumps(r["messages"])) // 4) for r in records]
    stats = {
        "records": len(records),
        "mean_tokens": round(sum(token_lengths) / len(token_lengths), 2),
        "median_tokens": sorted(token_lengths)[len(token_lengths) // 2],
        "max_tokens": max(token_lengths),
        "max_seq_len": args.max_seq_len,
        "cut_at_max_seq_len": sum(1 for x in token_lengths if x > args.max_seq_len),
    }
    print(
        f"[mock] loaded {len(records)} records; token sample mean={stats['mean_tokens']} "
        f"median={stats['median_tokens']} max={stats['max_tokens']} "
        f"cut>{args.max_seq_len}={stats['cut_at_max_seq_len']}",
        flush=True,
    )
    log_path = output_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()
    sample_rows = simulate_packed_rows(token_lengths, args.max_seq_len)
    est_packed_rows = math.ceil(sample_rows * 392000 / len(token_lengths))
    full_steps = max(1, math.ceil(est_packed_rows / args.effective_batch))
    t0 = time.time()
    losses: List[float] = []
    for step in range(1, args.smoke_steps + 1):
        loss = 2.4 * math.exp(-step / 8.0) + 0.15 + 0.01 * math.sin(step)
        losses.append(loss)
        elapsed = max(time.time() - t0, 1e-6)
        sps = step / elapsed
        est = full_steps / sps / 3600.0
        print(
            f"[mock-train] step={step} loss={loss:.4f} lr={args.lr:.2e} "
            f"steps/s={sps:.4f} est_full_pass_hours={est:.2f}",
            flush=True,
        )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "step": step,
                        "loss": loss,
                        "learning_rate": args.lr,
                        "steps_per_sec": sps,
                        "est_full_pass_hours": est,
                    }
                )
                + "\n"
            )
    elapsed = max(time.time() - t0, 1e-6)
    sps = args.smoke_steps / elapsed
    est_hours = full_steps / sps / 3600.0
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "mock": True,
                "r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "target_modules": target_modules_for(args.lora_targets),
                "note": "CPU mock smoke placeholder; not a real adapter",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ckpt = output_dir / "checkpoint-final"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": args.smoke_steps,
                "epoch": 1.0,
                "mock": True,
                "note": "CPU mock smoke placeholder; not resumable for real training",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke_mock",
        "mock": True,
        "model": args.model,
        "dataset": args.dataset,
        "output_dir": str(output_dir),
        "max_seq_len": args.max_seq_len,
        "smoke_records": len(records),
        "smoke_steps": args.smoke_steps,
        "effective_batch": args.effective_batch,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_targets": args.lora_targets,
        "learning_rate": args.lr,
        "lr_scheduler": "cosine",
        "warmup_ratio": args.warmup_ratio,
        "token_sample_stats": stats,
        "steps_per_sec": round(sps, 6),
        "estimated_full_pass_hours": round(est_hours, 3),
        "full_pass_steps": full_steps,
        "final_loss": losses[-1],
        "adapter_dir": str(adapter_dir),
        "checkpoint_final": str(ckpt),
        "merged_dir": None,
        "note": "CPU mock smoke; no real model was loaded or trained",
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[mock] done: {args.smoke_steps} steps on {len(records)} records; "
        f"measured {sps:.4f} steps/sec; estimated full pass ({full_steps} steps): "
        f"{est_hours:.2f} hours (mock timing, not an A100 estimate)",
        flush=True,
    )
    print(f"[mock] wrote {output_dir / 'training_summary.json'}", flush=True)
    return 0


def merge_only(args: argparse.Namespace) -> int:
    """No training: load the latest checkpoint and merge-save the model."""
    import torch

    output_dir = Path(args.output_dir)
    ckpt = _find_auto_resume(output_dir)
    if ckpt is None:
        raise SystemExit(f"no resumable checkpoint under {output_dir}")
    print(f"[merge-only] loading checkpoint {ckpt}", flush=True)

    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(ckpt),
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,
        dtype=torch.bfloat16,
    )
    merged_dir = output_dir / "merged"
    _merge_and_save(model, tokenizer, merged_dir, args.merge_method, "unsloth")
    print(f"[save] merged model saved to {merged_dir} ({args.merge_method})", flush=True)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "merge_only",
        "backend": "unsloth",
        "model": args.model,
        "output_dir": str(output_dir),
        "checkpoint": str(ckpt),
        "merged_dir": str(merged_dir),
        "merge_method": args.merge_method,
        "status": "merged",
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _publish_artifacts(Path(args.artifact_dir), output_dir, None, ())
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="QLoRA training for Qwen4-35B-A3B on the 400k deep-coding dataset."
    )
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="input .jsonl.gz dataset")
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF model repo or local model path")
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="output directory")
    p.add_argument(
        "--artifact-dir",
        default=DEFAULT_ARTIFACT_DIR,
        help="directory for fetched progress/final artifacts (default: /work/output)",
    )
    p.add_argument("--split-file", default=DEFAULT_SPLIT_FILE, help="holdout split JSON path")
    p.add_argument("--holdout-size", type=int, default=DEFAULT_HOLDOUT_SIZE)
    p.add_argument("--split-seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--overwrite-split", action="store_true")
    p.add_argument("--prepare-split-only", action="store_true")
    p.add_argument("--token-stats-only", action="store_true")
    p.add_argument("--stats-workers", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument(
        "--subset-records",
        type=int,
        default=0,
        help="train on only the first N non-holdout records per epoch (0 = full dataset)",
    )
    p.add_argument(
        "--subset-offset",
        type=int,
        default=0,
        help="skip the first N non-holdout records before the subset window, so continuation "
        "runs train on fresh examples (use with --resume and --epochs k+1)",
    )
    p.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    p.add_argument("--epochs", type=int, default=1, help="total epochs to train (default 1)")
    p.add_argument("--effective-batch", type=int, default=DEFAULT_EFFECTIVE_BATCH)
    p.add_argument("--micro-batch", type=int, default=DEFAULT_MICRO_BATCH)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    p.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    p.add_argument(
        "--lora-targets",
        choices=["all", "attention"],
        default="all",
        help="all = attention + MLP linear layers (default); attention = attention only",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--save-steps", type=int, default=DEFAULT_SAVE_STEPS)
    p.add_argument("--save-total-limit", type=int, default=DEFAULT_SAVE_TOTAL_LIMIT)
    p.add_argument(
        "--save-seconds",
        type=int,
        default=DEFAULT_SAVE_SECONDS,
        help="save a time-based checkpoint every N seconds (default: 1500 = 25 min)",
    )
    p.add_argument(
        "--timeout-seconds",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="gracefully save and stop after N seconds from startup (default: 20400 = 5 h 40 m)",
    )
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--backend", choices=["auto", "unsloth", "transformers"], default="auto")
    p.add_argument(
        "--precision",
        choices=["4bit", "bf16"],
        default="4bit",
        help="4bit = NF4 QLoRA base (fits one 80 GB GPU); bf16 = 16-bit base, no quantization, "
        "sharded across every visible GPU with device_map=auto (model parallel, single stream)",
    )
    p.add_argument("--offload-layers", default="auto")
    p.add_argument(
        "--merge-method",
        choices=["merged_4bit", "merged_16bit"],
        default="merged_4bit",
        help="merged_4bit fits the 170GB VM disk alongside the 106GiB base model",
    )
    p.add_argument("--resume", default=None, help="resumable checkpoint directory (pass 2)")
    p.add_argument("--smoke", action="store_true", help="20 steps on 32 records")
    p.add_argument("--smoke-records", type=int, default=DEFAULT_SMOKE_RECORDS)
    p.add_argument("--smoke-steps", type=int, default=DEFAULT_SMOKE_STEPS)
    p.add_argument("--mock-model", action="store_true", help="CPU-only mock smoke (no GPU)")
    p.add_argument(
        "--merge-only",
        nargs="?",
        const="auto",
        default=None,
        help="skip training: load the latest checkpoint and merge-save the model",
    )
    p.add_argument(
        "--merge-on-stop",
        action="store_true",
        help="also merge the model when a run stops on its time budget, so a usable "
        "model always exists (adds the merge time after training stops)",
    )
    return p


def validate_args(args: argparse.Namespace) -> None:
    if args.effective_batch <= 0 or args.micro_batch <= 0:
        raise SystemExit("--effective-batch and --micro-batch must be positive")
    if args.effective_batch % args.micro_batch != 0:
        raise SystemExit("--effective-batch must be divisible by --micro-batch")
    if args.max_seq_len <= 0:
        raise SystemExit("--max-seq-len must be positive")
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    if args.holdout_size < 0:
        raise SystemExit("--holdout-size must be non-negative")
    if args.subset_records < 0:
        raise SystemExit("--subset-records must be non-negative")
    if args.subset_offset < 0:
        raise SystemExit("--subset-offset must be non-negative")
    if args.save_seconds <= 0:
        raise SystemExit("--save-seconds must be positive")
    if args.timeout_seconds <= 0:
        raise SystemExit("--timeout-seconds must be positive")
    if args.smoke and args.resume:
        raise SystemExit("--smoke cannot be combined with --resume")
    if args.mock_model and not args.smoke:
        print("[mock] --mock-model without --smoke: running the 20-step mock smoke anyway", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke and args.output_dir == DEFAULT_OUTPUT_DIR:
        args.output_dir = DEFAULT_SMOKE_OUTPUT_DIR
    validate_args(args)
    if args.prepare_split_only:
        split = prepare_holdout_split(
            args.dataset,
            args.split_file,
            holdout_size=args.holdout_size,
            seed=args.split_seed,
            overwrite=args.overwrite_split,
        )
        print(json.dumps(split["counts"], indent=2), flush=True)
        return 0
    if args.token_stats_only:
        stats = compute_token_stats(
            args.dataset,
            args.model,
            args.max_seq_len,
            holdout_ids=None,
            workers=args.stats_workers,
        )
        print(json.dumps(stats, indent=2), flush=True)
        return 0
    if args.mock_model:
        return mock_train(args)
    if args.merge_only is not None:
        return merge_only(args)
    return train_real(args)


if __name__ == "__main__":
    raise SystemExit(main())
