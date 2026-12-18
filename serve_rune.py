"""Serve Rune 1 over an OpenAI-compatible HTTP API on the Modal A100.

Used by the "Terminal-Bench on Rune 1" workflow: Harbor (the Terminal-Bench
harness) runs mini-swe-agent inside each task sandbox on the GitHub runner,
and the agent calls this endpoint for every model turn.

    modal deploy serve_rune.py     # start the server (prints its URL)
    modal app stop rune-serve      # stop it again

The model is loaded exactly as eval_bf16.py loads it: 4-bit NF4 for the
nn.Linear layers, the MoE experts stay 16-bit on the GPU, and layer 1's n-gram
table stays in host RAM and runs on the CPU.

Everything heavy (torch, transformers, fastapi) is imported inside the
container only, so `modal deploy` on the runner does not need them.
"""

import json
import os
import time
import uuid

import modal

MODEL_PATH = "/work/checkpoints/pass1/merged"
NGRAM_MODULE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
SERVED_NAME = "rune-1"

app = modal.App("rune-serve")

from runner import hf_secret, image as base_image, volume  # noqa: E402

image = base_image.pip_install("fastapi", "uvicorn").add_local_file("runner.py", "/root/runner.py")


def _load():
    """Load the 16-bit Rune 1 merge in 4-bit, keeping the n-gram table on the CPU."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:  # older transformers
        from transformers import AutoModelForVision2Seq as AutoModelForImageTextToText

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model_cls = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )

    # accelerate's dispatch_model reads a "cpu" entry as an offload and pulls the
    # 38 GiB n-gram table back onto the GPU; attach a plain hook instead so the
    # module runs on the CPU with only its inputs and outputs crossing the bus.
    import transformers.integrations.accelerate as tf_accelerate
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    orig_dispatch = tf_accelerate.dispatch_model

    def dispatch_pin_cpu(model, device_map=None, **kwargs):
        device_map = dict(device_map or {})
        for name, device in device_map.items():
            if device == "cpu" and name:
                add_hook_to_module(
                    model.get_submodule(name),
                    AlignDevicesHook(execution_device=torch.device("cpu"), io_same_device=True),
                )
        model.hf_device_map = device_map
        return model

    tf_accelerate.dispatch_model = dispatch_pin_cpu
    try:
        model = model_cls.from_pretrained(
            MODEL_PATH,
            quantization_config=bnb,
            device_map={NGRAM_MODULE: "cpu", "": 0},
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
    finally:
        tf_accelerate.dispatch_model = orig_dispatch
    model.eval()
    print(f"[serve] Rune 1 loaded in {time.time() - t0:.1f}s", flush=True)
    return model, tokenizer


def _make_api(model, tokenizer):
    import torch
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse

    thinking = os.environ.get("RUNE_THINKING", "0") == "1"
    api = FastAPI(title="Rune 1")

    @api.get("/health")
    def health():
        return {"ok": True, "model": SERVED_NAME}

    @api.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": SERVED_NAME, "object": "model", "owned_by": "quanti-ai"}]}

    def render(messages):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        except Exception:  # noqa: BLE001
            return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)

    def complete(text, max_new, temperature, stop):
        enc = tokenizer(text, return_tensors="pt")
        # Keep the prompt within the GPU's spare memory: the model has ~17 GB
        # free next to its ~68 GB of weights and the logits are ~0.5 MB/token.
        ids = enc.input_ids[:, -6000:].to(model.device)
        kwargs = dict(max_new_tokens=max_new, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=float(temperature))
        else:
            kwargs.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(ids, **kwargs)
        new_ids = out[0][ids.shape[1]:]
        reply = tokenizer.decode(new_ids, skip_special_tokens=True)
        if "</think>" in reply and not thinking:
            reply = reply.split("</think>", 1)[1].lstrip("\n")
        finish = "length" if len(new_ids) >= max_new else "stop"
        for s in stop:
            if s and s in reply:
                reply = reply.split(s, 1)[0]
                finish = "stop"
        return reply, finish, int(ids.shape[1]), int(len(new_ids))

    @api.post("/v1/chat/completions")
    def chat_completions(payload: dict):
        import traceback

        messages = payload.get("messages") or []
        prompt = render(messages)
        max_new = min(int(payload.get("max_completion_tokens") or payload.get("max_tokens") or 512), 512)
        stop = payload.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]

        print(f"[req] {len(messages)} msgs, prompt chars={len(prompt)}, max_new={max_new}", flush=True)
        try:
            reply, finish, n_prompt, n_new = complete(prompt, max_new, payload.get("temperature"), stop)
        except Exception as exc:  # noqa: BLE001
            print("[req] failed: " + "".join(traceback.format_exc(limit=-6)), flush=True)
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"[:500]}, status_code=500)
        print(f"[req] replied {n_new} tokens, finish={finish}", flush=True)
        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if payload.get("stream"):
            def events():
                yield "data: " + json.dumps(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": SERVED_NAME,
                        "choices": [
                            {"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}
                        ],
                    }
                ) + "\n\n"
                yield "data: " + json.dumps(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": SERVED_NAME,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    }
                ) + "\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": SERVED_NAME,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": finish}
            ],
            "usage": {
                "prompt_tokens": n_prompt,
                "completion_tokens": n_new,
                "total_tokens": n_prompt + n_new,
            },
        }

    return api


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/work": volume},
    secrets=[hf_secret],
    cpu=8,
    memory=65536,
    timeout=60 * 60 * 6,
    max_containers=1,
)
@modal.web_server(8000, startup_timeout=900)
def serve():
    model, tokenizer = _load()
    api = _make_api(model, tokenizer)
    import uvicorn

    uvicorn.run(api, host="0.0.0.0", port=8000, log_level="warning")
