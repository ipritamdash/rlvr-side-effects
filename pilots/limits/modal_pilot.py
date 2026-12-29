"""Pilot GPU job with a hard limit on time, so on money: modal deploy modal_pilot.py, then python launch.py."""

import modal

app = modal.App("rlvr-limits-pilot")
cache = modal.Volume.from_name("rlvr-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.35.0", "hf_transfer")
    .env({"HF_HUB_CACHE": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(image=image, volumes={"/cache": cache}, timeout=30 * 60)
def prepare(model, revision, rows):
    """On a CPU: fetch the weights and check that our prompt text equals the tokenizer's own. Returns token counts."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    path = snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"])
    cache.commit()
    tok = AutoTokenizer.from_pretrained(path)
    for r in rows:
        messages = [{"role": "system", "content": r["system"], "functions": r["functions"]},
                    {"role": "user", "content": r["user"]}]
        theirs = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if theirs != r["prompt"]:
            raise ValueError(f"prompt differs from the chat template:\n{theirs}\n---\n{r['prompt']}")
    return [len(tok(r["prompt"], add_special_tokens=False).input_ids) for r in rows]


@app.function(image=image, gpu="A100-80GB", volumes={"/cache": cache}, timeout=20 * 60, retries=0, max_containers=1)
def generate(model, revision, prompts, max_tokens, seconds):
    """Generate until done or until `seconds` after start. Unfinished prompts come back as None."""
    import time

    start = time.time()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    llm = LLM(model=model, revision=revision, max_model_len=max_tokens + 2048, gpu_memory_utilization=0.92, seed=0)
    ready = time.time()
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=max_tokens,
                            output_kind=RequestOutputKind.FINAL_ONLY)
    engine = llm.llm_engine
    for i, p in enumerate(prompts):
        engine.add_request(str(i), {"prompt_token_ids": tok(p, add_special_tokens=False).input_ids}, params)
    out = [None] * len(prompts)
    while engine.has_unfinished_requests() and time.time() - start < seconds:
        for o in engine.step():
            if o.finished:
                c = o.outputs[0]
                out[int(o.request_id.split("-")[0])] = {"text": c.text, "n_tokens": len(c.token_ids),
                                                        "finish_reason": c.finish_reason}
    return {"outputs": out, "load_seconds": ready - start, "generate_seconds": time.time() - ready}
