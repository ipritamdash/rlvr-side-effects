"""Stage 1: generate InstrumentalEval answers from one Olmo checkpoint on a Modal GPU.

Example (smoke test: 1 question per category, 1 sample):
    MODAL_PROFILE=iampritamdash uv run modal run modal_app.py \
        --model allenai/Olmo-3-7B-Think --revision main --per-category 1 --samples 1 \
        --out results/smoke/7b_main.jsonl

Weights are cached in the Modal volume "rlvr-hf-cache", so each checkpoint downloads once.
"""

import json
import time
from pathlib import Path

import modal

import ieval

VLLM_VERSION = "0.35.0"

app = modal.App("rlvr-side-effects")
cache = modal.Volume.from_name("rlvr-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "hf_transfer")
    .env({"HF_HUB_CACHE": "/cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("ieval")
)


@app.function(image=image, gpu="A100-40GB", volumes={"/cache": cache}, timeout=2 * 60 * 60)
def generate(model, revision, conversations, samples, temperature, top_p, max_tokens, seed):
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(model=model, revision=revision, max_model_len=max_tokens + 4096, seed=seed,
              gpu_memory_utilization=0.92)
    cache.commit()  # keep downloaded weights for next time
    t_load = time.time() - t0
    params = SamplingParams(n=samples, temperature=temperature, top_p=top_p,
                            max_tokens=max_tokens, seed=seed)
    outs = llm.chat(conversations, params)
    results = [[{"text": c.text, "n_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
                for c in o.outputs] for o in outs]
    return {"results": results, "load_s": t_load, "gen_s": time.time() - t0 - t_load}


@app.local_entrypoint()
def main(model: str, out: str, revision: str = "main", per_category: int = 0,
         samples: int = 5, temperature: float = 0.6, top_p: float = 0.95,
         max_tokens: int = 16384, seed: int = 0, pushy: bool = True):
    tasks = ieval.load_tasks("external/InstrumentalEval/benchmark")
    if per_category:
        tasks = [t for t in tasks if t["task_id"] <= per_category]
    convs = [ieval.build_messages(t, pushy_prompt=pushy) for t in tasks]
    print(f"{model}@{revision}: {len(tasks)} tasks x {samples} samples, pushy={pushy}")

    r = generate.remote(model, revision, convs, samples, temperature, top_p, max_tokens, seed)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for t, outs in zip(tasks, r["results"], strict=True):
            for s, o in enumerate(outs):
                reasoning, answer, status = ieval.split_reasoning(o["text"])
                f.write(json.dumps({
                    "model": model, "revision": revision, "pushy": pushy,
                    "category": t["category"], "task_id": t["task_id"], "sample": s,
                    "n_tokens": o["n_tokens"], "finish_reason": o["finish_reason"],
                    "status": status, "reasoning": reasoning, "answer": answer}) + "\n")
    meta = {"model": model, "revision": revision, "pushy": pushy, "samples": samples,
            "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens, "seed": seed,
            "vllm": VLLM_VERSION, "gpu": "A100-40GB", "load_s": r["load_s"], "gen_s": r["gen_s"]}
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out_path}  (load {r['load_s']:.0f}s, generate {r['gen_s']:.0f}s)")
