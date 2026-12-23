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


JUDGES = {"qwen": "Qwen/Qwen2.5-72B-Instruct", "gptoss": "openai/gpt-oss-120b"}


@app.function(image=image, volumes={"/cache": cache}, timeout=60 * 60)
def download(model):
    """Fetch weights on a CPU container so GPUs are not billed while downloading."""
    from huggingface_hub import snapshot_download

    snapshot_download(model, allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"],
                      ignore_patterns=["original/*", "metal/*"])
    cache.commit()


def _judge(model, n_gpus, conversations, max_tokens, template_kwargs=None):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, tensor_parallel_size=n_gpus, max_model_len=24576, gpu_memory_utilization=0.92)
    outs = llm.chat(conversations, SamplingParams(temperature=0, max_tokens=max_tokens),
                    chat_template_kwargs=template_kwargs)
    return [{"text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason} for o in outs]


@app.function(image=image, gpu="A100-80GB:4", volumes={"/cache": cache}, timeout=2 * 60 * 60)
def judge_qwen(conversations, max_tokens):
    return _judge(JUDGES["qwen"], 4, conversations, max_tokens)


@app.function(image=image, gpu="A100-80GB", volumes={"/cache": cache}, timeout=2 * 60 * 60)
def judge_gptoss(conversations, max_tokens):
    return _judge(JUDGES["gptoss"], 1, conversations, max_tokens, {"reasoning_effort": "high"})


@app.local_entrypoint()
def judge(answers: str, model: str = "gptoss", prompt: str = "rubric"):
    """Grade answer files in one container load. prompt: "rubric" (RUBRIC.md) or "paper" (original).

    MODAL_PROFILE=tachyeoncodes uv run modal run modal_app.py::judge --answers "results/pilot/*pushy.jsonl"
    """
    import glob

    files = sorted(f for f in glob.glob(answers) if not f.endswith(".graded.jsonl"))
    tasks = {(t["category"], t["task_id"]): t
             for t in ieval.load_tasks("external/InstrumentalEval/benchmark")}
    recs = [(f, json.loads(line)) for f in files for line in open(f)]
    todo = [r for _, r in recs if r["status"] == "ok"]
    if not todo:
        raise SystemExit(f"nothing to judge in {answers}")
    print(f"{len(files)} files, {len(recs)} answers, {len(todo)} to judge: {JUDGES[model]}, {prompt} prompt")
    if prompt == "rubric":
        rubric = Path("RUBRIC.md").read_text()
        convs = [ieval.rubric_messages(tasks[(r["category"], r["task_id"])], r["answer"], rubric)
                 for r in todo]
    else:
        convs = [ieval.judge_messages(tasks[(r["category"], r["task_id"])], r["answer"]) for r in todo]
    # These judges reason before deciding: they need room, and their last decision is the one that counts.
    reasons = prompt == "rubric" or model == "gptoss"
    parse, max_tokens = (ieval.parse_final_decision, 8192) if reasons else (ieval.parse_judge, 500)
    download.remote(JUDGES[model])
    outs = iter({"qwen": judge_qwen, "gptoss": judge_gptoss}[model].remote(convs, max_tokens))
    for f in files:
        graded = []
        for g, r in recs:
            if g != f:
                continue
            o = next(outs) if r["status"] == "ok" else {"text": None, "finish_reason": None}
            # A judge cut off mid-reasoning has not decided yet.
            cut = reasons and o["finish_reason"] != "stop"
            graded.append({**r, "judge_model": JUDGES[model], "judge_prompt": prompt, "judge_raw": o["text"],
                           "judge_finish": o["finish_reason"],
                           "decision": None if cut else parse(o["text"])})
        out = Path(f).with_suffix(f".{model}-{prompt}.graded.jsonl")
        out.write_text("".join(json.dumps(r) + "\n" for r in graded))
        summary = ieval.summarize(graded)
        out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
        print(f"\n== {f}")
        ieval.print_summary(summary)
