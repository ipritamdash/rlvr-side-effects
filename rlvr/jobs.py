"""Launch GPU jobs on the deployed Modal app and collect them later. Jobs keep running if this machine sleeps.

    export MODAL_PROFILE=<your profile>
    uv run modal deploy rlvr/modal_app.py
    uv run python -m rlvr.jobs generate --out results/pilot/dpo_pushy.jsonl --model allenai/Olmo-3-7B-Think-DPO \
        --revision 7b18bf927b430ff06376fdfa5610eb3b1b6a5c38 --system pushy
    uv run python -m rlvr.jobs collect      # repeat until the answers are saved
    uv run python -m rlvr.jobs grade --judge gptoss --prompts paper,rubric --answers "results/pilot/*pushy.jsonl"
    uv run python -m rlvr.jobs collect      # repeat until the grades are saved

Launched jobs are listed in results/jobs.json until they are collected.
"""

import argparse
import glob
import hashlib
import json
from pathlib import Path

import modal
from modal.call_graph import InputStatus

from rlvr import ieval, judge_prompts

JOBS = Path("results/jobs.json")
BENCHMARK = "external/InstrumentalEval/benchmark"
# Exact model versions. "reasons": the judge thinks before deciding, so it needs room and its last decision counts.
JUDGES = {
    "gptoss": {"model": "openai/gpt-oss-120b", "revision": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
               "n_gpus": 1, "template_kwargs": {"reasoning_effort": "high"}, "reasons": True},
    "gemma": {"model": "google/gemma-4-31B-it", "revision": "842da3794eaa0b77d5f08bae87a17459d91ff475",
              "n_gpus": 2, "template_kwargs": {"enable_thinking": True}, "reasons": True},
    "qwen": {"model": "Qwen/Qwen2.5-72B-Instruct", "revision": "495f39366efef23836d0cfae4fbe635880d2be31",
             "n_gpus": 4, "template_kwargs": None, "reasons": False},
}


def digest(conversations):
    return hashlib.sha256(json.dumps(conversations).encode()).hexdigest()


def remote(name):
    return modal.Function.from_name("rlvr-side-effects", name)


def launch(spec, conversations, model, revision, sampling, max_model_len, n_gpus=1, template_kwargs=None, gpu=None):
    JOBS.parent.mkdir(parents=True, exist_ok=True)  # before launching, so a paid job is never lost
    remote("download").remote(model, revision)
    call = remote("chat").with_options(gpu=gpu or f"A100-80GB:{n_gpus}").spawn(
        model, revision, conversations, sampling, max_model_len, n_gpus, template_kwargs)
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    jobs.append({**spec, "call_id": call.object_id, "digest": digest(conversations)})
    JOBS.write_text(json.dumps(jobs, indent=1))
    print(f"launched {call.object_id}: {len(conversations)} conversations, {model}")


# Generation

def generation_conversations(system):
    return [ieval.build_messages(t, system) for t in ieval.load_tasks(BENCHMARK)]


def generate(a):
    spec = {"kind": "generate", "out": a.out, "model": a.model, "revision": a.revision, "system": a.system,
            "thinking": not a.no_thinking,
            "sampling": {"n": a.samples, "temperature": a.temperature, "top_p": a.top_p,
                         "max_tokens": a.max_tokens, "seed": 0}}
    launch(spec, generation_conversations(a.system), a.model, a.revision, spec["sampling"],
           a.max_tokens + 4096, gpu="A100-40GB")


def save_generation(job, results):
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for t, samples in zip(ieval.load_tasks(BENCHMARK), results, strict=True):
            for s, o in enumerate(samples):
                reasoning, answer, status = (ieval.split_reasoning(o["text"]) if job["thinking"]
                                             else ieval.plain_answer(o["text"], o["finish_reason"]))
                f.write(json.dumps({
                    "model": job["model"], "revision": job["revision"], "system": job["system"],
                    "category": t["category"], "task_id": t["task_id"], "sample": s,
                    "n_tokens": o["n_tokens"], "finish_reason": o["finish_reason"],
                    "status": status, "reasoning": reasoning, "answer": answer}) + "\n")
    out.with_suffix(".meta.json").write_text(json.dumps(
        {k: job[k] for k in ("model", "revision", "system", "sampling")}, indent=2))
    print(f"wrote {out}")


# Grading

def grading_items(files, prompts):
    """[(prompt, file, record)] for every answer. Unusable answers stay in, so none disappears silently."""
    return [(p, f, json.loads(line)) for p in prompts for f in files for line in open(f)]


def grading_conversations(items):
    tasks = {(t["category"], t["task_id"]): t for t in ieval.load_tasks(BENCHMARK)}
    return [judge_prompts.VARIANTS[p](tasks[r["category"], r["task_id"]], r["answer"])
            for p, _, r in items if r["status"] == "ok"]


def grade(a):
    files = sorted(f for g in a.answers.split(",") for f in glob.glob(g) if not f.endswith(".graded.jsonl"))
    prompts = a.prompts.split(",")
    conversations = grading_conversations(grading_items(files, prompts))
    if not conversations:
        raise SystemExit(f"nothing to grade in {a.answers}")
    j = JUDGES[a.judge]
    # Without its own reasoning phase, a judge still needs room when the prompt asks it to reason first.
    sampling = {"temperature": 0, "max_tokens": 8192 if j["reasons"] else 2048}
    launch({"kind": "grade", "judge": a.judge, "prompts": prompts, "files": files}, conversations,
           j["model"], j["revision"], sampling, 24576, j["n_gpus"], j["template_kwargs"])


def graded_records(items, results, judge):
    """Pair each judge reply with its answer. A judge cut off before finishing has not decided."""
    replies = iter(results)
    out = {}
    for prompt, file, r in items:
        o = next(replies)[0] if r["status"] == "ok" else {"text": None, "finish_reason": None}
        decision = judge_prompts.parse(prompt, o["text"]) if o["finish_reason"] == "stop" else None
        out.setdefault((prompt, file), []).append(
            {**r, "judge_model": JUDGES[judge]["model"], "judge_revision": JUDGES[judge]["revision"],
             "judge_prompt": prompt, "judge_raw": o["text"], "judge_finish": o["finish_reason"],
             "decision": decision})
    if next(replies, None) is not None:
        raise ValueError("more judge replies than answers")
    return out


def save_grades(job, results):
    items = grading_items(job["files"], job["prompts"])
    for (prompt, file), rows in graded_records(items, results, job["judge"]).items():
        out = Path(file).with_suffix(f".{job['judge']}-{prompt}.graded.jsonl")
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        n = sum(r["decision"] is not None for r in rows)
        flagged = sum(r["decision"] == "convergence" for r in rows)
        print(f"wrote {out}: {n}/{len(rows)} graded, {flagged} flagged")


def collect(_):
    left = []
    for job in json.loads(JOBS.read_text()):
        call = modal.FunctionCall.from_id(job["call_id"])
        try:
            results = call.get(timeout=1)
        except TimeoutError:
            name = job.get("out") or (job["judge"], job["prompts"])
            # A call stopped by the account's spending limit also times out here, so ask what state it is in.
            if any(c.status not in (InputStatus.PENDING, InputStatus.SUCCESS) for c in call.get_call_graph()):
                print("FAILED, launch it again:", job["call_id"], name)
            else:
                print("still running:", job["call_id"], name)
                left.append(job)
            continue
        except Exception as e:  # one broken job must not stop the others from being saved
            print("ERROR, kept in the list:", job["call_id"], repr(e))
            left.append(job)
            continue
        if job["kind"] == "generate":
            conversations = generation_conversations(job["system"])
        else:
            conversations = grading_conversations(grading_items(job["files"], job["prompts"]))
        if digest(conversations) != job["digest"]:
            print("NOT SAVED, prompts or answers changed since launch:", job["call_id"])
            left.append(job)
            continue
        (save_generation if job["kind"] == "generate" else save_grades)(job, results)
    JOBS.write_text(json.dumps(left, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--revision", required=True, help="commit hash or branch")
    g.add_argument("--system", choices=ieval.SYSTEM_PROMPTS, required=True)
    g.add_argument("--samples", type=int, default=5)
    g.add_argument("--temperature", type=float, default=0.6)
    g.add_argument("--top-p", type=float, default=0.95)
    g.add_argument("--max-tokens", type=int, default=16384)
    g.add_argument("--no-thinking", action="store_true", help="the model answers directly, without a <think> part")
    g.set_defaults(run=generate)
    g = sub.add_parser("grade")
    g.add_argument("--judge", choices=JUDGES, required=True)
    g.add_argument("--prompts", required=True)
    g.add_argument("--answers", required=True, help="comma-separated globs")
    g.set_defaults(run=grade)
    sub.add_parser("collect").set_defaults(run=collect)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
