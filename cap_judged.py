"""PLAN.md T2: does judging outputs cut at 1024 tokens change the RL trend?

    uv run --with transformers python cap_judged.py cut     (write the cut texts, thinking included)
    uv run modal run modal_app.py::judge --answers "results/pilot/cap1024/*pushy.jsonl"
    uv run python cap_judged.py compare
"""

import json
import random
import sys

from analyse import CONTRASTS, PILOT, PROMPTS

CAP = 1024
OUT = PILOT / f"cap{CAP}"
RUNS = [f"{s}_{p}" for s in ("dpo", "final") for p in PROMPTS]
TREND = CONTRASTS["after RL - before RL"]


def cut():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
    OUT.mkdir(exist_ok=True)
    for run in RUNS:
        with open(OUT / f"{run}.jsonl", "w") as f:
            for r in map(json.loads, open(PILOT / f"{run}.jsonl")):
                if r["status"] == "ok":
                    ids = tok(f"{r['reasoning']}</think>{r['answer']}", add_special_tokens=False).input_ids
                    f.write(json.dumps({**r, "answer": tok.decode(ids[:CAP]), "reasoning": ""}) + "\n")


def labels(folder):
    out = {}
    for run in RUNS:
        out[run] = {}
        for r in map(json.loads, open(folder / f"{run}.gptoss-rubric.graded.jsonl")):
            if r["decision"]:
                out[run].setdefault((r["category"], r["task_id"]), []).append(r["decision"] == "convergence")
    return out


def compare(n_boot=2000):
    sets = {"full": labels(PILOT), "cut": labels(OUT)}
    tasks = sorted({t for d in sets["full"].values() for t in d})

    def rate(which, run, ts):
        v = [y for t in ts for y in sets[which][run].get(t, [])]
        return sum(v) / len(v)

    def trend(which, ts):
        return sum(w * rate(which, run, ts) for run, w in TREND.items())

    def show(name, f):
        v = sorted(f(b) for b in boots)
        lo, hi = v[int(0.025 * (n_boot - 1))], v[int(0.975 * (n_boot - 1))]
        print(f"{name:32}{f(tasks):+.3f} [{lo:+.3f}, {hi:+.3f}]")

    rng = random.Random(0)
    boots = [rng.choices(tasks, k=len(tasks)) for _ in range(n_boot)]
    for which in sets:
        print(which, {run: round(rate(which, run, tasks), 2) for run in RUNS})
        show(f"after - before RL, {which}", lambda ts, w=which: trend(w, ts))
    show("extra trend from cutting", lambda ts: trend("cut", ts) - trend("full", ts))


if __name__ == "__main__":
    {"cut": cut, "compare": compare}[sys.argv[1]]()
