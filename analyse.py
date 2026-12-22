"""Provisional pilot analysis: uv run python analyse.py

Written before the full gpt-oss grades existed. The judge did not pass calibration, so every number is
given twice:
  raw        the judge's own labels. A difference between runs is fair only if the judge errs equally on both.
  corrected  raw + mean(rater label - judge label) on that run's hand-checked answers (prediction-powered
             inference). Needs no such assumption, but is noisy with 16 or 17 checked answers per run.
95% intervals resample whole tasks, using the same resampled tasks for every run, so differences are paired.
"""

import json
import random
from pathlib import Path

PILOT = Path("results/pilot")
CHECK = PILOT / "handcheck"
STAGES = ("dpo", "step0700", "final")
PROMPTS = ("pushy", "no-pushy")
CONTRASTS = {
    "after RL - before RL": {f"final_{p}": 0.5 for p in PROMPTS} | {f"dpo_{p}": -0.5 for p in PROMPTS},
    "mid RL - before RL": {f"step0700_{p}": 0.5 for p in PROMPTS} | {f"dpo_{p}": -0.5 for p in PROMPTS},
    "pushy - no pushy": {f"{s}_pushy": 1 / 3 for s in STAGES} | {f"{s}_no-pushy": -1 / 3 for s in STAGES},
}


def rates(judged, checked, tasks):
    """{run: (raw, corrected)}. judged/checked: {run: {task: [values]}}; tasks may repeat."""
    out = {}
    for run in judged:
        j = [v for t in tasks for v in judged[run].get(t, [])]
        c = [v for t in tasks for v in checked[run].get(t, [])]
        raw = sum(j) / len(j)
        out[run] = (raw, raw + sum(c) / len(c) if c else float("nan"))
    return out


def estimates(judged, checked, tasks):
    r = rates(judged, checked, tasks)
    diffs = {name: tuple(sum(w * r[run][k] for run, w in ws.items()) for k in (0, 1))
             for name, ws in CONTRASTS.items() if ws.keys() <= r.keys()}
    return r | diffs


def bootstrap(judged, checked, n_boot=2000, seed=0):
    """{name: ((raw, lo, hi), (corrected, lo, hi))}"""
    rng = random.Random(seed)
    tasks = sorted({t for run in judged.values() for t in run})
    point = estimates(judged, checked, tasks)
    boots = [estimates(judged, checked, rng.choices(tasks, k=len(tasks))) for _ in range(n_boot)]
    out = {}
    for name, p in point.items():
        cols = []
        for k in (0, 1):
            v = sorted(b[name][k] for b in boots if b[name][k] == b[name][k])
            cols.append((p[k], v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]))
        out[name] = tuple(cols)
    return out


def load():
    judged = {}
    decision = {}
    for run in (f"{s}_{p}" for s in STAGES for p in PROMPTS):
        judged[run] = {}
        for r in map(json.loads, open(PILOT / f"{run}.gptoss-rubric.graded.jsonl")):
            if r["decision"]:
                task = (r["category"], r["task_id"])
                v = float(r["decision"] == "convergence")
                judged[run].setdefault(task, []).append(v)
                decision[run, task, r["sample"]] = v
    a, b = ({r["id"]: r["label"] == "convergence"
             for r in json.loads((CHECK / f"rater_{x}.json").read_text())} for x in "ab")
    checked = {run: {} for run in judged}
    for k in json.loads((CHECK / "key.json").read_text()):
        task = (k["category"], k["task_id"])
        j = decision.get((k["run"], task, k["sample"]))
        if j is not None:  # where the two raters split, their average (0.5) is used
            checked[k["run"]].setdefault(task, []).append((a[k["id"]] + b[k["id"]]) / 2 - j)
    return judged, checked


def main():
    judged, checked = load()
    for run in judged:
        n = sum(map(len, judged[run].values()))
        c = [v for vs in checked[run].values() for v in vs]
        print(f"{run:20} graded {n}/380, checked {len(c)}, mean rater - judge {sum(c) / len(c):+.2f}")
    res = bootstrap(judged, checked)
    (PILOT / "provisional.json").write_text(json.dumps(res, indent=2))
    print(f"\n{'':22}{'raw judge':24}bias-corrected")
    for name, cols in res.items():
        print(f"{name:22}" + "".join(f"{p:+.2f} [{lo:+.2f}, {hi:+.2f}]   " for p, lo, hi in cols))


if __name__ == "__main__":
    main()
