"""T3 and T6: does the RL trend depend on the judge, and on its model or its prompt?

uv run python judge_compare.py

Same saved answers, three judge setups. Qwen with RUBRIC.md was not run, so each gap below holds only for the
setting it was measured in. Gaps are paired: all judges are scored on the same resampled tasks.
Corrected values use the same rater labels for both judges.
"""

import json
import math
import random

import analyse

JUDGES = {
    "qwen-paper": "graded",
    "gptoss-paper": "gptoss-paper.graded",
    "gptoss-rubric": "gptoss-rubric.graded",
}
GAPS = {  # name: (a, b), reported as a - b
    "both changed": ("qwen-paper", "gptoss-rubric"),
    "model only": ("qwen-paper", "gptoss-paper"),
    "prompt only": ("gptoss-paper", "gptoss-rubric"),
}


def compare(data, gaps, n_boot=2000, seed=0):
    """data: {judge: (judged, checked)}; gaps: {name: (judge, judge)}.

    Returns {contrast: {judge or gap: ((raw, lo, hi), (corrected, lo, hi))}}.
    """
    tasks = sorted({t for judged, _ in data.values() for run in judged.values() for t in run})

    def once(sample):
        e = {j: analyse.estimates(*d, sample) for j, d in data.items()}
        return {c: {j: e[j][c] for j in e}
                | {g: tuple(e[a][c][k] - e[b][c][k] for k in (0, 1)) for g, (a, b) in gaps.items()}
                for c in next(iter(e.values()))}

    rng = random.Random(seed)
    point = once(tasks)
    boots = [once(rng.choices(tasks, k=len(tasks))) for _ in range(n_boot)]

    def interval(c, who, k):
        v = sorted(b[c][who][k] for b in boots if b[c][who][k] == b[c][who][k])
        return point[c][who][k], v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]

    return {c: {who: (interval(c, who, 0), interval(c, who, 1)) for who in point[c]} for c in point}


def log_odds_trends(data, gaps, n_boot=2000, seed=0):
    """Raw after - before RL trend in log-odds: a gap in points can come from overall rates alone."""
    tasks = sorted({t for judged, _ in data.values() for run in judged.values() for t in run})

    def once(sample):
        out = {}
        for j, d in data.items():
            r = analyse.rates(*d, sample)
            out[j] = sum(w * math.log(r[run][0] / (1 - r[run][0]))
                         for run, w in analyse.CONTRASTS["after RL - before RL"].items())
        return out | {g: out[a] - out[b] for g, (a, b) in gaps.items()}

    rng = random.Random(seed)
    point = once(tasks)
    boots = [once(rng.choices(tasks, k=len(tasks))) for _ in range(n_boot)]
    out = {}
    for name, p in point.items():
        v = sorted(b[name] for b in boots)
        out[name] = (p, v[int(0.025 * (n_boot - 1))], v[int(0.975 * (n_boot - 1))])
    return out


def main():
    data = {j: analyse.load(g) for j, g in JUDGES.items()}
    odds = log_odds_trends(data, GAPS)
    data["raters only"] = analyse.load(ignore_judge=True)  # raw column is 0 by construction
    res = compare(data, GAPS)
    (analyse.PILOT / "judge_compare.json").write_text(json.dumps(res, indent=2))
    for c, rows in res.items():
        print(c)
        for who, cols in rows.items():
            print(f"  {who:15}" + "".join(f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]   " for p, lo, hi in cols))

    print("after RL - before RL, log-odds (exploratory)")
    for who, (p, lo, hi) in odds.items():
        print(f"  {who:15}{p:+.2f} [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
