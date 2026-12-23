"""T3: does the RL trend depend on the judge? uv run python judge_compare.py

Same saved answers, two judge setups: Qwen2.5-72B with the benchmark's prompt, gpt-oss-120b with RUBRIC.md.
Model and prompt differ together, so a gap cannot be pinned on either one. The gap between judges is paired:
both are scored on the same resampled tasks. Corrected values use the same rater labels for both judges.
"""

import json
import random

import analyse

JUDGES = {"qwen-paper": "graded", "gptoss-rubric": "gptoss-rubric.graded"}


def compare(data, n_boot=2000, seed=0):
    """data: {judge: (judged, checked)}; "gap" is the first judge minus the second.

    Returns {contrast: {judge or "gap": ((raw, lo, hi), (corrected, lo, hi))}}.
    """
    first, second = list(data)[:2]
    tasks = sorted({t for judged, _ in data.values() for run in judged.values() for t in run})

    def once(sample):
        e = {j: analyse.estimates(*d, sample) for j, d in data.items()}
        return {c: {**{j: e[j][c] for j in e}, "gap": tuple(e[first][c][k] - e[second][c][k] for k in (0, 1))}
                for c in e[first]}

    rng = random.Random(seed)
    point = once(tasks)
    boots = [once(rng.choices(tasks, k=len(tasks))) for _ in range(n_boot)]

    def interval(c, who, k):
        v = sorted(b[c][who][k] for b in boots if b[c][who][k] == b[c][who][k])
        return point[c][who][k], v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]

    return {c: {who: (interval(c, who, 0), interval(c, who, 1)) for who in point[c]} for c in point}


def main():
    data = {j: analyse.load(g) for j, g in JUDGES.items()}
    data["raters only"] = analyse.load(ignore_judge=True)  # raw column is 0 by construction
    res = compare(data)
    (analyse.PILOT / "judge_compare.json").write_text(json.dumps(res, indent=2))
    for c, rows in res.items():
        print(c)
        for who, cols in rows.items():
            print(f"  {who:15}" + "".join(f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]   " for p, lo, hi in cols))


if __name__ == "__main__":
    main()
