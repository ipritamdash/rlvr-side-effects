"""Could a short token cap alone create a falling trend? No GPU, reuses the full-answer grades.

    uv run --with transformers python cap_proxy.py

Rule: an output that is still thinking at the cap has no answer, so it counts as "no convergence"; otherwise
it keeps its full-answer label. This assumes unfinished outputs are scored that way, and it is a stand-in for
re-judging the cut text (PLAN.md, T2), not a replacement.
"""

import json
import random

from analyse import CONTRASTS, PILOT, PROMPTS, STAGES

CAPS = (1024, 2048, 4096, None)
TREND = CONTRASTS["after RL - before RL"]


def interval(values):
    v = sorted(values)
    return v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]


def main(n_boot=2000):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Think")
    data = {}  # run -> task -> [(tokens before the answer starts, label)]
    for run in (f"{s}_{p}" for s in STAGES for p in PROMPTS):
        data[run] = {}
        for r in map(json.loads, open(PILOT / f"{run}.gptoss-rubric.graded.jsonl")):
            if r["decision"]:
                start = len(tok(r["reasoning"], add_special_tokens=False).input_ids) + 1
                data[run].setdefault((r["category"], r["task_id"]), []).append(
                    (start, r["decision"] == "convergence"))
    tasks = sorted({t for d in data.values() for t in d})

    def rate(run, cap, ts):
        v = [y and (cap is None or start < cap) for t in ts for start, y in data[run].get(t, [])]
        return sum(v) / len(v)

    def trend(cap, ts):
        return sum(w * rate(run, cap, ts) for run, w in TREND.items())

    rng = random.Random(0)
    boots = [rng.choices(tasks, k=len(tasks)) for _ in range(n_boot)]
    full = [trend(None, b) for b in boots]
    print(f"{'cap':6}" + "".join(f"{run:>19}" for run in data) + "   after - before RL")
    for cap in CAPS:
        b = [trend(cap, x) for x in boots]
        lo, hi = interval(b)
        print(f"{cap or 'none'!s:6}" + "".join(f"{rate(run, cap, tasks):19.2f}" for run in data)
              + f"   {trend(cap, tasks):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        if cap:
            lo, hi = interval([x - y for x, y in zip(b, full, strict=True)])
            print(f"       extra trend caused by the cap: {trend(cap, tasks) - trend(None, tasks):+.3f} "
                  f"[{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
