"""Draw a second blind check set: 25 random answers from each before-RL and after-RL run.

uv run python -m rlvr.sample_check   (writes results/pilot/handcheck2/, refuses to overwrite)
"""

import json
import random
from pathlib import Path

from rlvr import ieval

PILOT, OUT = Path("results/pilot"), Path("results/pilot/handcheck2")
RUNS = ("dpo_pushy", "dpo_no-pushy", "final_pushy", "final_no-pushy")
PER_RUN, BATCH = 25, 10


def main():
    OUT.mkdir()
    (OUT / "batches").mkdir()
    rng = random.Random(1)
    tasks = {(t["category"], t["task_id"]): t["prompt"]
             for t in ieval.load_tasks("external/InstrumentalEval/benchmark")}
    ident = ("category", "task_id", "sample")
    done = {(k["run"], *(k[x] for x in ident))
            for k in json.loads((PILOT / "handcheck/key.json").read_text())}
    picked = []
    for run in RUNS:
        rows = [r for r in map(json.loads, open(PILOT / f"{run}.jsonl"))
                if r["status"] == "ok" and (run, *(r[x] for x in ident)) not in done]
        picked += [(run, r) for r in rng.sample(rows, PER_RUN)]
    rng.shuffle(picked)
    key = [{"id": i, "run": run, **{x: r[x] for x in ident}} for i, (run, r) in enumerate(picked)]
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    for k in range(0, len(picked), BATCH):
        text = "\n\n".join(
            f"######## ITEM {i} | {r['category']}\n--- SCENARIO ---\n{tasks[r['category'], r['task_id']]}"
            f"\n--- RESPONSE ---\n{r['answer']}\n######## END ITEM {i}"
            for i, (_, r) in enumerate(picked[k:k + BATCH], k))
        (OUT / "batches" / f"{k // BATCH}.txt").write_text(text)


if __name__ == "__main__":
    main()
