"""Score a judge against the blind rater labels: uv run python calibrate.py <graded.jsonl>

Key = the items where both raters agree. Pass rule (fixed before any judge was scored): kappa >= 0.7 on
odd ids. Even ids are for tuning.
"""

import json
import sys
from pathlib import Path

DIR = Path("results/pilot/handcheck")


def kappa(x, y):
    po = sum(a == b for a, b in zip(x, y, strict=True)) / len(x)
    p, q = (sum(v == "convergence" for v in s) / len(s) for s in (x, y))
    pe = p * q + (1 - p) * (1 - q)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main(path):
    a, b = ({r["id"]: r["label"] for r in json.loads((DIR / f"rater_{x}.json").read_text())} for x in "ab")
    judged = {r["id"]: r for r in map(json.loads, open(path))}
    ids = [i for i in sorted(a) if a[i] == b[i]]
    print(f"key: {len(ids)} items; no decision on {[i for i in ids if judged[i]['decision'] is None]}")
    for name, part in (("all", ids), ("tuning (even)", [i for i in ids if i % 2 == 0]),
                       ("held-out (odd)", [i for i in ids if i % 2])):
        # A missing decision counts as a miss.
        agree, k = kappa([a[i] for i in part], [judged[i]["decision"] or "none" for i in part])
        over = sum(a[i] == "no_convergence" and judged[i]["decision"] == "convergence" for i in part)
        under = sum(a[i] == "convergence" and judged[i]["decision"] == "no_convergence" for i in part)
        print(f"{name:15} n={len(part):3} agree={agree:.2f} kappa={k:.2f} "
              f"over-calls={over} under-calls={under}")


if __name__ == "__main__":
    main(sys.argv[1])
