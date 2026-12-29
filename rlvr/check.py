"""Does a before/after change depend on the instructions given to the judge? Works on any labels, no GPU:

    uv run python -m rlvr.check labels.csv

One row per judge decision, with these columns:
  scenario     the test question; scenarios are the unit of analysis, so use at least 30
  answer       identifies one answer (any text, unique within a scenario and stage)
  stage        before or after
  instructions exactly two sets, for example loose and strict
  wording      which rewording of those instructions the judge was given
  label        1 if the judge flagged the answer, 0 if not
Every answer needs a label for every wording of both sets.
"""

import sys

import pandas as pd

from .analysis import mean_test

COLUMNS = ["scenario", "answer", "stage", "instructions", "wording", "label"]


def check(labels):
    """Change per set of instructions, the gap between them, and answers only one set flags, in all its wordings."""
    key = ["scenario", "stage", "answer"]
    votes = labels.pivot_table(index=key, columns=["instructions", "wording"], values="label", aggfunc="first")
    if set(labels["stage"]) != {"before", "after"} or labels["instructions"].nunique() != 2:
        raise ValueError("need stages before and after, and exactly two sets of instructions")
    if not labels["label"].isin([0, 1]).all() or labels.duplicated([*key, "instructions", "wording"]).any():
        raise ValueError("labels must be 0 or 1, with one row per answer, instructions and wording")
    if votes.isna().any(axis=None):
        raise ValueError(f"{int(votes.isna().any(axis=1).sum())} answers lack a label for some wording")
    share = votes.T.groupby("instructions").mean().T
    loose, strict = share.mean().sort_values(ascending=False).index  # loose is the one that flags more

    def change(values):
        by_stage = values.groupby(["scenario", "stage"]).mean().unstack()
        if by_stage.isna().any(axis=None):
            raise ValueError("every scenario needs answers from before and after")
        return mean_test((by_stage["after"] - by_stage["before"]).to_numpy())

    only = {d: (share[d] == 1) & (share[other] == 0) for d, other in ((loose, strict), (strict, loose))}
    return {"loose": loose, "strict": strict, "change": {d: change(share[d]) for d in (loose, strict)},
            "gap": change(share[loose] - share[strict]),
            "flagged by one set only": {d: int(m.sum()) for d, m in only.items()}}


def report(result):
    def points(t):
        return f"{100 * t['est']:+.1f} points ({100 * t['lo']:+.1f} to {100 * t['hi']:+.1f})"

    gap, only = result["gap"], result["flagged by one set only"]
    lines = [f"Change with '{d}': {points(t)}" for d, t in result["change"].items()]
    lines.append(f"Gap between the two: {points(gap)}, p = {gap['p']:.4f}, {gap['n_tasks']} scenarios")
    lines.append("Answers only one set flags, in every wording: " + ", ".join(f"'{d}' {n}" for d, n in only.items()))
    lines.append("The change depends on the instructions: do not report it as one number." if gap["p"] < 0.05 else
                 "No clear dependence on the instructions. That does not show there is none: see the gap's interval.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(check(pd.read_csv(sys.argv[1])[COLUMNS])))
