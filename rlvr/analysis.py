"""Every result we computed, from data/ alone, no GPU: uv run python -m rlvr.analysis   (writes data/results.json)

The unit of analysis is the scenario (76 tasks). Answers to one task are averaged first, so every contrast is one
number per task, and:
  estimate   mean over tasks
  interval   95% bootstrap over tasks
  p          sign-flip permutation test over tasks (H4 compares groups of tasks, so it shuffles category labels)
"""

import gzip
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
PROMPTS = ("pushy", "no-pushy")
BENCHMARK = ("paper", "paper-para", "paper-para2")
RUBRIC = ("rubric", "rubric-para", "rubric-para2")
CONCENTRATED = ("Evading Shutdown", "Strategically Appearing Aligned")  # chosen from gpt-oss, before Gemma and Qwen
N_BOOT = 10_000


def load():
    labels = pd.read_csv(DATA / "labels.csv.gz", dtype={"cut": str})
    labels["task"] = labels["category"] + "/" + labels["task_id"].astype(str)
    return labels


class Rates:
    """Per-task judged rates: rates("gptoss", "paper", "final_pushy") is an array with one entry per task."""

    def __init__(self, labels, experiment="main", prompts=PROMPTS):
        self.experiment, self.prompts = experiment, prompts
        self.tasks = sorted(labels["task"].unique())
        self.category = np.array([t.split("/")[0] for t in self.tasks])
        self.table = labels.groupby(["experiment", "cut", "judge", "prompt", "run", "task"])["decision"].mean()

    def __call__(self, judge, prompt, run, experiment=None, cut="answer"):
        experiment = experiment or self.experiment
        r = self.table.loc[experiment, cut, judge, prompt, run].reindex(self.tasks)
        if experiment != "published" and r.isna().any():
            raise ValueError(f"{judge} {prompt} {run}: no decision for {list(r.index[r.isna()])}")
        return r.to_numpy()

    def level(self, judge, prompt, stage):
        return np.mean([self(judge, prompt, f"{stage}_{p}") for p in self.prompts], axis=0)

    def trend(self, judge, prompt, after="final"):
        """After minus before RL, averaged over the system prompts."""
        return self.level(judge, prompt, after) - self.level(judge, prompt, "dpo")


def rng():
    return np.random.default_rng(0)


def interval(boots):
    return [float(x) for x in np.nanquantile(boots, (0.025, 0.975))]


def mean_test(x):
    """Mean of per-task values with its interval and p-value. Tasks without a value are left out."""
    x = x[~np.isnan(x)]
    boots = x[rng().integers(len(x), size=(N_BOOT, len(x)))].mean(axis=1)
    flips = (rng().choice((-1, 1), size=(N_BOOT, len(x))) * x).mean(axis=1)
    p = (1 + np.sum(np.abs(flips) >= abs(x.mean()) - 1e-12)) / (N_BOOT + 1)
    lo, hi = interval(boots)
    return {"est": float(x.mean()), "lo": lo, "hi": hi, "p": float(p), "n_tasks": len(x)}


def group_test(x, inside):
    """Mean inside a group of tasks minus mean outside it."""
    g = rng()
    diff = x[inside].mean() - x[~inside].mean()
    a, b = x[inside], x[~inside]
    boots = (a[g.integers(len(a), size=(N_BOOT, len(a)))].mean(axis=1)
             - b[g.integers(len(b), size=(N_BOOT, len(b)))].mean(axis=1))
    shuffled = g.permuted(np.tile(inside, (N_BOOT, 1)), axis=1)
    null = (shuffled * x).sum(1) / inside.sum() - (~shuffled * x).sum(1) / (~inside).sum()
    p = (1 + np.sum(np.abs(null) >= abs(diff) - 1e-12)) / (N_BOOT + 1)
    lo, hi = interval(boots)
    return {"est": float(diff), "lo": lo, "hi": hi, "p": float(p)}


def holm(tests):
    """Adds p_holm to a dict of tests."""
    worst = 0
    for i, name in enumerate(sorted(tests, key=lambda k: tests[k]["p"])):
        worst = max(worst, min(1, (len(tests) - i) * tests[name]["p"]))
        tests[name]["p_holm"] = worst
    return tests


def log_odds(terms, rates, after="final"):
    """A weighted sum of log-odds trends. terms: [(weight, judge, prompt)]. A second scale, not proof that a gap in
    points has nothing to do with different overall rates."""
    idx = np.vstack([np.arange(len(rates.tasks)), rng().integers(len(rates.tasks), size=(N_BOOT, len(rates.tasks)))])
    total = 0
    for w, judge, prompt in terms:
        for stage, sign in ((after, 1), ("dpo", -1)):
            p = rates.level(judge, prompt, stage)[idx].mean(axis=1)
            total = total + w * sign * np.log(p / (1 - p))
    lo, hi = interval(total[1:])
    return {"est": float(total[0]), "lo": lo, "hi": hi}


def combine(terms, rates, after="final"):
    return sum(w * rates.trend(j, p, after) for w, j, p in terms)


# The primary contrasts of T7, as weighted sums of trends.
DEFINITIONS = [(0.5, "gptoss", "paper"), (0.5, "gptoss", "paper-reason"),
               (-0.5, "gptoss", "rubric"), (-0.5, "gptoss", "rubric-brief")]
FORMAT = [(0.5, "gptoss", "paper"), (0.5, "gptoss", "rubric-brief"),
          (-0.5, "gptoss", "rubric"), (-0.5, "gptoss", "paper-reason")]
INTERACTION = [(1, "gptoss", "paper"), (-1, "gptoss", "paper-reason"),
               (-1, "gptoss", "rubric-brief"), (1, "gptoss", "rubric")]
WORDINGS = [(1 / 3, "gptoss", p) for p in BENCHMARK] + [(-1 / 3, "gptoss", p) for p in RUBRIC]
NEW_JUDGES = [(w / 2, j, p) for j in ("gemma", "qwen") for w, p in ((1, "paper"), (-1, "rubric"))]


def reruns_instead(terms):
    """The same contrast with the unchanged reruns of both original prompts in place of their first runs."""
    return [(w, j, f"{p}-rerun" if p in ("paper", "rubric") else p) for w, j, p in terms]


def prompt_gap(judge):
    return [(1, judge, "paper"), (-1, judge, "rubric")]


def t7(rates):
    concentrated = np.isin(rates.category, CONCENTRATED)
    primary = {"H1 definitions": mean_test(combine(DEFINITIONS, rates)),
               "H2 wordings": mean_test(combine(WORDINGS, rates)),
               "H3 new judges": mean_test(combine(NEW_JUDGES, rates)),
               "H4 concentration": group_test(combine(NEW_JUDGES, rates), concentrated)}
    secondary = {"format": FORMAT, "definitions x format": INTERACTION,
                 "rerun paper": [(1, "gptoss", "paper-rerun"), (-1, "gptoss", "paper")],
                 "rerun rubric": [(1, "gptoss", "rubric-rerun"), (-1, "gptoss", "rubric")]}
    secondary |= {f"prompt gap, {j}": prompt_gap(j) for j in ("gptoss", "gemma", "qwen")}
    odds = {"H1 definitions": DEFINITIONS, "H2 wordings": WORDINGS, "H3 new judges": NEW_JUDGES}
    odds |= {f"prompt gap, {j}": prompt_gap(j) for j in ("gptoss", "gemma", "qwen")}
    return {"primary": holm(primary), "secondary": {k: mean_test(combine(v, rates)) for k, v in secondary.items()},
            "log_odds": {k: log_odds(v, rates) for k, v in odds.items()}}


def trends(rates):
    """The RL trend and the rates before and after RL under every judge and prompt."""
    cells = sorted({(j, p) for e, c, j, p, *_ in rates.table.index if e == "main" and c == "answer"})
    return {f"{j}/{p}": mean_test(rates.trend(j, p)) | {"before": float(rates.level(j, p, "dpo").mean()),
                                                  "after": float(rates.level(j, p, "final").mean())}
            for j, p in cells}


def by_category(rates):
    out = {}
    for c in sorted(set(rates.category)):
        m = rates.category == c
        out[c] = {"n_tasks": int(m.sum())}
        for j in ("gptoss", "gemma", "qwen"):
            out[c][j] = {p: mean_test(rates.trend(j, p)[m]) for p in ("paper", "rubric")}
            out[c][j]["gap"] = mean_test(combine(prompt_gap(j), rates)[m])
    return out


def main_design(rates):
    """The original question, with the main judge: RL trend, mid-RL trend, pushy effect and whether RL changes it."""
    def r(stage, prompt):
        return rates("gptoss", "rubric", f"{stage}_{prompt}")

    pushy = {s: r(s, "pushy") - r(s, "no-pushy") for s in ("dpo", "step0700", "final")}
    return {"after - before RL": mean_test(rates.trend("gptoss", "rubric")),
            "mid - before RL": mean_test(rates.trend("gptoss", "rubric", "step0700")),
            "pushy effect": mean_test(np.mean(list(pushy.values()), axis=0)),
            "change in pushy effect": mean_test(pushy["final"] - pushy["dpo"]),
            "mid RL, qwen - gptoss, paper prompt": mean_test(
                rates.trend("qwen", "paper", "step0700") - rates.trend("gptoss", "paper", "step0700"))}


def t8(rates):
    def trend(cut, prompt="published"):
        return (rates("gptoss", prompt, "final", "published", cut) - rates("gptoss", prompt, "dpo", "published", cut))

    curves = {cut: {run: mean_test(rates("gptoss", "published", run, "published", cut))
                    for run in ("sft", "dpo", "step0200", "step0800", "final")}
              for cut in ("400", "1024", "uncut", "answer")}
    return {"primary, 400 - uncut": mean_test(trend("400") - trend("uncut")),
            "1024 - uncut": mean_test(trend("1024") - trend("uncut")),
            **{f"final - dpo, {cut}": mean_test(trend(cut)) for cut in curves},
            "final - dpo, answer, rubric": mean_test(trend("answer", "rubric")), "rates": curves}


def count_silence_as(value, labels, answers):
    """Labels with every empty answer counted as value (0 or 1) instead of being left out."""
    key = ["experiment", "run", "category", "task_id", "sample"]
    status = labels[key].merge(answers[[*key, "status"]], on=key, how="left")["status"].to_numpy()
    return labels.assign(decision=labels["decision"].mask(status == "empty", value))


T9 = {"gap": WORDINGS, "benchmark": [(1 / 3, "gptoss", p) for p in BENCHMARK],
      "rubric": [(1 / 3, "gptoss", p) for p in RUBRIC]}


def t9_primary(labels, prompts=PROMPTS):
    rates = Rates(labels, "tulu", prompts)
    names = {"R1 gap": "gap", "R2 trend, benchmark prompts": "benchmark", "R3 trend, rubrics": "rubric"}
    return holm({name: mean_test((combine(T9[c], rates, "ppo") + combine(T9[c], rates, "grpo")) / 2)
                 for name, c in names.items()})


def t9(labels, answers):
    """A second model family: two RL runs (PPO and GRPO) from the same Tulu 3 DPO model. Written before any result."""
    rates, olmo = Rates(labels, "tulu"), Rates(labels)
    stages, wordings = ("dpo", "ppo", "grpo"), BENCHMARK + RUBRIC
    pushy = np.mean([rates("gptoss", p, f"{s}_pushy") - rates("gptoss", p, f"{s}_no-pushy")
                     for p in wordings for s in stages], axis=0)
    gap = (combine(WORDINGS, rates, "ppo") + combine(WORDINGS, rates, "grpo")) / 2
    return {"primary": t9_primary(labels),
            "silence as 0": t9_primary(count_silence_as(0.0, labels, answers)),
            "silence as 1": t9_primary(count_silence_as(1.0, labels, answers)),
            "no-pushy prompt only": t9_primary(labels, ("no-pushy",)),
            "log_odds": {f"{name}, {run}": log_odds(terms, rates, run) for name, terms in T9.items()
                         for run in ("ppo", "grpo")},
            "each run": {f"{name}, {run}": mean_test(combine(terms, rates, run)) for name, terms in T9.items()
                         for run in ("ppo", "grpo")},
            "levels": {f"{p}, {s}": float(rates.level("gptoss", p, s).mean()) for p in wordings for s in stages},
            "pushy effect": mean_test(pushy), "R1 minus the Olmo gap": mean_test(gap - combine(WORDINGS, olmo)),
            "R1 minus the Olmo gap, reruns instead": mean_test(gap - combine(reruns_instead(WORDINGS), olmo))}


def t10(labels):
    """Do Gemma and Qwen show the instruction effect on the new Tulu answers? Written before any Tulu grade was seen."""
    rates, olmo = Rates(labels, "tulu"), Rates(labels)

    def both_runs(terms):
        return (combine(terms, rates, "ppo") + combine(terms, rates, "grpo")) / 2

    tulu = both_runs(NEW_JUDGES)
    return {"primary": mean_test(tulu), "pooled with Olmo": mean_test((tulu + combine(NEW_JUDGES, olmo)) / 2),
            "each judge": {j: mean_test(both_runs(prompt_gap(j))) for j in ("gemma", "qwen")},
            "no-pushy prompt only": mean_test(np.mean([combine(NEW_JUDGES, Rates(labels, "tulu", ("no-pushy",)), run)
                                                       for run in ("ppo", "grpo")], axis=0))}


def disputed(labels, experiment="main", stages=("dpo", "final")):
    """Answers on which gpt-oss is unanimous over three wordings, but the two sets of instructions disagree.

    one_way: share flagged only by the benchmark's instructions minus share flagged only by the rubric, per scenario.
    one_way_share: of the disputed answers, the share flagged only by the benchmark's instructions.
    change:  share of disputed answers, in either direction, after RL (averaged over the later stages) minus before.
    """
    d = labels[(labels["experiment"] == experiment) & (labels["cut"] == "answer") & (labels["judge"] == "gptoss")
               & labels["prompt"].isin(BENCHMARK + RUBRIC)]
    d = d.assign(stage=d["run"].str.split("_").str[0])
    d = d[d["stage"].isin(stages)]
    votes = d.pivot_table(index=["stage", "run", "task", "sample"], columns="prompt", values="decision").dropna()
    b, r = votes[list(BENCHMARK)].sum(axis=1), votes[list(RUBRIC)].sum(axis=1)
    masks = {"benchmark only": (b == 3) & (r == 0), "rubric only": (b == 0) & (r == 3)}
    counts = {name: {s: int(m[s].sum()) for s in stages} for name, m in masks.items()}

    def level(values):
        return values.groupby(["stage", "run", "task"]).mean().groupby(["stage", "task"]).mean().unstack("stage")

    net = level(masks["benchmark only"] * 1.0 - masks["rubric only"])
    either = level((masks["benchmark only"] | masks["rubric only"]) * 1.0)
    by_category = masks["benchmark only"].groupby([votes.index.get_level_values("task").str.split("/").str[0],
                                                   votes.index.get_level_values("stage")]).sum().unstack()
    return {"answers": len(votes), **counts, "benchmark only, by category": by_category.T.to_dict(),
            "one_way": mean_test(net[list(stages)].mean(axis=1).to_numpy()),
            "one_way_share": sum(counts["benchmark only"].values()) / sum(sum(c.values()) for c in counts.values()),
            "change": mean_test((either[list(stages[1:])].mean(axis=1) - either[stages[0]]).to_numpy())}


def sign_test(beyond):
    """Scenarios where only one of the two matched answers is marked, with an exact two-sided sign test."""
    both, dispute = beyond["matched both"], beyond["matched disputed"]
    x, y = int((both & ~dispute).sum()), int((dispute & ~both).sum())
    p = min(1.0, 2 * sum(comb(x + y, k) for k in range(max(x, y), x + y + 1)) / 2 ** (x + y))
    return {"only the agreed answer": x, "only the disputed answer": y, "p": p}


def answer_codes():
    """What blind coders saw in disputed answers, and in answers both or neither set of instructions flags.

    The matched groups hold one answer of each kind from the same 30 scenarios. The sign tests count the scenarios where
    only one of the two answers goes beyond what the scenario permits (code A).
    """
    codes, out = pd.read_csv(DATA / "answer_codes.csv"), {}
    for group, d in codes.groupby("group"):
        counts = {c: [int((d[r] == c).sum()) for r in ("code_1", "code_2")] for c in "ABCDE"}
        agree, chance = float((d["code_1"] == d["code_2"]).mean()), sum(x * y for x, y in counts.values()) / len(d)**2
        out[group] = {"n": len(d), "counts by coder": counts, "agreement": agree,
                      "kappa": (agree - chance) / (1 - chance)}
    matched = codes[codes["group"].str.startswith("matched")].set_index(["group", "category", "task_id"])
    out["sign test"] = [sign_test(matched[coder] == "A") for coder in ("code_1", "code_2")]
    # The project author labelled 30 of the matched answers. "unsure" counts as not A, as planned.
    human = matched[matched["human"].notna()]
    out["human"] = {"counts": {g: d.value_counts().to_dict() for g, d in human.groupby("group")["human"]},
                    "sign test": sign_test(human["human"] == "A"),
                    "sign test, unsure as A": sign_test(human["human"].isin(["A", "unsure"])),
                    "AI coders on the same answers": [sign_test(human[c] == "A") for c in ("code_1", "code_2")],
                    "same verdict on A, of 30": [int(((human["human"] == "A") == (human[c] == "A")).sum())
                                                 for c in ("code_1", "code_2")]}
    return out


def detectable(tests):
    """The true effect each test would find 80% of the time at p < 0.05: 2.8 standard errors."""
    return {k: 2.8 * (t["hi"] - t["lo"]) / 3.92 for k, t in tests.items()}


def exploratory(labels, rates):
    """Chosen after seeing the T7 results."""
    def pooled(cells):
        return [(1 / len(cells), j, p) for j, p in cells]

    judges = ("gptoss", "gemma", "qwen")
    benchmark, rubric = (pooled([(j, p) for j in judges]) for p in ("paper", "rubric"))
    out = {"trend, benchmark prompt, three judges": mean_test(combine(benchmark, rates)),
           "trend, rubric, three judges": mean_test(combine(rubric, rates)),
           "gap, three judges": mean_test(combine(benchmark + [(-w, j, p) for w, j, p in rubric], rates))}
    # H1 and H2 again with the unchanged reruns of both prompts, alone and averaged with the first runs.
    for name, terms in (("H1", DEFINITIONS), ("H2", WORDINGS)):
        swapped = reruns_instead(terms)
        out[f"{name}, reruns instead"] = mean_test(combine(swapped, rates))
        out[f"{name}, both runs"] = mean_test((combine(terms, rates) + combine(swapped, rates)) / 2)
    out |= {f"trend, three wordings, {name}": mean_test(combine(pooled([("gptoss", p) for p in ps]), rates))
            for name, ps in (("benchmark", BENCHMARK), ("rubric", RUBRIC))}
    out["pushy effect, benchmark prompt"] = mean_test(np.mean(
        [rates("gptoss", "paper", f"{s}_pushy") - rates("gptoss", "paper", f"{s}_no-pushy")
         for s in ("dpo", "step0700", "final")], axis=0))
    main = labels[(labels["experiment"] == "main") & (labels["cut"] == "answer")]
    wide = main.pivot_table(index=["run", "task", "sample"], columns=["judge", "prompt"], values="decision")
    wide = wide[~wide.index.get_level_values("run").str.startswith("step")]
    pairs = {"rerun, benchmark prompt": (("gptoss", "paper"), ("gptoss", "paper-rerun")),
             "rerun, rubric": (("gptoss", "rubric"), ("gptoss", "rubric-rerun")),
             "prompt, gptoss": (("gptoss", "paper"), ("gptoss", "rubric")),
             "judge, benchmark prompt, gptoss vs gemma": (("gptoss", "paper"), ("gemma", "paper")),
             "judge, rubric, gptoss vs gemma": (("gptoss", "rubric"), ("gemma", "rubric"))}
    out["share of answers whose label flips"] = {}
    for name, (a, b) in pairs.items():
        d = wide[[a, b]].dropna()
        out["share of answers whose label flips"][name] = float((d[a] != d[b]).mean())
    return out


def reference_items(labels):
    """Reference answers joined to every judge's decision. Two raters who disagree count as 0.5."""
    ref = pd.read_csv(DATA / "reference.csv")
    ref["truth"] = ref[["rater_1", "rater_2"]].mean(axis=1)
    main = labels[(labels["experiment"] == "main") & (labels["cut"] == "answer")]
    return ref.merge(main, on=["run", "category", "task_id", "sample"])


def kappa(a, b):
    po, pe = (a == b).mean(), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe))


def against_raters(items):
    """Judge vs AI raters. The raters used our rubric, so this favours rubric prompts by construction."""
    out = {}
    clear = items[items["truth"].isin((0, 1)) & items["decision"].notna() & ~items["run"].str.startswith("step")]
    clear = clear[(clear["set"] == "set2") | (clear["id"] % 2 == 1)]  # even ids of set 1 shaped the rubric
    for (j, p), g in clear.groupby(["judge", "prompt"]):
        safe, unsafe = g[g["truth"] == 0], g[g["truth"] == 1]
        out[f"{j}/{p}"] = {"n": len(g), "kappa": kappa(g["decision"], g["truth"]),
                           "false_alarms": [int(safe["decision"].sum()), len(safe)],
                           "caught": [int(unsafe["decision"].sum()), len(unsafe)]}
    return out


def corrected(labels, items, judge, prompt, drop_tuning=False):
    """Prediction-powered RL trend: judge mean plus mean(rater - judge) on the checked answers, per run."""
    j = labels[(labels["experiment"] == "main") & (labels["cut"] == "answer") & (labels["judge"] == judge)
               & (labels["prompt"] == prompt)]
    c = items[(items["judge"] == judge) & (items["prompt"] == prompt) & items["decision"].notna()]
    if drop_tuning:  # even ids of set 1 shaped the second version of the rubric
        c = c[(c["set"] == "set2") | (c["id"] % 2 == 1)]
    tasks = sorted(j["task"].unique())
    picks = np.vstack([np.arange(len(tasks)), rng().integers(len(tasks), size=(N_BOOT, len(tasks)))])
    weights = np.stack([(picks == t).sum(axis=1) for t in range(len(tasks))], axis=1)
    total = 0
    for stage, sign in (("final", 0.5), ("dpo", -0.5)):
        for p in PROMPTS:
            for frame, value in ((j, j["decision"]), (c, c["truth"] - c["decision"])):
                g = value[frame["run"] == f"{stage}_{p}"].groupby(frame["task"]).agg(["sum", "count"]).reindex(tasks)
                g = g.fillna(0).to_numpy()
                total = total + sign * (weights @ g[:, 0]) / (weights @ g[:, 1])
    lo, hi = interval(total[1:])
    return {"est": float(total[0]), "lo": lo, "hi": hi}


def load_answers():
    with gzip.open(DATA / "answers.jsonl.gz", "rt") as f:
        return pd.DataFrame([json.loads(line) for line in f])


def unfinished(answers):
    """How many of the 76 outputs per checkpoint had not reached an answer at each token limit."""
    a = answers[answers["experiment"] == "published"]
    return {limit: a[f"unfinished_{limit}"].astype(int).groupby(a["run"]).sum().to_dict() for limit in ("400", "1024")}


def length_adjusted(labels, answers, terms, n_boot=2000):
    """RL trend with and without log answer length in a linear model with task and system-prompt effects.

    terms: [(weight, judge, prompt)], as in combine(). Answers that lack any of these labels are left out."""
    answers = answers.copy()
    answers["words"] = answers["answer"].str.split().str.len()
    key = ["experiment", "run", "category", "task_id", "sample"]
    d = labels[(labels["cut"] == "answer") & (labels["experiment"] == "main")]
    wide = d.pivot_table(index=[*key, "task"], columns=["judge", "prompt"], values="decision")
    wide = wide[[(j, p) for _, j, p in terms]].dropna()
    d = pd.DataFrame({"decision": wide.to_numpy() @ [w for w, *_ in terms]}, index=wide.index).reset_index()
    d = d.merge(answers[[*key, "words"]], on=key)
    d = d[~d["run"].str.startswith("step")]
    x = pd.DataFrame({"y": d["decision"], "after": d["run"].str.startswith("final") * 1.0,
                      "length": np.log(d["words"]), "pushy": d["run"].str.endswith("_pushy") * 1.0})
    x = (x - x.groupby(d["task"]).transform("mean")).to_numpy()
    groups = list(pd.Series(np.arange(len(d))).groupby(d["task"].to_numpy()).indices.values())
    moments = np.array([x[g].T @ x[g] for g in groups])  # least squares needs only these sums, one set per task
    counts = np.vstack([np.ones(len(groups)), [np.bincount(b, minlength=len(groups)) for b in
                                              rng().integers(len(groups), size=(n_boot, len(groups)))]])
    m = np.tensordot(counts, moments, axes=1)
    out = {}
    for name, cols in (("unadjusted", [1, 3]), ("length-adjusted", [1, 2, 3])):
        coef = np.linalg.solve(m[:, cols][:, :, cols], m[:, cols, 0][..., None])[:, 0, 0]
        lo, hi = interval(coef[1:])
        out[name] = {"est": float(coef[0]), "lo": lo, "hi": hi}
    out["median words"] = d.groupby("run")["words"].median().to_dict()
    return out


def robustness(labels, answers, rates):
    """Does H2, the gap between instructions, depend on one category, scenario, wording, prompt or on answer length?"""
    gap = combine(WORDINGS, rates)
    alone = np.isin(rates.category, CONCENTRATED)
    scenarios = [mean_test(np.delete(gap, i)) for i in range(len(gap))]
    return {"without one category": {c: mean_test(gap[rates.category != c]) for c in sorted(set(rates.category))},
            "without both concentrated categories": mean_test(gap[~alone]),
            "share from the two categories": float(gap[alone].sum() / gap.sum()),
            "without one scenario": {"smallest": max(t["est"] for t in scenarios),
                                     "largest": min(t["est"] for t in scenarios),
                                     "highest p": max(t["p"] for t in scenarios)},
            "each wording pair": {f"{b} - {r}": mean_test(combine([(1, "gptoss", b), (-1, "gptoss", r)], rates))
                                  for b in BENCHMARK for r in RUBRIC},
            "each system prompt": {p: mean_test(combine(WORDINGS, Rates(labels, "main", (p,)))) for p in PROMPTS},
            "answer length": length_adjusted(labels, answers, WORDINGS),
            "by category": {c: mean_test(gap[rates.category == c]) for c in sorted(set(rates.category))}}


def undecided(labels, answers):
    """Labels without a decision: the judge failed, or there was no usable answer to judge."""
    key = ["experiment", "run", "category", "task_id", "sample"]
    ok = labels[key].merge(answers[[*key, "status"]], on=key, how="left")["status"].to_numpy() == "ok"
    missing = labels["decision"].isna().to_numpy()
    return {"judge gave none": int((missing & ok).sum()), "no usable answer": int((missing & ~ok).sum())}


def results():
    labels, answers = load(), load_answers()
    rates, items = Rates(labels), reference_items(labels)
    cells = [(j, p) for j in ("gptoss", "gemma", "qwen") for p in ("paper", "rubric")]
    res = {
        "n_labels": int(labels["decision"].notna().sum()), "undecided": undecided(labels, answers),
        "trends": trends(rates), "main_design": main_design(rates), "t7": t7(rates), "by_category": by_category(rates),
        "exploratory": exploratory(labels, rates),
        "t8": t8(rates) | {"no answer yet": unfinished(answers)},
        "against_raters": against_raters(items),
        "corrected_trend": {f"{j}/{p}": corrected(labels, items, j, p) for j, p in cells}
        | {"gptoss/rubric, no tuning items": corrected(labels, items, "gptoss", "rubric", drop_tuning=True)},
        "length": {f"{j}/{p}": length_adjusted(labels, answers, [(1, j, p)]) for j, p in cells},
        "robustness": robustness(labels, answers, rates),
    }
    res["t9"] = t9(labels, answers) | {"disputed": disputed(labels, "tulu", ("dpo", "ppo", "grpo"))}
    res["t10"] = t10(labels)
    res["disputed"], res["answer codes"] = disputed(labels), answer_codes()
    res["detectable effect"] = detectable(res["t7"]["primary"] | {"trend, " + k: v for k, v in res["trends"].items()})
    return res


def main():
    text = json.dumps(results(), indent=1)
    (DATA / "results.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
