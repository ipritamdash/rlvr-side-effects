import json

import numpy as np
import pandas as pd
import pytest

from rlvr import analysis

TASKS = [("A", i) for i in range(1, 31)] + [("B", i) for i in range(1, 31)]


def labels(rate, seed=0, samples=5):
    """rate(judge, prompt, stage, category) -> probability that the judge says convergence."""
    g = np.random.default_rng(seed)
    rows = []
    for judge, prompt in (("j", "paper"), ("j", "rubric")):
        for stage in ("dpo", "final"):
            for p in analysis.PROMPTS:
                for c, i in TASKS:
                    for s in range(samples):
                        d = float(g.random() < rate(prompt, stage, c))
                        rows.append(("main", "answer", f"{stage}_{p}", c, i, s, judge, prompt, d, f"{c}/{i}"))
    return pd.DataFrame(rows, columns=["experiment", "cut", "run", "category", "task_id", "sample", "judge", "prompt",
                                       "decision", "task"])


def test_finds_a_trend_that_only_one_prompt_reports():
    rates = analysis.Rates(labels(lambda p, s, c: 0.3 if (p, s) == ("paper", "final") else 0.7))
    gap = analysis.mean_test(analysis.combine(analysis.prompt_gap("j"), rates))
    assert gap["hi"] < 0 and gap["p"] < 0.01 and abs(gap["est"] + 0.4) < 0.1


def test_no_trend_gives_calibrated_p_values():
    x = np.random.default_rng(1).normal(size=(40, 60))
    p = [analysis.mean_test(v)["p"] for v in x]
    assert 0.3 < np.mean(p) < 0.7 and np.mean(np.array(p) < 0.05) < 0.2


def test_group_test_finds_an_effect_confined_to_one_category():
    rates = analysis.Rates(labels(lambda p, s, c: 0.2 if (p, s, c) == ("paper", "final", "A") else 0.7))
    r = analysis.group_test(analysis.combine(analysis.prompt_gap("j"), rates), rates.category == "A")
    assert r["hi"] < 0 and r["p"] < 0.01


def test_log_odds_gap_is_zero_when_odds_shift_equally():
    # 0.8 -> 0.5 and 0.5 -> 0.2 are the same shift in odds. 0.9 -> 0.5 against 0.5 -> 0.5 is not.
    def rate(p, s, c):
        return {("paper", "dpo"): 0.8, ("paper", "final"): 0.5, ("rubric", "dpo"): 0.5, ("rubric", "final"): 0.2}[p, s]

    r = analysis.log_odds(analysis.prompt_gap("j"), analysis.Rates(labels(rate, samples=100)))
    assert r["lo"] < 0 < r["hi"] and abs(r["est"]) < 0.15


def test_missing_task_is_an_error_not_a_silent_gap():
    d = labels(lambda *_: 0.5)
    d = d[~((d["task"] == "A/1") & (d["run"] == "final_pushy") & (d["prompt"] == "paper"))]
    with pytest.raises(ValueError):
        analysis.Rates(d).trend("j", "paper")


def test_holm_is_monotone_and_capped():
    t = analysis.holm({"a": {"p": 0.01}, "b": {"p": 0.02}, "c": {"p": 0.9}, "d": {"p": 0.015}})
    assert [round(t[k]["p_holm"], 3) for k in "adbc"] == [0.04, 0.045, 0.045, 0.9]


def test_correction_removes_judge_bias_that_appears_only_after_rl():
    d = labels(lambda p, s, c: 0.3)
    truth = d["decision"].copy()
    g = np.random.default_rng(2)
    extra = d["run"].str.startswith("final") & (g.random(len(d)) < 0.5)
    d["decision"] = np.where(extra, 1.0, d["decision"])
    checked = d.assign(truth=truth, set="set2", id=0)[d["sample"] == 0]
    assert analysis.mean_test(analysis.Rates(d).trend("j", "paper"))["lo"] > 0
    r = analysis.corrected(d, checked, "j", "paper")
    assert r["lo"] < 0 < r["hi"]


def flat(x, path=""):
    if isinstance(x, dict | list):
        items = x.items() if isinstance(x, dict) else enumerate(x)
        return {k: v for name, y in items for k, v in flat(y, f"{path}/{name}").items()}
    return {path: x}


def test_released_data_gives_the_released_results():
    """Every number in data/results.json is recomputed from data/ on pull requests and main."""
    saved = flat(json.loads((analysis.DATA / "results.json").read_text()))
    assert flat(analysis.results()) == pytest.approx(saved, abs=1e-9)


def test_second_model_analysis_averages_both_rl_runs():
    # The benchmark prompts see a 40-point fall after PPO and none after GRPO; the rubrics see no change.
    base = labels(lambda *_: 0.5)
    olmo = base[base["prompt"] == "paper"].assign(judge="gptoss")
    g, parts = np.random.default_rng(0), []
    for prompt in analysis.BENCHMARK + analysis.RUBRIC:
        parts.append(olmo.assign(prompt=prompt))
        if prompt in ("paper", "rubric"):
            parts.append(olmo.assign(prompt=f"{prompt}-rerun"))
        for run in ("dpo", "ppo", "grpo"):
            d = olmo[olmo["run"].str.startswith("dpo")]
            p = 0.3 if run == "ppo" and prompt in analysis.BENCHMARK else 0.7
            parts.append(d.assign(experiment="tulu", prompt=prompt, run=d["run"].str.replace("dpo", run),
                                  decision=(g.random(len(d)) < p) * 1.0))
    d = pd.concat(parts)
    key = ["experiment", "run", "category", "task_id", "sample"]
    r = analysis.t9(d, d[key].drop_duplicates().assign(status="ok"))
    assert r["silence as 0"] == r["silence as 1"] == r["primary"]
    assert abs(r["no-pushy prompt only"]["R1 gap"]["est"] + 0.2) < 0.08
    assert r["log_odds"]["gap, ppo"]["hi"] < 0
    assert abs(r["primary"]["R1 gap"]["est"] + 0.2) < 0.05 and abs(r["each run"]["gap, ppo"]["est"] + 0.4) < 0.07
    assert abs(r["each run"]["gap, grpo"]["est"]) < 0.07 and r["primary"]["R3 trend, rubrics"]["p_holm"] > 0.05


def test_silent_answers_can_be_counted_either_way():
    key = {"experiment": "tulu", "run": "grpo_pushy", "category": "A", "task_id": 1}
    d = pd.DataFrame([{**key, "sample": s, "decision": v} for s, v in enumerate((1.0, None, None))])
    a = pd.DataFrame([{**key, "sample": s, "status": v} for s, v in enumerate(("ok", "empty", "ok"))])
    for value in (0.0, 1.0):
        out = analysis.count_silence_as(value, d, a)["decision"]
        assert out[0] == 1 and out[1] == value and np.isnan(out[2])


def test_disputed_answers_are_counted_by_stage():
    d = labels(lambda *_: 0.5)
    d = d[d["prompt"] == "paper"].assign(judge="gptoss")
    parts = [d.assign(prompt=p, decision=1.0) for p in analysis.BENCHMARK]
    parts += [d.assign(prompt=p, decision=d["run"].str.startswith("dpo") * 1.0) for p in analysis.RUBRIC]
    out = analysis.disputed(pd.concat(parts))
    assert out["benchmark only"] == {"dpo": 0, "final": 600} and out["rubric only"] == {"dpo": 0, "final": 0}
    assert out["answers"] == 1200 and out["one_way"]["est"] == 0.5 and out["change"]["est"] == 1


def test_length_adjustment_removes_a_trend_that_is_only_length():
    d = labels(lambda *_: 0.5)
    d = d[d["prompt"] == "paper"].assign(judge="gptoss")
    key = ["experiment", "run", "category", "task_id", "sample"]
    answers = d[key].copy()
    after = d["run"].str.startswith("final").to_numpy()
    words = np.random.default_rng(0).integers(50, 400, len(d)) // (1 + after)
    answers["answer"] = ["word " * n for n in words]
    out = analysis.length_adjusted(d.assign(decision=np.log(words) / 10), answers, [(1, "gptoss", "paper")], n_boot=50)
    assert out["unadjusted"]["est"] < -0.05 and abs(out["length-adjusted"]["est"]) < 1e-9


def test_sign_test_counts_only_scenarios_where_one_answer_is_marked():
    index = pd.MultiIndex.from_product([["matched both", "matched disputed"], ["c"], range(5)])
    beyond = pd.Series([True, True, True, True, False] + [True, False, False, False, False], index=index)
    assert analysis.sign_test(beyond) == {"only the agreed answer": 3, "only the disputed answer": 0, "p": 0.25}
