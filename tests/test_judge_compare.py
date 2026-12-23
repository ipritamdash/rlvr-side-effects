import judge_compare


def test_gap_finds_a_trend_only_one_judge_reports():
    runs = ("dpo_pushy", "dpo_no-pushy", "final_pushy", "final_no-pushy")
    checked = {r: {t: [0.0] for t in range(20)} for r in runs}
    flat = {r: {t: [1.0, 0.0] for t in range(20)} for r in runs}
    falling = {r: {t: [1.0, 0.0] if r.startswith("dpo") else [0.0, 0.0] for t in range(20)} for r in runs}
    res = judge_compare.compare({"a": (falling, checked), "b": (flat, checked)}, {"gap": ("a", "b")},
                                n_boot=50)
    rows = res["after RL - before RL"]
    assert rows["a"][0][0] == -0.5 and rows["b"][0][0] == 0
    assert rows["gap"][0] == (-0.5, -0.5, -0.5)
