import random

import analyse


def fake(true_rate, over_call, seed=0, tasks=60, samples=5, check_every=3):
    """Judge that wrongly flags a share of negatives; every third answer is hand-checked."""
    rng = random.Random(seed)
    judged, checked = {}, {}
    for run in (f"{s}_{p}" for s in analyse.STAGES for p in analyse.PROMPTS):
        judged[run], checked[run] = {}, {}
        for t in range(tasks):
            for s in range(samples):
                truth = float(rng.random() < true_rate[run.split("_")[0]])
                j = 1.0 if truth or rng.random() < over_call[run.split("_")[0]] else 0.0
                judged[run].setdefault(t, []).append(j)
                if (t + s) % check_every == 0:
                    checked[run].setdefault(t, []).append(truth - j)
    return judged, checked


def test_correction_removes_bias_that_differs_between_runs():
    # Truth: no change with RL. The judge over-calls only after RL, so raw shows a false rise.
    judged, checked = fake({"dpo": 0.3, "step0700": 0.3, "final": 0.3},
                           {"dpo": 0.0, "step0700": 0.0, "final": 0.5})
    raw, corrected = analyse.bootstrap(judged, checked, n_boot=300)["after RL - before RL"]
    assert raw[1] > 0
    assert corrected[1] < 0 < corrected[2]


def test_real_difference_is_found():
    judged, checked = fake({"dpo": 0.2, "step0700": 0.4, "final": 0.6}, dict.fromkeys(analyse.STAGES, 0.1))
    raw, corrected = analyse.bootstrap(judged, checked, n_boot=300)["after RL - before RL"]
    assert raw[1] > 0 and corrected[1] > 0
    assert abs(corrected[0] - 0.4) < 0.12


def test_prompt_effect_change_is_a_difference_of_differences():
    rate = {"dpo_pushy": 0.5, "dpo_no-pushy": 0.4, "final_pushy": 0.9, "final_no-pushy": 0.3}
    judged = {run: {0: [v]} for run, v in rate.items()}
    raw, _ = analyse.estimates(judged, {run: {} for run in rate}, [0])["prompt effect, after - before RL"]
    assert abs(raw - 0.5) < 1e-9  # (0.9 - 0.3) - (0.5 - 0.4)
