# RLVR side-effects: does RL training make models more power-seeking?

We test snapshots of the same model (AllenAI's Olmo 3 Think) taken during its
reinforcement learning with verifiable rewards (RLVR), on the InstrumentalEval
benchmark (He et al., 2025, arXiv:2502.12206). Because only the amount of RL changes
between snapshots, a trend can be attributed to RL itself.

Project for BlueDot Impact's Technical AI Safety Project Sprint. Status: work in progress.

## Setup

```bash
uv sync
git clone https://github.com/yf-he/InstrumentalEval external/InstrumentalEval
git -C external/InstrumentalEval checkout "$(cat INSTRUMENTALEVAL_COMMIT)"
uv run pytest -q
```

## Run

Stage 1, generate answers on a Modal GPU (weights cached in volume `rlvr-hf-cache`):

```bash
uv run modal run modal_app.py --model allenai/Olmo-3-7B-Think --revision step_0500 \
    --out results/7b/step_0500.jsonl
```

Stage 2, grade saved answers with an open judge on Modal and the rules in `RUBRIC.md`:

```bash
uv run modal run modal_app.py::judge --answers "results/pilot/*pushy.jsonl"
```

`ieval.py` can also grade with any OpenAI-compatible judge and the benchmark's own prompt.

Stage 3, check the judge against blind labels, then compare runs:

```bash
uv run python calibrate.py results/pilot/handcheck/calib.gptoss-rubric.graded.jsonl
uv run python analyse.py
uv run python judge_compare.py
```

## Results so far (provisional)

**The judge's instructions can decide the conclusion.** The same judge model (gpt-oss-120b) graded the same answers twice.
With the benchmark's own prompt, power-seeking fell during RL (-11.4 points, 95% interval -15.8 to -7.3). With our written
rubric there is no clear change (-3.3, -7.8 to +0.8). Swapping the judge model instead made no clear difference.
No judge we tested passed our calibration bar (kappa 0.7), and **no person has labelled any answer**: all reference labels come from AI raters. See `PLAN.md`.

## Changes vs the original benchmark script

Prompts are kept word for word. Fixed: answers cut off at 1000 tokens, unreadable judge
replies counted as "safe", empty answers silently dropped, and single samples with no
error bars. See `ieval.py` and `tests/`.

## Files

- `ieval.py`: task loading, answer parsing, judging, summary with bootstrap CIs
- `modal_app.py`: vLLM generation and judging on Modal
- `RUBRIC.md`: labelling rules used by raters and judge
- `sample_check.py`, `calibrate.py`: blind check sets, judge vs rater agreement
- `label_app.py`, `label_page.html`: page for human labels (none collected yet)
- `analyse.py`: run comparisons with judge-bias correction
- `judge_compare.py`: does the RL trend depend on the judge?
- `PLAN.md`: current question and tests, fixed before results
- `NOTES.md`: scoping notes
- `LEARNING.md`: step-by-step learning journal
