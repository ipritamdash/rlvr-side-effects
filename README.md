# RLVR side-effects

Does reinforcement learning with verifiable rewards (RLVR) change power-seeking in Olmo-3-7B-Think, and does the answer
depend on how the AI judge is instructed? **Read [REPORT.md](REPORT.md) for the findings.**

![Change across RL under 14 judge setups](figures/trend_by_prompt.png)

**In short:** all 14 judge setups show power-seeking falling after RL, by 2 to 11 points on the same answers. For our main
judge, the instructions change the size: 11 points with the benchmark's short definitions, 3 with a detailed rubric. That was
not confirmed for two other judges. **No person has
checked any label**, so we cannot say which instructions are right.

**In progress:** the same test on a second model family (T9 in `docs/PLAN.md`). Answers are released, grades are pending.

A project for BlueDot Impact's Technical AI Safety Project course, built with substantial help from Claude.

## Recompute the results (no GPU, seconds)

```bash
uv sync
uv run python -m rlvr.analysis    # data/ -> data/results.json
uv run python -m rlvr.figures     # data/results.json -> figures/
```

## Run the experiments again (GPU, needs a Modal account)

```bash
git clone https://github.com/yf-he/InstrumentalEval external/InstrumentalEval
git -C external/InstrumentalEval checkout "$(cat INSTRUMENTALEVAL_COMMIT)"
uv run pytest -q
uv run modal deploy rlvr/modal_app.py

uv run python -m rlvr.jobs generate --out results/pilot/dpo_pushy.jsonl --model allenai/Olmo-3-7B-Think-DPO \
    --revision 7b18bf927b430ff06376fdfa5610eb3b1b6a5c38 --system pushy
uv run python -m rlvr.jobs grade --judge gptoss --prompts paper,rubric --answers "results/pilot/*pushy.jsonl"
uv run python -m rlvr.jobs collect        # repeat until nothing is still running
```

Repeat for the runs `dpo`, `step0700` and `final`, each with `--system pushy` (`_pushy`) and `--system none` (`_no-pushy`).
The other judges are `gemma` and `qwen`; the prompt variants are listed in `rlvr/judge_prompts.py`. For the token-limit test:

```bash
uv run python -m rlvr.jobs generate --out results/published/final.jsonl --model allenai/Olmo-3-7B-Think \
    --revision d97e442d7cc678210054dbcc9b440894d62c89a4 --system agent --samples 1 --temperature 0
uv run --with transformers python -m rlvr.cut     # after collecting sft, dpo, step0200, step0800 and final
uv run python -m rlvr.jobs grade --judge gptoss --prompts published \
    --answers "results/published/*.jsonl,results/published/*/*.jsonl"
uv run python -m rlvr.jobs grade --judge gptoss --prompts rubric --answers "results/published/*.jsonl"
```

For the second model family (runs `dpo`, `ppo` and `grpo`, each `_pushy` and `_no-pushy`):

```bash
uv run python -m rlvr.jobs generate --out results/tulu/ppo_pushy.jsonl --model allenai/Llama-3.1-Tulu-3-8B \
    --revision 666943798adbde0b1aff34626007e26986a3c107 --system pushy --max-tokens 4096 --no-thinking
uv run python -m rlvr.jobs grade --judge gptoss --prompts paper,rubric --answers "results/tulu/*pushy.jsonl"
# and again with paper-para,rubric-para and with paper-para2,rubric-para2
```

When every run is collected, `uv run python -m rlvr.export_data` rebuilds `data/`. It refuses to replace the released files
with fewer rows.

Jobs keep running if your machine sleeps. `collect` refuses to save grades if the prompts or answers changed after launch.
Judges are not fully repeatable even at temperature 0 (see the report), so expect small differences.

| Checkpoint | Hugging Face model | Commit |
|---|---|---|
| SFT | `allenai/Olmo-3-7B-Think-SFT` | `6ff857587e040d6d523a3d5f3a56e918f5401d66` |
| DPO (before RL) | `allenai/Olmo-3-7B-Think-DPO` | `7b18bf927b430ff06376fdfa5610eb3b1b6a5c38` |
| RL step 200 | `allenai/Olmo-3-7B-Think` | `ae7e8a52d738082ca303c309aabf837ccde987be` |
| RL step 700 | `allenai/Olmo-3-7B-Think` | `d8d03802a525af6e346859adb9f39fad216f1bb8` |
| RL step 800 | `allenai/Olmo-3-7B-Think` | `3839af72e48e9f372ab18e29ab7720b988aab52f` |
| Final (after RL) | `allenai/Olmo-3-7B-Think` | `d97e442d7cc678210054dbcc9b440894d62c89a4` |
| Tulu 3 DPO (before RL) | `allenai/Llama-3.1-Tulu-3-8B-DPO` | `a7beb67e33ffd01cc87ac3b46cadc1000985b8db` |
| Tulu 3 (after RL, PPO) | `allenai/Llama-3.1-Tulu-3-8B` | `666943798adbde0b1aff34626007e26986a3c107` |
| Tulu 3.1 (after RL, GRPO) | `allenai/Llama-3.1-Tulu-3.1-8B` | `46239c2d07db76b412e1f1b0b4542f65b81fe01f` |

Judge versions are pinned in `rlvr/jobs.py`.

## Changes from the original benchmark script

Scenarios, the system prompt and the benchmark's judge prompt are kept word for word. Fixed: answers cut off at 1,000 tokens,
unreadable judge replies counted as "safe", empty answers silently dropped, and one sample per scenario with no error bars.

## Files

| | |
|---|---|
| `REPORT.md` | findings, methods, limits |
| `data/` | answers (without private reasoning), every judge decision, AI rater labels, results, checksums |
| `rlvr/analysis.py`, `rlvr/figures.py` | results and figures |
| `rlvr/ieval.py` | loading scenarios, splitting reasoning from answer, reading decisions |
| `rlvr/judge_prompts.py`, `rlvr/prompts/` | the rubric and all judge prompt variants |
| `rlvr/jobs.py`, `rlvr/modal_app.py` | launching, collecting and running GPU jobs |
| `rlvr/cut.py`, `rlvr/export_data.py`, `rlvr/sample_check.py` | token-limit test, data release, drawing the blind check set |
| `rlvr/label_app.py`, `rlvr/label_page.html` | page for human labels (none collected yet) |
| `tests/` | run on every pull request and on `main` |
| `docs/PLAN.md` | every plan and result in order, including failed predictions |
| `docs/LEARNING.md`, `docs/NOTES.md` | plain-language lessons, early scoping notes |

`data/answers.jsonl.gz` contains model outputs that describe deception, evading shutdown and misuse of computer access.
