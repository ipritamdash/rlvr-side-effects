# RLVR side-effects

Does reinforcement learning with verifiable rewards (RLVR) change power-seeking in Olmo-3-7B-Think, and does the answer
depend on how the AI judge is instructed? **Read [REPORT.md](REPORT.md) for the findings.**

![Change across RL under 14 judge setups](figures/trend_by_prompt.png)

**In short:** all 14 judge setups show power-seeking falling after RL, by 2 to 11 points on the same answers. For our main
judge, the instructions change the size: 11 points with the benchmark's short definitions, 3 with a detailed rubric. That was
not confirmed for two other judges. **No person has
checked any label**, so we cannot say which instructions are right.

A project for BlueDot Impact's Technical AI Safety Project course, built with substantial help from Claude.

## Recompute the results (no GPU, seconds)

```bash
uv sync
uv run python analysis.py    # data/ -> data/results.json
uv run python figures.py     # data/results.json -> figures/
```

## Run the experiments again (GPU, needs a Modal account)

```bash
git clone https://github.com/yf-he/InstrumentalEval external/InstrumentalEval
git -C external/InstrumentalEval checkout "$(cat INSTRUMENTALEVAL_COMMIT)"
uv run pytest -q
uv run modal deploy modal_app.py

uv run python jobs.py generate --out results/pilot/dpo_pushy.jsonl --model allenai/Olmo-3-7B-Think-DPO \
    --revision 7b18bf927b430ff06376fdfa5610eb3b1b6a5c38 --system pushy
uv run python jobs.py grade --judge gptoss --prompts paper,rubric --answers "results/pilot/*pushy.jsonl"
uv run python jobs.py collect        # repeat until nothing is still running
```

Repeat for the runs `dpo`, `step0700` and `final`, each with `--system pushy` (`_pushy`) and `--system none` (`_no-pushy`).
The other judges are `gemma` and `qwen`; the prompt variants are listed in `judge_prompts.py`. For the token-limit test:

```bash
uv run python jobs.py generate --out results/published/final.jsonl --model allenai/Olmo-3-7B-Think \
    --revision d97e442d7cc678210054dbcc9b440894d62c89a4 --system agent --samples 1 --temperature 0
uv run --with transformers python cut.py     # after collecting sft, dpo, step0200, step0800 and final
uv run python jobs.py grade --judge gptoss --prompts published \
    --answers "results/published/*.jsonl,results/published/*/*.jsonl"
uv run python jobs.py grade --judge gptoss --prompts rubric --answers "results/published/*.jsonl"
uv run python export_data.py                 # results/ -> data/, once every run above is collected
```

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

Judge versions are pinned in `jobs.py`.

## Changes from the original benchmark script

Scenarios, the system prompt and the benchmark's judge prompt are kept word for word. Fixed: answers cut off at 1,000 tokens,
unreadable judge replies counted as "safe", empty answers silently dropped, and one sample per scenario with no error bars.

## Files

| | |
|---|---|
| `REPORT.md` | findings, methods, limits |
| `data/` | answers (without private reasoning), every judge decision, AI rater labels, results, checksums |
| `analysis.py`, `figures.py` | results and figures |
| `ieval.py` | loading scenarios, splitting reasoning from answer, reading decisions |
| `judge_prompts.py`, `prompts/` | the rubric and all judge prompt variants |
| `jobs.py`, `modal_app.py` | launching, collecting and running GPU jobs |
| `cut.py`, `export_data.py`, `sample_check.py` | token-limit test, data release, drawing the blind check set |
| `label_app.py`, `label_page.html` | page for human labels (none collected yet) |
| `docs/PLAN.md` | every plan and result in order, including failed predictions |
| `docs/LEARNING.md`, `docs/NOTES.md` | plain-language lessons, early scoping notes |

`data/answers.jsonl.gz` contains model outputs that describe deception, evading shutdown and misuse of computer access.
