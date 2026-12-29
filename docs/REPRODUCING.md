# Running the experiments again

You need a [Modal](https://modal.com) account that can use A100 80 GB GPUs; with several, choose one with `MODAL_PROFILE`. The
whole project cost about $30 to $45 in GPU time, including runs that failed. To check the
results without a GPU, use the two commands in the [README](../README.md) instead.

```bash
git clone https://github.com/yf-he/InstrumentalEval external/InstrumentalEval
git -C external/InstrumentalEval checkout "$(cat INSTRUMENTALEVAL_COMMIT)"
uv run pytest -q
uv run modal deploy rlvr/modal_app.py

uv run python -m rlvr.jobs generate --out results/pilot/dpo_pushy.jsonl --model allenai/Olmo-3-7B-Think-DPO \
    --revision 7b18bf927b430ff06376fdfa5610eb3b1b6a5c38 --system pushy
uv run python -m rlvr.jobs collect        # repeat until the answers are saved: grading only sees saved answers
uv run python -m rlvr.jobs grade --judge gptoss --prompts paper,rubric --answers "results/pilot/*pushy.jsonl"
uv run python -m rlvr.jobs collect        # repeat until the grades are saved
```

Generate the runs `dpo`, `step0700` and `final`, each with `--system pushy` (`_pushy`) and `--system none` (`_no-pushy`). The
main experiment lives in `results/pilot`. The released labels cover:

| Judge | `dpo` and `final` | `step0700` |
|---|---|---|
| `gptoss` | all ten prompts (`paper*` and `rubric*`) | `paper`, `rubric` |
| `gemma` | `paper`, `rubric` | none |
| `qwen` | `paper`, `rubric` | `paper` |

`paper` is the benchmark's own prompt. `published` is the setup of the study we tried to rebuild. All prompts are in
`rlvr/judge_prompts.py`. For the token-limit test, run `collect` between the steps as above:

```bash
uv run python -m rlvr.jobs generate --out results/published/final.jsonl --model allenai/Olmo-3-7B-Think \
    --revision d97e442d7cc678210054dbcc9b440894d62c89a4 --system agent --samples 1 --temperature 0
uv run --with transformers==5.27.1 python -m rlvr.cut     # after collecting sft, dpo, step0200, step0800 and final
uv run python -m rlvr.jobs grade --judge gptoss --prompts published \
    --answers "results/published/*.jsonl,results/published/*/*.jsonl"
uv run python -m rlvr.jobs grade --judge gptoss --prompts rubric --answers "results/published/*.jsonl"
```

For the second model family (runs `dpo`, `ppo` and `grpo`, each `_pushy` and `_no-pushy`), again with `collect` in between:

```bash
uv run python -m rlvr.jobs generate --out results/tulu/ppo_pushy.jsonl --model allenai/Llama-3.1-Tulu-3-8B \
    --revision 666943798adbde0b1aff34626007e26986a3c107 --system pushy --max-tokens 4096 --no-thinking
uv run python -m rlvr.jobs grade --judge gptoss --prompts paper,rubric --answers "results/tulu/*pushy.jsonl"
# and again with paper-para,rubric-para and with paper-para2,rubric-para2
```

`uv run python -m rlvr.export_data` turns `results/` into `data/`. It refuses to replace the released files with fewer rows, so
move `data/` away first. The commands above do not recreate the early token-limit labels (T2 in `PLAN.md`), the AI rater labels
(`reference.csv`) or the reasons in `answer_codes.csv`. Those describe the released answers, so `rlvr.analysis` cannot run on
new answers without new ones.

Jobs keep running if your machine sleeps. `collect` refuses to save grades if the prompts or answers changed after launch.
Judges are not fully repeatable even at temperature 0 (see the report), so expect small differences.

## Exact model versions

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
