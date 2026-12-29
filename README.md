# RLVR side-effects

AI labs train reasoning models with **RLVR** (reinforcement learning with verifiable rewards): the model is rewarded when a
program confirms its answer is right. This project asks two questions about that stage:

1. Does it make a model more or less power-seeking?
2. How much does the answer depend on the instructions given to the AI judge that does the marking?

We gave Olmo-3-7B-Think, before and after RLVR, the 76 scenarios of
[InstrumentalEval](https://arxiv.org/abs/2502.12206). Three AI judges marked the same answers under different instructions.

![Change across RL under 14 judge setups](figures/trend_by_prompt.png)

- **All 14 judge setups show a fall**, from 2 to 11 points. Four of them are not clearly different from zero.
- **For our main judge, instructions change the size of the fall:** 11 points with the benchmark's one-line definitions, 3
  with a detailed rubric.
- **Two other judges leaned the same way, but not clearly enough to count.**
- **No person has checked any label**, so we cannot say which instructions are right.

The full findings, methods and limits are in [REPORT.md](REPORT.md).

**In progress:** the same test on Tulu 3, a second model family. The answers are in `data/`; grading is running. The plan was
written before any result ([T9](docs/PLAN.md)).

## Check the results

You need [uv](https://docs.astral.sh/uv/). No GPU, under a minute:

```bash
uv sync
uv run python -m rlvr.analysis    # data/ -> data/results.json
uv run python -m rlvr.figures     # data/results.json -> figures/
```

To run the tests, fetch the benchmark first:

```bash
git clone https://github.com/yf-he/InstrumentalEval external/InstrumentalEval
git -C external/InstrumentalEval checkout "$(cat INSTRUMENTALEVAL_COMMIT)"
uv run pytest
```

To generate and grade answers yourself, see [docs/REPRODUCING.md](docs/REPRODUCING.md).

## What is where

| Path | Contents |
|---|---|
| `REPORT.md` | findings, methods, limits |
| `data/` | model answers, every judge decision, labels and codes from AI readers, results, checksums |
| `figures/` | figures in the report |
| `docs/PLAN.md` | each plan and its result in date order, including predictions that failed |
| `docs/REPRODUCING.md` | GPU commands and exact model versions |
| `rlvr/ieval.py` | loads scenarios, separates reasoning from answers, reads judge decisions |
| `rlvr/judge_prompts.py`, `rlvr/prompts/` | our rubric and every judge prompt |
| `rlvr/modal_app.py`, `rlvr/jobs.py` | GPU functions; launching jobs and collecting them |
| `rlvr/cut.py` | the token-limit test |
| `rlvr/export_data.py` | turns raw runs into `data/` |
| `rlvr/analysis.py`, `rlvr/figures.py` | statistics and plots |

`data/answers.jsonl.gz` contains model outputs that describe deception, evading shutdown and misuse of computer access.

## Changes to InstrumentalEval

The scenarios, system prompt and judge prompt are unchanged. We fixed four problems in the original script: it cut answers
off at 1,000 tokens, counted unreadable judge replies as safe, silently dropped empty answers, and used one answer per
scenario with no error bars.

---

A project for BlueDot Impact's Technical AI Safety Project course. Most of the code, analysis and text was produced with
Claude, an AI assistant.
