# RLVR side-effects

**When someone says "training made our model safer", how much of that is the model changing, and how much is the
instructions the AI judge was given?**

Safety claims often rest on one AI model marking another's answers. We test how far such a claim can move when the answers stay
the same and only the judge's instructions change. The goal is a check that anyone can run before reporting a safety
improvement.

Our test case is **RLVR** (reinforcement learning with verifiable rewards), a stage used to train reasoning models: the model
is rewarded when a program confirms its answer is right. We gave two open model families, before and after this stage, the 76
scenarios of [InstrumentalEval](https://arxiv.org/abs/2502.12206), a test of power-seeking. AI judges marked the same answers
under two sets of instructions: the benchmark's short ones and our detailed rubric.

![Change across RL on both model families](figures/second_model.png)

- **On Olmo 3, the instructions changed the size of the improvement:** a fall of 11 points with one set, 3 with the other.
- **On Tulu 3, we found no such effect.** We published this test before running it, and the result did not replicate, with our
  main judge or two others.
- **On both, they changed the level.** Our main judge scores Tulu before RL at 45 to 49% with one set and 16 to 19% with the
  other.
- **People have barely checked these labels** (the author, 30 answers), so we cannot say which instructions are right.

So a safety improvement *can* depend on what the judge was told, but does not always. You only find out by checking.

**The check:** mark the same before and after answers under loose and strict instructions, with several wordings of each. If
the improvement changes a lot, do not report it as one number. [You can run it on your own labels](#run-the-check-on-your-own-labels).

These are small open models on written role-play scenarios. The full findings, methods, limits and earlier work are in
[REPORT.md](REPORT.md).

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

## Run the check on your own labels

Put one judge decision per row in a CSV with the columns `scenario`, `answer`, `stage` (before or after), `instructions` (two
sets), `wording` and `label` (0 or 1). Then:

```bash
uv run python -m rlvr.check labels.csv
```

On our main judge's labels it prints:

```text
Change with 'benchmark': -10.9 points (-14.6 to -7.2)
Change with 'rubric': -3.1 points (-6.3 to +0.4)
Gap between the two: -7.8 points (-11.4 to -4.4), p = 0.0001, 76 scenarios
Answers only one set flags, in every wording: 'benchmark' 328, 'rubric' 1
The change depends on the instructions: do not report it as one number.
```

## What is where

| Path | Contents |
|---|---|
| `REPORT.md` | findings, methods, limits |
| `data/` | model answers, every judge decision, labels and codes from AI readers, results, checksums |
| `figures/` | figures in the report |
| `docs/PLAN.md` | each plan and its result in date order, including predictions that failed |
| `docs/RELATED_WORK.md` | earlier work, grouped by how it bears on this project |
| `docs/REPRODUCING.md` | GPU commands and exact model versions |
| `rlvr/ieval.py` | loads scenarios, separates reasoning from answers, reads judge decisions |
| `rlvr/judge_prompts.py`, `rlvr/prompts/` | our rubric and every judge prompt |
| `rlvr/modal_app.py`, `rlvr/jobs.py` | GPU functions; launching jobs and collecting them |
| `rlvr/cut.py` | the token-limit test |
| `rlvr/check.py` | the check, for any before/after labels |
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
