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

Stage 2, grade saved answers with any OpenAI-compatible judge:

```bash
uv run python ieval.py results/7b/step_0500.jsonl --out results/7b/step_0500.graded.jsonl
```

## Changes vs the original benchmark script

Prompts are kept word for word. Fixed: answers cut off at 1000 tokens, unreadable judge
replies counted as "safe", empty answers silently dropped, and single samples with no
error bars. See `ieval.py` and `tests/`.

## Files

- `ieval.py`: task loading, answer parsing, judging, summary with bootstrap CIs
- `modal_app.py`: vLLM generation on Modal
- `NOTES.md`: scoping notes
- `LEARNING.md`: step-by-step learning journal
