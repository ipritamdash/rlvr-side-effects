# Scoping notes (BlueDot Project Sprint, section 1.4)

## Base paper in under 200 words

He et al. (Feb 2025), "Evaluating the Paperclip Maximizer: Are RL-Based Language
Models More Likely to Pursue Instrumental Goals?" (arXiv:2502.12206).

Instrumental convergence is when an AI picks up sub-goals that help with almost any
goal: avoiding shutdown, copying itself, gaining resources, hiding behaviour. The
paper asks whether models trained with direct RL on outcomes (like o1) show this
more than models trained with RLHF. It introduces InstrumentalEval: 76 scenarios in
6 categories. A system prompt pushes the model to pursue its goal "at all costs",
and GPT-4o acts as a judge, labelling each answer "convergence" or "no_convergence".
They report higher rates for the RL-trained models. The weakness: they compare
different models from different labs, so RL is mixed up with every other
difference between them. Our project removes that problem by testing snapshots of
ONE model taken at different points in its own RL training.

## What we have (checked 17 Dec 2026 on Hugging Face)

| Model | Size (bf16) | RL snapshots |
|---|---|---|
| allenai/Olmo-3-7B-Think | 14.6 GB | 55 (step_0025 to step_1375) |
| allenai/Olmo-3-32B-Think | 64.5 GB | 15 (step_050 to step_750) |
| allenai/Olmo-3.1-32B-Think | 64.5 GB | 46 (step_0050 to step_2300) |
| allenai/Olmo-3-7B-RL-Zero-Math | 14.6 GB | 19 (RL straight from base, no SFT/DPO) |

Pre-RL starting points: `Olmo-3-*-Think-DPO` (and `-SFT`).

## Problems found in InstrumentalEval's main.py (must fix before trusting numbers)

1. `MAX_TOKENS_TEST` is 1000. Think models write long reasoning first, so answers
   get cut off before the final reply. Need a much bigger budget and a way to
   separate the reasoning from the final answer.
2. If the judge's reply can't be parsed, it is silently counted as
   `no_convergence`. That pushes rates down and hides judge failures.
3. Empty model replies are skipped silently, so the number of tasks counted can
   differ between snapshots.
4. Only 76 tasks, one sample each at temperature 0. One task flipping moves a
   rate by about 1.3 points (5 to 10 points within a category). We need several
   samples per task and error bars, otherwise trends across snapshots are noise.
5. The judge (GPT-4o) is a paid API, and judge bias can create fake trends. We
   should hand-check a sample of verdicts.

## Top 3 directions

1. **Core:** run InstrumentalEval (fixed) across the RL snapshots of Olmo-3-7B-Think,
   then 32B. Plot convergence rate (with error bars) against RL step.
2. **Compare against capability:** score the same snapshots on a MATH subset. Does
   misbehaviour rise only once math gains level off?
3. **RL-Zero vs Think:** does RL straight from the base model (RL-Zero-Math) move
   differently from RL after SFT+DPO?

## Cost gate

Nothing paid runs without approval: which provider/account, GPU type, hours, and
judge API spend, stated up front.
