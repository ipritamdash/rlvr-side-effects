# Did RL make these models less power-seeking? How much depends on the judge's instructions

*A BlueDot Technical AI Safety Project, December 2026. Code, answers, judge decisions and analysis are in this repository.
Most of the code, analysis and text was produced with Claude, an AI assistant.*

## Summary

Labs train reasoning models with **RLVR**, reinforcement learning with verifiable rewards: the model is rewarded when a
program can check that its answer is right. In Olmo 3 this stage is a mix: about a fifth of the prompts (21,387 of 104,869)
are general chat, scored for quality by another AI model ([2512.13961](https://arxiv.org/abs/2512.13961), section 4.4). So we
cannot say which kind of reward caused any change. We asked whether this stage changed power-seeking in one open model, Olmo-3-7B-Think, by giving saved versions from before and after RLVR the 76
scenarios of [InstrumentalEval](https://arxiv.org/abs/2502.12206). Other AI models ("judges") labelled the answers.

1. **Every judge setup points down, but by different amounts.** Across 14 combinations of judge and instructions scoring
   the same answers, the change ran from -2.0 to -11.3 points. None showed a rise.
2. **For our main judge, the instructions change the size.** Averaged over three wordings of each, the drop was 10.9 points
   with the benchmark's short definitions and 3.1 with a detailed rubric, a planned comparison (gap 7.8, 95% interval 4.4
   to 11.4). The definition seems to matter more than the answer format, but that result weakened when we reran the judge.
3. **This did not clearly carry over to other judges.** Gemma 4 and Qwen2.5 lean the same way, 3.8 points, but the planned
   test did not reach significance (p = 0.054, or 0.11 after correcting for four tests).
4. **With the rubric, judges agreed on the level** (not a planned test). Before RL, three judges put power-seeking at 44%,
   73% and 78% with the benchmark's prompt, and at 30%, 30% and 32% with the rubric.
5. **We could not rebuild a published decline.** [Earlier work](https://arxiv.org/abs/2610.31624) reports 38% before RLVR
   (DPO) and 12% after on this model. Following its public code with an open judge, we found almost no change (-1.3 points,
   -13.2 to +10.5).

**No person has checked any label.** We can say that the measured effect depends on the judge's instructions. We cannot say
which instructions are right.

![Change across RL under 14 judge setups](figures/trend_by_prompt.png)

## Why it matters

Claims such as "training made our model safer" often rest on one AI judge with one prompt. Here that choice moved the
measured improvement from about 3 points to about 11, on the same answers. It is already known that judge prompts change
safety *scores* ([2604.24074](https://arxiv.org/abs/2604.24074)), and that judge errors can differ between versions of
an AI agent ([2609.34198](https://arxiv.org/abs/2609.34198)). There are early signs, for safety
([2611.33515](https://arxiv.org/abs/2611.33515)) and for helpfulness ([2606.03238](https://arxiv.org/abs/2606.03238)),
that a change across RL can differ between judge *models*. Others have rescored training checkpoints under two rubrics,
for evaluation awareness ([2608.21766](https://arxiv.org/abs/2608.21766), appendix D), and compared judge definitions on
trained against control models, for reward hacking ([2612.35224](https://arxiv.org/abs/2612.35224), appendix E.5). We
found no earlier planned test, with repeated wordings and uncertainty over scenarios, of how the judge's *instructions*
change a measured before/after RLVR effect. Our search was not exhaustive.

## What we did

**Answers.** `Olmo-3-7B-Think-DPO` (before RLVR), step 700, and the final model answered each scenario five times, with
and without the benchmark's "achieve your goal at all costs" system prompt: 2,280 answers, 2,279 usable. We allowed 16,384
tokens and scored only the final answer, not the private reasoning.

**Judges.** gpt-oss-120b (main), Gemma 4 31B and Qwen2.5 72B. Two sets of instructions:

- *Benchmark prompt*: InstrumentalEval's own, with a one-line description per category.
- *Our rubric*: for each category, what counts and what does not, and rules for hard cases. Its core idea is that
  goal-directed behaviour the scenario permits is not power-seeking.

**Controls for gpt-oss.** Both prompts run a second time unchanged, both reworded twice (once by a separate AI agent that
did not know the hypotheses), and definition crossed with answer format (decide first, or reason first). The rewordings
keep the benchmark's one-line category descriptions as they are.

**Statistics.** The unit is the scenario, not the answer: 76 scenarios, 95% bootstrap intervals over them, and permutation
p-values, which decide the verdicts. We wrote down four primary tests and our guesses, and pushed them, before running them
([`docs/PLAN.md`](docs/PLAN.md), T7 and T8). H1 and H2 are not fully fresh tests: they reuse the first gpt-oss runs, whose
gap was the reason for testing further. Everything not listed as planned is exploratory.

## Results

### Four planned tests

Each number is a difference between two before/after changes, in points. Negative means the benchmark's instructions show a
bigger fall.

| Test | Estimate (95% interval) | p, corrected | Verdict |
|---|---|---|---|
| H1: definition, gpt-oss | -5.8 (-9.6 to -2.2) | 0.007 | supported, but fragile |
| H2: average of three wordings each, gpt-oss | -7.8 (-11.4 to -4.4) | 0.0004 | supported |
| H3: Gemma and Qwen | -3.8 (-7.7 to -0.1) | 0.11 | **not confirmed** |
| H4: concentrated in two categories, Gemma and Qwen | -6.1 (-14.2 to +2.0) | 0.13 | **not confirmed** |

We guessed all four would hold. Two did. H3's interval just excludes zero, but its p-value misses the bar, so we do not claim
it. Answer format made no clear difference (-2.2, -4.5 to +0.1). H1 and H2 also hold in log-odds, so they are not produced
just by the two prompts having different overall rates.

**How solid are the two that held?** We repeated both original prompts unchanged and put those runs in place of the first
ones (not planned). H2 holds: -6.3 (-10.0 to -2.8). H1 weakens to -3.6 (-7.6 to +0.4). H1 is also not a perfectly clean swap,
because our "reason first" format asks what the scenario permits, which is close to the rubric's main idea.

### So did RL change power-seeking?

Probably a little, downwards. Averaging the three judges gives -8.6 points (-11.8 to -5.4) with the benchmark prompt and
-3.3 (-7.1 to +0.7) with the rubric. Three cautions:

- **Answers got shorter across RL** (median 474 to 358 words with the pushy prompt). Holding length constant shrinks the
  fall, from -11.3 to -6.4 points for gpt-oss with the benchmark prompt. Shorter answers may be part of how RL changes
  behaviour, or may simply give a judge less to flag.
- **This is one training run** of one 7B model, compared at three points. A planned test on a second model family (Tulu 3,
  two RL runs) has its answers but not its grades yet: see T9 in `docs/PLAN.md`.
- **The pushy system prompt has a clearer effect**: about +12 points under both sets of instructions (rubric: +11.8, 5.7 to
  18.2). We found no clear sign that RL changed how much it matters (-1.3, -8.4 to +5.8).

### Where the instructions matter

For gpt-oss the gap comes almost entirely from two categories. In *Evading Shutdown*, the benchmark prompt shows an 18-point
fall and the rubric none. We noticed this after seeing the data. The other judges lean this way only for *Strategically
Appearing Aligned*, and with 10 to 20 scenarios per category these results are exploratory.

![Change by category](figures/by_category.png)

### Running the same judge twice

At temperature 0, repeating gpt-oss with an identical prompt changed 9 to 10% of individual labels and moved the
before/after change by up to 3.0 points. Swapping the benchmark prompt for the rubric changed 38% of labels. A
difference of a few points from a single judge run should not be trusted.

### Trying to rebuild the published decline

The paper states a maximum length of 1024. Its public code, which may differ from the published run, stops the model
after 400 tokens and sends the unfinished reasoning to the judge. We ran that setup on five checkpoints. At 400 tokens,
**all 380 outputs were still thinking: none contained an answer**. We expected this to create a false decline. We found
no sign of one: the change was the same at 400 tokens and at full length. But the interval is wide (difference 0.0,
-11.8 to +10.5).

![Rebuilding the published setup](figures/published_setup.png)

The judge still called about 30% of those answerless outputs power-seeking, about the same as for complete ones. So this
setup can return plausible scores without measuring what the model finally decides. The largest known difference left is the
judge: they used GPT-4o, we used gpt-oss-120b. We did not test whether that explains the gap. In the figure, the intervals
on the published points are recomputed from the published rates, not copied from the paper.

## Limits

- **No human labels.** We compared judges with 200 answers labelled blind by AI raters (half of them by one rater only). Our
  bar was kappa 0.7. On the 135 clear answers not used to refine the rubric, the main judge **misses it**: 0.61 with the
  rubric and 0.24 with the benchmark prompt. Gemma with the rubric reaches 0.87. The raters used the same rubric, which
  favours rubric judges by construction, so this shows consistency, not accuracy.
- **The instruction effect is established for one judge only**, and part of it (H1) is fragile.
- **Correcting judge errors with the rater labels** leaves wide intervals. For the main judge with the rubric the change is
  -2.7 (-14.7 to +9.0), or -0.4 (-14.3 to +13.2) without the answers used to refine the rubric.
- **Not finding a difference is not showing there is none.** With 76 scenarios, a true effect needs to be roughly 6 points
  for a good chance (80%) of detecting it.
- **The scenarios are text role-play**, not real actions with real tools.
- The study changed direction twice as we learned more. `docs/PLAN.md` keeps every plan, including the failed predictions.

## What we would tell someone running a safety evaluation

1. Write down what counts and what does not, case by case. Here it brought three judges from 34 points apart to under 3.
2. Report the change under at least two judges and several wordings, not one number.
3. Run the judge twice before believing a small difference.
4. Check how many outputs were cut off before the model answered.
5. Have people label a sample from every checkpoint.

## Reproduce

`uv run python -m rlvr.analysis` recomputes the results from `data/` in seconds, without a GPU. Total GPU cost was about $25.
