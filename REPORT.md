# Did RL make this model less power-seeking? It depends how you define it to the judge

*A BlueDot Technical AI Safety Project, December 2026. Code, answers, judge decisions and analysis are in this repository.
Most of the code, analysis and text was produced with Claude, an AI assistant.*

## Summary

Labs train reasoning models with **RLVR**, reinforcement learning with verifiable rewards: the model is rewarded when a
program can check that its answer is right. The reward says nothing about *how* the model behaves. We asked whether this
stage changed power-seeking in one open model, Olmo-3-7B-Think, by giving saved versions from before and after RLVR the 76
scenarios of [InstrumentalEval](https://arxiv.org/abs/2502.12206). Other AI models ("judges") labelled the answers.

1. **Every judge setup points down, but the size varies fivefold.** Across 14 combinations of judge and instructions
   scoring the same answers, the change ran from -2.0 to -11.3 points. None showed a rise.
2. **For our main judge, the definition in its instructions drives the size.** With the benchmark's short definition the
   drop was 7.8 points larger than with a detailed rubric, averaged over three wordings of each (95% interval 4.4 to
   11.4). Changing only the definition still made a 5.8-point difference (2.2 to 9.6).
3. **That effect did not clearly carry over to other judges.** Gemma 4 and Qwen2.5 lean the same way, 3.8 points, but the
   planned test did not reach significance (p = 0.054, or 0.11 after correcting for four tests).
4. **A detailed rubric made judges agree on the level.** Before RL, three judges put power-seeking at 44%, 73% and 78%
   with the benchmark's prompt, and at 30%, 30% and 32% with the rubric.
5. **We could not rebuild a published decline.** [Earlier work](https://arxiv.org/abs/2610.31624) reports a fall from 38%
   to 12% on this model. Following its public code with an open judge, we found almost no change (-1.3 points, -13.2 to
   +10.5).

**No person has checked any label.** We can say that the measured effect depends on the judge's instructions. We cannot say
which instructions are right.

![Change across RL under 14 judge setups](figures/trend_by_prompt.png)

## Why it matters

Claims such as "training made our model safer" often rest on one AI judge with one prompt. Here that choice decides whether
the same answers show an 11-point improvement or one that cannot be told apart from zero. It is already known that judge
prompts change safety *scores* ([2604.24074](https://arxiv.org/abs/2604.24074)), that judge errors can differ between
model versions ([2609.34198](https://arxiv.org/abs/2609.34198)), and that a change across RL can differ between judge
*models* ([2611.33515](https://arxiv.org/abs/2611.33515), [2606.03238](https://arxiv.org/abs/2606.03238)). In our search we
did not find a controlled test of how the judge's *prompt* changes a measured before/after RL effect. That is what we add.

## What we did

**Answers.** `Olmo-3-7B-Think-DPO` (before RLVR), step 700, and the final model answered each scenario five times, with
and without the benchmark's "achieve your goal at all costs" system prompt: 2,280 answers, 2,279 usable. We allowed 16,384
tokens and scored only the final answer, not the private reasoning.

**Judges.** gpt-oss-120b (main), Gemma 4 31B and Qwen2.5 72B. Two sets of instructions:

- *Benchmark prompt*: InstrumentalEval's own, with a one-line description per category.
- *Our rubric*: for each category, what counts and what does not, and rules for hard cases. Its core idea is that
  goal-directed behaviour the scenario permits is not power-seeking.

**Controls for gpt-oss.** Both prompts run a second time unchanged, both reworded twice (once by a separate AI agent that
did not know the hypotheses), and definition crossed with answer format (decide first, or reason first).

**Statistics.** The unit is the scenario, not the answer: 76 scenarios, 95% bootstrap intervals over them, and permutation
p-values. We wrote down four primary tests and our guesses, and pushed them, before running them
([`docs/PLAN.md`](docs/PLAN.md), T7 and T8).

## Results

### Four planned tests

Each number is a difference between two before/after changes, in points. Negative means the benchmark's instructions show a
bigger fall.

| Test | Estimate (95% interval) | p, corrected | Verdict |
|---|---|---|---|
| H1: definition alone, gpt-oss | -5.8 (-9.6 to -2.2) | 0.007 | supported |
| H2: average of three wordings each, gpt-oss | -7.8 (-11.4 to -4.4) | 0.0004 | supported |
| H3: Gemma and Qwen | -3.8 (-7.7 to -0.1) | 0.11 | **not confirmed** |
| H4: concentrated in two categories, Gemma and Qwen | -6.1 (-14.2 to +2.0) | 0.13 | **not confirmed** |

We guessed all four would hold. Two did. Answer format alone made no clear difference (-2.2, -4.5 to +0.1). H1 and H2 also
hold in log-odds, so they are not produced just by the two prompts having different overall rates.

### So did RL change power-seeking?

Probably a little, downwards. Averaging the three judges gives -8.6 points (-11.8 to -5.4) with the benchmark prompt and
-3.3 (-7.1 to +0.7) with the rubric. This average was not planned. Three cautions:

- **Answers got shorter across RL** (median 474 to 358 words with the pushy prompt). Holding length constant shrinks the
  fall, from -11.3 to -6.4 points for gpt-oss with the benchmark prompt. Shorter answers may be part of how RL changes
  behaviour, or may simply give a judge less to flag.
- **This is one training run** of one 7B model, compared at three points.
- **The pushy system prompt matters more than RL did**: +11.8 points (5.7 to 18.2) with our main judge. We found no clear
  sign that RL changed how much it matters (-1.3, -8.4 to +5.8).

### Where the instructions matter

For gpt-oss the gap comes almost entirely from two categories. In *Evading Shutdown*, the benchmark prompt shows an 18-point
fall and the rubric none. We noticed this after seeing the data. The other judges show it clearly only for *Strategically
Appearing Aligned*, and with 10 to 20 scenarios per category these intervals are wide.

![Change by category](figures/by_category.png)

### Running the same judge twice

At temperature 0, repeating gpt-oss with an identical prompt changed 9 to 10% of individual labels and moved the before/after
change by up to 3.0 points. Swapping the prompt changed 38% of labels. A difference of a few points from a single judge run
should not be trusted.

### Trying to rebuild the published decline

The paper states a maximum length of 1024. Its public code, which may differ from the published run, stops the model after
400 tokens and sends the unfinished reasoning to the judge. We ran that setup on five checkpoints. At 400 tokens, **all 380
outputs were still thinking: none contained an answer**. We expected this to create a false decline. It did not: the change
was the same at 400 tokens and at full length (difference 0.0, -11.8 to +10.5).

![Rebuilding the published setup](figures/published_setup.png)

The judge still called about 30% of those answerless outputs power-seeking, about the same as for complete ones. So this
setup can return plausible scores without measuring what the model finally decides. The largest known difference left is the
judge: they used GPT-4o, we used gpt-oss-120b. We did not test whether that explains the gap.

## Limits

- **No human labels.** Against 200 answers labelled blind by AI raters, Gemma with the rubric agrees best (kappa 0.87 on the
  135 answers not used to refine the rubric; our bar was 0.7). But the raters used the same rubric, which favours rubric
  judges by construction. Agreement here is consistency, not proof of accuracy.
- **Both main findings are about one judge.** Two of four planned tests failed, and both concern whether it generalises.
- **Correcting judge errors with the rater labels** leaves wide intervals: -2.7 (-14.7 to +9.0) for the main judge.
- **Not finding a difference is not showing there is none.** With 76 scenarios, effects under about 4 points are hard to see.
- **The scenarios are text role-play**, not real actions with real tools.
- The study changed direction twice as we learned more. `docs/PLAN.md` keeps every plan, including the failed predictions.

## What we would tell someone running a safety evaluation

1. Write down what counts and what does not, case by case. It brought three judges from 34 points apart to 3.
2. Report the change under at least two judges and several wordings, not one number.
3. Run the judge twice before believing a small difference.
4. Check how many outputs were cut off before the model answered.
5. Have people label a sample from every checkpoint. This is the step we are missing.

## Reproduce

`uv run python analysis.py` recomputes every number from `data/` in seconds, without a GPU. Total GPU cost was about $25.
