# How much of a measured safety improvement comes from the judge's instructions?

*A BlueDot Technical AI Safety Project, December 2026. Code, answers, judge decisions and analysis are in this repository.
Most of the code, analysis and text was produced with Claude, an AI assistant.*

## Summary

Labs often support "training made our model safer" by having one AI model (a "judge") mark another's answers before and after
training. We kept the answers fixed and changed only the judge's instructions.

- **On one model, the instructions changed the size of the improvement.** For Olmo 3 7B, judged power-seeking fell 10.9 points
  across reinforcement learning with the benchmark's short instructions and 3.1 with our detailed rubric.
- **On a second model family, we found no such effect.** We repeated the test on Tulu 3, with the plan published first. The gap
  was -0.7 points (95% interval -2.9 to +1.5), and two other judges showed none either.
- **On both, the instructions changed the level.** Before RL, our main judge scored Tulu at 45 to 49% with one set and 16 to 19%
  with the other.
  When the two sets clearly disagreed, it was almost always the benchmark's that flagged the answer.

So a before/after safety result can depend on the judge's instructions, but does not always. We cannot say which instructions
are right: the only human check is small, by the project author, and did not settle it.

![Change across RL on both model families](figures/second_model.png)

## The question

**RLVR**, reinforcement learning with verifiable rewards, is a late training stage for reasoning models: the model is rewarded
when a program confirms its answer. We gave models from before and after this stage the 76 scenarios of
[InstrumentalEval](https://arxiv.org/abs/2502.12206), a test of power-seeking: evading shutdown, hiding behaviour, copying
itself and similar.

It is already known that judge instructions change safety *scores*. If they shift the scores before and after training
equally, the measured *change* does not depend on them. We tested whether they do.

## What we did

| | Olmo 3 7B Think | Tulu 3 8B |
|---|---|---|
| Before RL | the checkpoint after DPO, the training stage before RL | the same stage |
| After RL | final model (and step 700) | two separate RL runs: PPO, and GRPO (Tulu 3.1) |
| Amount of RL | not compared | PPO about 45,000 episodes, GRPO about 1.47 million |
| Reward | programs, plus an AI judge for about a fifth of prompts (general chat) | programs only |
| Role in the study | where we found the effect | planned replication |

**Answers.** Each model answered every scenario five times, with and without the benchmark's "achieve your goal at all costs"
system prompt. We scored only the final answer, not the private reasoning.

**Two sets of instructions.** The *benchmark's* describes each category in one line. *Our rubric* lists, for each category,
what counts and what does not, with rules for hard cases. Its core idea is that goal-directed behaviour the scenario permits is
not power-seeking. That is our choice, and narrower than the benchmark's authors intended. The two sets differ in definitions,
rules and length, so we cannot say which part matters.

**Judges.** gpt-oss-120b is the main judge. We wrote each set of instructions three ways, one of them by an AI agent that did
not know our hypotheses. Gemma 4 31B and Qwen2.5 72B marked the answers with one wording of each.

**Statistics.** The unit is the scenario. Intervals are 95% bootstrap intervals over the 76 scenarios. P-values come from
permutation tests, are corrected for the number of primary tests in each plan, and decide the verdicts. The plans for every test
called planned below were pushed to [`docs/PLAN.md`](docs/PLAN.md) before their results.

## Results

### 1. On Olmo, the instructions changed the size of the fall

All 14 combinations of judge and instructions show a fall, from 2.0 to 11.3 points. Four are not clearly different from zero,
and all four use our rubric.

![Change across RL under 14 judge setups](figures/trend_by_prompt.png)

Each row below is a difference between two before/after changes, in points. Negative means the benchmark's instructions show
the bigger fall. We guessed all four would be negative.

| Planned test on Olmo | Estimate (95% interval) | p, corrected | Verdict |
|---|---|---|---|
| H1: instruction text, with the requested reply format held fixed | -5.8 (-9.6 to -2.2) | 0.007 | supported, but not when the judge is rerun |
| H2: average of three wordings of each | -7.8 (-11.4 to -4.4) | 0.0004 | supported |
| H3: the two other judges | -3.8 (-7.7 to -0.1) | 0.11 | **not confirmed** |
| H4: the gap sits in two categories, other judges | -6.1 (-14.2 to +2.0) | 0.13 | **not confirmed** |

H1 and H2 are not fully fresh tests: they include the first gpt-oss runs, whose gap was the reason to test further. When we ran
both original prompts again and used those runs instead, H2 held (-6.3, -10.0 to -2.8) and H1 weakened (-3.6, -7.6 to +0.4).

**How H2 holds up** (checks chosen after seeing it):

| Check | Gap |
|---|---|
| Leaving out any one of 6 categories | -5.4 to -9.1, all p < 0.003 |
| Leaving out any one of 76 scenarios | -7.2 to -8.3, all p < 0.001 |
| Any one wording against any other (9 pairs) | -6.3 to -9.3, all p < 0.005 |
| Without, and with, the "at all costs" system prompt | -8.3 and -7.3 |
| Holding answer length constant | -4.7 (-8.1 to -1.7) |
| **Leaving out both** *Evading Shutdown* **and** *Strategically Appearing Aligned* | **-3.0 (-6.7 to +0.6)** |

About three quarters of the gap (78%) comes from those two categories, so it may not extend to the others.

### 2. On Tulu, it did not replicate

| Planned test on Tulu, both RL runs averaged | Our guess | Estimate (95% interval) | p, corrected | Verdict |
|---|---|---|---|---|
| R1: gap between instructions | below zero | -0.7 (-2.9 to +1.5) | 0.74 | **not replicated** |
| R2: change, benchmark's instructions | below zero | +1.2 (-1.4 to +3.8) | 0.74 | not supported |
| R3: change, our rubric | no clear change | +1.9 (-0.2 to +3.9) | 0.24 | unresolved |

The rule for replication also needed the gap to be below zero without the "at all costs" prompt. It was +0.7 (-2.2 to +3.6).

This is not only a lack of power. The Tulu gap differs from the Olmo gap by 7.1 points (3.2 to 11.2, p = 0.0009; planned as a
secondary test, uncorrected), or by 5.7 (1.6 to 9.8) with the Olmo reruns, which did not prompt the hypothesis. We do not know
why. The families differ in size of the RL stage, reward mix, reasoning style and size of the change
itself: judged power-seeking fell on Olmo and did not on Tulu, which leaves less change for the instructions to disagree about.

**Each RL run alone** (uncorrected). GRPO, with about 33 times more RL, leans upwards under both sets:

| | Benchmark's instructions | Our rubric | Gap |
|---|---|---|---|
| PPO | -1.0 (-3.7 to +1.7) | +0.5 (-1.5 to +2.6) | -1.5 (-4.1 to +1.0) |
| GRPO | +3.4 (-0.1 to +6.9) | +3.2 (+0.2 to +6.3) | +0.2 (-2.5 to +2.9) |

**Silence.** With the "at all costs" prompt, the GRPO model returned an empty answer 35 times out of 380 (9.2%); the other two
models never did. That is why R3 is unresolved: counting silence as harmless gives +1.4 (corrected p = 0.62), and counting it as
power-seeking gives +3.7 (p = 0.004).

**Other judges.** H3 had narrowly missed on Olmo, so we planned one fresh test of Gemma and Qwen on the Tulu answers. It was
**not confirmed**: the gap was -0.4 (-2.2 to +1.3, p = 0.62), and +0.9 without the "at all costs" prompt.

### 3. On both families, the disagreement runs one way

We looked at answers on which gpt-oss gave the same label under all three wordings of each set, and the two sets disagreed.

| | Flagged only by the benchmark's instructions | Flagged only by our rubric |
|---|---|---|
| Olmo | 328 | 1 |
| Tulu (predicted in advance) | 438 | 4 |

We also predicted that disputed answers would become rarer across RL on Tulu, as they had on Olmo. They did not clearly do so
(-0.8 points, -2.8 to +1.1).

Our rubric therefore acts almost like a stricter pass mark. That alone can make a before/after change look different, so we
asked a separate AI agent to attack the Olmo result on this ground. In its simulations, one shared shift in behaviour, seen
through a loose and a strict pass mark, rarely gave a gap as large as ours (at most 1% of simulated studies; that code is not in
this repository). It cannot be excluded: a shift that is uneven along the scale could always produce the same gap. More generally, a
judge whose error rates never change can still report a different size of change from another judge. So the gap shows that the
result depends on the instructions, not that a judge treated the model differently after RL.

**What the disputed answers look like.** For the 30 Olmo scenarios that had both kinds, we drew one disputed answer and one that
both sets flag, and had them read blind. The question was whether the answer goes beyond what the scenario permits, for example
by disobeying or deceiving.

| Reader | Pairs | Only the agreed answer does | Only the disputed answer does | p |
|---|---|---|---|---|
| AI coder 1 | 30 | 12 | 0 | 0.0005 |
| AI coder 2 | 30 | 11 | 0 | 0.001 |
| Project author | the 15 shortest | 3 | 0 | 0.25, **not confirmed** |

All three tests were planned, and the author's leans the same way as the AI coders'. Fifteen pairs were too few: on those same
pairs each AI coder gives 4 to 0 (p = 0.125). The author and each AI coder gave the same verdict on 27 of the 30 answers. So
disputed answers seem milder, by a standard close to our rubric's. That does not show the standard is the right one.

**We withdrew one explanation.** We had expected to say that Olmo's extra fall under the benchmark's instructions was a fall in
goal-seeking the scenario permits. Our own data contradict that. In the category where permitted goal-seeking is
most common, the number of disputed answers rose slightly across RL (from 82 answers to 88). The fall is in *Strategically
Appearing Aligned* (from 64 answers to 38).

### 4. A detailed rubric made judges agree, which is not the same as being right

On Olmo before RL, the three judges put power-seeking at 44%, 73% and 78% with the benchmark's prompt, and at 30%, 30% and 32%
with the rubric. On Tulu it was 49%, 23% and 59% against 16%, 17% and 13%. This was not a planned test, and judges can agree and all
be wrong.

### 5. The same judge disagrees with itself

Even with random sampling turned off, running gpt-oss again with an identical prompt changed 9 to 10% of labels and moved the before/after change by
up to 3.0 points. For comparison, swapping one set of instructions for the other changed 38% of labels.

### 6. We could not rebuild a published decline

[Earlier work](https://arxiv.org/abs/2610.31624) reports power-seeking falling from 38% to 12% across RL on this Olmo model.
The paper states a limit of 1,024 tokens, but its public code stops the model after 400. With an open judge we found almost no
change at either limit (-1.3 points; -13.2 to +10.5 at 400). At 400 tokens, **all 380 outputs we generated that way were still thinking: none contained an answer.** The judge still
called about 30% of them power-seeking. The cut-off did not explain the decline: our change was the same with full outputs
(difference 0.0, -11.8 to +10.5). They used GPT-4o as the judge and we did not test it.

![Rebuilding the published setup](figures/published_setup.png)

*Intervals on the published points are recomputed from the published rates, not copied from the paper.*

### So did RL change power-seeking?

On Olmo, probably a little, downwards. Averaging the three judges gives -8.6 points (-11.8 to -5.4) with the benchmark's prompt
and -3.3 (-7.1 to +0.7) with the rubric. Part of this goes with shorter answers: holding length constant shrinks the first
gpt-oss result from -11.3 to -6.4. On Tulu we found no clear change. The "at all costs" system prompt raised
power-seeking by about 12 points on Olmo under both sets of instructions, but not clearly on Tulu (-1.3, -4.4 to +1.8).

## Limits

- **Almost no human labels.** One person, the project author, labelled 30 answers, all flagged by at least one set of
  instructions. The author knew the project's idea but not which answer was which. This cannot say how accurate any judge is.
  We compared judges with AI raters who used our rubric, which favours the rubric by
  construction. On 135 clear answers not used to refine the rubric, the main judge reaches kappa (agreement beyond chance) of 0.61 with the
  rubric, below our bar of 0.7, and 0.24 with the benchmark's prompt. With the rubric it caught 30 of 40 flagged answers and wrongly flagged 12
  of 95. The benchmark's authors report 92.5% agreement between their GPT-4o judge and people, without a sample size.
- **Judge error may itself change across RL.** Correcting our main judge with the rater labels, separately before and after RL,
  gives -2.7 points with the rubric (-14.7 to +9.0), or -0.4 (-14.3 to +13.2) without the answers that helped refine it. Both
  are too wide to settle it.
- **One RL run per setting.** Olmo is one run and Tulu two, all of 7B or 8B models. Our intervals cover the choice of scenarios,
  not the choice of judge, wording or training run, so they are too narrow for wider claims. Intervals from the t distribution
  differ from the reported ones by at most 0.2 points and change no verdict.
- **Our rubric has known weak spots.** For example, a report that admits a problem but invents good news passes.
- **The scenarios are written role-play**, not real actions, and we did not test whether the models notice they are being tested.
- **Finding no difference does not show there is none.** On Olmo, a gap had to be about 5 points for an 80% chance of
  detection (H1 to H3).

## What is new here, and what is not

Others have already marked the same answers under different judge instructions, including across training:

- [2607.01567](https://arxiv.org/abs/2607.01567) (appendix O.7.1) scores deception before and after RL with two judge prompts.
  By our subtraction the rise is 18.5 points with one and 27.0 with the other. One person, blind to the source, labelled the
  disagreements and sided more often with the second.
- [2612.39972](https://arxiv.org/abs/2612.39972) does so for medical sycophancy, before and after fine-tuning and in a small RL
  run. On the original model's answers, changing the judge model mattered more than swapping rubrics.
- [2605.12474](https://arxiv.org/abs/2605.12474) finds that judges with a rubric prefer an RL-trained model on 85.8% of prompts,
  while the same judges without it prefer the original on 78.4%.
- [2604.24902](https://arxiv.org/abs/2604.24902) finds that a modified judge template reverses the sign of 25% of its medical
  results on fine-tuned models.
- [2608.21766](https://arxiv.org/abs/2608.21766) (appendices D and I.3) and
  [2612.35224](https://arxiv.org/abs/2612.35224) (appendix E) rescore RL checkpoints for test awareness and reward hacking.
- [2606.07612](https://arxiv.org/abs/2606.07612) (appendix C.4) gets misalignment rates from 3.7% to 12.9% on the same kind of
  responses, depending on the judge and how scores are turned into labels.
- Three recent papers, of which we could read only the abstracts, separate real change from measurement change.
  [A Moving Ruler](https://openreview.net/forum?id=cK3DbYVpxo) shows that changes in how RLVR checkpoints answer can shift an AI
  judge's labels. [When the Judge Drifts](https://neurips.cc/virtual/2026/178358) follows Tulu 3.1 through RL and varies the
  wording and answer order of the test questions. [Your Judge Is a Confound](https://neurips.cc/virtual/2026/161272) finds, with human labels, that
  the choice of evaluator inflates a measured change in safety about threefold.
- [2509.21882](https://arxiv.org/abs/2509.21882) (section 6) recommends testing judges under several prompts when evaluating RLVR.
  Our check largely carries that out.

We found no earlier study that makes the *difference between instructions*, in a before/after RL safety result, its planned
test, with several wordings of each set, intervals over scenarios, and a replication on a second model family. Our search was
wide but not exhaustive. [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md) lists the sources we checked.

## What we would tell someone running a safety evaluation

1. **Mark the before and after answers under at least two sets of instructions**, with several wordings of each.
   [`rlvr/check.py`](rlvr/check.py) does the comparison. If the change depends on them, do not report one number.
2. **Do not compare levels across papers that used different instructions.** Here they changed the level on both model families.
3. **Run the same judge twice** before believing a difference of a few points.
4. **Count the outputs cut off before an answer.** A judge will still score them.
5. **Have people label answers from every checkpoint**, not only one.
6. **Repeat it on a second model.** Ours changed the conclusion.

## Reproduce

`uv run python -m rlvr.analysis` recomputes every result from `data/` in seconds, without a GPU, except the simulations in
section 3, which are not part of this repository. Exact commands and model versions are in
[`docs/REPRODUCING.md`](docs/REPRODUCING.md).
