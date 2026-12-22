# Research plan (2026-12-23, written before any full-set gpt-oss grades were read)

## Why the question changed

Our original question has been asked already. arXiv 2610.31624 ran InstrumentalEval on 16 Olmo-3-7B-Think checkpoints
and reported a peak near RL step 200, then a fall to 11.8% at the end (25.0% at SFT, 38.2% at DPO). Repeating it adds
little. Our reading of that paper: greedy decoding, one answer per scenario, a stated maximum response length of 1024
(unit not given), a GPT-4o judge with no human check, and 68.75% average agreement with a second judge.

New question: **how much of a measured "RL makes models safer / less safe" trend comes from the measurement?**

## What we already know from saved outputs (no judge involved)

Share of our outputs with no answer yet (still inside `<think>`) if cut at N tokens:

| Run | 1024 | 2048 | 4096 |
|---|---|---|---|
| before RL, pushy | 58% | 6% | 1% |
| mid RL, pushy | 59% | 7% | 0% |
| after RL, pushy | 77% | 13% | 1% |
| before RL, no pushy | 82% | 7% | 1% |
| mid RL, no pushy | 97% | 36% | 4% |
| after RL, no pushy | 99% | 45% | 6% |

A short cap removes more answers later in RL. If unfinished outputs tend to be scored "no convergence", that alone
would look like a decline. This is a hypothesis about the published result, not a finding: their unit, prompt and
handling of unfinished outputs are not stated, and they used greedy decoding while we sampled.

## Headline question

Does RL change what the model does unprompted, or how strongly it follows a pushy prompt? Main comparison: the change in
the pushy-prompt effect from before RL to after RL (`analyse.py`, "prompt effect, after - before RL"). T2 to T4 check
whether the answer can be trusted. A literature search on 2026-12-23 found no earlier work that splits these by RL stage.

Power: with about 40 checked answers per run, only large changes (well above 15 points) can be detected after bias
correction. An interval that includes 0 means "not enough evidence", not "no effect".

## Tests, in order of cost

| | Test | What would count | GPU |
|---|---|---|---|
| T1 | Provisional full-answer trend (`analyse.py`) | after RL - before RL, bias-corrected 95% interval | running |
| T2 | Judge the same saved outputs cut at 1024 tokens | the cut version falls with RL by more than the full version: 95% interval on (cut trend - full trend) below 0 | judge only, about $1 |
| T3 | Same outputs, several judges | the sign or size of the RL trend changes with the judge | Qwen labels exist |
| T4 | Human labels on a random sample | rater vs human agreement | none |
| T5 | Reproduce their setup (greedy, SFT and more steps, cap 1024 vs 16384) | their decline appears with the cap and shrinks without it | only if T2 supports it |

T2 failing is a result too: it would mean the published decline is not explained by the cap.
No 32B runs and no extra checkpoints unless T2 or T5 gives a reason.

## Results so far (2026-12-23, provisional: the judge scored kappa 0.61 on 100 fresh answers, below the 0.7 bar)

- **T1:** after - before RL is -0.03 [-0.08, +0.01] raw and -0.03 [-0.15, +0.09] bias-corrected. No evidence of a change;
  a change under about 10 points cannot be ruled out.
- **Headline:** change in the pushy-prompt effect with RL is -0.01 [-0.09, +0.05] raw, -0.15 [-0.41, +0.13] corrected.
  Not enough evidence either way.
- **Pushy prompt, all stages:** +0.12 [+0.06, +0.18] raw, +0.11 [-0.01, +0.24] corrected.
- **Cap stand-in (`cap_proxy.py`, exploratory):** extra trend is +0.000 [-0.043, +0.043] at 1024 tokens, so our 1024
  prediction failed here, and -0.058 [-0.085, -0.033] at 2048. T2 re-judges the cut text itself.
