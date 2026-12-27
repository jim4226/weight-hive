# How much unreliable feedback can a small classifier use?

This is a sensitivity analysis of the existing [CLINC study](../docs/coverage-protocol.md)
and the separate [MASSIVE replication](../replication/protocol.md). It reuses
their data, menus and pretrained features. Freeze this specification before
scoring any noisy or partial-feedback condition. Keep the two corpora separate.

## What the classifier observes

Replay all five CLINC menus and, when cached, all three MASSIVE menus.
Use the parent study's exact active training order for seeds 11, 23, 37,
53 and 71. Each fresh policy makes 384 decisions in 12 blocks of 32.
Retain the frozen prototypes, 16 active and four protected labels, the
original guard and the same sum-and-count head update. Every policy must
keep an initial protected prediction, including mistakes. Score only
after the last update. No test input, label or statistic enters adaptation.

Compare the frozen classifier, trusting every active guess, and the same
classifier updating on positive observed feedback. Each policy answers
its own block before receiving feedback. Use every combination of
**coverage 1/8, 1/2, 1** and **symmetric bit error 0, 0.10, 0.25, 0.50**.
These are probabilities. No retry or corrected class ID is supplied.

For mask seeds **101, 203, 307, 409, 503, 607, 701, 809** generate
`default_rng([mask_seed, corpus, menu, support_seed]).random((384, 2))`
with corpus 1 for CLINC and 2 for MASSIVE and one-based menu numbers.
Reuse these uniforms for all grid cells. Reveal the correctness bit when
column 0 is below coverage and invert it when column 1 is below the error
rate. Apply the mask to the policy's own correctness. Skip unavailable or
negative bits. Write only approved active predictions. The same issue
positions receive the same random numbers even when answers diverge.

An error rate of 0.10 means both a 10% chance to approve a wrong observed
guess and a 10% chance to reject a correct one. Report realized coverage,
mean writes per stream, wrong writes divided by observed wrong active
guesses and wrong writes divided by all writes. At 0.50 the approval bit
contains no correctness information. A gain there can arise from retaining
fewer guesses. Trust always keeps all active guesses.

## Readout and limits

Check every frozen, trust and complete reliable feedback prediction against
the corresponding parent study at 384, including controls. Stop on mismatch.
The two deterministic baselines and complete reliable condition may be
computed once per draw. No cell may change the menu or training stream.

Average accuracy over mask seeds and support draws. Report active macro
accuracy giving every represented menu-label pair equal weight, active micro
accuracy giving every active request equal weight, and micro accuracy on
protected labels. Include overall and per-menu results. For each cell give
the range of overall macro scores across mask seeds after averaging support
draws. This is variation from the feedback simulation only.

Flag a **lead** when both active macro and micro exceed both baselines.
Separately flag a **two-point gain** when macro beats each baseline by at
least two percentage points and strictly improves against each in at least
four of five CLINC menus or all three MASSIVE menus. Require control accuracy
within two points of frozen or better. Use unrounded scores and a numerical
tolerance of 1e−12 on the unit scale. The second flag covers only these two
baselines. It does not repeat the earlier retrieval comparisons.

Report all cells. Do not interpolate a break-even threshold, optimize the
feedback policy on the test data or treat masks and repeated predictions
as independent test sets. The benchmark provides the 20-label menu, active
training requests and simulated feedback independent of request difficulty.
Real feedback may be selective, biased or correlated across requests.
