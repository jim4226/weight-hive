# Should four streams get four separate weight updates?

**A shared update was slightly better at predicting probabilities. The specialist had no clear advantage in top answers.** Giving the unchanged model its earlier text back was worth 2,543 more correct predictions on the same 48,384 targets. The changes from rolling weight updates were much smaller.

[Design registered before scoring](https://github.com/jim4226/weight-hive/commit/ea39b534cef1a4956588606425d9b685b4b1a6a6) · [Check the results](reproduce.md) · [Data](../results/pulse/summary.json) · [Related work and derivation](research.md)

## What changed after each observation?

Four documents unfold side by side. Each model forecasts all four next tokens before observing any of them. When the actual words arrive, the shared model takes feedback from all four streams. Each specialist takes feedback from its own stream. Both differentiate their own predictions. Corrections affect the real final MLP projection of Qwen2.5-0.5B-Instruct. They have matched Frobenius norms, with the last 32 updates per stream kept in a rolling queue.

The 42 four-document groups used new token positions from 84 Python manuals and 84 WikiText-2 articles. The same sequence was scored twice. In the full condition the model could read all preceding segments of each passage. In the reset condition attention restarted every 128 tokens and the weight updates persisted. The same targets appear in both columns.

## Can a specialist beat sharing when it has the correct key?

| Method | Full, correct | Full, loss | Reset, correct | Reset, loss |
|---|---:|---:|---:|---:|
| No edit | 25,397 | 2.302157 | 22,854 | 2.666203 |
| Shared write | 25,393 | 2.301945 | 22,850 | 2.665483 |
| Correct specialist | 25,406 | 2.302319 | 22,826 | 2.665985 |
| Specialist using base gradients | 25,410 | 2.302333 | 22,829 | 2.665989 |
| Fixed warm-up specialist | 25,404 | 2.302334 | 22,868 | 2.664951 |
| Rotate by one | 25,394 | 2.302270 | 22,831 | 2.666171 |
| Rotate by two | 25,399 | 2.302159 | 22,845 | 2.665880 |
| Rotate by three | 25,397 | 2.302145 | 22,863 | 2.666072 |
| Token cache | 25,402 | 2.305598 | 22,842 | 2.663906 |
| Specialist with cache | 25,404 | 2.306021 | 22,831 | 2.664114 |
| Equal blend of three | 25,390 | 2.301921 | 22,833 | 2.665624 |
| Blend by observed evidence | 25,391 | 2.301901 | 22,845 | 2.665565 |
| Pick the evidence leader | 25,403 | 2.301911 | 22,847 | 2.665474 |
| Choose by prefix | 25,406 | 2.302185 | 22,834 | 2.665943 |

Loss is mean negative log probability per observed token in nats. Lower is better. The three rotated reads query the other specialists in cyclic order. For every read variant the true owner still receives the feedback. All 14 alternatives are [defined here](design.md#equal-size-updates).

**Primary contrast.** With earlier text available, sharing saved 0.000374 nats per token versus a correctly routed specialist, paired 95% interval [0.000115, 0.000654]. The correctly addressed specialist got 13 more top answers, +0.027 percentage points [−0.033, +0.089]. Both comparisons use 10,000 paired resamples of four-document groups. The interval for accuracy includes zero.

* A shared write repaired 117 incorrect answers and spoiled 121 previously correct ones. A specialist repaired 153 and spoiled 144. Neither reliably beat the unchanged network on accuracy.
* The prefix retriever picked the correct profile on 352 of 504 segments (69.84%). Its total number of hits matched perfect assignment in full context. It made different errors. With these observed endpoints, the hypothetical line for random wrong-key assignments has **no crossover between 0% and 100%** with the shared update. These small differences give no robust basis for a routing cutoff.
* Clearing earlier segments made the shared update worth 0.000720 nats relative to the unchanged model, while the no-edit token cache saved 0.002297. The cache cost 12 top answers. Refreshing each specialist after every reveal actually lost 42 top answers versus keeping its warm-up update unchanged. These are exploratory contrasts.
* The difference in specialist loss advantage between reset and full was −0.000128 [−0.000328, +0.000073]. The data do not show that clearing attention changed the ranking of the two weight-update strategies.

## Does the fast calculation match a real weight change?

We used the compact factors to avoid creating a separate giant matrix at each tick. In 168 spot checks we also inserted the dense matrix directly into Qwen, read only the visible prefix and recomputed the entire forward pass. All 168 top choices agreed. The largest absolute log probability difference across the vocabulary was 0.000311. The original parameter was restored after each check. The recorded three-way mixture losses also agreed with an [independent likelihood identity](research.md#a-second-way-to-check-the-adaptive-choice) within 0.000010 nats per group.

The study covers one checkpoint and one update geometry with feedback from real text. Some source documents had earlier passages in previous experiments. This is a stream prediction test. The separate [reader study](../handoff/README.md) asks what to do with a correction that applies to one person's next request.
