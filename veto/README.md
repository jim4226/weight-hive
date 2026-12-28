# When should the model decline a source?

**Screening four histories helped more than changing where the model applied a weight update.** Always prepending the nearest history cost 92 top predictions on 144 unfamiliar requests. A preview of all four candidates with the option to skip gained 11 instead. The +11 itself is uncertain. On all requests, the preview gained 257 over always using the nearest source.

[Download the interactive report](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/when-to-trust.html) · [Registered design](https://github.com/jim4226/weight-hive/blob/90f1a9fe1f2e26a160bf35ea3298441939e26c94/veto/design.md) · [What to reproduce](reproduce.md) · [Evidence calculation and references](research.md) · [Scores for every request](../results/veto/summary.json)

## Same model, different decisions

Qwen2.5-0.5B-Instruct saw four histories. Each supplied 256 tokens and 192 prediction errors to build a small weight change. The model could read a history, share a correction, call a specialist, or leave the weights alone. We kept the earlier [control on the size of a weight change](../dose/README.md). The two weight options match in Frobenius norm.

We used **41,472 new prediction positions** on 108 Python manuals and 108 WikiText-2 articles. The 36 disjoint groups each include four known sources and two unfamiliar ones. Each anonymous request shows 32 tokens. The model predicts the following 96, receiving each actual token after its prediction. The router has no document ID. A separate reference explicitly uses the IDs.

| What the policy does | Correct | Accuracy | Returning gain | Unfamiliar gain |
|---|---:|---:|---:|---:|
| Leave Qwen unchanged | 19,690 | 47.48% | 0 | 0 |
| Write a shared correction | 19,756 | 47.64% | +52 | +14 |
| Call a specialist by similarity | 19,776 | 47.69% | +73 | +13 |
| Read the nearest history | 20,766 | 50.07% | +1,168 | −92 |
| Check only that history first | 20,820 | 50.20% | +1,127 | +3 |
| Preview all four and choose once | 21,023 | 50.69% | +1,322 | +11 |
| Revisit the choice as tokens arrive | 21,061 | 50.78% | +1,348 | +23 |
| Read all four plus the base | 21,090 | 50.85% | +1,375 | +25 |
| Read all four plus the shared edit | 21,102 | 50.88% | +1,377 | +35 |

Returning and unfamiliar gains compare correct predictions against unchanged Qwen on their respective subsets of 27,648 and 13,824 tokens. Every percentage is over all 41,472 targets. The experiments used local public archives. The archive contains decisions and counts.

## Did changing course help?

**Yes on the primary measure.** For the 31 transitions already visible, the original preview picked the history that gave the observed text the highest probability. It declined even the best candidate unless its average gain crossed a fixed threshold. The alternative kept that best candidate and the base model in play, adjusting their probabilities each time it saw another token. Each request started over.

| Prespecified contrast | Mean loss saved per token | 95% paired interval |
|---|---:|---:|
| Revisit vs. choose once | **0.00676 nats** | **0.00227 to 0.01157** |

Revisiting won on loss in 22 of 36 groups. The model assigned higher probability to the observed tokens overall. The increase of 38 correct top predictions was +0.092 percentage points, with an interval of −0.024 to +0.212. That is insufficient evidence of an accuracy gain. The intervals use 10,000 stratified resamples of complete groups.

A useful check separates two effects. Even freezing the initial probability mixture got 21,049 answers right. Updating it as evidence arrived gained only 12 over that control, although the loss improvement of 0.00165 nats remained positive [0.00036, 0.00314]. Some of the improvement over picking once came from mixing in the first place.

## What did the extra computation buy?

* **One history or four.** The nearest history matched 248 of 288 returning requests. The best preview matched 274. The threshold accepted 257 correct matches, eight other histories on returning requests and 41 on unfamiliar ones. The four-way preview beat forced nearest retrieval by 0.620 accuracy points [0.354, 0.899]. That includes both choosing a better passage and rejecting weak ones. Rejecting weak ones alone gained 31 correct answers against always reading the best preview, with an interval spanning zero.
* **Keep a second path or stop early.** Following both paths until one had 99% of the mass would have required only 1,086 extra continuation predictions instead of 41,472. It committed immediately on 380 of 432 requests. It also lost 28 answers and 0.00397 nats per token [0.00237, 0.00571] to revisiting throughout. A high probability after a short prefix can still lock in the wrong source.
* **Keep every path.** Mixing four histories and the base gave 1,400 additional correct answers over the base [+3.38 points, 2.87 to 3.92]. It gained 67 over the original preview [+0.162, 0.024 to 0.304]. It also had five live continuations. It could beat the reference that knows the source because the reference is forced to use just one history or none.

These are counts of required predictions under each schedule. Our benchmark scores the alternatives together. The short routes can share the same transformer computation until the last projection. Each extra text context requires its own attention state. Storage, latency and energy are different quantities.

## Was a change to the weights still useful?

Without the text, writing gained 66 and calling gained 86 over unchanged Qwen. The call’s advantage over a same-size write was 20 correct answers [−0.036 to +0.135 points] and 0.00095 nats per token [−0.00041, +0.00246]. We again found no clear winner between these two.

The best **observed** accuracy among 24 alternatives was 21,102 correct with four contexts and a shared edit. It fixed 2,600 mistakes while spoiling 1,188 good predictions. The otherwise identical mixture with the original weights finished just 12 predictions behind. Those 12 correspond to +0.029 points [−0.017, +0.077]. A specialist in the same role gained eight. Including every route produced the lowest observed log loss, just 0.00020 nats better than the four contexts and plain model, with an interval crossing zero.

The experiment supports checking retrieved evidence before trusting it. The simpler four-context mixture explains 1,400 of the best configuration’s 1,412 extra correct predictions. The remaining difference is too small to justify keeping a weight update on this evidence alone.

## Could scoring an entire passage at once change the answer?

We reran all 432 requests one token at a time. The [streamed model](online.py) receives the 32 visible tokens first. It issues ten forecasts before receiving the next actual token and updating its attention caches. It uses dense weight changes for the two edit paths. A separate [comparison](stream.py) reproduces the original archived batch results before checking each token.

All **414,720** top predictions agreed across the two implementations. The four recorded decision fields agreed on every request. Small floating-point differences remained. The largest absolute difference in negative log probability on an observed token was **0.000235 nats**. This checks the implementation on the same 41,472 targets. It does not add independent examples to the study.

[Streamed measurements](../results/veto/stream.json) · [Recheck the comparisons](reproduce.md#no-dependencies)

## What the benchmark leaves open

The 24 policies share the same targets. Only the primary comparison was designated for inference. The other intervals are descriptive and unadjusted for multiple comparisons. Some documents recur between experiments, always at new positions here, and model pretraining overlap is unknown. These results are for one checkpoint and two public text sources. The adaptive rules need externally revealed tokens and compute more than one path. They provide no test of the quality of self-generated answers.

## All policies

The columns below use gains in correct predictions over the base on the same requests. The final column is mean negative log probability in nats per token, lower is better. See [decision rules](design.md) for each identifier.

| Method | Correct | Net | Returning | Unfamiliar | Loss |
|---|---:|---:|---:|---:|---:|
| `leave` | 19,690 | 0 | 0 | 0 | 2.65613 |
| `write` | 19,756 | +66 | +52 | +14 | 2.65335 |
| `call` | 19,776 | +86 | +73 | +13 | 2.65241 |
| `forced` | 20,766 | +1,076 | +1,168 | −92 | 2.46949 |
| `accept` | 20,992 | +1,302 | +1,344 | −42 | 2.42885 |
| `preview` | 21,023 | +1,333 | +1,322 | +11 | 2.42641 |
| `preview_write` | 21,043 | +1,353 | +1,331 | +22 | 2.42615 |
| `preview_call` | 21,044 | +1,354 | +1,328 | +26 | 2.42633 |
| `check` | 20,820 | +1,130 | +1,127 | +3 | 2.46025 |
| `check_write` | 20,832 | +1,142 | +1,130 | +12 | 2.45996 |
| `check_call` | 20,822 | +1,132 | +1,120 | +12 | 2.46037 |
| `identity` | 21,070 | +1,380 | +1,380 | 0 | 2.41546 |
| `frozen` | 21,049 | +1,359 | +1,347 | +12 | 2.42131 |
| `pick` | 21,032 | +1,342 | +1,346 | −4 | 2.42323 |
| `restart` | 21,034 | +1,344 | +1,310 | +34 | 2.41932 |
| `revisit` | 21,061 | +1,371 | +1,348 | +23 | 2.41966 |
| `nearby` | 20,877 | +1,187 | +1,185 | +2 | 2.45034 |
| `revisit_write` | 21,076 | +1,386 | +1,352 | +34 | 2.41935 |
| `revisit_call` | 21,066 | +1,376 | +1,351 | +25 | 2.41961 |
| `all` | 21,090 | +1,400 | +1,375 | +25 | 2.40959 |
| `all_write` | 21,102 | +1,412 | +1,377 | +35 | 2.40941 |
| `all_call` | 21,098 | +1,408 | +1,377 | +31 | 2.40955 |
| `all_routes` | 21,093 | +1,403 | +1,374 | +29 | 2.40940 |
| `commit` | 21,033 | +1,343 | +1,345 | −2 | 2.42363 |
