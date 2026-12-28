# When should the model decline a memory?

The [matched-size experiment](../dose/README.md) found a better average result from prepending the closest earlier text than from changing weights. But using the closest history on unfamiliar requests lost 88 correct answers. Test the following on later positions. We know the earlier results. No outcome from this round informed the rules below.

## Primary hypothesis

Does keeping both the most promising source and the plain model in play, and updating their probabilities as more true tokens arrive, reduce loss compared with choosing once after the first 32 visible tokens?

Use a two-sided 95% interval for the paired difference in mean negative log probability per target. Favor revisiting only if the lower endpoint of `revisit_over_preview` exceeds zero. Similarly favor choosing once if the upper endpoint is below zero. This is the only primary comparison. The two source-specific results, accuracy and all other comparisons are descriptive. A gain buys extra inference. There is no claim of equal cost or latency.

## Freeze the data first

Use the same pinned Python manual archive, WikiText-2 raw training archive, tokenizer, and Qwen2.5-0.5B-Instruct as in [the second window](../dose/design.md). Keep zero-based positions 1,024 through 1,535. Use the first eligible manual span as before. Omit articles with missing or recurring titles and reject article continuations that fail the earlier topical screen. Exclude complete candidates with any repeated window of 64 consecutive tokens in this set, within themselves, or in any screened document’s first 1,024 tokens. The tokenizer-only count is 111 manuals and 277 articles. Identities can recur across studies. Shorter repeats and pretraining overlap are possible.

Randomly order eligible manuals with NumPy seed 90311 and articles with 90312. Use the first 108 of each in 18 disjoint groups of six per domain. No group crosses domains. For each group, make four histories from the first 256 tokens of the first four documents. As before, all six contribute two separate 128-token requests. Shuffle those 12 requests using seed 90313 plus group index (zero based) plus 1,000 for articles. This gives 432 requests, of which 144 are unfamiliar, and 41,472 scored targets. Reset at each request. Every model route sees 32 visible tokens first. Score the next 96 conditional on actual earlier tokens. The source ID is only for reporting and an explicit reference that knows which source is correct.

## What the router can see

There are seven available predictions at any position. Three use the same short attention context. They are the unmodified model, the matched shared write and the matched nearest specialist from the [previous study](../dose/engine.py). The nearest specialist is selected once by mean activation similarity over the first 32 tokens. Both weight changes use the 0.003 step with identical Frobenius norm. The other four predictions use the unmodified model after prepending one 256-token history each.

Use tokens 2 through 32 to score the 31 already visible transitions under each route. We do a separate prefix pass. Choose the history with the lowest cumulative loss, breaking ties by enrollment order. This is the **best preview**. Keep its identity fixed throughout the request for all one-history comparisons. When we use just the **nearest** history we select it by the same activation rule as the specialist. That choice never uses losses from the other three histories.

* `preview` uses the best preview if it saved at least 0.40286773571748313 nats per visible transition over the base. Otherwise use the base. This is the old [frozen preview rule](../shelf/study.py).
* `revisit` uses that same best preview and the base as its two candidates. Give the base twice the starting mass of any one history. This corresponds to two unfamiliar documents versus one document for each enrolled source. Before predicting token 33, multiply each mass by the likelihood of tokens 2 through 32 under that candidate, normalize, and mix their next-token distributions. Repeat for each new observed token. Keep masses in log space. The first scored token affects only the second and later predictions. The actual 96th scored token affects no subsequent choice in the request.

This is a mixture of probabilities across full outputs. It differs from [combining effects before normalization](../dose/engine.py). The initial likelihoods help choose the candidate and its starting weight. For a selected pair these weights are a heuristic, with no claim of calibration. A small weight for a source still incurs its prediction cost. We count a hard decline only if the method actually excludes a history from its prediction.

## Controls and alternatives

* `leave`, `write`, `call` use the three short-context options above. `forced` always uses the nearest source text. `identity` has the answer to the routing problem, using the correct history when present and the unmodified base otherwise. It need not be optimal.
* `check` applies the same visible threshold as `preview` to just the nearest source, falling back to the base. `check_write` and `check_call` change only this fallback to the normalized write or call. `preview_write` and `preview_call` do the same for the best of four. `accept` always reads the best preview regardless of gain.
* `frozen` holds the initial two probabilities of `revisit` fixed. `pick` instead picks the more likely of that pair before each prediction (ties to base). `restart` starts the comparison at token 33 without prefix evidence, retaining the same choice of history. `nearby` uses `revisit` with the activation-nearest history. `revisit_write` and `revisit_call` replace the base in the pair with the corresponding matched update, including its own earlier likelihoods.
* `all` mixes all four histories with the base on every token with prior weights 1, 1, 1, 1 and 2 respectively. `all_write` and `all_call` use the corresponding matched update in place of the base. `all_routes` gives the base and two short-context updates equal portions of that initial mass of 2, and each of the four histories a mass of 1. All soft alternatives update from earlier observations unless specified otherwise.
* Check whether an inexpensive stop rule works. `commit` starts with `revisit`. If either candidate has at least 99% of the mass, use only that candidate from then on, including this position. Otherwise mix both. A decisive prefix can avoid all extra continuation predictions. Report the number of extra predictions required. In the evaluation harness we compute every counterfactual, so these counts are schedule costs rather than benchmark timings.

## Auditing

Record the four preview gains, routing choices, average history mass for selected mixtures, hard decisions, number of steps on two paths before committing, and aggregate loss, correct, repairs and spoils for each policy and request. Keep raw passages and token-level outputs local. Shuffle intact groups with replacement inside each domain for 10,000 paired bootstrap draws with Python Random seed 90314. Weight the domains equally for the pooled result. Take ranks 251 and 9,750 counting from one. See [the calculations](outcome.py) for the full list of planned contrasts. Validate causality on random inputs and compare the primary decision against an independent one-token replay. Continuous posterior updating is applicable when actual outcomes arrive. This test does not replace the observed tokens with the model’s own samples.
