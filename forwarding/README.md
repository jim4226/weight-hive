# When can the model skip a specialist?

**994 calls produced the same 2,448 answers as 2,448 calls.** Both got 1,706 right. The savings were real, while the accuracy advantage over one ordinary pooled classifier amounted to a single answer. Preparing a single combined classifier for each language was faster than either two-stage strategy.

[Download the offline replay](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/when-to-call.html) · [First study](../scope/README.md) · [Rule fixed in advance](https://github.com/jim4226/weight-hive/commit/fcb0b0004dfd7224372c269eb9cf334fb4f5ec06) · [Raw counts](../results/forwarding/summary.json) · [Timing](runtime.md) · [Speech transfer](speech.md)

## The change

On the [first 7,004 requests](../results/scope/native.csv) the specialist changed 399 winners when it had a quarter of the vote. We measured how far in front the shared model's best answer was each time it lost. The **largest overturned lead** was 1.8468125 score units. On new requests the classifier could therefore use a simple rule before computing any local scores.

```python
if winner_score - runner_up_score <= largest_overturned_lead:
    scores = 0.75 * shared_scores + 0.25 * specialist_scores
else:
    scores = shared_scores
```

This procedure needs predictions from the two systems on a calibration set. It does not need the correct labels to find reversals. The original rule used a smaller vote and a much tighter cutoff. The earlier result inspired this comparison, so we tested it on new families.

## A result depends on the goal

All methods below use the same underlying Qwen features. The reserve contains 612 source requests in four languages. The same 9,000 training examples were available when fitting each fully trained classifier. No fitting or calibration used the reserve.

| Approach | Calls to a second classifier | Correct | Accuracy | Different answers from full blend |
|---|---:|---:|---:|---:|
| Ordinary pooled classifier | 0 | 1,705 | 69.65% | 159 |
| Shared classifier + local rules | 0 | 1,690 | 69.04% | 141 |
| Original 12.5% rule | 272 | 1,703 | 69.57% | 75 |
| Original cutoff with 25% vote | 272 | 1,707 | 69.73% | 36 |
| Matched random mask | 994 | 1,702 | 69.53% | 77 |
| Largest overturned lead | 994 | 1,706 | 69.69% | 0 |
| Always use 25% vote | 2,448 | 1,706 | 69.69% | 0 |
| Precombined head | 0 extra | 1,706 | 69.69% | 0 |

The call budget counts evaluating a second linear head. The local rules require a separate lookup for seven examples under the new policy. The ordinary pooled model has no such table. A precombined head still needs the locale and access to the stored weights for that locale.

**Preserve the full blend.** The new rule cut calls by 59.4% and met the [registered economy goal](reserve.md). There were zero differences from the full blend, including wrong answers. With zero differences in all 612 families, every paired bootstrap replicate is zero by construction. This does not guarantee perfect agreement on future inputs.

**Get more answers right.** The new rule corrected 50 errors but lost 34 previously correct answers against the shared model with its rule table. That is +0.65 percentage points, paired 95% interval −0.04 to +1.35. The one-point target with a positive lower endpoint was missed. Versus the ordinary pooled classifier it gained 44 answers and lost 43. The gain of 0.04 points had an interval of −0.69 to +0.82.

**Spend the fewest calls.** Changing only the specialist's vote reached 1,707 correct in 272 calls. It disagreed with the full blend 36 times, repairing 13 and breaking 12 correct outcomes. That narrow edge does not establish a superior policy. If preserving the full model matters less than simple implementation, the ordinary pooled classifier is a credible default.

## What to keep in memory

At a known locale, a constant blend of linear classifiers is another linear classifier. Compute `0.75 W_shared + 0.25 W_local` and combine their biases in the same proportions. Across all 2,448 queries, the largest absolute score discrepancy was 2.14 × 10⁻¹⁴ or less. The resulting predictions agreed exactly. Storing one prepared head per language makes sense when the experts and their proportions change infrequently. An input-dependent combination, a remote tool or a nonlinear specialist may require an actual call.

The median classification time on the same CPU was 59.9 µs for shared alone, 81.3 µs for the precombined language head, 98.8 µs for selective calls and 107.0 µs for always evaluating two heads. The selective rule took 7.7% less time than always calling. This is one machine, one implementation and **only the work after the language model**. See the [timing notes](runtime.md) for definition of a call and mixed batches.

## Is this a fresh test?

We removed all families used in the prior study, the English project's older training draws, and cross-language or cross-dataset exact duplicates. The reserve has 54 represented intents out of 60. Some intents were disproportionately excluded. It is a fresh sample within a public corpus, not a claim of independence from pretraining. Its accuracy level cannot be compared directly with the first test's 71.10%.

## Reproduce

Without downloads or third-party packages, verify the archived decisions with `python -I -S -O tools/audit_forwarding.py`. The audit recomputes calibration, compares family IDs and checks prediction identities and counts. It cannot recover numerical logits or actual runtime from class IDs.

To rerun from new model caches, complete the [four-language setup](../scope/README.md#reproduce) first. Point `--prior` at your own original lock and score files together, with the lock named `selection.json`. The commands below use a fresh output path. On CPU omit the CUDA and pause options.

```bash
python -c "from shutil import copyfile; copyfile('cache/scope/lock.json','runs/scope/selection.json')"
python -m forwarding.reserve freeze --prior runs/scope
python -m forwarding.reserve score --prior runs/scope --device cuda --pause 0.72
```

A changed hardware stack can change the logits, selected model or gate. Use your own lock for fresh computation. The public one describes the archived run only.
