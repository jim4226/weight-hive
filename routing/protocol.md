# When should a caller trust the specialist?

This follow-up was designed after the [binary test](../direct/protocol.md) and its [post-score diagnostic](../results/direct/diagnostic.json). In those tests unedited Qwen always chose A, yet its scores usually ranked B questions above A questions. This follow-up asks whether correcting the threshold helps, then whether an automatically selected specialist beats the answer already available to its caller.

## Frozen inputs

Use the original 38 pairs, same label order, eight balanced keys, 24 practice cases and pinned Qwen. Keep the original raw writer as a comparator. Use only the previously unused Banking77 training cases in [the locked manifest](holdout.json), 16 per class, 1,216 in total. Remove exact normalized matches to any original support or official test question, then deduplicate globally in sorted label and file order. Sample and shuffle with NumPy default_rng(146129). The split is balanced and comes from this study's training distribution. The official test split stays closed. Pair labels and support examples are familiar. No claims about generalizing to new domains.

## Repair one bias

For a pair let the threshold be the mean frozen B minus A margin on its eight keys. Subtract that constant **after** the final RMS normalization for every calibration-aware score. Never refresh it. Keep the same physical edit, trit decoder, generator seeds, prompts, budget, tie order and gate set. Reuse compatible first proposals. Two approaches differ only in what the proposing Qwen sees.

* **Centered writer** sees the calibrated margins and uses them for gate selection and class decisions.
* **Blind writer** sees the original margins and uses calibrated margins for gate selection and decisions. Include the accepted first change in both the second prompt and the actual model proposing round two. Recompute the second round if the gate changes the first winner.

Also score unedited raw, old raw writer, centered with no edit, centered deterministic signed correction, mean of 100 independent centered random searches with identical proposal budgets, and cosine nearest key using the original uncentered final MLP inputs. Preserve all arms. Freeze every tool before model calls on fresh requests.

## Decide which tool to call

Use a single pass with the original Qwen chat format and only this user message. Replace the braced placeholder with the actual request.

```text
Read the message. What does the customer want?
Message: {message}
Intent:
```

Take the last-token pre-final-normalization residual and normalize by the model's RMSNorm including gain. Subtract the global mean derived from the 1,216 support cases, then L2-normalize. Average the 16 support vectors for each class and renormalize. Highest cosine over all 76 centroids gives the caller's own prediction and uniquely selects **one** of the 38 tools. Break ties in pair order, then A before B. The caller has all 16 labels per class and uses no query statistics. Freeze the same route across arms. As a descriptive comparison report the closest single support example in that space, with no edits.

Perform a second forward pass with only the selected pair's names. The specialist must choose within that pair. A wrong route always counts as a wrong final answer. No answers or corrections from the fresh requests reach either the caller or the edits. Compute the two-choice score with the correct pair supplied only as a separate diagnostic. That extra call is outside the two-pass deployment path. Reuse its input features if the chosen pair is the correct one. Test a live, physically merged centered edit and exact restoration on at least one fresh case per known pair. Use only predeclared labels and never execute model output.

## Decisions

The **deployment outcome** is 76-way accuracy on the 1,216 questions. A useful call must beat returning the original caller's class **and** delegating to the centered but unedited model. The **numerical-edit outcome** uses the correct pair supplied. Require the centered writer to beat the centered model without edits and mean calibrated random search. The **prompt diagnostic** compares the centered writer with the blind writer. Apply the same strict rule to each required contrast. Average over true pairs, require at least two percentage points, a strict win in at least 20 of 38 pairs and a positive lower endpoint from 10,000 paired bootstrap samples over the 38 true pairs using seed 61227.

Report both failures and wins, router success, within-route accuracy, corrections and regressions versus the caller. Check separately whether centered alone improves on unedited raw. Conditional and unconditional performance must remain separate. Estimates rely on one checkpoint, one pairing and one set of supports. The repeated bootstrap describes variability across these pairs only.
