# Do reader matrices help a fully retrained classifier?

This follow-up **reuses the opened GoEmotions test set**. The [original
study](protocol.md) found only two more correct judgments with its enabled
specialists than with a full refit and a table of reader offsets. Those two
systems had different shared classifiers and personal histories. Here the
classifier and history stay fixed within each comparison. The following
rules were written after seeing the original results and before fitting
these new alternatives. The comparisons are exploratory.

## Training and selection

Keep the archived [full refit](methods.md) on the 35,073 fit and feedback
comments. Keep its feature transform and chosen penalty. Give all new
personal components the same 112,449 historical judgments. Generate their
training logits by cross-fitting the refit head. Concatenate fit and feedback
in the original sorted order and assign whole comments cyclically to three
folds. Predict each fold using a head trained on the other two, multiplying
the penalty by the fraction of comments retained. The shared feature
transform and original validation choice remain fixed. Use the full head for
validation and evaluation.

Fit 28 offsets per reader. Given the resulting logits `a`, compare two
additional 28 × 28 tables per reader, learned separately by penalized
multinomial regression with `a` as the starting scores.

* **Soft matrix** adds `softmax(a) @ M`.
* **Hard lookup** adds `H[argmax(a)]`. This competing table uses the same
  number of parameters and needs only a winning class and a row lookup.

Use the [original grids](model.py) for offsets, personal matrices and the
common matrix. Tune the hard lookup on the personal matrix grid. Select each
penalty by lowest mean log loss on the same 16,396 validation judgments,
breaking exact ties toward larger penalties. Choose the offset penalty once
before fitting either matrix. For each method separately, enable a reader's
matrix if validation loss falls and accuracy loses at most 0.5 percentage
points against offsets alone. Report both enabled and always-on variants.

Keep the original common matrix, common matrix with soft permissions,
constant mean correction with soft permissions and cyclically wrong reader
controls, retrained where applicable. As a sensitivity check, add a soft
matrix directly to the **original** refit table using that table's in-sample
training logits and the same selection and enable rules. Reproduce the old
refit, original refit table and original enabled model for reference.

## Evaluation

Freeze all settings and private parameters before scoring the 32,710
judgments on 10,199 previously used test comments. The primary contrast is
enabled soft matrix versus its own cross-fitted offsets. Retain the original
target of at least 0.25 percentage points and a positive 95% lower endpoint.
To claim a gain over hard lookup, also require a positive lower endpoint
against the independently enabled hard table. Report repairs, regressions,
accuracy, mean log loss in nats, multiclass Brier score (sum across labels)
and top-label calibration error (ten equal-width confidence bins, weighted
absolute gaps). Use all logits, including those whose winning label could
be certified without a call.

One additional diagnostic isolates decisions between readers on the same
comment. For every unordered pair who chose different labels, supply the
two choices without their owners. Assign the labels to maximize the sum of
the two predicted log probabilities. Common class scores cancel. Give half
credit to ties within 1e-10 log units. Compare enabled soft matrices with
offsets and enabled hard lookups. This measures assignment conditional on
the two choices, a different task from predicting a label from scratch.

Resample whole comments 10,000 times with seed 943715. Carry every judgment
or disagreeing pair in the sampled comments together. Divide each paired
sum by the corresponding sampled count. Use percentile 95% intervals for
accuracy and log loss differences and pair assignment accuracy. The
intervals describe resampled comments for these known readers, without
multiple-comparison corrections or uncertainty from model selection.
No new blind sample is available. A second analysis of these comments
cannot provide independent confirmation.

## Replay

Start with the private [reader study caches](reproduce.md) and matching
reader lock and summary. Run the three commands in order.

```sh
python -m perspective.refit_fit
python -m perspective.refit_study freeze
python -m perspective.refit_study score
```

Keep the history logits and parameters in ignored `cache/refit_reader/`.
The public records under `runs/refit_reader/` contain aggregate results and
file fingerprints. No text, identifiers, individual predictions, ratings
or per-reader coefficients are released.
