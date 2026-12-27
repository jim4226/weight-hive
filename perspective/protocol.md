# When two people give different feedback on the same text

Suppose a comment looks neutral to one reader and mildly annoying to another. If the first reader corrects the model, should the next person inherit that change?

The [speech study](../forwarding/speech.md) asked the same question across languages with one common labeling task. Sharing every correction was hard to beat. Here we deliberately choose a setting with real differences in judgments. This protocol is being written during training feature collection and before fitting, tuning or encoding any held-out comments.

## Task and boundaries

Use [GoEmotions individual annotations](source.md). Predict which one of 28 labels a returning reader chose for a new text, conditional on a clear single-label response. There are 67 anonymous reader indices. We do not model a reader's internal state, infer personal characteristics, or treat any one rating as the objectively right emotion. The model sees only quoted text. A known ordinal identifies an available preference table or specialist. The true votes and the amount of agreement on a test comment are hidden when predicting.

| Partition | Distinct texts | Decisions | Role |
|---|---:|---:|---|
| Fit | 22,460 | 71,890 | Estimate scales and form an initial classifier |
| Feedback | 12,613 | 40,559 | Supply new supervision to update the model |
| Validation | 5,097 | 16,396 | Select strengths, decide whether to share and enable calls |
| Test | 10,199 | 32,710 | Record predictions once, then score |

One comment and all its ratings travel together. Known readers occur on each side of the split. We impose a minimum number of ratings and require more than one eligible reader per comment. The source notes specify all filters. No results from earlier corpora set the labels. The sequence of rounds is simulated.

## One backbone, two decisions

Capture one set of frozen Qwen2.5-0.5B-Instruct features per distinct comment. Use the residual halfway through its layers and the residual before final normalization for the initial classifier. Keep 1,024 inputs to the final feed-forward projection as potential edit coordinates. Use only fit features to choose and scale coordinates. Retain the original Qwen checkpoint. There is no larger teacher and no generated code.

1. **Write or leave.** Fit a regularized multinomial model on the initial comments. Fit an additive change to the final projection on feedback comments with the initial readout fixed. Choose regularization on validation. Install the change if validation log loss falls and top-one accuracy loses no more than 0.5 percentage points. Otherwise keep the initial model. Relative class logits must agree between the proposed correction and its lift into actual weights. Compare with training a fresh classifier on both sets.
2. **What is local?** First fit a table of 28 logit offsets per reader to adjust for their usual choices. This is a deliberately cheap alternative to calling a tool. Give a specialist a harder job. Predict when this reader deviates from their average tendencies depending on the specific comment. Learn a separate 28 × 28 matrix per reader. An extra score is a weighted average of its rows using this comment's predicted class probabilities. Fit the matrix after the offsets. Use a common regularization strength per component, selected on validation. Include a control with a single shared matrix. Estimate reader effects from the prior labels. Never learn from new evaluation-item feedback.
3. **Enable or skip.** Enable the matrix for an individual reader only if it reduces their average validation log loss relative to offsets alone without costing more than 0.5 points in accuracy. The candidate specialist is then available on that reader's later requests. Compare this rule with enabling every specialist. The rule uses earlier data and a numerical comparison. There is no Qwen voting prompt in this experiment.

A local-only control starts at the initial classifier and uses the same learning procedure for reader effects. A shared-only control never sees a reader index at evaluation. Include a wrong-reader control by cycling reader indices. Include a full refit with a preference table, to check if extra complexity earns its place. Regularization grids, fitting details, numerical checks, code hashes, tuning statistics and selection totals will be locked before test feature collection. Do not publish individual identities or weights.

## Can we skip calls with an exact bound?

Let a be the scores after offset lookup. Let j lead, and let p be the softmax of a. A specialist adds p times the reader's matrix M. A rival k can gain at most

    B[j,k] = max over i of ( M[i,k] − M[i,j] ).

If the current lead over every rival strictly exceeds that bound with a floating-point guard, keep j without the matrix product. Also test a tighter bound using the minimum possible softmax mass on j given the gap to second place. Require exact top-one agreement with running every enabled specialist. This certificate only protects the winning label. Do not use skipped logits to estimate the full model's probability loss. Materializing every score separately for audits and metrics does not count as work saved on an actual device. Measure classifier time, storage and calls separately.

## Success conditions and uncertainty

Primary outcome is top-one accuracy per individual judgment. Report the following tests separately.

* **Is personalizing useful?** The enabled policy must improve accuracy over the selected reader-blind model by at least one percentage point with a positive lower endpoint of the paired 95% interval.
* **Is the specialist necessary?** Require at least 0.25 points over the same model with only the reader offsets, again with a positive lower endpoint. Also report the comparison to the common matrix.
* **Is a shared update useful?** Compare the combined policy against keeping the initial model with every eligible update local. Require a positive lower endpoint. Report the independent effect of the shared update on the reader-blind classifier.
* **Does the call certificate work?** Both checks must preserve every enabled prediction. A useful reduction skips at least half the requests that would have called an enabled specialist. Report the lower clock time only if separately timed.

Use 10,000 paired bootstrap draws over whole comments with a fixed seed. Resample the numerator and denominator together. Intervals describe this reader cohort under resampling of comments. Also report accuracy averaged equally over readers and the sensitivity to leaving each reader out of scoring. These secondary analyses do not measure transfer to people we have never seen. Stratify outcomes by unanimous versus split judgments only after predicting. Count both repairs and regressions. Report log loss from full predictions and all primary comparisons even if the hypothesis fails. Intervals are descriptive and unadjusted for multiple comparisons.

## Related work

[Demszky and colleagues](https://aclanthology.org/2020.acl-main.372/) provide the original annotations. [Davani, Díaz and Prabhakaran](https://arxiv.org/abs/2110.05719) examine keeping annotator perspectives in supervised learning. [Sarumi and colleagues](https://aclanthology.org/2024.naacl-long.59/) show why a simple way of representing known readers deserves a serious comparison. A [recent preprint on emotion disagreement](https://arxiv.org/abs/2611.01539) discusses overlapping labels, varying use of categories and abstentions. These are reasons to state exactly which ratings we kept. The test is our own controlled adaptation study, not a reproduction of their scores.
