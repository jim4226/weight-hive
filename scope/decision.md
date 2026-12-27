# Frozen comparison for the four-language test

[Initial protocol](protocol.md) · [Input hashes](split.json)

This document fixes the decision and the controls **before the official development messages are encoded**. The development set serves as a final holdout here because earlier work in this project used the official English test set. It is a public dataset. Prior exposure during model pretraining is unknown.

## Question

Do local examples change the meaning of a request, the action taken on it, or neither? A language signal can help recognize a request. An action rule can change even if the interpretation is already correct. We test those separately. Locale is observed. It is available as a key, never included in the text prompt. The [customer support study](../transfercase/README.md) tests inferred context instead.

## What changed during exploration?

No holdout predictions guided this design. We explored ridge penalties, centering, scaled and normalized features, nearest examples, activation combinations, several column placement rules, local mixtures and linear losses. Only one fit completed in a slow support-vector sweep. The first placement rule gave 970 of 1,600 correct during selection. A pooled ridge got 1,016. After extending the regularization grid and combining two layers, the strongest pooled ridge pilot reached 1,087. An aligned linear classifier reached 1,106. A mixture of 75% pooled and 25% local reached 1,120. These are exploratory numbers from repeated use of training examples. Only the final holdout counts as new evidence.

## Inputs and permitted learning

Use Qwen2.5-0.5B-Instruct at the pinned revision, float32 with left padding. Capture the last token's residual before the final normalization (896 values) and the last feed-forward layer's input to its down projection (4,864 values). The base examples determine all coordinate transforms. Retain the 1,024 most variable feed-forward coordinates. Scale by the square root of each standard deviation and one overall length. Subtract the residual center and project out the mean direction of the feed-forward coordinates. This last transform is linear, so it can be folded into an actual weight change.

A corrected training label specifies what action should have been taken. We use all labeled training messages, including correct predictions. This is stronger supervision than one-bit rejection. The analyst sets the algorithms and search grids. A numerical learner fits weights and routing decisions. Qwen supplies features and receives a bounded, reversible change to its last projection during the physical check. No larger model supplies answers or edits.

## Two mechanisms

### Identical updates with different reach

Start with one residual readout, ridge penalty 0.05. Compute each locale's contribution to the residual error on the write block. Compare four independently fitted updates with four terms of one pooled least-squares solution. Select a bank on guard by adding the correct counts of its shared and local uses. Permit separate gains for these two uses. Unit-gain arms also compare the same numbers directly. [The full grids](selection.py) include nine penalties and eight gains.

For each of 60 output columns, compare the base, the sum of all four updates, and only the matching update on guard. Minimize per-column squared error with or without softmax, with one of four levels of shrinkage toward pooled risk. A column can be left alone, merged permanently or put behind a call. Select the loss, shrinkage and call threshold on tune. Break accuracy ties in favor of fewer calls. Refit the same updates on all 7,000 post-base examples. Preserve the decisions. Compare to a uniform mixture, disabled tools and a seeded permutation of placements. This tests whether allocating columns helps when the candidate edits are held fixed.

### Learn the meaning once and check exceptions

The stronger method assumes a closed action inventory with a possible one-to-one reassignment of old classes to new actions. It has no access to the true reassignment when fitting. A ridge head (0.05) trained on the base estimates initial classes. Within each locale, sum the anchor scores under each corrected action, add 0.5 to the identity and compute a maximum-weight one-to-one assignment. Map the corrected labels back to anchor coordinates before pooling. No additional label is required. An incorrect mapping can corrupt that pool.

Train a shared linear softmax classifier and four local linear classifiers on the combined, scaled features. Use L-BFGS with 64 iterations at most, L2 of 0.005, a 0.1 intercept feature and five correction pairs. Learn from base, write and guard before tuning. Refit from all four training stages once decisions are fixed. Use a majority assignment as the default with a small identity preference to break ties. Only disagreeing entries require a local action lookup. This lookup is a sparse permutation. It cannot express an arbitrary new skill.

On tune, try margins from 0%, 5%, 10%, 15%, 20%, 25%, one third, half, three quarters and all of the requests. For each nonzero budget, try mixing weights of 0.125, 0.25, 0.375, 0.5, 0.75 and 1. Choose the largest value of **100 times correct answers minus local classifier calls**, preferring fewer calls in ties. This exchange rate is an explicit research choice. Actual runtime and the value of an error depend on deployment. A call means applying a separate linear classifier to one vector. A table lookup is counted separately. No extra transformer pass is assumed. The chosen absolute logit gap is kept at evaluation, so the fraction called need not be 10%.

Compare with the shared classifier and the same exception table, always using the local classifier, always mixing at the chosen coefficient, always mixing at the best tune coefficient, and the same number of calls randomly redistributed within each locale (seed 497). Include table lookup without refitting, refitting without the table, routing the exception to the next locale, full matrix application of every action map, an ordinary pooled linear fit, nearest example, and fresh or full pooled and local ridge baselines. All tuning precedes evaluation. The same data must back the strongest controls.

## What counts as an improvement?

**Primary comparison.** On native labels compare conditional assistance with the identical refitted shared classifier and exception table, with local classifier calls disabled. Require at least one point of accuracy gain and a positive lower paired 95% interval endpoint. Compute the point estimate on all 7,004 messages. Sample 1,751 source IDs with replacement, keeping their four translations together. Use 10,000 draws and seed 25477, reporting the 2.5th and 97.5th percentiles of the paired difference. The interval conditions on the fitted models and languages.

**Call reduction.** A separate, secondary goal requires at most half as many classifier calls as the best tune mixture that calls on every request. The paired interval for conditional minus always mixing must have a lower endpoint of at least −0.5 percentage points. This is a prespecified tolerance for this experiment. Count lookups separately. It is possible to meet one goal, both, or neither. No other contrast decides these goals.

**Controlled conflict.** Starting only from the base label counts, permute the 32 most frequent classes with seed 1917. Rotate 12 in three blocks of four in every locale. Rotate 20 in five blocks of four by the locale index. Leave 28 alone. Apply only to post-base labels and holdout scoring. Same examples, parameters and tests. Treat all these contrasts as descriptive. In particular, breaking the common action assumption advantages a method designed for context-specific reassignment. It does not change the accuracy of recognizing the underlying message.

## Verification

Freeze code and parameter digests, learned mappings, threshold choices and training counts in a public commit before holdout encoding. Publish numeric decisions and retain message text and model weights locally. Use an independent standard-library audit to recount scores. Check the permanent weight change by inserting it into the live transformer and comparing against the compact score computation, then restore the exact original parameter. A matching linear shortcut matters because it demonstrates that changing the actual layer may be unnecessary for deployment.
