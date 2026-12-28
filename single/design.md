# Does the controller help on comments outside every original split?

## Prospective check, before computing these predictions

The [learned updater](../metastep/design.md) and [stopping controller](../handoff/design.md) were evaluated on the same previously inspected benchmark. Here we keep both unchanged and examine all 4,952 additional comments with exactly one eligible judgment from a known reader. We inspected the sample count, number of readers and distribution of session lengths before registering. The features and predictions for this sample are new to these experiments.

The **primary contrast** is the difference in mean log loss between the full learned update with stopping (`guard_dense`) and the previous validation-selected fixed blend (`static`), with feedback after every answer and half the simulated sessions correctly assigned. Lower loss wins. Report the same comparison for top-label accuracy and calls, even if the two predictive metrics disagree. Report the already specified secondary contrasts, including the standalone temporary head versus its earlier fixed update, and repeat without retuning on one feedback event per four requests.

## What changes

Apply the [original reader filters](../perspective/source.md) to the three pinned GoEmotions CSVs, discarding duplicate normalized text, unclear ratings, responses selecting anything other than one label and conflicting assignments. Reconstruct the original cohort and verify all keys and assignments on the old 50,369 comments to preserve the meaning of each specialist.

The previous partitions required at least two eligible readers. Select only comments with exactly one eligible judgment before the minimum reader count filter and retain it only if that reader has an existing profile. Original comments can have other raw ratings that failed the filters. Require uniqueness and check disjointness against all four original partitions by source key and normalized text. This is a different sample with potentially more disagreement, not a random set of held-out comments from the original distribution. It covers 62 of the same 67 readers. It cannot establish generalization to new readers. Pretraining exposure is unknown.

## What stays fixed

* Read the original Qwen2.5-0.5B-Instruct activations using the frozen prompt and preprocessing. Do not retrain or reselect the shared classifier, profile weights, thresholds, bias rule, controller weights, or fitted matrix.
* Use seed 90711 to randomly group the 62 represented readers into 20 groups of three or four and shuffle within each reader into sessions up to 32 judgments. Keep final partial sessions. Evaluate all 67 possible supplied profiles for each session. For the 50% scenario, average the 66 wrong-key alternatives first, then average that score with the score for the right key. This is a controlled stress test. An operational system's routing errors might concentrate on different profiles.
* Use the identical feedback schedule, 5% stop and predictions-before-feedback protocol. Compare the independently implemented fixed-rule path within every group. Score even when feedback is unavailable.
* The sampling unit for uncertainty is the group. Resample 20 groups with replacement 10,000 times, pairing all methods and using seed 90712. Report central percentile 95% intervals for differences of request-weighted means. These intervals omit changes from alternative training samples, different ordering and future populations. Secondary contrasts are descriptive. No per-reader or per-comment outcomes will be published.

The new records have one measured judgment per comment. A simulated assignment multiplies computational paths, without multiplying the amount of data.
