# Prospective test · twelve labels for a new wearer

Can an activity classifier use twelve labeled windows to write a small
personal correction that helps on another recording?

## Data and separation

Use the original raw files in [UCI HAPT v2.1](https://doi.org/10.24432/C54G7M),
Reyes-Ortiz, Anguita, Oneto and Parra (2015),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Official ZIP SHA-256
`4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09`.
Before scoring, the archive and labels were checked for recording counts,
class coverage and overlap. Use UCI's subject files to separate 21 training
people from nine held-out people. Discard the published overlapping windows.

For activities 1–6 only, cut disjoint 128-sample windows at 50 Hz inside
each labeled interval. Use the conservative Python slice `start+1:end-1`
and discard the remainder. Keep all such windows for fitting on training
people. For a new person, take the first two complete windows per activity
from their lowest numbered experiment as labeled feedback. Discard the
rest of that experiment. Score all windows in their other experiments.
One test person has two further recordings covering complementary activities.
Experiment numbers define the split. No separate-day assumption.

## Frozen procedure

Use each accelerometer and gyroscope axis plus each sensor's magnitude.
For each of eight channels compute mean, population SD and mean absolute
first difference. Standardize with training windows only, clip to ±5,
then append a constant. Fit a six-output ridge classifier to one-hot
labels with equal total weight per class.

Apply recursive least squares to the residuals of the frozen shared
classifier. Each person's twelve events produce a 25 × 6 float32 weight
delta. Route by an explicit local key, never a feature. Compare against
the unchanged model, one pooled update on the same feedback from everyone,
nearest personal class centroid and the mean score using each other
person's delta. All updates finish before any query. No test labels for
selection or adaptation beyond the twelve feedback examples per person.

Use three folds of training people only, holding out every third sorted
training ID by offset. Refit scaling in each fold. Choose the shared ridge
penalty by mean validation balanced accuracy from 0.0001, 0.001, 0.01,
0.1 and 1. Then tune personal and pooled penalties separately on the same
folds from 0.001, 0.01, 0.1, 1, 10 and 100. Penalize all coefficients
relative to mean squared loss. Prefer larger penalties on ties.

## Decision rule

Average recall across six classes within each person, then average people.
Call the result positive only if personal corrections beat the shared
model by at least two percentage points, help at least six of nine people
and exceed the mean of **each** other control. Report paired percentage
point differences and descriptive 95% percentile intervals from 20,000
resamples of the nine people (seed 341), conditional on the fitted models.
Never resample windows as independent people.

This tests supervised calibration on presegmented activities in a small
laboratory dataset. It cannot establish longitudinal, clinical or real-time
performance. [Overlap study](https://doi.org/10.3390/s19225026) and
[BayaHAR preprint](https://arxiv.org/abs/2606.04798) motivate the split
and the prototype comparison.
