# Does a useful correction return with its wearer?

This follow-up was designed after the [personal calibration study](../README.md)
and [anonymous simulation](../../stream/README.md). The previous study used
an explicit key and already reported performance on these nine people.
This is a new intervention on previously studied data. Freeze this plan
before fitting or scoring it.

## Data and boundaries

Use the offline [UCI HAPT v2.1 archive](https://doi.org/10.24432/C54G7M)
and the [original loader](../hapt.py), including its pinned SHA-256. Stop if
the digest or subject split fails. Before this protocol, a metadata check
confirmed 21 training and nine disjoint test people, unique assignment of
recordings, activity coverage and the following bout counts.

Keep the six basic activities, disjoint 128-sample windows and 24 sensor
features. Fit the [original shared model](../study.py) with class balancing,
training-only standardization, clipping and an intercept. Use all recordings
of training people. For each person outside the fit, use experiment number
order, with one of the nine test people having two later recordings.

* One historical visit supplies the first two windows of each activity in
  the earliest recording, 12 labels in all. Discard its remaining windows.
* On a later visit take the first two windows from each of the first two
  basic activity bouts. These are standing and sitting for everyone. All
  methods receive the same four labeled examples in the same class order.
* Exclude both entire bouts from the queries. Score every subsequent basic
  activity window, including all other recordings. This leaves all six
  activities and 630 query windows across the nine test people.

Activity boundaries and a calibration period are supplied. The procedure
never uses future labels for tuning, adaptation or routing. It does not
test how to discover a visit boundary. A first-window comparison before
calibration would always begin on the same scripted activity.

## Paired history intervention

For each target, enumerate every set of five other people and every possible
sixth other person outside that set. In one history add the target's old
visit to the five. In the other replace it with the sixth other visit.
Use the same random permutation of six slots for both histories in a pair
(NumPy default generator, seed 928, lexicographic enumeration). The test has
56 × 3 = 168 pairs per target. Both arms get 72 historical labels, four
current labels and the same scoring windows. Start each history independently.

The evaluator assembles histories. The policy sees only anonymous features
and activity feedback, with one group per old visit. No person or recording
numbers, history membership flag, sequence position, new query vectors or
query answers may enter the bank's choice. No method can carry state across
pairs. A retrieval classifier can use each individual query at prediction
time. Score every query, including cases where the parent was right.

## Policies

Let Z be the 25-column standardized design and Y the six one-hot targets.
For base coefficients W, fit a correction on n labeled windows by solving

```
D = (ZᵀZ + n a I)⁻¹ Zᵀ (Y − ZW)
W' = W + D
```

Store coefficients and archival features as float32, solve in float64.
Predict by the largest of six scores. Class order settles ties.

1. **Frozen** uses the shared model alone.
2. **Fresh** applies one correction to the shared model on the four current
   examples.
3. **Pooled** first corrects the shared model on all 72 historical examples
   together, then corrects that head on the four current examples.
4. **Bank** fits six separate historical corrections to the shared model.
   Choose the smallest mean squared error on the four current examples
   among the unchanged parent and six corrected heads. Favor the parent,
   then earlier shuffled slots on ties. Update only that choice on the
   four examples. Use one fixed head for all subsequent predictions.
5. **Centers** stores six activity centers per historical visit, averaging
   two standardized rows per class. This uses 36 × 25 float32 values,
   matching the bank's 6 × 25 × 6. Class is implicit in storage order.
6. **Examples** stores all 72 standardized rows in class order for twice
   the bank's persistent coefficient storage.

Both retrieval policies start from the validation-selected fresh head F.
For each query z, retrieve its k nearest historical vectors in squared
Euclidean distance, with stable ties. Add a times their mean residual
Y − ZF to zF. Keep all policies independent. Report historical storage
separately from the shared model, current head and temporary work.

## Validation and inference

Use three folds of training people only. Hold out every third sorted person
by offset, fit on 14 and validate on seven. Each held target has six
matched pairs. Choose the shared penalty by frozen balanced accuracy from
0.0001, 0.001, 0.01, 0.1 and 1. Select fresh first. Tune the bank and
pooled history and current penalties separately over all combinations of
0.001, 0.01, 0.1, 1, 10 and 100. Use the same grid for fresh. For each
retrieval policy tune k in 1, 3, 7, 15 and residual strength in 0, 0.1,
0.25, 0.5, 1. Maximize the equal-weight average of both history conditions
and all validation people. For ties after rounding to 12 decimals prefer
larger penalties, history first, or larger k then smaller strength.
Refit the shared model on all 21 before reading held-out sensor signals.
Use NumPy on CPU with at most two math threads.

Average six activity recalls within each person and archive, then average
archive pairs within person and people equally. Use unrounded scores for
decisions. Report percentages, paired changes, settings and all nine
anonymous score rows ordered by the bank's present-minus-absent change.
Do not treat repeated archives, windows or shared distractors as independent
replicates. Publish no participant identifiers, recordings or weights.

## Decision

The reference is the highest mean **present** score among all five other
policies, with ties in list order. This is a prespecified comparison of
already frozen policies. No test result changes any model. A practical
positive result requires all of the following.

* With matching history, bank beats the reference by at least 2 percentage
  points on average and strictly improves at least six of nine people.
* Bank's present-minus-absent gain is positive on average and strictly
  positive for at least six of nine people.
* With matching history absent, bank trails fresh by at most one point
  on average.

Also report the bank's paired history gain minus each control's gain.
A benefit shared by retrieval or pooling weakens the case that choosing
a separate head is special. Keep every failure. This small study tests
reuse under controlled history replacement on scripted activity data.
It cannot establish long-term identity recognition or a clinical benefit.
