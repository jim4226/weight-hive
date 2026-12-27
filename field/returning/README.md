# Does a familiar classifier help when a phone wearer returns?

**Including the wearer's own history reduced the bank's average balanced
accuracy by 0.26 percentage points.** One person improved, five tied and
three did worse. The best competing policy retrieved individual examples.
It scored 79.16% when the wearer's history was present. The bank scored
78.24%. The bank also trailed a retrieval policy using the same storage.

[Frozen protocol](protocol.md) · [Numeric results](results.json) ·
[All nine paired rows](scores.csv) · [Implementation](study.py)

## What changed in each pair?

Imagine a phone that has seen six calibration visits. Someone comes back
and supplies four labeled readings. Can the phone choose a helpful
classifier from those six visits without being told who returned?

For each held-out person we kept five other people's historical visits
fixed. The sixth visit came either from the returning person or from a
different person. We shuffled the six slots identically in each pair.
The current feedback and the following sensor windows stayed identical.
We tested every combination, giving 168 pairs per person.

Each historical visit supplied two labeled windows for each of six
activities from an earlier recording. Current feedback consisted of two
standing and two sitting windows from the next recording. All wearers
gave the same activity labels. Only the sensor values could distinguish
which old head fit that feedback. We discarded both entire calibration
bouts before scoring the next windows, leaving 630 disjoint query windows.

The bank chose among the unchanged parent and six corrected heads by
squared error on the four current windows. It updated the winner once
and used that head for all remaining predictions. The routing function
receives no identifiers, membership flag or query data. This is a fixed
selection rule with supervised ridge updates. The [simulation](../../stream/README.md)
also trained an editor. This study tests reuse on recorded data.

## Results

Scores average recall over six activities, then average paired histories
within each person and give all nine people equal weight. The change is
present minus absent, measured in percentage points. The last column counts
each policy's historical float32 values in bytes.

| Policy | Present | Absent | Change (pp) | Bytes |
|---|---:|---:|---:|---:|
| Frozen parent | 78.721% | 78.721% | 0.000 | 0 |
| Four current labels only | 78.844% | 78.844% | 0.000 | 0 |
| Pooled historical correction | 78.527% | 78.494% | +0.033 | 600 |
| Six-head bank | 78.242% | 78.499% | −0.257 | 3,600 |
| Retrieve class centers | 78.613% | 78.604% | +0.009 | 3,600 |
| Retrieve individual examples | 79.163% | 78.980% | +0.183 | 7,200 |

The protocol required all three checks. Only the final one passed.

* **Performance with history.** The bank needed a two-point gain and
  six person-level wins against the strongest fixed alternative. It
  trailed example retrieval by 0.921 points and won for one of nine.
* **Value of the right history.** The bank needed a positive mean and six
  wins. The bank's paired changes ranged from −2.083 to +0.198 points.
  Its average change was 0.440 points below example retrieval's.
* **Cost when history is missing.** The bank trailed the current-only
  correction by 0.345 points, within the permitted one-point loss.

The [CSV](scores.csv) lists one row per person, ordered by the bank's
paired change. Each score averages that person's 168 histories in one
condition. The [summary](results.json) uses 1 for a passed check or the
selected reference and 0 otherwise. It also compares the bank's history
gain with every control's gain.

## What the comparisons cost

The shared 25 × 6 classifier uses 600 coefficient bytes. The bank keeps
six additional 25 × 6 heads. Center retrieval keeps 36 vectors of length
25. Both need 3,600 historical bytes. Example retrieval keeps 72 vectors.
Class order is fixed. The counts exclude shared scaling, the current head,
array overhead and temporary work. These are per-policy stored values.
The evaluation process holds data for all policies.

The bank evaluates seven candidates on four readings once per visit,
then scores one head per query. Retrieval searches 36 or 72 vectors on
each query and corrects the current head's scores with the mean error
of 15 neighbors, scaled by 0.1. Three training-only folds chose those
settings. They selected the largest tested correction penalty, 100, for
both pooled and bank updates and for the current-only update. Large
penalties constrain changes. A tie in activity accuracy can still involve
different fitted weights.

## Reproduce offline

The protocol was committed as `b0e486323ac08fc25548777e72b2c0544ffcfaac`
before scoring. The run used Python 3.11.5, NumPy 2.4.6 and at most two
CPU math threads. From the repository root, point `--cache` to the
existing directory containing the original `hapt.zip`. The example uses
the same cache location as the [earlier field study](../README.md).

```bash
python -m unittest -v field.returning.test_returning
python -m field.returning --cache ../hapt-cache --verify
```

The tests use synthetic data. The study verifies the local archive's
SHA-256 before opening it and has no download path. Omit `--verify` to
print a fresh summary. The initial `--save` option creates both output
files only when neither exists. Verification compares the full saved
summary and all rows, including settings and decisions.

## Scope

These are previously studied test participants, so this is a follow-up
on the same data. Hyperparameters came only from the 21 official training
people. The intervention changes one historical visit at a time and
assumes known calibration boundaries. The participants share distractors.
There are nine people, and repeating the archive comparison does not add
independent participants. The protocol leaves open whether a different
selection rule or more varied feedback could help. It provides no evidence
of long-term drift, clinical performance or language-model improvement.

Data from J. Reyes-Ortiz, D. Anguita, L. Oneto and X. Parra (2015),
[UCI HAPT](https://doi.org/10.24432/C54G7M), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We derived disjoint sensor windows and summary features from the raw files.
