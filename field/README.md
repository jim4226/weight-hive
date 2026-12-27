# Do twelve labeled examples help a new wearer?

**The correction missed the target.** On nine people held out from model
training, personal weights raised mean balanced accuracy from **81.88% to
82.46%**. Three people improved, four tied and two got worse. The
[prospective rule](protocol.md) required at least two percentage points,
improvement for six people, and a higher mean than each other control.
Only the last condition held.

## Reproduce

Use Python 3.11 with NumPy. Run these commands from `field/`.

```bash
python -m pip install numpy
python -m unittest -v test_study
python study.py --cache ../../hapt-cache
```

The tests use synthetic examples. The study downloads the official 76 MiB
ZIP to an external cache once and verifies its SHA-256 before each run.
It prints [aggregate results](results.json), including settings and class
recalls. It saves no participant records or model weights. The published
run used Python 3.11.5 and NumPy 2.4.6 on CPU.

## One shared model, one small change per person

Each 2.56-second window gives 24 measurements from the accelerometer and
gyroscope. A [shared classifier](study.py) turns them and a constant into
six activity scores. For each labeled example, recursive least squares
updates a matrix that corrects errors in those scores. A personal callable
keeps the same shared model plus **150 float32 coefficients** (600 bytes).
An explicit local key selects the correction. The classifier never sees an
identifier. The byte count excludes the shared model and temporary fitting
state. Local routing alone gives no privacy guarantee.

The same 108 labeled windows also feed a pooled correction shared across
the nine people. A retrieval baseline picks the nearest of six personal
activity centers. The wrong-person control tries every other participant's
correction and averages the eight scores for each wearer.

| Method | Mean balanced accuracy | Personal minus method, percentage points | 95% interval |
| --- | ---: | ---: | ---: |
| Shared model | 81.88% | +0.58 | −0.92 to +2.22 |
| Personal correction | 82.46% | — | — |
| Pooled correction | 79.94% | +2.52 | +0.26 to +5.35 |
| Nearest personal center | 77.02% | +5.45 | −0.82 to +12.36 |
| Wrong person's correction | 81.14% | +1.32 | +0.29 to +2.65 |

Correct routing beat the average wrong assignment for eight of nine people.
The smaller gain over leaving the model unchanged is the more relevant
comparison for deciding whether to collect labels. For example, average
walking recall rose from 78.62% to 86.83%, while sitting recall fell from
54.92% to 51.50%. These class differences are descriptive.

## How the data stayed separate

The [loader](hapt.py) uses the official train/test subject lists. We fit
the shared model on 3,845 non-overlapping windows from 21 people. Three
folds inside those 21 selected the penalties before the program read
held-out sensor streams. Shared, personal and pooled penalties were 0.1,
10 and 0.01 respectively. Their comparison includes the effect of that
separate tuning.

For each new person, two windows per activity came from the lowest numbered
recording. Those labels represent 30.72 seconds of selected data. The
remaining recording or recordings supplied 766 test windows across the
nine people. We scored only the six basic activities. Labels define
homogeneous windows, so the study assumes known activity boundaries.
The recordings provide no test of drift over long periods.

We averaged six class recalls per person and then averaged people equally.
The paired intervals resample nine people, conditional on fixed fitted
models. They are descriptive. People share the pooled model and contribute
to each other's routing controls. Neither the repeated windows nor the
bootstrap replicates increase the number of participants.

## Data and context

J. Reyes-Ortiz, D. Anguita, L. Oneto and X. Parra (2015),
[Smartphone-Based Recognition of Human Activities and Postural Transitions](https://doi.org/10.24432/C54G7M),
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We created fresh windows and summary features from the raw signals.
[Dehghani et al.](https://doi.org/10.3390/s19225026) study window overlap in
activity recognition. The [BayaHAR preprint](https://arxiv.org/abs/2606.04798)
explores personal adaptation with activity prototypes. Our nearest-center
control uses simple averages. These results apply to this laboratory task
and do not evaluate clinical or real-time use.
