# Four memories fit in the space of one updated vector

**Four compressed examples won by 3.38 points on CLINC150 and 1.11 on MASSIVE.** They scored higher in seven of eight menus. The second margin fell short of our two-point requirement and one menu favored the weight update. Which to keep depends on the requests and the cost of being wrong.

This follow-up reused the [existing test sets](protocol.md). We fixed the comparison at commit `4cdb13f` before scoring. An independent frozen classifier selected the same confirmed examples for every method. The other feedback experiments let each method collect evidence through its own answers. That difference explains why the scores for the updated vector differ across experiments.

## Accuracy at equal storage

The first two columns give equal weight to each represented active label. The last column gives equal weight to each active request, so frequent labels count more. Both CLINC denominators give the same result.

| Adaptive memory per active label | Added bytes per menu | CLINC by label | MASSIVE by label | MASSIVE by request |
|---|---:|---:|---:|---:|
| No change | 0 | 56.92% | 48.54% | 47.28% |
| One updated weight vector | 57,408 | 66.82% | 58.13% | 54.72% |
| Most recent full example | 57,408 | 65.30% | 52.37% | 47.85% |
| **Four recent compressed examples** | **57,408** | **70.20%** | **59.24%** | **55.11%** |
| Four full examples | 229,440 | 70.19% | 59.31% | 55.09% |
| Every confirmed example | Varies | 72.12% | 61.24% | 61.57% |

On CLINC, four compressed examples repaired 709 active answers the updated weights got wrong and spoiled 303 good ones. On MASSIVE, the counts were 825 and 782. The second dataset's gain across individual requests was just **43 answers in 10,925 decisions**. On protected requests, the updated weight vector led by 0.50 points on CLINC and 0.25 points on MASSIVE. Scores combine five training draws over the same test set.

## What the bytes buy

The input has 896 components. Each active class has 3,584 bytes of values and one 4-byte counter. That buys one float32 vector or four int8 vectors. A new confirmed example replaces the oldest in its class. Scaling each example by its largest absolute component before rounding lets us restore the unit direction without saving a scale. Cosine similarity only needs the direction. Lookup compares stored examples with the original prototype scores so that every class remains eligible.

Quantization changed **13 of 15,000** CLINC decisions and **22 of 14,870** MASSIVE decisions against the same four examples stored at full precision. Those counts include the protected cases. In contrast, keeping all the examples took an average of 805,291 and 686,265 additional bytes, respectively.

These figures count persistent numeric state only. Scoring temporarily converts the int8 rows back to float32. For a full class this takes 14,336 bytes just for the converted rows, plus normalization work and score buffers. No runtime speedup follows from the storage result. The encoder, immutable prototypes and inputs are shared. Real queries can be sensitive even as vectors. This experiment retains only public data in memory and exports no vectors.

[Decisions on CLINC](../results/capacity/clinc.csv) · [Decisions on MASSIVE](../results/capacity/massive.csv) · [Per-menu summary](../results/capacity/summary.json) · [How to reproduce](../docs/reproduce.md#compare-equal-storage)

The [standard-library audit](../tools/audit_capacity.py) recomputes the scores and checks the budget and original reference decisions. Replaying [the study](study.py) with feature caches checks the actual vector computations.
