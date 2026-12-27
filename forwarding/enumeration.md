# How much did the placement choices matter?

**Writing all 14 corrections got 2,340 of 2,658 requests right.** Even with the test answers in hand, the best possible placement of these same corrections reached 2,353. That leaves at most 13 more correct answers, or 0.49 percentage points, for choosing where to put these particular matrices. This ceiling applies to one fixed choice per locale. A router that decides separately on each request is outside the comparison.

We asked this question **after seeing the test results**. The [centered vote](rotate.md) and [validation-count rule](speech_protocol.md) each put eight corrections into shared weights, reserved three for local calls and discarded three. We kept the initial classifier, the 14 correction matrices and the test requests fixed. We changed only which locales got each treatment.

## Where the two policies ranked

Every placement with this mix gets one vote in the distribution. Each reference counts as a tie with itself. Lower and higher refer to the number of correct answers relative to that reference.

| Reference | Correct | Comparison set | Lower | Tied | Higher | Share higher |
|---|---:|---|---:|---:|---:|---:|
| Centered vote | 2,323 | All 60,060 | 39,970 | 2,437 | 17,653 | 29.39% |
| Validation count | 2,334 | All 60,060 | 57,437 | 592 | 2,031 | 3.38% |
| Centered vote | 2,323 | 1,320 with 590 calls | 849 | 58 | 413 | 31.29% |
| Validation count | 2,334 | 660 with 615 calls | 634 | 5 | 21 | 3.18% |

Three local corrections can trigger different numbers of calls because locales have different numbers of requests. Eight triples of locales total 590 calls, and four total 615. Each triple leaves 165 ways to choose eight shared writes from the other eleven locales. Matching the call count still allows the identities of the called locales to vary.

| Comparison set | Mean correct | Central 95% of placements | Best correct |
|---|---:|---:|---:|
| All 60,060 | 2,318.44 | 2,301–2,336 | 2,350 |
| Exactly 590 calls | 2,319.08 | 2,300–2,335 | 2,344 |
| Exactly 615 calls | 2,319.22 | 2,303–2,335 | 2,342 |

The ranges are the 2.5th and 97.5th percentiles of these finite distributions, taking the first integer score whose cumulative fraction reaches each cutoff. They describe variation among placements on the same requests. The ranks cannot establish superiority or predict performance on new data. All placements reuse the same learned matrices and labels, and we chose this comparison after unblinding. The fractions are descriptive, with no significance test.

## How the count works

The [enumerator](enumerate_routes.py) evaluates all 16,384 subsets of shared writes. For a subset S, let H(S, g) be the number correct on locale g with those writes and no calls. For a locale g outside S, the gain from a local call is H(S ∪ {g}, g) − H(S, g). Only requests in g see that local change, so local gains add exactly once the shared writes are fixed.

For eight shared writes there are 3,003 subsets. Each leaves 20 possible triples of local corrections, giving 60,060 placements. For the unrestricted ceiling, add every positive local gain to each subset's score and take the largest total. This gives the maximum over all 3¹⁴ = 4,782,969 placements without saving a test-optimal assignment. The ceiling uses the correct test answers and cannot be used to estimate a deployable policy's performance.

We checked that every winning class led its runner-up by more than 10⁻¹⁰ in the subset calculation. Direct replay using the original matrix application reproduced both reference scores and call counts. [Synthetic tests](../tests/test_route_enumeration.py) also compare the shortcut with every direct assignment on five locales.

## Reproduce the diagnostic

The script checks the original [speech lock](../results/speech/lock.json), [order record](../results/speech/order.json), archived test feature digest and local fitted state. It requires the matching private caches from the [noncommercial MInDS-14 experiment](minds.md). It runs on the CPU without new model inference or fitting.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m unittest discover -s tests -p test_route_enumeration.py
python -m forwarding.enumerate_routes
```

The default output is `runs/speech/enumeration.json`. Each histogram lists pairs of correct answers and frequency. Use a fresh `--out` path for another run. Only aggregate counts, ranks, summaries and the two lock digests leave the computation.
