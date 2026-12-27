# How often does feedback need to be right?

## CLINC

**At half coverage with 10% of observed bits flipped, the classifier reached
64.93% accuracy.** Trusting every active guess reached **61.29%** and the
frozen classifier reached **56.92%**. Feedback on one request in eight
averaged 61.18% even with accurate bits. Across eight feedback samples that
cell ranged from 60.26% to 61.87%, spanning the trust baseline.

[Protocol](protocol.md) · [All five menus and aggregate scores](clinc.tsv)

Active macro and micro accuracy coincide here because each represented
intent has 30 test requests. Bold cells passed the two-point check.

| Feedback coverage | 0% flips | 10% flips | 25% flips | 50% flips |
|---|---:|---:|---:|---:|
| 12.5% | 61.18% | 59.66% | 57.34% | 53.99% |
| 50% | **66.44%** | **64.93%** | 62.44% | 57.42% |
| 100% | **67.88%** | **66.43%** | **64.21%** | 59.39% |

At half coverage and 25% flips, 62.44% still led both baselines but missed
the two-point margin. The grid cannot locate a precise break-even rate.

## MASSIVE

On [the second dataset](../replication/README.md), half coverage with
10% flipped bits also passed the two-point check. Its active accuracy
averaged 53.29% by intent and 51.24% by request. When all labels were
observed and half flipped, the 47.72% macro score fell below the frozen
48.54%. Trusting guesses reached 49.22% by intent.

| Feedback coverage | 0% flips | 10% flips | 25% flips | 50% flips |
|---|---:|---:|---:|---:|
| 12.5% | 49.97% | 48.72% | 46.46% | 43.99% |
| 50% | **55.42%** | **53.29%** | 50.50% | 45.82% |
| 100% | **57.42%** | **55.71%** | **52.63%** | 47.72% |

The [full grid](massive.tsv) reports protected classes and both
denominators. Each table entry above weights each active intent equally.
The same five cells passed on both datasets. This describes the tested
grid and does not predict a universal threshold for feedback quality.

## Reading the results

Each policy answered the original 384 training requests in blocks of 32.
It kept its own approved active predictions. Missing bits caused no write.
All cells shared the same random draws per issue. A flip can approve an
error or reject a correct answer. On CLINC at full coverage and 25% flips, 25.08%
of wrong active predictions were approved. Those errors made up 13.36%
of all writes. At 50% flips the bit carries no correctness information.

An `NA` in a table marks a value that does not apply. In the TSV, `lead` requires higher active macro and micro accuracy than both
baselines. `two_points` applies the protocol's macro margin, per-menu wins
and protected-label check. `writes` is the mean per 384 requests.
`false_approval_pct` uses observed wrong active guesses as its denominator.
`wrong_share_pct` uses all writes. Blank rates have no denominator.
The mask range describes simulated feedback variation on the same test set.
These are previously scored requests with known menus and randomly missing
feedback. Real users may correct some errors more often than others.

## Replay both grids

Run from the repository root with NumPy, the corresponding data and the
[original menu caches](../docs/reproduce.md). No encoder run or
download is needed. The protocol was frozen at `a55dc91` before this sweep.

```bash
python -m unittest -v stress.test_study
python -m stress --corpus clinc --assets assets --cache cache/menus --reference results/coverage/predictions.csv --verify
python -m stress --corpus massive --cache cache/massive --reference results/replication/predictions.csv --verify
```

The runner checks the frozen, trust and fully reliable feedback predictions
against the original rows, including protected labels. This checks
45,000 CLINC decisions and 44,610 MASSIVE decisions. Omit
`--verify` to print a fresh summary. The initial `--save` creates the TSV
only when absent.
