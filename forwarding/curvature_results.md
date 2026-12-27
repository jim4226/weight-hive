# Can a larger edit disturb fewer predictions?

**Yes, on these assistant prompts.** We had several ways of producing exactly the same banking correction. Steering the change away from directions to which the language model was sensitive preserved the two earlier intent classifiers and reduced average movement in its next-token probabilities by 89.47%. The size of the change to the weights grew by 3.55%.

[Plan recorded before the run](https://github.com/jim4226/weight-hive/commit/781422781d856e406f200787c290d61242ed329c) · [Equations and motivation](curvature.md) · [Numerical results](../results/speech/curvature.json)

The primary comparison used the [full-width correction trained on all errors](refinement_results.md). We measured the impact of installing that correction on 7,004 older assistant requests. Then we checked all 151,665 possible next tokens for 1,024 of those prompts, drawn as 256 original IDs with four translations each. None were in the previous 256-prompt check. The sensitivity estimate came from 512 separate training messages in the same prompt format.

| Where the change goes | Old pooled decisions changed | Old routed decisions changed | Top tokens changed | Mean KL, nats | Relative edit norm |
|---|---:|---:|---:|---:|---:|
| Ordinary shared edit | 120 | 107 | 13 | 0.00043332 | 54.06% |
| Protect the old classifiers | 0 | 0 | 28 | 0.00099717 | 73.49% |
| Also avoid sensitive directions | 0 | 0 | 0 | 0.00010503 | 76.10% |
| Separate banking tool, with service known | 0 | 0 | 0 | 0 by construction | 0 in shared weights |

The first three rows use cached final-layer features and a double-precision calculation of the token distribution. The last row is an analytical fallback. Selecting one service in advance keeps the update off the other service entirely. It assumes a correct service switch. Every correction reproduced the same 2,658 banking decisions as its source, including the 299 errors for the primary correction.

The mean change in forward KL from the protected version to the weighted version was **−0.000892 nats** with a paired 95% interval from −0.000982 to −0.000811. Smaller is closer to the original distribution. Even with zero top-token changes, some probabilities still moved. Neither closeness nor an unchanged top choice establishes general language quality.

## Two more checks

We repeated the same calculation with the other shared changes. Each row gives the difference between protecting only the old classifiers and also avoiding sensitive directions, in that order.

| Banking proposal | Mean KL before | Mean KL after | Top tokens changed before | After |
|---|---:|---:|---:|---:|
| Original all-shared | 0.00023172 | 0.00002296 | 13 | 0 |
| Wide, later errors only | 0.00074460 | 0.00007449 | 26 | 0 |

These checks use the same evaluation prompts and calibration. Large relative reductions from tiny starting values can be easy to overstate. A [separate plain-text check](prose.md) asks whether the result travels to a different format.

## Run the checks

```sh
python -I -S -O tools/audit_curvature.py
python -m unittest discover -s tests -p test_curvature.py
```

The first command checks public values, hashes and arithmetic. The second uses synthetic inputs to check the KL curvature by finite differences, verify optimality on a small example and compare the factored calculation with direct vocabulary logits. For a full rerun, first complete the [original retention work](retention_results.md#reproduce) and [refinement](refinement.md#reproduce). Use matching selection and state files. The following command uses the default frozen speech artifacts from the repository and the local recalculation state.

```sh
python -m forwarding.curvature --lock results/speech/lock.json --record results/speech/order.json --old-lock results/scope/selection.json
```
