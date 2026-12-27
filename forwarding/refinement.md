# Can a better shared correction beat the original placement ceiling?

This is post-hoc development on [the same MInDS-14 experiment](speech.md). We already know that writing all 14 proposals got 2,340 of 2,658 right. The [oracle placement](enumeration.md) used the answers to get 2,353. That ceiling applies only to those particular proposals. Our primary question is whether **one shared correction using all 4,864 MLP features and all fit residuals** can exceed 2,353, without changing the original 14-way classifier or adding labels.

We chose this question after seeing the earlier test results. A preliminary validation screen compared full-width ridge fits at penalties 0.01, 0.05, 0.2, 1 and 5 with output multipliers 0.5, 1, 1.5, 2 and 3. It suggested testing weaker penalties and retaining the simple unit multiplier. The procedure below fixes the comparisons before scoring any of these new fits on the old holdout. The validation split has seen repeated use. A result here needs independent replication.

## Fixed procedure

Use the original [speech split and feature cache](speech_protocol.md), 3,798 fit rows, 1,139 validation rows and 2,658 previously evaluated test rows. The original loader reconstructs and checks all three partitions. Only fit examples enter the solves. Freeze uses only fit and validation activations. Never refit on validation. Keep the same 1,887 initial examples, 1,911 subsequent examples and frozen ridge classifier. Its input X has 896 residual features.

For both 1,024 and 4,864 final MLP inputs, use the original initial examples to set the scales and remove the mean direction using a linear projection. Call these features Z. With one-hot labels Y and frozen scores F, fit

    T = argmin ||Z T - E||² + penalty ||T||²
    updated scores = F + Z T

Use E = Y − F for the **all** correction and set the first cohort's errors to zero for the **late** correction. Keep all fit rows in the Gram matrix either way. Compare the four combinations of width and error target. The 1,024-feature late correction with penalty 0.05 must reproduce the sum of the original 14 proposals. Also score the untouched classifier and this original sum directly. No locale is used to choose an update.

Two conventional controls replace the classifier entirely. Fit pooled ridge to Y minus the fit class frequencies, then add those frequencies back as an intercept. One uses Z alone at full width. The other uses the concatenation of X and full Z, divided by √2. Neither refit is a physical edit of the old head.

For each of the six fits separately, choose the penalty with the most correct validation decisions from 0.001, 0.005, 0.01, 0.05, 0.2, 1 and 5. Ties favor stronger regularization. Freeze the complete validation table, selected settings, protocol and source digests, original lock digest and private fitted-state digest. Report every selected fit, even if a control wins. Only the full-width all-error correction is primary.

## Checks and interpretation

For each selected correction and the original all-write control, lift the score change through the frozen readout's pseudoinverse into the final 896 by 4,864 down projection. Check its numerical rank at tolerance 10⁻⁹ times its Frobenius norm, with a maximum rank of 13. Report its norm relative to the original Qwen matrix and hash the complete float64 patch in row-major order. Add the raw activation times the transposed patch to the cached residual. On validation and test this calculation must reproduce every direct prediction and all mean-centered scores within 10⁻⁹. This checks representability in double precision. It does not rerun the transformer or establish retention on another task.

Report correct counts overall and by locale. Give paired differences of the primary correction against each control. Use the [original recording-cluster bootstrap](speech_protocol.md) with 10,000 draws and seed 629911. Report whether the primary count strictly exceeds 2,353, the descriptive difference from that ceiling, and whether the paired interval against writing all original proposals excludes zero in favor of the new correction. These are separate questions. The oracle has no saved prediction vector for a paired interval. Intervals condition on the fitted systems and ignore repeated exploration.

## Reproduce

Use the [original matching private caches](speech.md#reproduce) and local Qwen files. This runs on CPU. Keep weights under the ignored cache. Only the aggregate JSON files in `runs/speech` are intended for release. Use unused output paths. Run the two stages separately, archiving the selection before scoring.

```powershell
$env:OPENBLAS_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
python -m unittest discover -s tests -p test_refinement.py
python -m forwarding.refinement freeze --assets assets
python -m forwarding.refinement score --assets assets
```

The standard-library audit of the public archive runs with `python -I -S -O tools/audit_refinement.py`. It checks the tuning choices, replay diagnostics, previous controls, totals and paired aggregates. It cannot reconstruct the private learned matrices or rerun the bootstrap from individual recordings.
