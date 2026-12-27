# How much personal feedback helps?

This is a secondary diagnostic specified before fitting the reader models or collecting test features. It leaves the [main protocol](protocol.md) and its success criteria unchanged.

## What varies

For each known reader, take their first 4, 16, 64 or 256 eligible judgments from the feedback split, or all of them if fewer are available. Use the [fixed comment hash order](source.md) within that split. Each longer history contains the shorter ones. Also report the existing full-history policy. All comparisons use the same set of test judgments.

Hold the shared model fixed. Every run keeps all data used for the shared fit and the proposed shared correction, along with the original validation decision about installing it. Use the same feedback logits as the main personal models, including the same out-of-fold calculation when the shared change is installed. Restrict only the personal fitting rows. Fit the reader offsets and then the reader matrices on those rows using the two penalty values selected for the full-history model. Retain their absolute strengths in the summed loss. Do not tune a separate penalty at each cap.

Apply the same rule to each reader on the full validation split at every cap. Enable the matrix only if it lowers that reader's mean log loss and reduces accuracy by no more than 0.5 percentage points compared with offsets alone. Freeze every cap's offsets, matrices and enable decisions with the main fit. Reuse the existing full-history validation summary and test predictions. No point on the curve selects a new policy.

## Comparisons

Report validation and test accuracy for the reader-blind model, offsets alone, the specialist enabled by validation, and always using the specialist. Compare both specialist policies to offsets and to the reader-blind model. Also compare offsets alone to the reader-blind model. A repair means the first method was correct and the second was wrong. A regression reverses those outcomes.

Count each judgment once. Report the percentage correct, plus paired accuracy differences in the same fractional units as the main study. To express a difference in percentage points, multiply by 100. For each test contrast, resample whole comments with all their judgments 10,000 times, using the main seed 943715 and the same draws across the curve. Divide each sampled net gain by the sampled judgment count. Use the 2.5th and 97.5th percentiles. Intervals are descriptive and have no adjustment for multiple comparisons.

The caps measure the amount of **feedback used for personal fitting**. Shared training, penalty selection and validation still have access to the full data specified above. These results cannot establish how well a system would work with only four encounters in total, with new readers or in a chronological deployment. The histories overlap and the test comments are shared. Keep fitted arrays, individual assignments and predictions private. Publish only aggregate results.
