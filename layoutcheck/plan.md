# Does the larger-model decline survive a change in arithmetic?

This diagnostic follows publication of the [original scores](../results/prospect/large-stats.json) and the [batch investigation](../results/prospect/layout.json). We already know that the checked policy lost 4.60 percentage points on the untouched panel and that some choices differed when regrouping prompts. This rerun measures sensitivity on the same examples. It cannot provide an independent test of transfer.

## What changes

The original Qwen2.5-1.5B code sorted 192 prompts per task by length for encoding, then took batches of twelve. Some batches could combine the two mappings or prompts from fitting, voting, auditing and evaluation. The transformer uses separate attention for each prompt. Even so, matrix dimensions and padding can change rounding. A prompt length could indirectly affect a practice activation even though evaluation labels are never used for training.

Repeat **only the original checked policy** on the same 80 schedules. Use two new feature banks, always grouping by task, display and role before sorting by length. Work in batches of eight so each group of 16, 16, 16 or 48 divides evenly. Recompute the votes, checks, proposals and all later states in both modes. The digit menus keep the original six permutations and six controls, computed in the corresponding model precision.

1. **bf16** uses the original mixed-precision checkpoint and forward-pass arithmetic with isolated prompt batches.
2. **fp32** uses the same stored parameters and isolated batches. Upcast all transformer blocks to single precision, disable TF32 and use single precision for their inputs. The unmodified embedding table remains in its original storage dtype. Cast each lookup result to float32 before the first block. No parameters gain precision beyond what was stored. The intervention includes any changes to kernel selection as well as precision. The two new runs use the same score and ridge calculations in double precision as the original.

Compare bf16 with original (grouping and batch size change together), fp32 with bf16 (forward arithmetic under isolated grouping) and fp32 with original (both changes). Include all conditions regardless of sign. The protocol does not attempt to isolate checkpoint size from differences in model training.

## Measurements

Measure the change in percentage points from each mode’s own untouched-panel starting score to its final score. Report the same five checkpoints and five fold changes as the original. Also report final known-key returns on the 44 practiced tasks and their gain over that mode’s starting scores. For each pair of modes, report the difference in transfer gains and the difference in return accuracy. Count changed votes and deployed actions out of 3,520, changed predictions on the initial and final panels out of 42,240 each, and changed final returns out of 168,960. Repeated observations are included in these counts. Later differences may reflect earlier changes in the state.

Weight each source equally after averaging its 16 panel or 64 return visits. For descriptive 95% intervals, draw 10,000 samples of 55 tasks with replacement using the same Python `random.Random(202612281).choices` indices for each contrast. Use sorted values 250 and 9,750 counting from one. These intervals condition on the realized histories and code paths. Hardware changes need not give the same numbers.

## Reproduce

From the root on the original machine, retain the original prediction caches for this check. The original inputs and scores must match their published hashes. Use an isolated checkout for any independent rerun. Keep the feature banks and individual predictions local.

```sh
python tools/check_fp32.py
python tools/check_layout_reference.py
python -m layoutcheck.run register
python -m layoutcheck.run predict --mode bf16 --assets assets
python -m layoutcheck.run predict --mode fp32 --assets assets
python -m layoutcheck.run seal
python -m layoutcheck.run verify
```

Publish both forecast digests before regrading these same examples.

```sh
python -m layoutcheck.grade
python -I -S -O tools/audit_layoutcheck.py
```

Grading stages per-task counts and a summary under `runs/layoutcheck`. The offline audit uses their published copies under `results/layoutcheck`. It checks counts and recomputes the paired comparisons. If different hardware changes the reference predictions, a separate replication needs a new original release. Before registering in that separate checkout, explicitly bind the replication to the local release digest in `layoutcheck/stats.py`. The published verifier is specific to the results reported here.
