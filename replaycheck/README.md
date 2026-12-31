# Which earlier tasks can a weight edit still affect?

A fixed vote proposes one of three actions. A second check can veto the proposal. This study varies only that veto. The three policies run on the same 37 newly evaluated task families and store different histories.

[Prospective plan](PROTOCOL.md) · [First public lock](https://github.com/jim4226/weight-hive/commit/c7308e1ba86fce20273882e69fe16939c291e1f3) · [Task credits](NOTICES.md) · [Previous study](../prospect/README.md)

## Inspect the evidence

Run from the repository root with Python 3.11. The first two commands need only the standard library. They do not download a checkpoint.

```sh
python -m replaycheck.lock
python -m replaycheck.verify
python -m replaycheck.stats
python -m unittest discover -s tests -p "test_replaycheck.py"
```

The third command uses NumPy 2.4.6. It regenerates means, paired 95% order intervals, exact same-count expectations and family-level contrasts. The tests use synthetic data. All commands can run without the underlying benchmark texts.

The verifier reconstructs every deployed gate and shadow decision. It checks for changed specialist scores, incompatible judgments from identical histories and cumulative tallies that fail to sum to measured retention or untouched performance. It verifies consistency of recorded decisions. To check raw model behavior or the answers used to score it, reproduce the upstream run.

## Generate a new local run

Use a clean checkout with the versions in [requirements.txt](../requirements.txt), CUDA and native BF16 support. Install the PyTorch build for the device. The 1.5B model uses mixed precision. Study runs used one GPU at a time, disabled TF32, and used a single OpenBLAS thread. Set `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=2` before starting Python. On a laptop it can help to use `HIVE_PAUSE` (seconds of rest between forwards) and `HIVE_TEMP_C` (pre-batch cooling threshold via nvidia-smi). These affect pacing only.

```sh
python -m prospect.reproduce fetch
python -m replaycheck.sources
python -m replaycheck.capture large
python -m replaycheck.capture qwen
python -m replaycheck.capture smol
python -m replaycheck.predict large
python -m replaycheck.predict qwen
python -m replaycheck.predict smol
python -m replaycheck.local seal
```

The first command fetches the pinned checkpoints and recreates the earlier inputs for overlap filtering. The second fetches 40 pinned JSON files and rebuilds the split. Source curation uses answers for balance. Capture uses only prompts. Decisions receive only practice data for encountered tasks. The prediction archive contains ungraded binary outputs for both actions that change the weights, both answer orders and all keys. A protected task uses its own saved candidate. Archive `runs/replaycheck/commitment.json` and the three decision files before scoring. Your output may differ with hardware and library versions.

```sh
python -m replaycheck.local grade
python -m replaycheck.local verify
python -m replaycheck.local stats
python -m replaycheck.local physical --model large
python -m replaycheck.local physical --model qwen
python -m replaycheck.local physical --model smol
python -m replaycheck.matched large --record
```

Each local stage preserves the public records. Compare `runs/replaycheck/summary.json` with `results/replaycheck/summary.json`. Seeds are fixed, with no inference from a numerical mismatch alone. The installation checks patch and restore the last projection in memory. No trained checkpoint is distributed. Make a fresh working copy if changing versions or devices.

The old coin calibration is already fixed in the lock. To derive those frequencies independently, also run the original `prospect.reproduce capture` and `prospect.reproduce predict` stages as documented [here](../prospect/README.md), then `python -m replaycheck.calibrate`. Calibration replays earlier, publicly recorded choices. It does not call the model for new suggestions or read the earlier test counts.

## Conditional check using more practice rows

The [separate diagnostic](REDRAW.md) is evaluated on the recorded Original states only. It compares the observed checks with exact sampling probabilities and a full pass over all available older practice audit rows. Run `python -m replaycheck.redraw` to recompute the table from the compressed practice tallies and test counts. To recreate the per-key tallies, first regenerate the features above, then run the following against the published decisions.

```sh
python -m replaycheck.tally large
python -m replaycheck.tally qwen
python -m replaycheck.tally smol
```

Each `*-practice.json.gz` record stores a history index, an offer index and the number of gains and losses among the 16 old practice rows for each exposed key, in arrival order. The program verifies both sampled gates and both partial alternatives against the original recorded changes. It uses the projection norms of the three fixed checkpoints. The count-only redraw calculation requires no weights.

## Record format

The public [results](../results/replaycheck) contain no prompts or individual answer keys. Python's `gzip.open` and `json.load` read the compressed arrays. The arm order is Original, Exposed, Random. Histories follow `design.runs()`, with paired mappings adjacent. The terms *current*, *old* and *panel* refer to the new key, the previously encountered keys and seven keys left out of the entire adaptation history.

* `*-decisions.json.gz` contains 296 histories. Each has an archive hash, three trajectories in `rows`, and extra checks in `shadows`. Each of 30 rows per trajectory contains vote, implemented action, current probe before/after, old probe before/after, current audit before/after, old audit before/after. The old comparison always asks what sharing would do. Action codes 0, 1 and 2 mean keep, share and save a specialist. Shadow pairs on the Original path are Exposed, skipping only and spreading only, in that order. Shadows cannot affect live choices.
* `*-counts.json.gz` follows the same histories and arms. Each task row gives current correct before the offer, current correct if installed, total change on exposed older keys if shared, total change on untouched keys if shared, number of older keys hurt, number helped, final correct, frozen correct, reversed final correct and reversed frozen correct. All scores count correct answers. The panel lists the seven per-key counts after 0, 10, 20 and 30 offers.
* `summary.json` holds arm means, paired contrasts, fixed-state alternatives, decision disagreements and task summaries. Protection equals comparator loss minus Exposed loss. Gain difference equals Exposed immediate learning minus comparator immediate learning. Higher is better for both contrasts. The endpoints are percentage points. For each `discord` key, the first bit is Original acceptance and the second is Exposed acceptance, restricted to eligible shared proposals.
* The arm-level reporting unit for an earlier loss is **one encountered task**, even though a given shared write can affect many earlier keys. The denominator is 30 × 48 per history. In the fixed-state table, contributions are one-step changes on a common path. Its exact count-matched expectation does not simulate a separate long-run controller.

Data terms and additional acknowledgments are in [NOTICES.md](NOTICES.md) and [attribution.bib](attribution.bib). Respect original task licenses. Do not redistribute benchmark contents or add them to pretraining corpora.

## Secondary comparisons

To try a fixed-budget backup policy on the published results, run `python -S -m replaycheck.outages --slots 8 --missing 1`. This [post hoc stress test](OUTAGES.md) compares the same bank with and without unavailable storage slots. No training or checkpoint is needed.

[This addendum](BASELINES.md) was written during prediction and before the primary grading step. It compares sharing all updates, storing every specialist, counting practice answers directly and storing a fixed number of specialists. The code uses the saved upstream features and requires no additional GPU inference.

To verify the publication, run the following from the repository root.

```sh
python -m replaycheck.reference_audit
python -m replaycheck.reference_stats
python -m unittest discover -s tests -p "test_reference.py"
python paper/journal/update_reference.py .
```

To replicate, run the following **after the capture step but before grading** in the main recipe above.

```sh
python -m replaycheck.reference large
python -m replaycheck.reference qwen
python -m replaycheck.reference smol
python -m replaycheck.reference seal
python -m replaycheck.reference_audit --root runs/replaycheck --ungraded
```

Keep a copy of both ungraded commitments. After `python -m replaycheck.local grade` succeeds, run

```sh
python -m replaycheck.reference_grade
python -m replaycheck.reference_audit --root runs/replaycheck --write
python -m replaycheck.reference_stats --root runs/replaycheck --write
```

Each secondary decision record includes the two Count trajectories, the 32-question practice gain for each independent specialist in arrival order, and a digest of all five ungraded prediction arrays. Each entry of `*-reference-counts.json.gz` indexes method, response mapping and numeric task key. The method order is frozen, always fork, always share, Count with Original, Count with Exposed. Every history includes scores for all 37 keys. Private specialists are available only for the 30 encountered keys. The seven held-out keys use the parent. Ranking the practice gains with chronological tie breaks reproduces every selected bank.

After both grades, `python paper/journal/verify_from_predictions.py --results runs/replaycheck` checks each committed prediction digest and reconstructs the published score columns from the local predictions. The script requires NumPy 2.4.6. Do not include the task text, answer key or individual model predictions in public artifacts.

## Sustained improvement on unseen tasks

Run `python -m replaycheck.trajectory` to check the [descriptive transfer counts](../results/replaycheck/trajectories.json). For a new local run use `python -m replaycheck.trajectory --root runs/replaycheck --write` after the primary statistics step. For each run, we check the same seven untouched keys at 0, 10, 20 and 30 decisions. Improvement requires strictly more correct answers on the 336 held-out questions. We count histories that ended higher and histories that rose at every interval. The two `in_both` counts require the corresponding property in both initial answer mappings for a task order. This diagnostic supplements the primary comparison. Its denominator is 148 repeated orders for paired counts and 296 histories otherwise.

## Is the original interval sensitive to the resampling seed?

After seeing the lower bound close to zero we computed the [entire conditional bootstrap distribution](../results/replaycheck/order-precision.json) for both primary measures against both alternatives on every model. Run `python -m replaycheck.exact_order`. Use `--write --root runs/replaycheck` after scoring a local run. The paired mappings form one order. Each panel draws four of its four observed orders with replacement. Convolving the integer frequencies totals all 4^148 resamples, including repeats. The program checks the exact mass, mean and variance. Percentile endpoints use the smallest integers with cumulative probability at least 1/40 and 39/40.

For Exposed versus Random on Qwen 1.5B the planned 10,000 draws put the lower endpoint at −0.002 points. The calculation without Monte Carlo noise puts it at −0.006. All six loss intervals still include zero. These are intervals about the recorded orders within each panel. The procedure cannot measure variation over new tasks or alternative prompts.

## How much do the particular task groups matter?

This sensitivity analysis was added after examining the scores. Run `python -m replaycheck.inclusion` to recompute the [exact finite-collection averages](../results/replaycheck/capacity-sensitivity.json) over every 30-task subset and arrival order. For each candidate, condition on the number of preceding ties, count subsets with fewer than eight higher-priority tasks and weight the candidate’s measured change by the resulting selection probability. Recompute after each single-family omission. The file follows the same family index order as [tasks.json](../results/replaycheck/tasks.json). The [family breakdown](../results/replaycheck/capacity-by-family.csv) gives each term in the exact difference, averaged over the two training conventions. A positive term can reflect keeping a helpful edit more often or avoiding a harmful edit. The program checks that these terms sum exactly before rounding. Removing a task changes the other selection probabilities, so subtracting one row from the total generally differs from the leave-one-out result. These are descriptive contrasts on the same saved fits. The script never uses test gains for selection.

The [numerical spot check](READBACK.md) documents differences seen when installing the weights with a different inference batch layout.

## Saving a vetoed edit privately

| Qwen 1.5B | Discard on veto | Save privately on veto |
|---|---:|---:|
| Original sixteen | 56.15% | 57.43% |
| All exposed audit questions | 57.72% | 59.71% |

These are final accuracies on tasks the model previously encountered. Combining the full check and private fallback gained 3.57 points relative to the top-left control, with a 95% interval over orders of 3.36 to 3.77. It used 12.42 private vectors per history and 36.78 earlier audit questions per arrival, compared with 6.21 and 4.54 in the control. The [scored comparison](../results/replaycheck/fallback.json) reports the costs and effects of changing either rule on its own. Read the [prespecified exploratory analysis](FALLBACK.md) separately from the [primary plan](PROTOCOL.md).

This [separate analysis](FALLBACK.md) uses the same primary model and 296 histories. We designed it after the main scores were known. It runs each of four policies from scratch. The control must reproduce each archived decision and every prediction bit on the same machine. The other policies change the number of questions used to screen shared proposals, the response to a veto or both. The score files do not contain the original questions, model outputs or grading keys.

To check the released counts run the first two commands from the repository root. The first uses only the Python standard library. The second uses NumPy and checks the 10,000 order resamples in two ways.

```sh
python -m replaycheck.branch_audit
python -m replaycheck.branch_stats
```

To run on new local copies of the same inputs, first run the primary experiment through `replaycheck.local stats` above. Preserve the local cache. Run

```sh
python -m replaycheck.branching predict
python -m replaycheck.branching seal
python -m replaycheck.branch_audit --ungraded --root runs/replaycheck
```

Record the two new files named `fallback-commitment.json` and `fallback-decisions.json.gz` before grading. Then run

```sh
python -m replaycheck.branch_stats --score --root runs/replaycheck
python -m replaycheck.branch_audit --root runs/replaycheck
```

Each history in `fallback-decisions.json.gz` records the four rows of decisions in the order specified in the plan. The last two fields in each decision give parent and candidate reference counts for all unprotected audit rows. A value of −1 means no old-task check was needed. The first ten fields and outcomes in `fallback-counts.json.gz` follow the primary format. In `fallback.json`, `old_rows` gives the number of earlier audit questions required per arrival if a policy checks only qualifying proposals. This excludes menu and current checks. The program computes both old counts for diagnostics. Measured wall time therefore differs from this evidence cost.
