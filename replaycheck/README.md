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
