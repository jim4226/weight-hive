# Test and fork

Can a model tell when its latest correction belongs in the shared weights? The experiment offers a model a reversible weight change, lets it choose who inherits it, tests the choice a second time and tracks the effects through 44 tasks. All paths start with the same checkpoint.

[Preprint](../paper/weight-hive.pdf) · [Experiment plan](protocol.md) · [Additional model](scale.md) · [Paired-display test](pairs.md) · [Next-token check](plain.md) · [Task catalog](../results/prospect/tasks.json) · [Stored counts](../results/prospect/)

A [separate follow-up](../fieldtest/README.md) removes the two answer letters and limits the private bank during training.

## Read one decision

Imagine the current model gets 7 of 16 new questions right and passes 10 out of 16 replay checks. A candidate would get 11 new questions right but only 8 old ones. The model considers the following totals.

| Operation | New | Replay | Total |
|---|---:|---:|---:|
| Keep the parent | 7 | 10 | 17 |
| Write to the parent | 11 | 8 | 19 |
| Keep the edit in a specialist | 11 | 10 | 21 |

This is an illustrative calculation. In the actual study the model receives totals with operation names, then votes across six assignments of digits to operations. The arithmetic control picks the maximum directly. A separate block tests whether to accept the choice. A failed check discards the proposal. A keyed specialist inherits a snapshot of the edited parent. Later parent writes cannot overwrite that snapshot.

The most important measurement is accuracy on the same 11 new tasks after 0, 11, 22, 33 and 44 opportunities to learn. Old tasks are scored on different questions, including after all later decisions. A classifier can improve on those requests without improving on new ones.

## Verify with just Python

From the repository root with Python 3.11, run

```sh
python -I -S -O tools/audit_prospect.py
```

This reads the recorded counts and verifies source digests, study schedules, action and veto rules, paired contrasts, task bootstrap intervals, drift accounting and replay record provenance. It cannot independently regenerate the original prompts or model predictions. The score files contain no example texts, weight vectors or per-example keys.

## Run a fresh local study

Use a fresh checkout, Python 3.11 and a CUDA device supporting native bfloat16 for the additional model. Install the pinned packages in [requirements.txt](../requirements.txt) including a CUDA build of PyTorch. The study used PyTorch 2.5.1+cu121. The catalog fetch also requires `requests` (tested with 2.34.2). Downloads include about 4.8 GB of public checkpoints plus data. Allow extra space for temporary files and local arrays. Review the source terms in the [catalog](../results/prospect/tasks.json). Some tasks have noncommercial or share-alike terms. Consult the original providers for access to their materials.

```sh
python -m prospect.reproduce fetch
python -m prospect.reproduce capture
python -m prospect.reproduce predict
python -m prospect.reproduce replay
python -m prospect.reproduce seal
python -m prospect.reproduce grade
```

* **Fetch** verifies published model digests and downloads the 60 pinned task files. It builds the split, including the separate final answer key. To independently repeat the larger screen, use `python -m prospect.fetch --catalog` followed by `python -m prospect.tasks --catalog` and compare the resulting `cache/prospect/split/tasks.json` with the tracked catalog.
* **Capture** stores the input and residual at the final feedforward projection, with both answer orders. Neither this stage nor the learner opens the final key. The five development tasks are unnecessary to reproduce the scored study. For development-only checks see `python -m prospect.capture pilot`, `python -m prospect.second pilot --device cuda` and `python -m prospect.pilot qwen`.
* **Predict** runs the two-demonstration prompt control, then the paired trajectories and their shadow predictions. A final pass fits the two-display variants, reconstructs the weights for three original policies from their actions and checks both answer orders at identical weights. Local checkpoints live in `cache/prospect/`. Retry the same command after an interruption. Do not mix files from different code or hardware configurations.
* **Replay** changes real parameters temporarily on the first scheduled trajectory for two policies, then verifies exact restoration. It writes fresh summaries under `runs/prospect/`. Numerical differences from activation replay are reported. The size check isolates effects of reshaping a bfloat16 batch.
* **Seal** writes three files of prediction hashes under `runs/prospect/`. Archive these before scoring. Replay and seal deliberately refuse to replace prior outputs.
* **Grade** checks all three hash sets and reads the key. It produces counts and tables beside the local commitments. Compare those summaries to the [published records](../results/prospect/). Hardware and kernels can change floating-point reductions and choices near ties. No individual rerun has to match a hash produced on a different machine.

The model runs use local checkpoints after the fetch. The code never executes instructions found in a task. The driver runs the Python modules in the foreground. For the longer forward passes, `HIVE_PAUSE` (seconds) and `HIVE_TEMP_C` (a pre-batch threshold requiring `nvidia-smi`) enable optional pauses in the loaders that call `pace.throttle`. The original first-family capture is unchanged and does not use that helper. No system settings are modified.

The optional **plain text check** requires PyArrow 21.0.0 in addition to the packages above. After sealing the other experiments, run `python -m prospect.reproduce plain`. This downloads the pinned manual and WikiText archives if needed and scores the model on CPU over the full vocabulary. The input positions, prior-study overlap and measured quantities are specified in [plain.md](plain.md). The checked and self-taught paths all use the committed deployment decisions. No later answer influences their weight choices.

## Data layout

All quantities here are integer counts unless indicated. The two model IDs in the original protocol are `qwen` and `smol`. The separate size check is `large`. `plan.runs()` gives the exact order of the 80 rows per model, with no seed or orientation filtering. Task keys 5–59 use the same position in the public task list.

| File suffix | Structure |
|---|---|
| `-counts.json` | `controls.correct` is indexed by display, static control and task. In each run, `panel` is policy × checkpoint × 11 tasks including the extra bias control. `old` is policy × stage × 44 tasks. Each entry counts matches out of 48. |
| `-probes.json` | The 10 fields of `decisions` are the suggested and deployed action, then two sets of four passes for probe and audit. Each set records current key before/after and replay before/after. `limits` flags capped updates and `shadow` contains the comparison vote for the trained decision policy. |
| `-stats.json` | The complete output of [analysis.py](analysis.py), including paired uncertainty, individual fold estimates, action frequencies and the same-weights reversal checks. |
| `-paired-counts.json` | The additional [same-state study](pairs.md) records scheduled and paired correct counts, four deployment rules, changes between zero, one and two right displays, teacher agreement and hybrid scores. |
| `-paired-stats.json` | [Summaries](paired_summary.py) including scheduled accuracy, matched comparisons, swap diagnostics and the teacher decomposition. |
| `-physical.json` | Live installation, restoration and discrepancy counts for sampled tasks on fold 0, seed 0 and the initial option order. |

The five `old` stages are pre-decision, immediate, final, final on the opposite order and both final readings correct. `effects` reports the change from the current parent to the candidate in correct answers for the new key, the sum over earlier exposed keys, their count, and the sum over the untouched panel. These are signed one-step changes for the checked policy. Only a shared write applies the latter two changes. The offline verifier compares their cumulative effect to the observed changes after deployment.

[The task table](../results/prospect/by-task.csv) has one row per model and source. Every score column holds a number correct. Divide `new_*` by 768 (16 appearances × 48 inputs) and `return_*` by 3,072 (64 × 48) to obtain accuracy. The same questions recur. `new_checked_0` is the unedited score. `new_checked_44` is its matched endpoint. `new_distill_44` is the two-view voter's result. `return_checked_before`, `return_checked_after` and `return_checked` give the three return stages. Fold numbers in this file are one-based. `python -I -S paper/export.py --check` independently redoes the main and two-view intervals using integer counts.

The [decision table](../results/prospect/by-policy.csv) describes 3,520 proposals per model and policy. This supplementary breakdown was added after inspecting practice counts. The `check` column defines a pass. A reference pass agrees with the supplied answer, an agreement pass stays consistent when the answers trade places, and a teacher pass matches the frozen model's two-display decision. Only the first is a count of correct answers. Divide `audit_parent` and `audit_edit` by `new_questions` for the second check’s current-task pass rate. `veto_new` counts rejected changes that failed to improve the current task. `veto_replay_after_gain` counts the remaining rejected shared writes. Fixed and unchecked policies can log these observations without using them.

## Additional checks

Run `python -m prospect.arrival` to compare first encounters during the stream with the untouched panel. It uses the original forecasts made with the parent before each decision. Within each block of 11 arrivals, pair each score with its same-task and same-display starting accuracy and give all 55 tasks equal weight. Every task occurs in each block in 4–28 runs. The [calculation](arrival.py) was added after seeing practice decisions and checking the schedule, before opening the main grading key. The fixed-panel criterion stays unchanged.

Run `python -m prospect.matched` once the score and probe files exist in `runs/prospect/`. Each cell of [the matched comparison](matched.md) changes the action on one observed trajectory step. The arithmetic control also has an independent full rerun in the main study.

For the post hoc batch investigation run `python -m prospect.layout --all`. It checks installed weights in the original twelve-row batches and in the smaller physical replay batches. This command requires matching the original released trajectory hashes. First run `python -m prospect.reproduce replay`. A hardware change that affects a recorded choice or activation can break the exact-match requirement. Use the existing [summary](../results/prospect/layout.json) for an offline inspection. The [outside exam](../beyond/README.md) can use new local prediction records.

## Limits

The model chooses deployment, and an analytic solver proposes the direction and magnitude. The action menu and acceptance criteria are fixed. The main checks need labeled examples. The agreement and self-labeling variants exercise weaker information conditions within a deliberately balanced task collection. A task key is supplied on every return visit. None of these choices demonstrates that a general assistant learns to retrieve specialists or improves indefinitely.
