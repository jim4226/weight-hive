# How to reproduce Weight Hive

Start from the repository root. Use a fresh checkout for model reruns. The committed `results/` directory is the evidence for the original experiments. Write new results under `runs/`. Several commands refuse an existing destination so that two runs cannot be silently mixed.

## Repeated edits and specialist copies

The [preprint](../paper/weight-hive.pdf) follows three models through 55 binary tasks and five measurement points. From the repository root run `python -I -S -O tools/verify_preprint.py` with Python 3.11. It checks all nine releases, recomputes study results from counts, verifies the paper and checks the interactive reader without downloading weights. See [the full protocol and commands](../prospect/README.md) to repeat the forward passes, [the one-word extraction test](../fieldtest/README.md) to rerun the dialogue study, [the paired test](../paired/README.md) to score complete responses, or [the paper guide](../paper/README.md) to rebuild the figures, reader and PDF.

## Illustrated findings

[The three-page report](findings.pdf) reads the archived measurements. To rebuild it from the repository root, use ReportLab 5.1.0 with local Georgia, Georgia Italic, Segoe UI and Segoe UI Bold font files. Run `python web/findings.py --fonts /path/to/fonts --output my-findings.pdf`. The default font location is the Windows system font directory. The plots are vectors and the links lead to the individual protocols and results.

## Earlier studies

* [Skip a full local call](../interval/README.md#try-it) includes a two-class example, a NumPy implementation and a CPU benchmark.

* [Local specialist timing](../dispatch/README.md#verify-or-repeat) compares wall times with a native CPU implementation and checks every decision.

* [Keeping a learned fraction](../carry/README.md#reproduce) tests what part of a specialist's answer is reusable and when to ask again. [Open the budget report](call-budget.html) after saving the repository.
* [One-call copy](../relay/README.md#verify-or-rerun) includes a runnable NumPy demo and the tests that failed the quality targets.
* [Separate comment test](../single/README.md#check-it) covers the prospective score and the [offline calculator](when-to-learn.html). Running `node web/learn.test.cjs` compares all 404 slider scenarios with the raw group totals.
* [The stopping controller and the learned update](../handoff/reproduce.md) cover 1,057 simulated sessions, ordered feedback and two ways to update the weights.
* [Four simultaneous streams](../pulse/reproduce.md) checks rolling weight changes directly on Qwen, including both shared and specialist updates.
* [Declining earlier text](../veto/reproduce.md) tests choosing once or reconsidering a passage as actual tokens arrive.
* [Equal-size weight changes](../dose/reproduce.md) covers the matched experiment on later passages and the previous-token feedback rules.
* [Four specialists](../shelf/reproduce.md) includes an offline replay, a live check and the comparison with a text preview.
* [Anonymous requests](../blind/reproduce.md) removes the article ID and checks the cost of the actual chosen path.
* [Interrupted reading](../articles/reproduce.md) covers the calibration, causal comparison, physical weight check and interval replay.
* [Choosing where to put a correction](decide.md) includes a no-install calculator and [the interactive source](../web/write.py) for [the new report](when-to-write.html).
* [Repeating the reader study](../perspective/reproduce.md) covers personalization, testing identical updates in two locations and timing the decision.
* [Giving the refit its own specialists](../perspective/refit_results.md) tests stronger alternatives on the same judgments.
* [Cutting calls with the top three scores](../perspective/runner_results.md) includes a second native timing comparison.
* [Testing a banking edit outside banking](../forwarding/context_results.md) covers both the calibration and the separate text sample.

## The edit-or-call series

Open [the interactive decision report](when-to-call.html) from a local copy. It works without a network. Its controls recompute scores from archived decisions. See the individual guides to repeat each run on the original sources.

* [One business changes](../transfercase/README.md) tests whether the update travels to other settings.
* [Four languages](../scope/README.md) compares a shared correction, local calls and an answer table.
* [A fresh evaluation](../forwarding/README.md) measures how often the specialist can be skipped. It includes actual classifier timings.
* [Three decisions for each of 14 speech updates](../forwarding/speech.md) lets the same Qwen model choose where to install weights. [The placement census](../forwarding/enumeration.md) checks how much placement alone could improve the predictions.
* [Improving the proposed correction](../forwarding/refinement_results.md) compares a wider update with a fresh classifier. The [one-message demo](../forwarding/example.md) compares the same choices locally.
* [Interference](../forwarding/retention_results.md) compares edits that protect old services with edits that may change their responses. [Sensitivity weighting](../forwarding/curvature_results.md) also tests changes in next-token probabilities. [WikiText](../forwarding/prose_results.md) checks the same edit in the live model on ordinary text.

Run `python -I -S web/decision.py` to rebuild the page or add `--check` to verify it byte for byte.

## Inspect without a model

Open [lab.html](lab.html) in a browser. Its 40-visit experiment uses real signed calibration rows drawn from one simulated world. It runs entirely in the browser. The language tabs display saved results.

Run `python -I -S replay.py --verify` for a single offline check from the repository root. It verifies the score tables and report, then walks through the first specialist's recorded decisions. Use `python -I -S replay.py --tool 2 --every` to see every return to the second pair, including the cases the caller handled alone. The script never invokes a model.

These individual commands need only Python 3.11 and its standard library. They do not require NumPy or Internet access.

```sh
python -I -S tools/audit_scores.py
python -I -S tools/audit_direct.py
python -I -S tools/audit_replication.py
python -I -S tools/audit_routing.py
python -I -S tools/audit_oncall.py
python -I -S tools/audit_capacity.py
python -I -S tools/audit_choice.py
python -I -S tools/audit_rejection.py
python -I -S tools/audit_ridge.py
python -I -S tools/audit_reserve.py
python -I -S tools/audit_transfercase.py
python -I -S tools/audit_scope.py
python -I -S tools/audit_forwarding.py
python -I -S tools/audit_speech.py
python -I -S tools/audit_vote.py
python -I -S tools/audit_enumeration.py
python -I -S tools/audit_retention.py
python -I -S tools/audit_refinement.py
python -I -S tools/audit_curvature.py
python -I -S tools/audit_prose.py
python -I -S web/decision.py --check
python -I -S web/placement.py --check
python -I -S web/build.py --check
```

| Check | What it verifies |
|---|---|
| `scores` | Five CLINC studies, selection criteria and live references. The bootstrap uses a different random generator and allows a one-point difference at the interval endpoints. |
| `direct` | Binary tasks, random-run totals, gate continuity and the eight-shot comparison. Uses the stored confidence intervals. |
| `replication` | The MASSIVE results and shared example histories. |
| `routing` | Initial and final choices across mixed requests, including misroutes. |
| `oncall` | Each tool's creation time, predictions, request order and target hashes. |
| `capacity` | Both score tables under the equal-storage constraint and the byte counts. |
| `choice` | Every call selected from raw token scores, both menu orders and the edited and unedited answers. |
| `rejection` | All development selections, test predictions and success criteria. |
| `ridge` | Reuse of the exact stronger classifier, eight settings and development selection on the earlier sample. |
| `reserve` | Sample separation, the new comparison and the paired change counts. |
| `build` | Whether the included offline lab matches the archived results. |

These checks operate on recorded numbers. They do not invoke a model or establish independence of repeated test cases.

The interactive run has a separate check with Node.js, with no npm dependencies.

```sh
node web/engine.test.cjs
```

## Python environment

Recorded on Windows, Python 3.11.5, PyTorch 2.5.1+cu121, a laptop RTX 4060 and NumPy 2.4.6. The language model runs in float32. The controller, writer, transfer, recall and phone studies run on CPU. Install the matching PyTorch wheel for your OS and compute platform. The example below installs a CPU wheel. Use a Python 3.11 environment with the desired GPU wheel already installed for GPU runs.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python tools/check.py --code-only
python tools/check.py
```

The full command also reruns the synthetic streaming experiment and compares reference outputs. Exact checks on the tensors are sensitive to the math libraries, PyTorch build, number of threads and platform. Keep the CPU replay unoptimized by Python so its internal checks are active. The reported wall times include machine-specific variation. We paced longer GPU runs between batches to let the laptop cool. The pauses are outside the model and affect elapsed time.

## Call the smaller language tools

```sh
python -m hive.intent_data
python -m hive.online_data --device cpu --batch 16
python -m hive.play --warm 384 --query "What should the pressure in my tires be?" --query "Please change the voice to French"
python -m hive.play --warm 384
```

The first command verifies local SHA-256 checksums or downloads the pinned public CLINC data and Qwen checkpoint (roughly 1 GB). Loading uses Safetensors, local files and disabled remote model code. The second creates the language embeddings and synthetic anchors under `cache/online`. If this cache exists, skip the second command.

In the last command, enter an everyday question from the [twenty categories](online-protocol.md). Confirm a correct answer with `y`. Other answers discard the pending edit in the default mode. `:state` shows counts. To compare a warm start and a blank copy in one session, start with `python -m hive.play --warm 384`, then enter the following lines.

```text
:fork blank
:reset
:compare What should the pressure in my tires be?
:use main
:drop blank
:quit
```

A fork copies only 57,408 bytes of adaptive arrays. It keeps the parent classifier and Qwen shared. `:compare` encodes the query once and asks every copy without learning from it. `:undo` reverses the most recent accepted live update on the active copy. `:reset` clears that copy including any warm start. `:copies` lists the active copy and its neighbors. There is a six-copy cap and no disk persistence for this interactive feedback. The user controls these branches. The learned routing experiment is a separate test. Use `--tool vehicle` to inspect only four vehicle labels, `--no-guard` to permit protected answers to change, or `--warm 0` to start with no confirmed guesses. Explicit `--query` and forced-tool calls are read-only. Interactive visits update one example at a time. The scored experiments use blocks of 32. There is no API call, transaction or external action when an intent is selected. Avoid sensitive inputs.

## Recompute CLINC results

Use `--device cuda` for the recorded GPU configuration, or replace it with `--device cpu` throughout. A CPU rerun can be much slower. Generated examples and near-tied decisions can vary by device. These commands assume a fresh root, including no pre-existing `cache/online` if you run `hive.online_data`. Model and dataset checksums are recorded in [intent_data.py](../hive/intent_data.py).

```sh
python -m hive.intent_data
python -m hive.extract --device cuda --batch 24
python -m hive.evaluate --out runs/intent
python -m hive.live_check --assets assets --cache cache --device cuda --out runs/intent/merge.json
python -m hive.synthesize --device cuda --batch 16
python -m hive.calibrate --out runs/calibrated
python -m hive.online_data --device cuda --batch 16
python -m hive.online_eval --out runs/online
python -m hive.check_online --device cpu --out runs/online/live.json
python -m hive.holdout --device cuda
python -m hive.head_eval --out runs/heads
python -m hive.menus --device cuda --batch 16 --pause 0.4
python -m hive.coverage --out runs/coverage
python tools/audit_scores.py --results runs
python -m hive.flat --archive runs/coverage
```

The live checks temporarily add the update to the final down projection and restore the exact original values. Score-only checks use cached activations and the exact final normalization formula. A live check validates the implementation on sampled calls. It provides no independent accuracy estimate. The initial three-prompt cache under `cache/` contains files directly at its top level. The other experiments use subdirectories.

## Recompute the direct-edit experiment

The [direct protocol](../direct/protocol.md) is a new study on a separate corpus. It uses the same unmodified Qwen snapshot. A named tool here has only two possible answers. `direct.run` fetches the pinned Banking77 CSVs when necessary, saves and freezes all fitted choices under `cache/direct`, then evaluates all test pairs. It checks the actual model weight on each round, on an independently frozen editor comparison and during two test calls per pair. It accepts no executable text from the model.

```sh
python -m hive.intent_data
python -m direct.run --device cuda --pause 0.4
python -m direct.score --out runs/direct
python -m direct.diagnose --out runs/direct/diagnostic.json
python -m direct.context --device cuda --pause 0.4 --binary runs/direct --out runs/context
python tools/audit_direct.py --results runs
python -m direct.call --list
python -m direct.call --tool 0 --text "Can I get a refund for an item I returned?"
```

The last call uses the real local weights and prints the original and final choices. A tool can have zero edits when none of the candidates improved the gate. A prediction from this toy classifier has no authority to carry out an action. The random control gets eight attempts in each of two rounds, repeated in 100 independent runs. No system chooses the best of those 100 budgets.

## Test a self-chosen route

Run after `direct.run`, with the same model and software configuration. The first command verifies the 1,216 query IDs committed before any routing score was seen. The second builds the 38 tools and freezes their choices before requesting a route. The third counts misroutes as errors. The fourth checks the published decision table without model inference. The last command loads a local model and temporarily merges a single specialist chosen from the user's request. It prints both labels, including any disagreement. It takes no external action.

```sh
python -m routing.split
python -m routing.collect --device cuda --pause 0.4
python -m routing.score --out runs/routing
python -I -S tools/audit_routing.py --results runs
python -m routing.call --text "How can I ask a shop for a refund on an order?"
```

## Create a specialist on demand

After recording `routing`, use `python -m oncall.play` to open an empty bank. Enter short, public examples from the Banking77 domain. A specialist becomes available after the same unordered pair of top answers has appeared three times. It is eligible from the fourth occurrence. A second pass happens only when the nearest support example votes for the runner-up. The process keeps at most 16 temporary specialists and discards them at exit. The system prints labels and actions as JSON. `:quit` exits.

To replay the fresh sample, keep the existing `direct` and `routing` caches. Do not recreate the input lock. Run the collection step on the same device and environment as the previous two recording steps.

```sh
python -m oncall.split
python -m oncall.collect --device cuda --pause 0.4
python -m oncall.score --out runs/oncall
python -m oncall.verify
python -m oncall.verify --oncall cache/oncall
python -I -S tools/audit_oncall.py --results runs
```

The `oncall.verify` commands reconstruct the full weight change twice. They compare every byte of the original and compact representations on the 38 fixed tools and on the dynamically allocated ones. This is a check on the model edits. The separately collected training and diagnostic caches take more space than a deployed specialist.

Collection batches the independent first passes for speed, then replays each allocation in order. It also records hypothetical visits the extra vote would have skipped. The scorecard counts only the extra calls each policy would need. It reports tool creation separately. Each created tool uses 32 original support requests and two rounds of eight proposed updates. Per-query results omit the cost of this setup. The interactive path executes these operations as requests arrive.

## Let Qwen choose the tool

After preparing the original 16 tools, run `python -m choice.play --list`. To let Qwen choose one or fall back, try `python -m choice.play --query "My refund still has not shown up"` on a local CPU. This command needs the previous training and tool caches, without the new test labels or score tables. It prints choices in both menu orders and invokes the selected specialist only if the two adjusted choices agree. The underlying action is always text classification. No financial system is contacted.

The following commands recreate [the held-out selection test](../choice/protocol.md). Match the device used for the earlier tool bank. The initial recording includes 1,024 new messages, 2,048 model choices, two blank reference scores, batched general answers and every distinct requested second pass with both sets of weights. A completed block is reused on a restart if its recorded checksum matches.

```sh
python -m choice.split
python -m choice.collect --device cuda --pause 0.4
python -m choice.score --out runs/choice
python -I -S tools/audit_choice.py --results runs
```

The last command needs `runs/oncall/tools.csv` from the previous stream. The audit checks calls, agreement and the headline score directly from the recorded decisions and logits. Rerunning the GPU computation is a separate step. Single-message inference and large batches may differ on nearly tied scores.

## Learn from a rejection across 76 labels

Use the direct, routing and on-demand caches described above. The tool-choice data are excluded by the locked IDs. The new sample has its own cache, so recording the 1,024 choice messages again is unnecessary.

```sh
python -m rejection.split
python -m rejection.study record --device cuda --pause 0.4
python -m rejection.study score --device cuda --out runs/rejection
python -I -S tools/audit_rejection.py --results runs
```

Use the same interpreter and compute settings for recording and scoring. We hash the fitted float64 parameters before capturing new test representations. Different linear algebra implementations may give small numeric differences, particularly in the ridge solution. Cache replay requires the same hash. A fresh run uses its own cache and new output folder. The independent audit verifies the decisions and totals in an archive without needing weights or the encoder.

After the initial routing cache exists, run `python -m rejection.play` for a live demonstration with a local copy of Qwen. This starts at the original class weights. Give a public example. Enter `no` to discourage that guess for similar messages, `yes` to confirm or `skip` to leave the model alone. It shows the outcome again on the same example. This immediate replay tests mechanics and has no bearing on generalization. The demo updates after one question, while the study uses blocks of 32. Use `:undo` to reverse the most recent rejection, `:reset` to clear the session and `:quit` to exit. The program writes no user queries or adapted models to disk.

## Try the stronger starting classifier

After the rejection run, reuse its caches for the exploratory comparison. The reserve test uses new model reads on 2,327 separate messages. The model and data dependencies are the same as in the rejection study.

```sh
python -m rejection.ridge --out runs/ridge
python -I -S tools/audit_ridge.py --results runs
python -m rejection.reserve record --device cuda --pause 0.4
python -m rejection.reserve score --device cuda --out runs/reserve
python -I -S tools/audit_reserve.py --results runs
```

The ridge audit checks the earlier `runs/rejection/test.csv` too. Do not combine the exploratory and reserve scores. The former motivated the latter. The committed row manifests exist already, so no manifest creation step is needed.

## Test a second dataset

Run after `python -m hive.intent_data`. The recorder downloads the pinned MASSIVE archive (about 38 MiB), reads just the American English member and prepares normalized features without writing any model output to the public results folder. Each of three disjoint menus gets its own generated anchors. Use the same precision, generation seeds and batch sizes when comparing reruns. The recording step needs one Qwen checkpoint. The next two commands use only NumPy and the local caches. The final command independently checks the primary replication tables and the fixed-history diagnostic.

```sh
python -m replication.record --device cuda --pause 0.4
python -m replication.study --out runs/replication
python -m replication.collector --out runs/collector
python -I -S tools/audit_replication.py --results runs
```

## Compare equal storage

With both sets of menu caches prepared, run `python -m capacity --out runs/capacity`. The default reference directory reads the archived CLINC coverage and MASSIVE frozen collector predictions. Use `--reference runs` to check against freshly generated equivalents. Verify the new tables with `python -I -S tools/audit_capacity.py --results runs` after preparing both reference studies there. The [fixed budget](../capacity/protocol.md) is 57,408 additional bytes per menu. The [results](../capacity/README.md) separate accuracy by label from accuracy by request.

## Test missing and noisy feedback

After `hive.menus` and `replication.record`, the following CPU commands check every original prediction for the three shared policies and reproduce both [stress tables](../stress/README.md). They require the original model feature caches. Use `runs` instead of `results` to check a locally regenerated prediction file against its corresponding feature cache, and omit `--verify` to print scores without comparing to the original TSV.

```sh
python -m stress --corpus clinc --cache cache/menus --reference results/coverage/predictions.csv --verify
python -m stress --corpus massive --cache cache/massive --reference results/replication/predictions.csv --verify
```

## Recompute the smaller studies

These studies do not use Qwen. The first four create synthetic data locally. See their individual READMEs for the per-seed findings and timings.

```sh
python micro/experiment.py --json
python micro/linear_control.py
python -m transfer.experiment --out transfer/replay.json
python -m recall.experiment --out recall/replay.json
python stream/verify.py
python stream/fair.py --verify
python stream/browser_sample.py --out sample.json
python field/study.py --cache cache/hapt
python -m field.returning --cache cache/hapt --verify
```

The first field command verifies or fetches the UCI HAPT archive (about 76 MiB) and prints fresh scores. The 12 feedback windows per new participant come from different recordings than the evaluation windows. The final command reuses that cache to perform the paired history intervention on 630 query windows. No health or rehabilitation decision is being made.

## Files, cost and boundaries

* Model and data files are separate downloads. Keep `assets/`, `cache/`, virtual environments and local experiments private. Local activations, generated text, temporary checkpoints and user-entered feedback are outside the source archive.
* Archived text-classification results contain label names, row identifiers, decision codes and scores. The browser includes a synthetic example, with no natural-language dataset rows embedded. The license links and citations are in [the data notes](sources.md).
* Rebuild the standalone report with `python web/build.py`. Its source uses no framework, server, analytics or network requests. It reads the checked-in score tables. Compare an alternate run under a fresh working copy before replacing reference artifacts.
* The scripts never accept executable model output or overwrite the downloaded checkpoint. Only use trusted local caches. A checksum detects accidental changes against a recorded digest. A writable local cache is not an authorization boundary.

## Four specialists, 198 manuals

Run `python -I -S tools/audit_service.py` for the archived study, call-matched diagnostic, and live trace. Explore individual decisions with `python -I -S shelf/play.py --group 1 --mode chosen` or the [offline replay](who-inherits.html). See [the setup](../shelf/reproduce.md) to refit and run Qwen.
