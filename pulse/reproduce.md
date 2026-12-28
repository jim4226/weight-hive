# Repeat the four-stream comparison

[Code frozen before evaluation](https://github.com/jim4226/weight-hive/commit/ea39b534cef1a4956588606425d9b685b4b1a6a6) · [Protocol](design.md) · [What a result means](research.md)

## Check the arithmetic locally

Run from the repository root with Python 3.11 or later.

```sh
python -I -S -O tools/audit_pulse.py
```

This checks the recorded data hashes, update code, group sizes, route eligibility, repaired and spoiled counts, three-way mixture identity, selected physical probes and paired comparisons. It reruns the reduction, including resampling. The underlying text, model and GPU are unnecessary. A verifier of archived scores cannot establish that the original forward passes happened or certify what the model would do on new data.

## Run Qwen again

Use a new checkout and the [setup commands](../dose/reproduce.md#repeat-the-model-run) through the two `prepare()` calls. The assets are Qwen2.5-0.5B-Instruct, [Python documentation](../shelf/source.md) and [WikiText-2](../articles/source.md). No earlier benchmark run is required. Expect sizable compute and memory demands. CPU is supported with `--device cpu` and no `--thermal` flag.

```sh
python -m unittest discover -s tests -p "test_pulse*.py"
python -m pulse.study score --assets assets --device cuda --pause 1.85 --thermal
```

The public `results/pulse/lock.json` is the registration. Use `score` directly. `freeze` only creates a local registration for a new experiment. Use an untouched checkout to reproduce these results. The model runner checks fingerprints and data sizes, writes only local files under `cache/pulse` and `runs/pulse`, and resumes by completed batches. Temperature monitoring pauses between bursts of computation. There is no adjustment of device settings. Differences in GPU, libraries or backend can move scores near a tie. Compare numerical results from `runs/pulse/summary.json` before interpreting a file hash change.

## Read one group

In the [archive](../results/pulse/summary.json), `groups.manuals[0]` contains the first four documents. Its `full` and `reset` records score exactly the same tokens. Each contains the following entries.

* `metrics` gives total negative log probability in nats, top predictions correct, errors fixed and new errors, in that order. Each method faces 1,152 predictions per group.
* `losses` gives four rows of three totals for the unmodified, shared and local models. `actions` counts which of those the leader rule would use before each reveal. `posterior` gives their summed probability weights across 288 forecasts per lane.
* `route` gives the specialist index chosen from the visible prefix for each later segment. The correct index is the row number, starting at zero.
* `checks` is stored outside the group table. Each entry gives the prediction index, whether earlier text was visible, the update kind (1 shared or 2 specialized), maximum absolute residual difference, maximum absolute log probability difference and top-token agreement.

The record contains aggregate scores and numeric route labels. Text, token IDs, gradients, checkpoints and actual correction factors stay out of the repository.
