# Check the reader experiments

## Offline verification

Run these from the repository root with Python 3.11 or newer. No packages or network connection are needed.

```sh
python -I -S -O tools/audit_handoff.py
python -I -S -O tools/audit_metastep.py
python -I -S -O tools/audit_single.py
```

The checks verify archived hashes, source links and code, validation choices, the earlier reference counts, assignment weights, identities such as hits gained minus lost, and the reported paired intervals. They recalculate from group aggregates. They cannot regenerate individual ratings or verify a new model run from those aggregates.

[Session data](../results/handoff/summary.json) · [Learned update data](../results/metastep/summary.json) · [Separate sample](../single/README.md)

## Run the research code

For just the small [session example](README.md#use-the-controller), install NumPy. To refit, use the repository environment, the [reader data and feature setup](../perspective/reproduce.md) and the [cross-fitted classifier](../perspective/refit.md#replay). This requires Qwen, three GoEmotions CSVs and local intermediate arrays. The public record contains no original text, individual labels, reader coefficients or checkpoint. The data license and preprocessing are in the [source notice](../perspective/source.md).

From a checkout with those matching private caches, run the following commands in order.

```sh
python -m unittest discover -s tests -p "test_handoff*.py"
python -m handoff.study freeze
python -m handoff.study score
python -m unittest discover -s tests -p "test_metastep*.py"
python -m metastep.study freeze
python -m metastep.study score
```

The original controller freezes a static share and learning rate using only validation. The learned controller trains on CPU through 64 epochs, then selects among seven checkpoints per candidate. The source files, fixed schedules and fitted matrix fingerprints are locked. A second NumPy implementation checks each selected validation loss independently of automatic differentiation.

## Exact runs and new runs

A `freeze` writes the candidate under `cache/<study>/lock.json`. A `score` reads the published `results/<study>/lock.json`. Compare these before starting. The scripts do not automatically replace the published reference. Scoring requires matching earlier records, including private byte fingerprints for the referenced features and fits. A different software version, hardware backend or numerical order can legitimately change these. For an independent rerun with different hashes, work on an isolated copy and keep each earlier study's new records and caches together, in dependency order. Preserve the published baseline separately. Never treat a new numerical run as an exact reproduction just because the headline scores round to the same value.

## Read the tables

The `right` arm uses one assignment per judgment. The `wrong` arm sums 66 alternatives in the raw group records. To compare mean losses, counts or rates at different assignment reliabilities, first divide the wrong totals by 66. At 50% reliability, take the arithmetic mean of those scaled values and the right totals. Fractional hits are expected counts under the assignment model.

The first archive gives five values per method and interval in order. They are total negative log probability, correct answers, repairs, spoiled answers and calls. The learned update archive retains the first two and the last one. In a paired contrast, positive values mean less loss, greater accuracy and fewer calls, respectively. The last two use percentage points.
