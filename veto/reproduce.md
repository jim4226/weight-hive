# Reproduce the decision to use a passage

The [protocol, seeds and comparison code](https://github.com/jim4226/weight-hive/commit/90f1a9fe1f2e26a160bf35ea3298441939e26c94) were public before we generated any scores. The [streaming implementation](online.py) came later as an independent check on the calculation.

## No dependencies

Run these from the repository root with Python 3.11 or later.

```sh
python -I -S -O tools/audit_veto.py
python -I -S -O tools/audit_streaming.py
```

The first command checks the locked files, the order of all 432 source assignments, the seven candidate outcomes per request, the rules for using an earlier passage, the evidence for four mixtures, and all confidence intervals. It does not need the underlying text, weights or a GPU. See [the probability identity](research.md) for which totals can be checked algebraically.

The second checks all 108 batches of streamed comparisons against their code and input fingerprints. It reports discrepancies separately for top choices, routing decisions and loss. Both checks use only the Python standard library.

## Fresh model run

Use the [same setup and asset preparation](../dose/reproduce.md#repeat-the-model-run) through the two `prepare()` calls. The two source archives are the [Python documentation](../shelf/source.md) and [WikiText-2 raw training split](../articles/source.md). Earlier model experiments need not be repeated. From a fresh checkout run

```sh
python -m unittest discover -s tests -p "test_veto*.py"
python -m veto.study score --assets assets --device cuda --pause 0.48 --thermal
python -m veto.stream --assets assets --device cuda --pause 0.75 --thermal
```

Use `--device cpu` without `--thermal` to run on CPU. Network access is needed only for downloads. The scoring command checks the source and code hashes, then produces `runs/veto/summary.json`. The streaming command independently predicts with growing attention caches. It also regenerates batch predictions for each group and checks them against `results/veto/summary.json` before comparing individual predictions. Use the published dependencies and device family for the strict comparison. A different backend can legitimately produce small floating-point differences near ties. The stream summary is `runs/veto/stream.json`.

Both commands resume at group boundaries when repeated with the same inputs and leave finished runs untouched. Use a fresh checkout for another trial. The timing pauses make the two commands unsuitable as speed tests. Thermal checks read the GPU sensor and do not change device settings.

## Reading one row

In `results/veto/summary.json` pick a domain under `groups`, a group and a request. History numbers are 1 to 4 in enrollment order. Zero in `owner` means the earlier sources do not include this document. The model never sees this number. `nearest` is chosen by the similarity of the unmodified model’s activations. `best` indexes the largest of four visible-prefix benefits in `gains`. A positive value means that history helped on the 31 already visible transitions.

* `options` stores the base, shared edit, specialist and the four candidate passages. Each cell lists total loss in nats, correct top predictions, fixed mistakes and spoiled predictions across 96 targets. `metrics` stores the same four measurements by policy.
* `start` is the initial mass of the selected history under `revisit`. `mass` is the mean probability assigned to text under `revisit`, `nearby`, `all` and `all_routes` respectively. A low mass is still a full prediction in a probability mixture.
* `picked` counts how many times the hard per-token rule preferred that history. `switches` counts changes inside the request. `extra` counts steps needing two continuations under the stopping policy. In `final`, zero means the plain route, a positive value identifies a history, and −1 means it never committed.
* The results preserve observations only at request level. The implementation comparison reports aggregate disagreements and largest differences. There are no raw passages, individual token predictions or checkpoints in the public record.

[Decision rules](design.md) · [Mixture calculations](rules.py) · [Numerical results](README.md)
