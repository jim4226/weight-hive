# Check the comparison at equal weight norms

The [study design](design.md), [five frozen files and settings](../results/dose/lock.json) and executable runner were [published before scoring](https://github.com/jim4226/weight-hive/commit/cbc88ae22c1702b5a3bcf5afab19435acb0ed646). Run all commands from the repository root.

## Inspect the evidence offline

Python 3.11 or newer can check the data without installing packages.

```sh
python -I -S -O tools/audit_dose.py
python -S -O -m unittest discover -s tests -p "test_dose_record.py"
```

The first check hashes the public files, checks each group, independently sums the scores, and recomputes every interval from the [public measurements](../results/dose/summary.json). It does not run a neural network. The second command checks whether corrupted synthetic measurements are rejected.

Each `groups[domain]` array holds 23 records in order. Each of their 12 requests has a source indicator (`0` for unfamiliar, otherwise `1`, `2`, `4` or `8` for one of the four known sources), the unconditional nearest choice and the gated choice. A source indicator is never an input to the decision. For each method the four numbers under `metrics` give the total negative log probability across 96 targets in nats, top choices correct, mistakes fixed and correct answers spoiled relative to the base. The three `actions` counts are for the unchanged, shared and specialist choices in the hard feedback policy. The mean mixture weights are in that same order. A request starts with no accumulated loss.

## Repeat the model run

Use a fresh checkout. Install a suitable PyTorch 2.5.1 build first, then prepare the pinned model files and the two public archives. See the [Python manuals](../shelf/source.md) and [article source notes](../articles/source.md) for selection and attribution.

```sh
python -m pip install -r requirements.txt
python -m pip install pyarrow==21.0.0
python -c "from pathlib import Path; from hive.intent_data import BASE_URL, MODEL_DIR, MODEL_FILES, fetch; [fetch(BASE_URL + name, Path('assets') / MODEL_DIR / name, sig) for name, sig in MODEL_FILES.items()]"
python -c "from shelf.source import prepare; prepare()"
python -c "from articles.source import prepare; prepare()"
python -m unittest discover -s tests -p "test_dose*.py"
python -m dose.study score --assets assets --device cuda --pause 0.42 --thermal
```

The archived run used float32 on a laptop RTX 4060 with Python 3.11 and PyTorch 2.5.1+cu121. For CPU choose `--device cpu` and omit `--thermal`. The local output is `runs/dose/summary.json`. Identical restarts can reuse completed groups in `cache/dose/evaluation`. The runner refuses to overwrite a finished summary or mix groups with different run metadata. Do not run `freeze` to rescore. That was the one-time registration step.

Compare the new `summary` section against the published one. Tiny differences between kernels or environments can change scores at near ties. The offline audit deliberately pins the exact published record, so leave it in place.

## Rebuild the illustrated summary

The [PDF](../docs/decision-brief.pdf) is optional. With ReportLab 5.1.0 and licensed local copies of Georgia, Georgia Italic, Segoe UI and Segoe UI Bold, run `python web/brief.py --fonts /path/to/fonts --output my-brief.pdf`. The fonts directory defaults to the Windows system font directory. The graphics are vector drawings.

[What happened](README.md) · [Calculations](outcome.py) · [Weight updates and routing](engine.py)
