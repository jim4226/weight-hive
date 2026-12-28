# Replay or rerun the four-specialist study

The [study plan, before evaluation](https://github.com/jim4226/weight-hive/commit/14ec185c1f58ec343cf9b2325930f07bf0e2d888) fixes the selection, update, controls, analyses and intervals. The [service check](https://github.com/jim4226/weight-hive/commit/1b0201800cb93a044792f2aaf0eb22ec5bc719a9) followed the initial results.

## Without a model

Run at the project root with Python 3.11. None of the Python commands below require external packages. The service audit includes the full shelf audit.

```sh
python -I -S tools/audit_service.py
python -I -S shelf/play.py --group 1 --mode chosen --request 1
python -I -S shelf/play.py --group 1 --mode manual --write A,C
python -I -S shelf/play.py --group 33 --mode online
python -I -S web/shelf.py --check
node web/shelf.test.cjs
```

The last command is optional and uses Node. Open [who-inherits.html](../docs/who-inherits.html) locally for the graphical replay. It needs no server. Replay uses actual group observations and cannot score a new document.

[One archive](../results/shelf/summary.json) holds 33 groups of twelve requests each. The four learned corrections are bits 1, 2, 4 and 8. A placement of −1 bypasses all changes. Zero allows calls only. Fifteen installs all changes. The `weights` table holds each request's results for all 16 effective subsets, including the unmodified model at index zero. The `text` table has five columns, with no passage followed by passage A, B, C and D. Each cell contains summed loss, correct predictions, newly correct predictions and previously correct predictions lost. Each request has 96 scored targets. The `owner` field is zero for unfamiliar manuals. See the [full selection rule](design.md).

The offline audit validates the frozen implementation, source order fingerprint, validation decisions, full-feedback decisions, counts and intervals. It cannot reconstruct neural activations or independently recover the text matches without the model.

## Run on a local checkpoint

Use a clean Python 3.11 environment. Install a PyTorch 2.5.1 build for your hardware first. We used CUDA 12.1 and one RTX 4060 Laptop GPU. The package setup and two data preparation commands use the network. The previous article experiments need no local rerun. The model script below downloads only the files for the pinned Qwen checkout and checks each digest.

```sh
python -m pip install -r requirements.txt
python -c "from pathlib import Path; from hive.intent_data import BASE_URL, MODEL_DIR, MODEL_FILES, fetch; [fetch(BASE_URL + name, Path('assets') / MODEL_DIR / name, sig) for name, sig in MODEL_FILES.items()]"
python -c "from shelf.source import prepare; prepare()"
python -m unittest discover -s tests -p "test_shelf*.py"
python -m shelf.study score --assets assets --device cuda --pause 0.45 --thermal
python -m shelf.serving_trial --assets assets --device cuda --pause 0.40 --thermal
```

For CPU, set `--device cpu` and omit `--thermal`. The GPU check reads the temperature sensor without writing device settings. The release archive and checkpoint must pass their respective integrity checks. Local outputs live under `runs/shelf`. The study runner resumes complete groups in `cache/shelf/evaluation` when rerun with identical settings. Use a new checkout for a fresh run. The live replay deliberately starts from an empty state and does not resume. Individual floating-point scores can vary by backend.

Two earlier scalar cutoffs are recorded in [the lock](../results/shelf/lock.json). Our lock creation checked them against the original local [blind calibration](../blind/reproduce.md). If re-deriving the cutoffs for research, run that calibration first. Scoring from the public lock skips that step.

[Source and attribution](source.md) · [Physical replay](service.md) · [Results](README.md)
