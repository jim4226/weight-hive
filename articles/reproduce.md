# Interrupted reading, step by step

The [protocol](protocol.md), [calibration grid and policy hash](../results/articles/lock.json) and all evaluation code were [published together](https://github.com/jim4226/weight-hive/commit/5e359d095c7818f2bdaddaf21f36c349b2e8b831) before the final run. Work at the repository root. You can inspect our decisions and all reported outcomes without a checkpoint.

## Check the archive

```sh
python -I -S -O tools/audit_articles.py
python -I -S web/read.py --check
node web/read.test.cjs
```

Only the last command needs Node. The first check uses the standard library and compares the archived hashes, counts, action logic and arithmetic. To recalculate the paired intervals as well, use an environment with NumPy and run `python -I -O tools/audit_articles.py --exact`. To see the comparisons interactively, open [the standalone HTML report](../docs/when-to-read.html) offline.

The aggregate record has one element per four-article group. `history` holds the three block-two losses used for the first decision. `turns` holds the two scored rounds. Each method has four numbers per round, in order.

1. Summed negative log probability of 384 tokens, in natural logs.
2. Number of correct top choices.
3. Number of correct choices where the original short-context model was wrong.
4. Number of wrong choices where that original was correct.

The third number minus the fourth must equal the change in the second. The block-level selector also has to copy all four values from an available action chosen on earlier evidence. No one can establish the underlying model behavior from the aggregate checks alone.

## Run the experiment on your own hardware

Use a clean Python 3.11 environment, install a suitable PyTorch 2.5.1 build first and then use these commands. The tested GPU runtime was PyTorch 2.5.1+cu121. CPU has the same interfaces and can take considerably longer. Network access is needed only for dependency and asset preparation. The model loader checks a pinned revision and runs without remote model code. `hive.intent_data` also prepares an intent dataset for other experiments. Its examples never enter these language scores.

```sh
python -m pip install -r requirements.txt
python -m pip install pyarrow==21.0.0
python -m hive.intent_data
python -c "from articles.source import prepare; prepare()"
python -m unittest discover -s tests -p "test_article*.py"
```

Run both searches on the 64 development articles. The second command also collects the causal predictor features. The third writes `cache/articles/final/lock.json` and its matching local `policy.json`. User-specific hardware and math libraries can give different hashes. The check stops if the selected strength or cache setting changes. Report such a change as a different experiment.

```sh
python -m articles.calibrate --assets assets --device cuda --pause 0.4
python -m articles.extend --assets assets --device cuda --pause 0.4 --dest cache/articles/final
python -m articles.study freeze
python -m articles.study score --assets assets --device cuda --pause 0.65 --thermal --lock cache/articles/final/lock.json
python -m articles.physical --assets assets --device cuda --pause 1 --lock cache/articles/final/lock.json
```

For CPU, replace `--device cuda` with `--device cpu` and omit `--thermal`. For an NVIDIA run, the thermal option reads the temperature from `nvidia-smi`, pauses at 76 °C and stops if the device stays warm. No hardware settings change. The study uses a single device, subgroup size four and three math threads in our run.

Use a fresh workspace for a new calibration. The commands refuse to overwrite final artifacts. Interrupted scoring can continue with the same recipe, cached policy and runtime by rerunning the score command. Completed group records live in `cache/articles/evaluation`. Each carries the lock hash. Results go to `runs/articles`. The public archive stays unchanged.

```sh
python -c "import json; from pathlib import Path; d=json.loads(Path('runs/articles/summary.json').read_bytes()); print(d['comparisons']['local_over_shared'])"
```

The physical check independently builds the full change and merges it into the final feed-forward weight. It compares all third-block positions for the first eight evaluation articles with the factorized computation and checks exact restoration. Floating point precision and ties can affect the last digits and even some top choices. It is a spot check of the execution path. Do not count these as new observations.
