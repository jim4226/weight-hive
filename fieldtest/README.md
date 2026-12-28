# Can the model extract a word with no answer menu?

[Study plan](plan.md) · [Data manifest](inputs.json) · [Results](../results/fieldtest/) · [Source credits](../docs/sources.md)

Each question gives a request and a field description. Every output token competes, including those outside the request. We compare the highest-scoring token with the exact annotated word. The selection process restricts the dataset to one-token answers. This custom test does not evaluate a complete generated reply.

In each run we train on 12 service domains and repeatedly test on the remaining four. We repeat the experiment with both Qwen sizes. The private bank has room for four domains. Each saved specialist preserves the current shared edits as well as its own. A fifth private write evicts the oldest entry. We count which old requests lose a specialist during both checks. One comparison gives the model enough room to save all 12.

## Offline count checks

Use Python 3.11 at the repository root. No data or models are needed.

```sh
python -I -S -O tools/audit_fieldtest.py
```

Each of [qwen.json](../results/fieldtest/qwen.json) and [large.json](../results/fieldtest/large.json) contains a summary and 16 runs. Domain indices refer to `domains` in the [manifest](inputs.json). Each arm has the following fields.

* `new` counts correct answers by wording, checkpoint and held-out domain in ascending order. The five checkpoints follow 0, 3, 6, 9 and 12 opportunities to change weights. Each count is out of 32.
* `end` counts correct answers by wording and by the run's domain order on return, again out of 32. Original descriptions precede reworded descriptions in both arrays.
* `trace` gives the vote and action followed by two blocks of five counts. Actions 0, 1 and 2 mean keep, share and fork. For the probe then the audit, the columns are current correct before and after, prior correct under keep, prior correct under share and prior correct under fork. There is no trace for frozen or in-context controls.
* `saved` in the summary counts retained private weight states. The examples control stores labeled pairs.

The [extra counts](../results/fieldtest/overlap.json) distinguish whether the target token occurred in any of the 576 practice labels available in that run. They use the original description and include repeated presentations under four histories. The [physical check](../results/fieldtest/physical.json) compares replayed predictions with directly installed edits. The verifier checks count consistency and digests. It cannot recreate raw predictions.

## Run the models

Use a clean checkout with Python 3.11, the [pinned packages](../requirements.txt), CUDA and a device with native bfloat16 support. Review the [Google and Qwen terms](../docs/sources.md) before fetching. The first command downloads just the smaller Qwen checkpoint. The next commands fetch the larger checkpoint and the original dialogue release. Files stay in `assets` and `cache`.

```sh
python -c "from pathlib import Path; from hive.intent_data import BASE_URL, MODEL_DIR, MODEL_FILES, fetch; [fetch(BASE_URL+n,Path('assets')/MODEL_DIR/n,h) for n,h in MODEL_FILES.items()]"
python -m prospect.scale fetch --assets assets
python -m fieldtest.data prepare
python -m fieldtest.data verify
python -m fieldtest.run register
python -m fieldtest.run predict --model large --assets assets
python -m fieldtest.run predict --model qwen --assets assets
```

The runner checks the original protocol and data digests before inference. For interruption recovery use the same command and environment. Practice and final questions are encoded in separate batches. The data builder creates a separate scoring file. The prediction code never loads it. For efficiency, the program prepares examples and tests first edits for every domain before splitting the runs. Each run receives practice labels for its own twelve domains alone. The physical check tests eight examples after an initial write, with a separate restoration check after each domain. It does not cover the accumulated edits or the decision logits. Repeated tests can reuse earlier replay examples. Use one software and hardware configuration per checkout, as the feature cache does not record the platform.

Use the following commands for an exact replay.

```sh
python -m fieldtest.run verify
python -m fieldtest.grade --check
```

Floating-point or platform differences can change a vote. For an independent replication, start a separate checkout and move its published `results/fieldtest/commitment.json` to a backup outside that checkout. Leave the protocol intact. Once both models finish, run `python -m fieldtest.run seal` there to record that machine's forecasts, then `python -m fieldtest.run verify`. Preserve the hashes before scoring with `python -m fieldtest.grade`. This writes new summaries in `runs/fieldtest`. Compare them with the published tables. The public offline verifier always targets the original release.
