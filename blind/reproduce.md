# Reproduce the anonymous-request test

Use the root of the public repository. There are three levels of verification.

## Check aggregate consistency, no dependencies

```sh
python -I -S -O tools/audit_blind.py
python -I -S -O tools/audit_blind_timing.py
```

The first command checks the lock, the ordered owner mask, all 22 methods and 34 comparisons, gains on returning and unfamiliar text, call counts, break-even shares and bytes. The second checks whether the timed requests match the corresponding scoring requests and whether the live merge restored the model. Neither command recovers private inputs or retimes a GPU.

## Replay the intervals with NumPy

```sh
python -I -O tools/audit_blind.py --exact
```

For every block the [public archive](../results/blind) contains sums over 96 predictions. Each `scores` entry is an array of total loss, number correct, repaired top choices and spoiled top choices relative to the unchanged model. A boolean `votes` entry records each rule's decision. Evaluation uses the `returning` flag for subgroup totals only.

All reported intervals resample 77 article pairs as intact units with seed 510414. The random-call comparator uses the analytically expected result of choosing a uniformly random subset of equal size. Its call rate is recalculated within each bootstrap sample. Reported differences are positive if the first policy does better. The primary contrast is `chosen_over_fixed` in nats per token.

## Run the actual model

Start with the [article setup](../articles/reproduce.md) through `python -m articles.study freeze`, including both development passes. This recreates the earlier trained memory rule. You do not need to run the 384-article evaluation. Keep all private files in the ignored folders. The [two stages](https://github.com/jim4226/weight-hive/commit/1a075f79205e30e2def054bab4f8c39127c88910) were separated by an explicit [decision lock](https://github.com/jim4226/weight-hive/commit/63330539fee5c3ece3500e8a8b80afdf1deb53b6).

```sh
python -m unittest discover -s tests -p "test_blind*.py"
python -m blind.calibrate --assets assets --device cuda --pause 0.4 --thermal
python -m blind.study freeze
python -m blind.study score --assets assets --device cuda --pause 0.5 --thermal --lock cache/blind/lock.json
python -m blind.study timing --assets assets --device cuda --pause 1.1 --thermal --lock cache/blind/lock.json
```

Replace `cuda` with `cpu` and omit `--thermal` on CPU. The flag only reads the NVIDIA sensor. The timers exclude pacing. Avoid concurrent model jobs when timing.

Calibration saves local parameters in `cache/blind/model.json`. Only the digest and aggregate validation results appear in the public lock. Scoring accepts each complete shard once, with the same device, runtime and plan. Rerun the score command to resume. Timing deliberately replays the first four evaluation pairs. Neither evaluation writes to the source model. Final summaries go in `runs/blind`. Timing is machine dependent and floating-point differences can affect a threshold or top choice. Use a fresh checkout for another independent run.

[Data sampling and prefix features](source.md) · [Decision plan](design.md) · [Timing details](timing.md)

## Reuse the first 256 tokens

The [follow-up](reuse.md) uses the same model and local calibration. Run the first command to inspect the public record without a model. The remaining commands freeze and measure a new local comparison using the setup above.

```sh
python -I -S tools/audit_reuse.py
python -m blind.speed freeze --lock cache/blind/lock.json
python -m blind.speed score --assets assets --device cuda --pause 0.65 --thermal --lock cache/blind/lock.json --plan cache/blind/reuse_lock.json
```

The [frozen protocol](../results/blind/reuse_lock.json) preceded the paired measurement. Compare the two columns within each rerun. The archive check recomputes the setup break-even count and validates agreement with the previous run on the same four pairs.
