# Repeating the reader study

Use Python 3.11 and the [repository environment](../docs/reproduce.md) from a new checkout. Keep the extracted source texts and learned arrays off Git. The public records are for auditing the reported run. New physical runs may produce different hashes, floating-point values or decisions. Keep every phase of a new run together.

## Offline check

```sh
python -I -S -O tools/audit_reader.py
python -I -S -O tools/audit_placement.py
python -I -S -O tools/audit_timing.py
```

These checks require only the standard library. They verify the published inputs, file identities and aggregate arithmetic. They cannot recover unpublished arrays or the original order of resampled comments. The [unit tests](../tests) also check the learner, paired resampling, corrections and inequalities on synthetic inputs.

## Train the shared model and personalize it

First obtain the original Qwen checkpoint as described in the [main reproduction guide](../docs/reproduce.md). The following commands assume the original directory layout, including a local checkpoint under `assets/`. The first command downloads three CSVs and verifies their hashes. The remaining reader commands read local files. For CPU-only machines use `--device cpu` and expect longer runtimes. The pause between batches limits sustained GPU load and can be adjusted.

```sh
python -m perspective.data prepare
python -m perspective.data check
python -m perspective.capture --assets assets --device cuda --pause 0.74
python -m perspective.study freeze
```

The capture stage writes private shards for fit, feedback and validation, one forward pass per unique comment. The freeze command refuses to run if the test feature directory already exists. It selects the shared correction, offsets, reader tools, and smaller histories. It creates `cache/reader/reader_state.npz` and `cache/reader/lock.json`. The second file records decisions and file identities, with no text or per-reader coefficients.

## Optional paired placement experiment

For [the matched comparison](placement.md), prepare the [original speech experiment](../forwarding/speech.md) first. The adapter expects its pinned selection, validation history and local features. Its controls check the published run and will refuse a different speech archive. This step uses validation only. Run it **before** capturing the reader test split. A reader-only reproduction can skip both placement commands.

```sh
python -m perspective.placement freeze --out cache/reader/placement_lock.json
```

Preserve copies of your selection records and their digests at this stage. We published ours separately before encoding any test comments.

## Score and check the physical change

```sh
python -m perspective.capture --assets assets --device cuda --pause 0.74 --test-with-lock cache/reader/lock.json
python -m perspective.study score
python -m perspective.physical --assets assets --device cuda --pause 0.95
python -m perspective.placement score --plan cache/reader/placement_lock.json --out runs/reader/placement.json
python -m perspective.timing
```

The last command needs a local C++17 compiler supporting the options in [the timing procedure](timing.md). It measures only the additional decision stage, checks each answer and records elapsed times. No text is passed to the compiler or the benchmark. Compare the aggregate JSON under `runs/reader/` with [the reference archive](../results/reader/). Each command refuses an existing output path. Use a fresh destination for repeats.
