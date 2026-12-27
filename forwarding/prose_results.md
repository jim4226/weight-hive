# An edit can look harmless on familiar prompts and still hurt ordinary language

**The protection did not travel.** A banking edit changed none of Qwen's top next-token choices on 1,024 earlier assistant prompts. Applied to 512 unrelated English passages, it changed **118** choices. Fewer of the new top choices were correct, and the average probability loss on the actual continuation increased.

[Plan before scoring](https://github.com/jim4226/weight-hive/commit/23c5480f69cda36b2860eefeb499ec5d49e789ed) · [Sampling and source](prose.md) · [Check the numbers](../results/speech/prose.json) · [Earlier assistant test](curvature_results.md)

## What ran

We used the original Qwen2.5-0.5B-Instruct checkpoint. Each condition read 64 tokens from each of 512 distinct WikiText-2 validation prefixes. We compared the next-token prediction to the actual 65th token. We inserted each version of the same [wider banking correction](refinement_results.md) into the live final feed-forward projection. All three passes restored the original weights exactly. The earlier assistant test used a cached readout calculation in double precision. These live runs used float32 transformer weights and float64 normalization.

| Condition | Top choices changed | Correct out of 512 | Mean loss, nats | Mean KL from original |
|---|---:|---:|---:|---:|
| Original | 0 | 205 | 3.03783 | 0 |
| Ordinary shared edit | 81 | 187 | 3.11750 | 0.05877 |
| Protect two earlier classifiers | 109 | 189 | 3.17826 | 0.11787 |
| Also avoid sensitive directions | 118 | 191 | 3.17428 | 0.12181 |

Protecting the classifiers alone changed 28 of the earlier 1,024 top tokens. Estimating sensitivity on assistant prompts removed all 28 changes there. Our primary question was whether it would also reduce average divergence on the new passages. **Mean forward KL rose by 0.00393 nats** instead, with a paired 95% interval from +0.00037 to +0.00717. The method moved the distribution slightly more in this setting.

For the sensitivity-weighted edit, mean negative log probability of the correct next token rose **0.13645 nats** relative to unchanged Qwen, with a paired 95% interval of +0.08966 to +0.18472. Higher loss means poorer predictions. The ordinary shared edit raised it by 0.07967 (+0.04897 to +0.11125). Changing an answer can help or hurt. These separate measurements distinguish disruption from loss of predictive quality.

This is a fixed collection of one-token tests. The passages can share articles. The intervals resample prefixes as independent units and do not capture article dependence. These means are not standard perplexity estimates. They cannot predict general conversation quality. A model serving both banking and ordinary writing has a concrete reason to keep the banking correction local, even if old classification scores look perfect.

## Reproduce

Run the earlier [curvature experiment](curvature_results.md#run-the-checks) first in the same local environment. This step also used PyArrow 21.0.0. The prepare command verifies the original file before use. Only aggregate measurements are stored in Git.

```sh
python -m pip install pyarrow==21.0.0
python -m forwarding.prose prepare
python -m forwarding.prose score --device cuda --pause 0.95 --old-lock results/scope/selection.json --lock results/speech/lock.json --record results/speech/order.json
python -I -S -O tools/audit_prose.py
```

The score command writes a new local file. The audit checks the published hashes and aggregate arithmetic. Use `--candidate runs/speech/prose.json` to inspect a local rerun without asserting byte identity.
