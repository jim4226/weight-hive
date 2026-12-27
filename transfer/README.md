# Does one device teach the parent to make a better child for the next?

**Yes, while the operating conditions stay similar.** After 128 devices,
keeping the parent's updates cut error on new devices by **40.0%** versus
resetting it after every job. A simple linear correction did just as well
numerically. When the hidden relationship reversed, the old updates hurt.

This is a separate follow-up to the [sensor experiment](../micro/README.md).
The [protocol](protocol.md) was committed at `59d01b2` before this run.
The [results](results.json) include all five seeds, paired comparisons and controls.

## What the parent learns

Each device has nine noisy calibration readings. The parent uses them to write
a [104-byte child](../micro/child.py) before seeing any operating measurement.
Only then does the simulator supply **one clean reference value** at a randomly
chosen reading of −0.9 or +0.9. The signed prediction error updates the 320
weights in the parent's final writing layer. Every child and its readings are
discarded. The parent keeps no device history, IDs or optimizer state.

In regime A the operating slope rises with the device's offset. In B that
relationship reverses. The calibration readings alone cannot reveal the regime.
The parent has to use earlier errors to decide how to interpret a new calibration.
Its update rule is fixed normalized least mean squares. The initial network
already had supervision from 256,000 simulated devices with no shift.

## The test on fresh children

The first 128 jobs were in A. All four methods began with identical children,
received the same 128 measurements and took one update per job.
The reset arm immediately removed each update. The two simpler methods retained
the original pretrained writer and learned an additive correction.

| Writer after 128 jobs | Online weights | Mean RMSE on A | SD across seeds |
| --- | ---: | ---: | ---: |
| Reset after each job | 320 reset | 0.040790 | 0.000420 |
| Persistent parent | 320 retained | 0.024468 | 0.001177 |
| Linear correction from nine residuals | 90 retained | 0.024432 | 0.001029 |
| Slope correction given the form of the shift | 1 retained | 0.023619 | 0.001221 |

Lower error is better. The primary paired difference was −0.016321 RMSE
(descriptive 95% t interval [−0.017651, −0.014992]). The parent beat reset
on all five seeds. It beat the linear correction on three and the slope
correction on one. Only the comparison with reset met the prespecified
threshold of at least 0.002 lower mean error and wins on four or more seeds.
The one-parameter rule knew to adjust the slope in proportion to estimated
offset. It received neither the true offset nor the direction of the shift.

## A useful correction can become harmful

The first update reduced absolute error on its own measured point from 0.08398
to 0.06365 on average. On **other devices** it reduced A error by 0.00233
but increased B error by 0.00316 relative to reset.

| Persistent writer state | A RMSE | B RMSE | Nominal RMSE |
| --- | ---: | ---: | ---: |
| Original | 0.04079 | 0.04221 | 0.02227 |
| After one A device | 0.03846 | 0.04537 | 0.02329 |
| After 128 in A | 0.02447 | 0.07215 | 0.04193 |
| Then 128 in B | 0.07123 | 0.02430 | 0.04123 |
| Then 128 back in A | 0.02428 | 0.07171 | 0.04156 |

Learning B raised A error by 0.04676. The same anchors can require opposite
corrections, so this measures interference under a hidden change of conditions.
It leaves open how well a model could retain two identifiable tasks. In a
separate branch with no shift, 128 nominal updates slightly worsened nominal
error to 0.02358, a mean increase of 0.00131.

All checkpoints were scored after learning ended on the same 128 unseen
devices per seed. Each device was evaluated under all three possible conditions.
The paired intervals use five independent seeds. The grids, conditions and
checkpoints are repeated measurements.

Finally, all **160** children on another fresh panel differed from the original
writer's outputs. Restoring just the parent's final matrix reproduced every
original child byte for byte. This isolates persistent weights as the carrier
of the change. The experiment provides no evidence that the parent learned
an improved update rule or that the result transfers to language models.

## Reproduce from the repository root

Use Python with NumPy and PyTorch. The experiment runs on CPU with two threads.
The output path must be new. Omit `--out` to print the results.

```bash
python -m unittest -v transfer.test_experiment
python -m transfer.experiment --out transfer/replay.json
```

The [implementation](experiment.py) uses the same child runtime for all four
conditions. For related mechanisms, [fast weight programmers](https://proceedings.mlr.press/v139/schlag21a.html)
use outer-product updates, and [continual learning with hypernetworks](https://arxiv.org/abs/1906.00695)
studies preserving generated weights across named tasks.
