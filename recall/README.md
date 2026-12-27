# Can a parent bring back an earlier way of making children?

**Yes, with a cost on the first device.** Over the first eight new devices
after a hidden operating condition returned, keeping one earlier writer cut
mean error by 22% versus continuously updating a single writer. The first
device did worse. There was no warning before the change and feedback
arrived only after delivery.

In this [simulator](../transfer/protocol.md), a device's offset affects its
operating slope. The sign of that effect reverses at random times. Each of
20 episodes started with two long runs followed by six short returns of
8–24 devices each. No device or child was reused within a stream.

| Policy | First device | Devices 2–8 | First eight | All return devices | Stable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single updating writer | 0.06143 | 0.05072 | 0.05206 | 0.04411 | 0.02454 |
| Reset on error | 0.06217 | 0.04635 | 0.04833 | 0.04082 | 0.02435 |
| Recall one writer | 0.07385 | 0.03587 | **0.04062** | 0.03319 | 0.02435 |
| Update one slope coefficient | 0.06987 | 0.04230 | 0.04575 | 0.03554 | 0.02366 |
| Recall one slope coefficient | 0.07208 | 0.03411 | **0.03886** | 0.03161 | 0.02366 |

The numbers are mean per-device RMSE. Lower is better. We averaged within
each episode and then equally across four episodes per seed. The 120 returns
give 960 first-eight observations. The [paired intervals](results.json)
use the five independent seed means.

Recall beat single by 0.01144 (descriptive 95% t interval for recall minus
single [−0.01427, −0.00861]) and reset by 0.00771 [−0.00894, −0.00648].
Both contrasts favored recall in all five seeds and met the
[prespecified rule](protocol.md). The slope control knew how the shift
depended on offset. With the same recall policy it had the lowest mean error.
The writer's difference from that control was +0.00176 [−0.00041, +0.00393].
These results support trying recall even with a very simple model.

## How the parent decides

Each simulated device gets a new 104-byte child from the
[same sensor writer](../transfer/README.md). Before the device supplies any
operating feedback, the evaluator scores that child's curve. The parent also
prepares a child from the original weights and, when available, a child from
the previous saved weights. Neither alternative can replace the issued answer.

The device then supplies **one clean reference reading**. Each candidate's
gain is its squared-error advantage over the current child plus 80% of its
previous gain, floored at zero. If the largest gain exceeds 0.020, the parent
saves its outgoing weights as a difference from the original and switches to
the winner. It keeps one such difference. Every policy takes one update on
the measurement. A switch can help only later devices.

Change times and signs stay inside the simulator. For every episode a second
path uses the same devices and check locations but holds the second regime
stable. The histories match through the two long blocks. This tests whether
the cache triggers false switches once an earlier state is available.

The writer restored a saved state during the first seven checks of **115/120**
returns, early enough to affect at least one of the first eight deliveries.
The slope policy did so on 77/120 returns. Neither policy switched or recalled
on the 1,913 stable continuation devices (zero per 100). At the start of
that period, 19/20 writer caches and 10/20 slope caches held a saved state.
Zero observed false switches gives limited assurance on longer streams.

## What recall costs

All policies use the same 6,632 bytes of parent parameters. The 320
mutable writer weights are included in that number. A slope correction
adds one float32. Reset retains the original layer and one gain. Recall
also retains one previous delta and a second gain.

| Policy | Original copy | Saved delta | Gain values | Extra children per return device |
| --- | ---: | ---: | ---: | ---: |
| Single writer or slope | 0 | 0 | 0 | 0 |
| Reset on error | 1,280 B | 0 | 8 B | 1 |
| Recall one writer | 1,280 B | 1,280 B | 16 B | 1.999 |
| Recall one slope | 4 B | 4 B | 16 B | 1.897 |

Storage is the maximum numeric payload at four bytes per weight and eight
per gain. It excludes runtime objects and temporary child buffers. The
policies pay for extra child predictions while using exactly the same
one observed value and one update per delivery. This is a fixed error
detector tested on two recurring simulated conditions.

## Reproduce

The [protocol](protocol.md) was committed at `ede2c2f` before training.
Run the [experiment](experiment.py) from the repository root with Python,
NumPy and PyTorch. It uses two CPU threads. Choose a new output path or
omit `--out` to print the results.

```bash
python -m unittest -v recall.test_experiment
python -m recall.experiment --out recall/replay.json
```
