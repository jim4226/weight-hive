# Can nine readings become a reusable sensor model?

A parent network learns to calibrate **simulated** sensors. Give it nine noisy
reference values and it writes ten output weights for a copy of its own small
network. The resulting **104-byte child** runs in a fresh Python interpreter
using only the standard library.

On 320 held-out devices, the child cut mean error from **0.1271 to 0.0218**
relative to the unedited copy. A simpler learned writer did slightly better.
Loading the wrong device's child raised error to **0.1749**.

## Reproduce

From this directory, use Python 3.11 with NumPy and PyTorch. The experiment
uses two CPU threads, synthetic data and temporary files. No model download
or network connection is needed after installation.

```bash
python -m pip install numpy torch
python -m unittest -v test_experiment
python experiment.py
python experiment.py --json
python linear_control.py
```

The two `experiment.py` commands run the same study with different output
formats. The [protocol](protocol.md) was committed before training. The
[main results](results.json) contain every seed mean, paired comparison,
timing and software version. A second full run reproduced every score.

## What the child knows

Each device has a different smooth response curve. During training, the
parent sees 256,000 simulated devices and gets supervision from clean
reference values at 128 query points per device. For a new device it sees
only the nine noisy anchor values. Their differences from the known raw
readings drive a small network that edits the ten base output weights.
Device identifiers play no role in learning.

The child file holds eight slopes, eight biases and the edited ten weights
as 32-bit floats. The [runtime](child.py) evaluates a straight line plus
eight weighted tanh terms. The [experiment](experiment.py) launches
`python -I -S` in a separate process, passing device keys and new raw
readings. Predictions from disk agreed with the parent within 0.00000035.

| Method on unchanged devices | Mean RMSE | SD across five seeds |
| --- | ---: | ---: |
| Unedited child | 0.127067 | 0.006011 |
| Straight line fit | 0.037469 | 0.001802 |
| Linear interpolation | 0.031858 | 0.000545 |
| Ridge refit of the same head | 0.023691 | 0.000923 |
| Emitted child | 0.021805 | 0.000998 |
| Analytic estimator with known simulator basis and covariances | 0.021432 | 0.000836 |

Lower is better. The primary paired difference was −0.10526 RMSE for
emitted minus unedited, with a descriptive 95% t interval of
[−0.11343, −0.09709]. The analytic estimator beat the parent in every seed.
These five runs vary training and test devices together.

## When does reuse pay off?

The caller supplies a device ID and calibration revision. On five visits
to 64 unchanged devices, a cache cut generations from 320 to 64 with
identical predictions. In the recorded run, the five-visit sweep took
18.20 ms regenerating and 8.07 ms reusing children. **Ridge was faster**
at 6.02 ms refitting and 5.53 ms reusing. Its fixed design matrix lets us
precompute the projection. These are medians of per-seed medians using
the same in-memory NumPy prediction code. They include the first build
and exclude training, disk access and process startup.

The parent has 1,658 trainable parameters, or 6,632 bytes at float32.
One child needs 104 bytes, but 64 complete children need 6,656 bytes.
For comparison, nine anchor values alone need 36 bytes per device.
These counts exclude runtime and storage overhead.

The cache cannot detect drift. After adding 0.15 to every offset, reusing
the old revision gave 0.15204 RMSE. Supplying updated anchors under a
new revision reduced it to 0.02631. The wrong-device test rotates all keys
by one place. Neither test models an automatic router.

## Follow-up after seeing the results

The simulator is linear in its unknown coefficients. Could one matrix
write a good child? The [exploratory control](linear_control.py) fits a
9 × 10 matrix on the identical training stream, keeping the initial tanh
features fixed. It learns from anchor and query pairs without receiving
the simulator basis. It exports the same 104-byte format.

The [linear writer](linear-results.json) scored **0.021434 ± 0.000840**,
slightly lower than the nonlinear writer in all five seeds. After a
refresh it scored 0.02165. This example supports reuse of generated weights.
It provides little reason to prefer a nonlinear writer for this sensor family.
The tests say nothing about accuracy on physical sensors or language tasks.

## Try one saved tool

From this directory, run this snippet in Python. It uses the linear writer
to make a calibration for device 7, revision 0, then discards the writer.
The temporary directory disappears after the call.

```python
import tempfile
import numpy as np
import experiment as ex
from linear_control import fit

writer = fit(np.random.default_rng(17))
labels = ex.ANCHORS + 0.08
with tempfile.TemporaryDirectory() as store:
    tool = ex.child.tool_path(store, 7, 0)
    tool.write_bytes(writer(labels))
    del writer
    readings = np.array([-0.5, 0.0, 0.5])
    print(ex.standalone(store, [(7, 0)], readings).round(3))
    # [[-0.421  0.079  0.579]]
```

## Related work

[HyperNetworks](https://arxiv.org/abs/1609.09106) describes learning to
generate another network's weights. The
[Model of Models preprint](https://arxiv.org/abs/2608.21386) compares
weight generation with other ways of adapting to examples and examines how
the cost of reuse varies across tasks.
