# Prospective experiment · a calibration network that writes a smaller network

**Question.** Can a parent transform nine labeled readings into a standalone
calibrator that improves on its unedited copy? What does reuse save, and what
happens if the sensor changes without a new calibration ID?

## Simulator and split

Use CPU only, at most two threads. Use seeds 17, 29, 43, 61 and 79. Each seed
has independent initialization, training, validation and test streams.
One synthetic device maps a raw reading x in [−1, 1] to

```text
y = x + a + b*x + c*(x*x - 1/3) + d*sin(pi*x)
```

Draw independent uniform coefficients centered on zero with half widths
0.20, 0.20, 0.12 and 0.10. For each device give every adaptive method the
same nine evenly spaced anchors including both endpoints. Add independent
Gaussian noise with standard deviation 0.04 to the nine reference values.
Score against clean labels on 128 equally spaced bin centers. These query
points are distinct from the anchors. Reserve 64 validation devices per seed
for selecting ridge strength only, then score 64 new test devices per seed.

## Learning and controls

The parent owns the child network. Its features are a constant, x and eight
trainable tanh units. Its ten base output weights start at the identity. A
bias-free 9→32→32→10 tanh network emits an additive change to those weights
from the nine noisy residuals divided by 0.20. The last layer is linear.
Train all parent parameters jointly with Adam at 0.003 for 2,000 updates,
128 fresh devices per step. Minimize clean query MSE using supervised
simulation labels. No gradient steps or clean query labels at deployment.

Compare the emitted child against the unedited copy, ordinary affine least
squares, linear interpolation, a head refit by ridge regression around the
unedited head, and a linear minimum mean square error estimator given the
simulator basis and true coefficient/noise covariances. Select ridge penalty
from 0.0001, 0.001, 0.01, 0.1 and 1 by mean validation RMSE. Report losses
as well as wins. The analytic control knows the generating family.

## Reuse and failure tests

For five visits to the same 64 devices, hold each calibration fixed. An
explicit (device ID, calibration revision) pair selects the cache entry.
No learned routing. Compare regenerating, refitting and reusing. Rotate
device assignments by one as a wrong-key control. Then add 0.15 to every
device's offset, keeping the noise draw fixed. Compare silently reusing
the old key against incrementing the revision and refreshing all anchors.

Serialize 26 float32 values per complete child. Run the saved children in
a fresh isolated Python process without site packages or parent state.
Require agreement with the parent-computed predictions within 0.00001
absolute error. Keep only aggregate results. Report parameter counts,
payload bytes, generation/refit counts and median warmed CPU time over
five sweeps of five visits. Include first-visit work and predictions. Exclude
process launch, disk I/O and offline training from the timed sweeps.

## Scoring

Compute RMSE per device and average devices equally within each seed.
Report the mean and sample SD over the five seed means. The primary
comparison is emitted minus unedited RMSE. Also compare against interpolation,
ridge, analytic and stale vs refreshed. For each paired contrast use the
seed-wise differences and a descriptive 95% t interval (df 4). The repeated
visits and individual query points are not independent samples. No claims
about physical sensors, language models or wall-clock speed outside this run.
