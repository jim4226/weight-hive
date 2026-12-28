# When should a model stop calling the specialist?

**Let it earn the next call.** On 32,710 previously studied judgments with a simulated 50% chance of receiving the right specialist, a controller using feedback and 28 temporary weights got **47.07%** right. The best fixed blend picked on validation got **45.25%**. The controller requested **30.07% fewer** specialist predictions.

[Experiment registered before this replay](https://github.com/jim4226/weight-hive/commit/843c80802a043b24a744497ec92c86ddc3491508) · [Use the controller](#use-the-controller) · [Numbers](../results/handoff/summary.json) · [Check the comparison](reproduce.md)

## How the test works

An existing classifier [built from Qwen features](../perspective/refit_results.md) predicts which label a reader assigned to a comment. A small specialist can adjust the answer based on prior examples from that reader. A routing mistake gives it the wrong history. Can the system recognize that the offered advice is unhelpful even if it never learns which profile it should have received?

We shuffled 32,710 real [GoEmotions](../perspective/source.md) judgments into 1,057 simulated sessions of up to 32 requests each. We tested every session with the right specialist and with each of the 66 alternatives. The wrong-key figures average all the alternatives uniformly. The 50% column weights correct and incorrect assignment equally. It describes a stress test. Actual error rates in a live service are unknown.

Each session begins with 50% weight on the offered specialist, 25% on the shared classifier, and 25% on a fresh copy of its output head. After feedback, the controller multiplies each share by the probability that head assigned to the observed answer and normalizes. It also takes one gradient step on the 28 temporary biases. Once the specialist's share drops below 5%, it stops requesting that specialist for the rest of the session. The temporary biases expire when the session ends.

| Policy | Right key | Wrong key | Half right | Calls at half right |
|---|---:|---:|---:|---:|
| Shared classifier | 43.71% | 43.71% | 43.71% | 0% |
| Trust the offered specialist | **49.80%** | 37.76% | 43.78% | 100% |
| Fixed blend chosen on validation | 48.09% | 42.41% | 45.25% | 100% |
| Learn only 28 temporary biases | 45.29% | **45.29%** | 45.29% | 0% |
| Adapt trust and stop, no temporary weights | 49.11% | 43.65% | 46.38% | 71.37% |
| Keep all three active and adapt trust | 49.23% | 45.00% | **47.11%** | 100% |
| Adapt trust, learn biases and stop | 49.13% | 45.00% | 47.07% | 69.93% |

## What mattered

* **The primary comparison.** The stopping controller saved 0.06891 nats per judgment [0.05237, 0.08665] versus the validation-selected fixed blend. Its accuracy gain was 1.82 percentage points [1.41, 2.24]. That is about 594 additional correct predictions and 9,836 avoided specialist calls in expectation over this traffic.
* **Changing weights contributed.** Adding the 28 temporary weights to the stopping controller raised accuracy by 0.68 points [0.39, 1.01]. Without any prior specialist the temporary head alone beat the shared classifier by 514 judgments.
* **Stopping had a price.** Keeping all three heads active gained another 0.047 points [0.021, 0.078]. This amounts to roughly 15 expected answers for 9,836 extra calls. Cost here measures requested predictions. The replay computes every path for comparison, so the study supplies no latency or dollar estimates.
* **How fast feedback arrived mattered.** With one observed answer in four, the controller scored 46.15%. It saved 7.88% of calls and gained 0.90 points [0.67, 1.14] over the fixed blend.
* **A bad assignment became less influential.** On requests 17–32 the controller used the offered specialist on 96.35% of correctly assigned requests and 19.38% of wrongly assigned ones. It had no access to those flags during a prediction.

These are retrospective comparisons on the same data as the earlier reader study, with fixed model fits, synthetic sessions and anonymous keys. The [intervals](design.md#limits-of-inference) resample 22 groups of readers and keep the alternative routes paired. A reader's label is a recorded judgment. It is not a diagnosis or a claim about how anyone felt.

## Use the controller

Only NumPy is needed for the [standalone controller](policy.py). Supply raw class scores in the same class order. Give it a callback that accepts a vector of active row indices. The callback is skipped entirely when no session still needs a specialist. Create a new controller for each new batch of sessions.

```python
import numpy as np
from handoff.policy import Guard

guard = Guard(rows=1, classes=2, rate=0.5, threshold=0.05)
shared = np.log([[0.2, 0.8]])
specialist = np.log([[0.9, 0.1]])
for response in [1, 1, 1, -1]:
    forecast = guard.predict(shared, lambda active: specialist[active])
    print(forecast[0].round(3), "called", bool(guard.alive[0]))
    guard.observe([response])  # -1 means that feedback was unavailable
```

This small example uses invented scores. The real task has 28 labels. The public controller stores short-lived scores and bias vectors in memory. Its call threshold measures relative predictive evidence, which can differ from the actual probability of a routing error.

[Learn the update itself](../metastep/README.md) · [Read the full design](design.md)

[See what held up on 4,952 new comments](../single/README.md)
