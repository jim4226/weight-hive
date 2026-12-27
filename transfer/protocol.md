# Can a parent's work improve the next child?

Prospective follow-up to [the sensor study](../micro/protocol.md).
The earlier results informed this design. Freeze this file before training or scoring this follow-up.
The primary question is whether carrying a weight update into **another device** helps.
The update rule is fixed. A gain would show supervised transfer across devices.
It would take a separate comparison to claim an advantage over ordinary online learning.

## One measurement after delivery

Use the same simulator, nine noisy anchors, 128 clean query points, parent architecture,
2,000 pretraining steps and 104-byte standalone child format as the earlier study.
Use five new seeds (101, 103, 107, 109, 113). For each seed spawn four independent
NumPy SeedSequence streams in order for pretraining, work, evaluation and final reset.
Pretraining uses nominal devices only. Use CPU with at most two threads.

For one new device let f(x) be its nominal clean curve and a its true offset.
The calibration bench still measures f at the nine anchors with noise SD 0.04.
In operation, the clean curve is

```text
f(x) + s * 0.60 * a * x
```

Use 128 new devices in regime A (s = +1), 128 in B (s = −1), then 128 in A again.
The hidden relationship reverses. Anchor distributions stay identical, while the
required slope correction changes with each device's offset. A constant patch cannot
solve this. This is a deliberately constructed transfer test on simulated sensors.

Every method must emit its child **before** the first operating check.
Then reveal one clean operating value at x drawn uniformly from {−0.9, +0.9},
outside both the anchor and evaluation grids. The learner receives its anchors,
the check position and this one value. It never receives a, s, task boundaries,
an ID or evaluation labels. All methods see identical events in the same order.
After each event discard the device, child and all context. Only weights persist.

## Equal feedback and one update per device

Let r be the nine anchor residuals divided by 0.20, h the pretrained writer's
last hidden vector, and p the child's ten features at the check position.
Use the signed error e = observed value minus the issued child's prediction.
Every learner takes exactly one normalized least mean squares update per device,
with step 0.25 and stabilizer 0.05. No optimizer state, replay or retuning.

- **Persistent parent.** Update the actual 10 × 32 output matrix of the writer.
  Add 0.25 e G / (0.05 + sum of squared entries of G), where G = p hᵀ.
  Freeze all other parameters.
- **Reset parent.** Take the same update and restore the original matrix before
  the next birth. This controls for pretraining, current-device calibration,
  feedback and number of training steps. It also gives the fixed-writer prediction.
- **Linear correction.** Keep the original writer frozen and add U r to each
  emitted head. Start U at zero and update it by the same rule with G = p rᵀ.
- **Slope correction.** Give a simple control the correct form of the shift
  but no true offset or sign. Add w mean(r) to the emitted slope, starting at
  w = 0. Use the same rule with scalar G = x mean(r).

Run a separate nominal branch of the persistent parent on the same first 128
devices and check locations with s = 0 to measure drift from ordinary feedback.

## Readout and falsification

Use a fixed, sealed panel of 128 previously unseen devices per seed.
Score each emitted child against A, B and nominal counterfactuals of the same
device. Reuse the panel only for paired measurement, with no feedback or tuning.
Score after one A update, at each 128-device boundary and after the nominal branch.
Record the first A check's absolute error before and after its update as a
same-device diagnostic. Compare this with transfer after that single update.
For the closing intervention, use 32 additional unseen devices per seed.
Restore the persistent parent to its original weights and require byte-for-byte
agreement with original children. Count how many differed before restoration.

Average RMSE across devices within each seed. The **primary** difference is
persistent minus reset on A after the first 128 updates. Require at least 0.002
lower mean RMSE and a win on at least four of five seeds for a useful effect.
Apply that rule separately against each simple online control before claiming
an advantage over either. Report paired seed differences with descriptive 95%
t intervals (df 4). Count only independent seeds for uncertainty.

Report B immediately after A, A after B versus A before B (forgetting), A after
return, and nominal drift. Report adverse and null results. Do not infer that
the model learned the optimizer, improved without supervision or learned a
general self-improvement strategy.
