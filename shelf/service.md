# Can it route while the shared weights are live?

The [first check](live.py) installed real weights but supplied the route chosen by an unmodified model. That verifies the effect of a given choice. This follow-up asks whether the model can make that choice for itself in the presence of the write.

## Replay all 396 requests

Start again from the pinned checkpoint. In each group, learn four updates from the first blocks. Use the second blocks to choose one of 17 placements by the [original procedure](design.md). Refit on both blocks. Hold the selected dense update in the last down projection throughout the group's twelve requests. Derive decisions before opening the corresponding suffix or running an unchanged comparison. Keep the checkpoint on disk unchanged.

For this particular projection there is a shortcut. All attention keys and values and the input `z` to the last feedforward down projection have already been computed when its output is used. Let `D` be the actual change in that projection after rounding. From a prefix pass through the changed model, recover the original final residual as `r − z Dᵀ` for routing only. Match the recovered features with the four enrolled sources. The prefix cache is valid for the remainder of this same request. If a new call is needed, use only that specialist's factors on the output path. A match already present in the shared projection needs no further change.

The first 32 inputs determine the decision. The next 95 inputs, together with the last prefix state, yield forecasts for 96 target tokens. Each request gets its own attention state. The Python context manager restores the original projection even on exceptions. It assumes a dedicated, single-user engine for the duration of a group.

## What the check establishes

[The runner](serving_trial.py) records fresh placements, routes, call counts, total loss and correct predictions. After each group, with the shared change removed, recompute the untouched-prefix route and the equivalent factored outputs. Count disagreements, measure the maximum absolute change in a cosine and in single-token loss, and verify restoration. Open the prior evaluation record only after all groups have finished. Report numeric differences even if small.

This reuses the same documents. It checks implementation fidelity, with no additional evidence for generalization. It measures neither new-task accuracy nor decoding speed. It requires keeping the original matrix or its exact change and doing the inverse multiplication. A change earlier in the network can affect the attention state, so the shortcut is specific to this layer.
