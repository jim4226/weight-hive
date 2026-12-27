# Can Qwen decide which of its own tools to call?

The earlier [stream](../oncall/README.md) used a fixed rule to decide whether to call a specialist. Freeze its 16 resulting tools, all original examples and the 76-way caller. This follow-up tests selection by the unchanged Qwen2.5-0.5B-Instruct language model. We commit the prompt, menu, gates and sample before encoding the new messages.

## Test set

Sample 1,024 more requests without replacement using seed 610227. Apply the same normalization and sorted class order as the previous study. Exclude previous labeled support, all test messages, the 1,216 earlier routes and the 2,048 previous creation-stream messages. The pool has 5,399 unique normalized texts from 76 known Banking77 classes. Report accuracy on all 1,024 regardless of how many labels a specialist can cover. Keep all tools and prompts fixed. No scoring feedback enters the model.

## Prompt and outputs

Present 16 descriptions of actual tools. Each line names the two labels that tool can classify. Add a seventeenth option to keep the general answer. The model sees the message and options. It never sees the general answer, votes, true label or whether a valid specialist exists. Constrain decoding to the 17 single letters A to Q. Compare next-token logits from the unmodified model. Declining a tool preserves the original classifier prediction. It does not decline the customer's request.

Present two orders to each request. Order 0 is creation order followed by the fallback. Order 1 rotates every option including the fallback by eight places. Map back to canonical slot IDs and break ties in canonical order. In each order, also record scores for the same prompt with only N/A as its message. Subtract those per-letter scores from the corresponding real scores in float64. Report both raw orders because a content-free message could legitimately favor the fallback.

**Primary rule.** Invoke a specialist only when the two calibrated choices agree on the same specific tool. Keep the original general answer in every other case. This requires two model reads per request beyond the common caller and occasionally a third for a tool.

Also report raw choice in each order, calibrated choice in each order, and the largest sum of calibrated scores. An additional gate allows the primary call only when the caller's top two choices match the selected pair and a nearest example favors the runner-up. Repeat the primary calls using the same two-label prompt and adjusted threshold but unchanged model weights. Actually apply and restore every requested specialist and also run its unedited counterpart. Batch matching requests to avoid duplicate execution across policies.

## Criteria and interpretation

For each policy count full-stream accuracy, calls, fixes, broken answers, true labels inside the called pair, and recoverable errors where the caller was wrong and the true label was inside the called pair. Report raw and calibrated decision agreement including fallback. Count calls when the truth was outside all tools separately. Require the primary rule to earn at least **11 net answers** (one percentage point) over the general classifier and to beat both its unedited counterpart and the extra gate. Report every comparison regardless of outcome. This checks a bounded menu, one base checkpoint, two orders and one fresh sample. A positive result could not establish autonomous tool invention.

[Lee's MetaTool preprint](https://arxiv.org/html/2612.17348v1) motivates changing the order. [Zhao et al.](https://proceedings.mlr.press/v139/zhao21c.html) motivate a content-free calibration comparison. Neither paper supports a claim about this exact setup.
