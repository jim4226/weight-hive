# Would I recognize a useful change without the article ID?

Imagine a person finishes one document and then asks for help with an anonymous paragraph. Should an assistant keep what it learned in its own weights, keep the change available as a tool, or leave it unused? Our [four-article test](../articles/design.md) gives the assistant the article ID. This experiment removes it. **One edit is held constant across the three decisions.**

## What information is available

We reuse only the 64 development articles to pick the rule. The 154 evaluation articles fall outside the earlier 448-article draw, including development. Shuffle them into 77 pairs, A and B. Give the model two 128-token blocks from A. Use the last 96 positions of each to form a single centered rank-at-most-192 change to the final feed-forward projection. Keep the original Qwen frozen everywhere else.

The assistant receives four independent requests, two later blocks from A and two corresponding blocks from B, in shuffled order. Both owners supply blocks 3 and 4. **Only the first 32 tokens of a request are visible at decision time.** No file name, position in the pair, time, ID, answer or previous request feedback is an input to routing. There is no rolling state across these four decisions. The two histories never get mixed. After the decision, score the next 96 tokens with causal masking. The actual words arrive one at a time. Never transfer a scoring label back into the gate.

## How a model can check its own edit

* The simplest question is whether the tokens or their hidden vectors resemble the enrolled text. Try a lexical and a representation threshold separately.
* A more expensive check asks whether applying that very change would have improved Qwen's own predictions **on the visible part of the request**. Score tokens 2 through 32 twice and take the average drop in negative log likelihood. This spends 62 readout positions per request in addition to the 96 scored positions. If the unchanged model has already scored the prefix, only 31 extra readouts are necessary. We pay for both sides of the preview in timing.
* Compare regression on the five similarity features with a second regression that also sees this preview. Fit all rules on development pairs only. The regression target is the change in predictive loss on the continuation. A classifier of topic identity could be very accurate and still fail at predicting useful edits.
* Fit a threshold and choose a candidate family by fourfold grouped validation. The simple rules include both constant endpoints. A rule that degenerates to always using or always skipping the edit is a possible outcome. Fit the final choice again on development. Publish a fingerprint before making predictions on new articles.

## Comparisons planned before scoring

Use strength 0.01 as fixed in the earlier single-article calibration, regardless of request type. Our primary comparison pits the selected callable change against the best fixed decision (leave or write at 0.01, chosen on development). Count a gain only if the paired 95% interval for mean nats saved per token is above zero. Also compare to both actions individually. Include a stronger always-written alternative whose scale is chosen from 0, 0.001, 0.003, 0.01 and 0.03 on the same development pairs. An action cannot be recommended purely because the fixed comparator had the wrong scale.

Compare with calling the same fraction of specialists at random, the known-ID policy, always applying the change and retaining the input. The known-ID policy calls on A only. It is an information advantage, not a theoretical ceiling. For memory, compare giving the enrolled story to every request with returning it only when the blind policy calls. Test two ways of giving it back. Prepend the 256 enrolled tokens exactly or mix a continuous cache of the 192 earlier prediction contexts into the next-token distribution. Also include a query-only adaptive weight for memory from the previous [development fit](../articles/protocol.md), with and without a small local edit. The assigned gate is identical for each type of payload, even when another choice might suit that payload better. Include an explicitly separate gate learned for text to check this limitation.

Report mean loss and exact first-choice counts across 29,568 targets, repair and spoil counts relative to no change, call counts, positive and harmful calls, missed gains and losses on A and B. Show the traffic share at which a different policy becomes preferable if subgroup performance stays constant. Resample the 77 pairs together, with replacement, 10,000 times with NumPy seed 510414. Other comparisons are descriptive. A request is useful when it reduces total loss on that block, irrespective of article identity. Do not treat the 29,568 positions as independent.

## Cost and limits

Report the actual probe cost, total retained bytes and a separate timing check. Scoring all candidates in this experiment is extra evaluation work. It is not a speed measurement. Time at least the selected request path, leaving the model unchanged, preinstalling the change once and looking up raw text. Report hardware, included stages and input sizes.

This isolates where a correction should go. The study supplies known correct next tokens through reading, an enrollment boundary, and a small fixed menu of actions. It does not test general self-improvement, multiple competing specialists, free-form answers, or forgetting across extended use. The source may have been used in pretraining. No original text, prompts, names, per-token features, individual predictions or model parameters are posted.
