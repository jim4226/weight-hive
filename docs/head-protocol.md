# Can the stronger baseline run as a small bank of callable weights?

This is a prospective **replication of a selected alternative**. The [online comparison](online-protocol.md) failed. Adaptive centroids scored 61.5% on that test set. The model saw only whether its own answers were correct. The next step is to drop the training history and compile the winning rule as small output heads. The 400 validation requests for this second menu have not been encoded or scored yet. They share topics and training streams with the original comparison. Keep that dependence visible.

## What actually changes

Leave Qwen's embeddings and backbone alone. Each of four topic tools owns four rows. It receives the normalized, centered vector of a request. At a feedback boundary, sum unit features for each accepted guess. An updated row is the unit vector of the initial prototype plus the unit vector of the running sum. A row with no accepted example retains its original value. Each tool returns four scores. A fixed fifth group scores four no-call labels. Pool all twenty scores to make a choice. A task-specific client can also call one head explicitly.

This is mathematically the same as a single nearest-prototype classifier. It does **not** demonstrate that splitting it improves accuracy. Compare the compiled version against the retained-history reference on all 384 training decisions per seed and all 600 original test decisions, including controls. Report any disagreement. Count float32 sums, uint32 counts, frozen prototype and center bytes. The implementation may materialize temporary row matrices and a block of pending unit features. Hold no previous utterances or example features between updates. Reset the dynamic state and verify exact original predictions. Count the potential storage saved versus this particular retained-history implementation, not an optimized baseline. No privacy guarantee follows from retaining sums.

## New readout

Use the same 140 anchors, model, order, one-pass encoding, 384 requests, five seeds and blocks of 32 as in the online comparison. Score the read-only validation split of 320 active requests and 80 controls only after fixing the policy. Equal streams per seed.

* **Frozen.** Never update.
* **Trust every guess.** No correctness signal. Keep every in-scope guess.
* **Confirmed.** One correctness bit per request after each block, exactly as in the earlier centroid arm.
* **Shuffled bits.** Roll the policy's own correctness bits forward by 13 positions within each block before selecting guesses. This breaks the association while holding the count of positive bits within that block fixed before the control-label filter.
* **Full labels.** Substitute the true training class for every guess, without changing the prototype formula. This is a reference with much more information.

The primary criterion is a confirmed gain of at least 2 percentage points over both frozen and trust-every-guess, winning at least four out of five streams against each with no more than two points lost on controls versus frozen. Also compare shuffled bits, the original MLP hive and the full-label reference. Keep both original and new results. Report paired differences resampling the 16 intents, coverage at 96 and 384, and exact normalized text overlap. No claim that a result here generalizes to other task families.

Run a separate implementation check on the same Qwen used to cache the activations. For the original MLP hive, compare real weight merges with replay on one example per routed specialist and check exact restoration. For the compact version, compare output heads against independent score computation. No raw requests, checkpoint or learned head is shared.
