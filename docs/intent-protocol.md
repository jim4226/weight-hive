# Before scoring · Can one model write useful specialists?

Protocol recorded on 27 December 2026 before running either support or test predictions on CLINC. This is a local commit, not a public trial registration. The only model smoke check to date was an unrelated two-option question about an oven. The small study is a feasibility test.

## Claim and scope

Can a frozen instruction model generate enough useful information from unlabeled requests to create reusable, callable weight edits? Do they add value over simply asking the same model several ways, sharing one update, or looking up similar past examples? What changes with one correctness bit per attempt?

A specialist is a virtual copy of the same model with different weights in its final MLP. All copies share the expensive trunk. An edit is a compact factorization of a change to an existing weight matrix. The runtime implements a fixed learning rule. The language model chooses the answer evidence and which specialist to call. It does not invent the optimizer. No larger model supplies labels. This is a constrained 20-choice prediction task. It is not a claim about arbitrary text generation.

## Data boundary

Use [Larson et al., EMNLP 2019](https://aclanthology.org/D19-1131/) and the official [CLINC150 full release](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de). Use four deliberately chosen, distinct topics with four intents each. The topics are human-specified slots. The model assigns requests to slots by its own top predicted intent. A fifth group will have no specialist.

| Tool | Intents in fixed order |
| --- | --- |
| Travel | book_flight, flight_status, book_hotel, lost_luggage |
| Dining | restaurant_reservation, cancel_reservation, restaurant_suggestion, restaurant_reviews |
| Planning | todo_list, todo_list_update, calendar, calendar_update |
| Music | play_music, next_song, update_playlist, what_song |
| Untouched controls | weather, flip_coin, time, alarm |

The experiment uses 480 test requests from the first 16 intents and 120 untouched test controls from four others. Each label contributes 30 cases. Keep the official test set intact. Record normalized exact duplicates and a sensitivity check excluding any test string that matches a support string. Pretraining exposure is unknown. Do not publish queries, checkpoints or individual embeddings.

Shuffle the 1,600 in-scope training requests without replacement and keep the first 384 for each of seeds 11, 23, 37, 53 and 71. They are mixed, without topic boundaries. Use the same draws across methods. No validation labels, test labels, test-defined thresholds or caller-supplied topic IDs in the ordinary adaptation or routing path. Use labels only for defining scope, the explicitly marked feedback and supervised arms, diagnostic oracle routing and offline scoring. Score after support sizes 96 and 384. Report both. The primary comparison uses 384.

## Frozen computation

Use [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), without sampling or external calls. Restrict next-token logits to A through T. Render each label by changing underscores to spaces. Compare one prompt with a mean-probability vote over the same menu rotated left by 0, 7 and 13 slots. The same three votes generate candidate answers on support cases. Each incoming request chooses its call from the one-pass prediction. The call reuses that pass's activations. There is no separate router with access to the label.

Three evidence budgets are reported independently.

1. **Self only.** Use the three-view model guess. No correctness feedback.
2. **One bit.** Retain a guess only when it receives a positive equality check. A negative bit withholds the right answer. No retry. This is weak supervision.
3. **Labeled reference.** Give the correct label for each support request to measure what stronger evidence would buy.

Create a specialist only after at least eight retained examples and at least two distinct answer letters for its topic. Assign an example by its retained answer. Refit the small factors at each checkpoint. Keep the unedited answer on missing tools and the control route. Make every edit reversible. A routing oracle and a deliberately incorrect rotating assignment are diagnostics.

### Weight update and controls

For the last token, cache the final feed-forward layer input to its down projection and the residual immediately before final RMS normalization. Fit a minimum-norm ridge correction to the existing projection, using each specialist's four answer directions. Target logits within the edited columns are the original mean over 20 classes plus six times the centered one-hot target. Divide the Gram matrix by mean squared feature length and use ridge penalty 0.02. Project through the pseudoinverse of the RMS-scaled answer weights. Check that applying the factors and multiplying by a dense edited projection give matching outputs on held-out inputs within floating-point tolerance. Test restore and zero-edit behavior.

Compare with the original one-pass model, three-pass vote, same-budget shared rank-16 correction across all 16 labels, rank-four truncation of that correction, nearest support vector and nearest centroid based on the same model's final representation, and a simple word-based nearest neighbor. No feedback source can see additional support labels. Tabulate one-time support work separately from per-query cost and stored bytes. Report absolute percentage points.

### What counts as success

The primary endpoint is macro accuracy over the 16 in-scope test intents, averaged across the five support draws. A useful self-only win requires at least two percentage points over the strongest non-oracle comparison in the same evidence arm, a positive paired difference in at least four of five draws against that method and at most two points lost on the controls relative to the base. Report separately whether any help appears relative to the base alone. Smaller or inconsistent improvements do not meet the threshold.

Use a paired resample over **intents** after averaging repeated draws within each intent. Show a descriptive 95% interval using 10,000 draws with seed 20261227. Repeated predictions on the same requests do not constitute independent test cases. The selected strongest comparison is descriptive. Include the weaker cases. No claims of general intelligence, new architecture priority, indefinite improvement or applicability beyond the tested tasks.
