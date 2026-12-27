# Last language replication · don't override an out-of-scope decision

The [compact head test](head-protocol.md) improved in-scope accuracy but missed the control requirement. New active scores overruled previously correct control answers. This final test freezes the revised policy before scoring any of 100 previously unused CLINC labels. No additional model, higher-precision feedback or tuning.

## All menus count

Remove the 40 labels in the first two menus. Sort the remaining 110 training label names lexicographically. Permute them with NumPy default_rng(271828) and take the first 100 in order, split into five disjoint 20-label menus. Keep every menu, regardless of label or score. Set aside the remaining ten. No clinical or financial advice is generated. Only category IDs are scored.

Each menu has 16 active and four control labels in that order, independent of semantic topic. This tests adaptation rather than the utility of a particular grouping. The four heads are a partition of one classifier. Both the initial and updated predictions compete across all classes. The first 20 anchors are names, followed by six Qwen generations per label. Reuse generation seed 407 at each menu, the previous menu template, frozen Qwen, one pass per text, 384 training requests per draw in blocks of 32, the same five support seeds, and all 600 official test requests per menu. Score at 96 and 384.

Each method issues its own guesses. Use each in-scope question's own success bit only after the entire block, including the cases with out-of-scope guesses. Store only guesses confirmed correct on active labels, except where a control explicitly states otherwise. No test labels enter feedback. For the **guard**, if the original highest score is one of the four control labels, keep that original prediction, including any error. Apply it to both training decisions and scoring. Report the cost in active requests that the guard cannot rescue, plus newly corrected controls. Control retention is a consequence of the rule, not independent evidence of robustness to unknown tasks.

* **Frozen.** No update.
* **Trust.** Use the guard and treat all guesses as true. No feedback.
* **Confirmed.** Guarded, one bit per request.
* **Unguarded.** The earlier unrestricted competition with one bit.
* **Shuffled.** Use the guard and rotate its own bits by 13 within each block as before.
* **Nearest.** After eight positives, use the most similar confirmed request vector across all 16 active labels. Keep original control guesses. Give it its own one bit per request.
* **Labels.** Let every true training label update its corresponding head. Apply the guard at inference. This higher-information reference is outside the ranking.

## What would count

At 384, confirmed must improve active accuracy by at least two percentage points over **each** of frozen, trust, shuffled, and nearest, beat each in at least four of five menus and lose no more than two points overall on controls against frozen. Unguarded is a tradeoff diagnostic. Separately apply the same two-point and four-menu rule to trust versus frozen to test whether learning from guesses alone helps. Accuracy weights all intents equally, averaging within each menu over the support draws. There are 2,400 active and 600 control test requests, each seen across five draws. Report each menu, overlap sensitivity, and exploratory 95% intervals from resampling whole menus after averaging support draws (10,000 draws, seed 20261227). Five menus from one dataset limit generalization.

Regardless of the result, close this benchmark here. No positive result establishes an accuracy benefit from physically splitting a single output matrix, general self-improvement, or protection against out-of-distribution requests.
