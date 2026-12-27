# Does a model need 67 specialists?

A comment can sound neutral to one person and annoying to another. Here Qwen predicts which label a **returning reader** chose on a new comment. Readers have different histories. A shared model must give one answer per comment. A personal tool can change it. The hidden answer is the reader's recorded choice. There is no claim about how a person feels.

## Run the cheap comparison first

On 10,199 new comments with 32,710 single-label judgments, the main system moved from **43.40% to 48.63%** by using reader history. About 86% of that gain came from looking up only 28 numbers per reader. The remaining 0.72 points came from running a small specialist when validation justified it.

| Method | Correct | Accuracy |
|---|---:|---:|
| Initial model | 14,124 | 43.18% |
| Add one shared update to Qwen | 14,197 | 43.40% |
| Shared update plus 28 offsets per reader | 15,671 | 47.91% |
| Give the same additional matrix to everyone | 15,709 | 48.02% |
| Leave the parent alone, add local tables and enabled specialists | 15,829 | 48.39% |
| **Shared update, tables and 52 enabled specialists** | **15,908** | **48.63%** |
| Make all 67 specialists available | 15,929 | 48.70% |
| Refit the full classifier and add a table | 15,906 | 48.63% |
| Send the main system the wrong reader key | 12,532 | 38.31% |

Each specialist is a 28-by-28 matrix that maps the model’s probabilities to score adjustments. A caller needs the correct reader key. The shared change can be applied to Qwen’s final projection. We [tested that change in the model](../results/reader/physical.json). It changed 917,503 weights. On 512 comments, all 1,629 routed decisions and call flags matched the cached calculation. Restoring the weights was verified.

## What the paired comparisons say

| Main system compared with | Fixed | Broke | Net gain in percentage points, paired 95% interval |
|---|---:|---:|---:|
| Shared update alone | 3,247 | 1,536 | +5.23 [+4.79, +5.68] |
| Shared update and table | 803 | 566 | +0.72 [+0.50, +0.95] |
| Same matrix for everyone | 848 | 649 | +0.61 [+0.38, +0.84] |
| Personal tools with no shared write | 709 | 630 | +0.24 [+0.02, +0.46] |
| Full refit plus table | 1,098 | 1,096 | +0.01 [−0.28, +0.29] |
| Every specialist available | 102 | 123 | −0.06 [−0.15, +0.03] |

The comparisons with the shared model, the table and the local-only system all cleared the [specified thresholds](protocol.md). If a full refit is affordable, it and a table were competitive. Two extra answers do not demonstrate that the specialist system wins. Even the most useful method on average can make some answers worse. Sending the wrong key was costly. A missing or uncertain key is a good reason to fall back to the reader-blind model.

Each interval draws whole comments 10,000 times. It keeps the same people and training histories. A reader could appear in every split, but the same text could not. We kept comments with multiple eligible judgments, and ratings with only one label. These results cannot estimate performance for a new reader, the usual multilabel GoEmotions task or an average member of the public.

[Giving the refitted classifier its own specialists](refit_results.md) raised the score to 49.70% with selected tools and 49.80% with all tools. This follow-up reuses the same test judgments.

## How much feedback is needed?

| Personal observations per reader, capped | Offsets only | Enabled specialists | All specialists |
|---|---:|---:|---:|
| 4 | 44.51% | 44.86% | 44.67% |
| 16 | 45.48% | 45.73% | 45.48% |
| 64 | 46.74% | 46.87% | 46.77% |
| 256 | 47.65% | 47.90% | 47.93% |
| All available | 47.91% | 48.63% | 48.70% |

Only data for fitting each person's adjustments were limited. The full validation set and shared training were still available. The [history test](history.md) does not establish how well four encounters alone would work.

## Can we cut the number of calls in half?

**The planned test missed.** Of 28,433 eligible calls, the original bound needed 22,695 and the tighter version needed 20,658. The latter skipped 27.3%. An additional [two-part check](margins.md) needed 15,563, skipping 45.3%. All preserved the leading answer for every judgment. They cannot protect a probability that was never computed.

In the [timing experiment](timing.md) the two-part check reduced median local decision time from 934 to 570 nanoseconds, about 39%. Looking up offsets alone took 23 nanoseconds. All times exclude Qwen, initial classification and network traffic. We timed 16 passes per method on one core of an Intel Core i9-13905H running Windows with GCC 13.2. The raw timing file keeps Python's empty machine string. We checked the processor separately through the operating system.

A [follow-up using the three leading labels](runner_results.md) reduced full calls to **8,905**, preserving all 32,710 labels. That analysis reused this test.

[Compare the same change in two places](placement_results.md) · [Interactive results](../docs/when-to-write.html) · [Source](source.md) · [Training and controls](methods.md) · [Reproduce](reproduce.md) · [Measurements](../results/reader/)
