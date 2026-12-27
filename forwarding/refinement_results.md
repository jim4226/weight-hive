# Improving the candidate edit

**A wider weight correction got six more answers right than the best possible placement of the previous updates.** A conventional classifier trained afresh did better still. We explored this change after seeing the [earlier speech test](speech.md). Treat the differences as development results on the same 2,658 requests.

[Selection locked before rescoring](https://github.com/jim4226/weight-hive/commit/6fc8185e8fcddeb7f72f629fa107e0aab6c4e5f5) · [Procedure](refinement.md) · [Tuning record](../results/speech/refinement_lock.json) · [Scores](../results/speech/refinement.json)

## The old ceiling was about the particular corrections

After the first run, we asked what we could gain by perfectly deciding which of 14 changes to keep local. Across [4,782,969 possible assignments](enumeration.md), the answer was at most 13 extra correct decisions over applying every update. So we kept the initial Qwen readout fixed and changed which inputs the correction could use. We also asked whether to correct earlier errors alongside recent ones. Each fit used the same labeling budget. All four new variants separately chose regularization on validation.

| Approach | Correct | Accuracy | Relative edit norm |
|---|---:|---:|---:|
| Initial classifier | 2,257 | 84.91% | 0 |
| Earlier shared correction | 2,340 | 88.04% | 10.11% |
| 1,024 features, later errors only | 2,339 | 88.00% | 22.39% |
| 1,024 features, all fit errors | 2,338 | 87.96% | 12.53% |
| **4,864 features, all fit errors** | **2,359** | **88.75%** | **54.06%** |
| 4,864 features, later errors only | 2,372 | 89.24% | 40.69% |
| New classifier on the 4,864 features | 2,369 | 89.13% | No transformer edit |
| New classifier on the features and residual | 2,371 | 89.20% | No transformer edit |

The bold row was the primary test. Versus the previous shared correction it fixed 82 errors and introduced 63. The gain of 0.71 percentage points had a paired 95% interval from −0.19 to +1.62. Versus the initial classifier it gained 3.84 points (+2.75 to +4.93). The test set preferred the later-only variant to the primary one, reversing their order on validation. The best conventional refit finished one answer behind that secondary variant.

The final column compares the Frobenius norm of a change with the original projection's norm. It measures magnitude. A 54% ratio does not mean 54% of the weights were changed. All five candidate edits had rank 13. Applying each complete matrix to the cached activations in double precision reproduced the direct correction on every request. This checks the matrix algebra on existing model activations.

**What I would use.** For this one classifier I would keep the strongest simple refit in the comparison. It needs no shared transformer change. A small matrix can reproduce a new prediction without exposing every other use of the model to that edit. The most interesting result for editing is that the representation had more room to improve than the placement rule did.

Run `python -I -S -O tools/audit_refinement.py` without data. The [procedure](refinement.md#reproduce) gives the local rerun commands.
