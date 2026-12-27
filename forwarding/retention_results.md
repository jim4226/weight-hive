# What a shared edit changed elsewhere

**Protecting two old classifiers preserved every one of their decisions. It also increased movement in Qwen's unprotected next-token distribution on a small sample.** The right choice depends on what else uses that weight.

[Plan recorded before scoring](https://github.com/jim4226/weight-hive/commit/d4dd26cdb1c5945fa26d9bd7f80124c75fbe5ccd) · [Equations and references](retention.md) · [Full calculation](../results/speech/retention.json) · [In-memory check](../results/speech/retention_live.json)

## Two services on the same Qwen

The first service recognizes 60 intents in [four languages](../scope/README.md). It has a simple pooled classifier and a second policy that can call a local classifier. The second service classifies [banking transcripts](speech.md). Suppose we install the eight changes that Qwen chose to share on the banking task. Does the earlier service still behave the same way?

Using the final-layer features we already had, we calculated the effect of the banking edit on all 7,004 earlier requests. The columns count changed decisions or calls compared with the unmodified model. Each row uses the same inputs. These are checks on existing experiments.

| Banking update | Older scores protected | Pooled decisions | Routed decisions | Calls changed | New banking decisions changed |
|---|---|---:|---:|---:|---:|
| Adjusted Qwen | None | 44 | 39 | 75 | 0 |
| Adjusted Qwen | Pooled only | 0 | 3 | 0 | 0 |
| Adjusted Qwen | Both policies | 0 | 0 | 0 | 0 |
| All shared | None | 48 | 63 | 97 | 0 |
| All shared | Pooled only | 0 | 8 | 4 | 0 |
| All shared | Both policies | 0 | 0 | 0 | 0 |

In the first row, 14 of the 44 changed pooled answers became right and 11 became wrong. The others moved from one wrong class to another. Looking only at accuracy would have shown a gain of three and hidden those changes.

We calculated an alternate edit with exactly the same effect on the banking readout and zero effect in the directions used by the earlier classifiers. Protecting their full span took 353 of the 896 residual dimensions. The adjusted vote's shared edit grew **35.74% in Frobenius norm**. Every one of the 2,658 new banking labels stayed the same. We can only impose both constraints when the remaining directions are sufficient. The [constraint solver](protection.py) refuses incompatible edits.

## What happened in the actual transformer?

First we [applied the original, unprotected edits](../results/speech/physical.json) in the last feed-forward projection of Qwen2.5-0.5B-Instruct. There were nine distinct weight settings across the four policies. The two no-change policies shared a pass. The adjusted vote and the validation-count rule each used changed weights for all 2,658 requests. All four policy replays agreed with their faster calculations on all 2,658 class decisions each. We checked restoration after every patch.

Then we applied the adjusted vote's shared change under three different protection rules. We repeated the ordinary forward pass on 256 older prompts and 224 banking requests, using each relevant local change on the banking side. Each run restored the original weights. The reference for the protected trials used the same batching, since changing batches alone slightly changes floating-point scores.

| Protection | Old pooled flips | Old routed flips | New banking flips | Top next token changed | Mean KL in nats |
|---|---:|---:|---:|---:|---:|
| None | 1 | 2 | 0 | 2 / 256 | 0.00004566 |
| Pooled only | 0 | 0 | 0 | 3 / 256 | 0.00005298 |
| Both policies | 0 | 0 | 0 | 4 / 256 | 0.00010688 |

For the last two columns we used the full distribution over the tokenizer's 151,665 valid token IDs. The divergence is from original to edited. A top-token change is a difference, with no quality label attached. A single prompt format and a small sample cannot establish a change in general writing ability. Even the most constrained edit moved some language predictions.

**Practical rule.** If the current service is known and the old model must remain identical, save a local patch and activate it only for the matching service. If the new behavior needs to be shared, check the existing readouts, measure what changed outside them and keep a reversible copy. A finite list of protected readouts can leave other outputs exposed.

## Reproduce

A standard-library check verifies recorded identities, arithmetic and replay metadata. It cannot regenerate model predictions from aggregates.

```sh
python -I -S -O tools/audit_retention.py
```

Complete the [four-language run](../scope/README.md#reproduce) and [speech run](speech.md#reproduce) using matching local files. Their respective held-out features are required. From the repository root run the following once with unused output paths.

```sh
python -m forwarding.retention
python -m forwarding.retention_live --device cuda --pause 0.78
```
