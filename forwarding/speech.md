# Should the model decide which weights to share?

**The same model made better choices after calibration. Sharing every correction still gave the highest measured accuracy.** On 2,658 held-out requests, merging all 14 updates fixed 118 mistakes and spoiled 35 previously correct answers. Calling a different specialist for each language variety also helped. Only eight correct answers separated those two strategies.

[Original plan](speech_protocol.md) · [First decisions](https://github.com/jim4226/weight-hive/commit/e93ec9dfab9ed492afe7abc34f74d0adbd8189e6) · [Voting correction](rotate.md) · [Second decisions](https://github.com/jim4226/weight-hive/commit/aab1b8af8bcf0ace9d841129470c72fdfc66f27d) · [Score archive](../results/speech/)

## What changed inside the model?

One local Qwen2.5-0.5B-Instruct read [MInDS-14 speech transcripts](minds.md). We trained a 14-way classifier from 1,887 labeled examples. The model then saw another 1,911 examples with the correct answers. Its mistakes supplied a numerical solver with a target for a correction. We kept a separate matrix for each of 14 locales. No larger model or human chose where each of these 14 changes went.

For each batch we showed Qwen how many of 1,139 validation answers each option got right. It could leave the model alone, write the change for everyone, or make it a tool called only on that locale. Earlier shared edits were installed while Qwen chose later ones. The order was fixed. All policies got the same candidate matrices. Only the destination changed.

| Strategy | Shared / local / skipped | Extra calls | Correct | Accuracy |
|---|---:|---:|---:|---:|
| Leave alone | 0 / 0 / 14 | 0 | 2,257 | 84.91% |
| Qwen, original vote | 0 / 0 / 14 | 0 | 2,257 | 84.91% |
| Qwen, all six orders | 0 / 0 / 14 | 0 | 2,257 | 84.91% |
| Qwen, adjusted vote | 8 / 3 / 3 | 590 | 2,323 | 87.40% |
| Highest validation count | 8 / 3 / 3 | 615 | 2,334 | 87.81% |
| Least squared error on validation | 9 / 5 / 0 | 995 | 2,335 | 87.85% |
| Call by locale | 0 / 14 / 0 | 2,658 | 2,332 | 87.74% |
| **Share every change** | **14 / 0 / 0** | **0** | **2,340** | **88.04%** |

A call means applying a local matrix on one request. The column excludes validation, fitting and the model prompts that choose destinations. The paired gain of sharing every change over doing nothing was **3.12 percentage points** (95% interval +2.26 to +4.06). Versus local calls the gain was **0.30 points** (−0.45 to +1.05). That interval includes a small advantage for either strategy. We resampled 2,650 groups of related recordings 10,000 times. Differences use unrounded scores.

## Why the original experiment failed

**Qwen picked digit 0 in all 42 prompts.** Rotating the possible actions made each action win once. Our tie rule then discarded every change. We kept that result. The predeclared target of beating both unconditional strategies by at least one point failed.

After seeing this on validation, we tried all six orders. That still discarded all 14 updates. For the last version, we repeated each prompt with the three counts set equal. We subtracted those scores from the original scores, then averaged in action order. This let the numerical evidence affect which label won. We recorded the choices before encoding the held-out requests. Both diagnostics cost extra model calls.

The adjusted model chose a highest-count option on seven of 14 rounds. It made 12 of its decisions with earlier weight changes installed. It fixed 95 decisions and broke 29 relative to the original vote, a gain of 2.48 points (+1.66 to +3.31). It trailed sharing everything by 17 answers. Treat the adjusted result as exploratory.

**Did Qwen pick particularly good updates?** After scoring, we [enumerated all 60,060 placements](enumeration.md) with that same mix of actions. Qwen beat 66.6% of them. Choosing the highest validation count beat 95.6%. With access to the answers and any mix of actions, the best possible placement reached 2,353. That leaves only 13 more correct answers available by changing the placement of these particular proposals.

[A physical replay](retention_results.md) checks the 2,658 actions from each of four strategies in the actual transformer. It also tests what changed on older tasks.

## A different question about call frequency

We also trained the [earlier call rule](README.md) on this corpus. This separate comparison uses a shared classifier and a 25% local vote. It has a different starting accuracy. We fitted the cutoff using validation predictions and froze it before testing.

| Classification rule | Extra calls | Correct | Accuracy |
|---|---:|---:|---:|
| Shared classifier | 0 | 2,234 | 84.05% |
| Random calls at the same budget | 494 | 2,233 | 84.01% |
| Call when the top two scores are close | 494 | 2,246 | 84.50% |
| Always add a local vote | 2,658 | 2,248 | 84.57% |

Skipping **81.4% of calls** changed two answers. Both became wrong. The paired difference from always calling was −0.075 points (−0.19 to 0.00), within the stated half-point tolerance. The separate one-point improvement target over shared classification failed. The exploratory jointly trained system scored 2,236 with 881 calls. The selective lookup saves work only when the local computation has a real incremental cost. A fixed linear blend can be combined in advance.

## Reproduce

To audit the committed counts, votes and histograms without the source transcripts, use Python 3.11 from the repository root.

```sh
python -I -S -O tools/audit_speech.py
python -I -S -O tools/audit_vote.py
python -I -S -O tools/audit_enumeration.py
```

For a new experiment, follow the [environment guide](../docs/reproduce.md#python-environment) and prepare Qwen with the [scope instructions](../scope/README.md#reproduce). Read the [source terms and partition details](minds.md) before the text-only download. Run from a clean checkout with unused output paths. Use CPU by omitting the GPU and pause flags. Keep each run's decisions and private feature cache together. The score verifiers check the published run, while a new run can differ across hardware.

```sh
python -m forwarding.minds prepare
python -m forwarding.minds check
python -m forwarding.speech_capture --device cuda --pause 0.75
python -m forwarding.speech_study freeze --device cpu
python -m forwarding.rotate freeze --device cpu
python -m forwarding.speech_capture --hold-with-lock cache/speech/lock.json --device cuda --pause 0.75
python -m forwarding.speech_study score
python -m forwarding.rotate score
python -m forwarding.live --device cuda --pause 0.80
python -m forwarding.enumerate_routes
```

The enumeration uses the two published decision files and requires matching private state and test feature hashes. Follow the [enumeration notes](enumeration.md) if your hardware produces different numbers. The public archive contains aggregate results and policy decisions. We keep the recordings, transcripts, identifiers, activations and learned matrices out of Git. The study tests a specific classifier with labeled feedback. It cannot establish that a language model improves its general reasoning by editing itself.
