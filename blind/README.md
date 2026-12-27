# Can the model recognize a useful update on its own?

**Calling the weight change helped a little. Checking whether to reuse earlier text helped much more.** These tests have no file name, article ID or chat history to tell Qwen which request should receive the change.

[Design](design.md) · [Frozen settings](https://github.com/jim4226/weight-hive/blob/63330539fee5c3ece3500e8a8b80afdf1deb53b6/results/blind/lock.json) · [Reproduce](reproduce.md) · [Aggregate evidence](../results/blind)

## The experiment

A small Qwen reads 256 tokens from a document. Its errors suggest one low-rank change to the last feed-forward layer. Should that change go into the parent or stay available as a tool? We held the change and its strength fixed and allowed a third option of leaving the model alone.

We tested on **154 previously unused articles** from the [same corpus](source.md). Each pair contributes two requests from the enrolled document and two from an unfamiliar one. Each request starts with 32 visible tokens. A rule must commit before it scores any of the next 96. The four requests arrive in shuffled order. The router never learns which requests belong together.

We tried vocabulary overlap, similarity of Qwen’s internal states, a preview of each candidate on the first 32 tokens, and combinations of those signals. We [froze the winners](https://github.com/jim4226/weight-hive/commit/63330539fee5c3ece3500e8a8b80afdf1deb53b6) on 32 development pairs before scoring the remaining 77 pairs.

* **Weights.** Similarity of the average normalized hidden vectors won. If it clears the fitted threshold, apply the specialist. Otherwise keep the original. Always writing at strength 0.01 was the strongest fixed option, even after calibration across four nonzero strengths.
* **Text.** Qwen reads the visible prefix twice, with and without the enrolled text. It uses the text for the continuation if the improvement exceeds a separate fitted threshold. This preview costs 62 extra vocabulary predictions. Its training objective is loss on later tokens.

![Always writing gained 100 correct predictions on returning text and lost 24 on unfamiliar text. Conditional edits gained 99 and lost 14. Reusing text gained 857 and lost 130. Previewing text gained 817 and 12.](../docs/anonymous.svg)

## What changed?

| Policy | Loss ↓ | Correct of 29,568 | Top choice | Change vs reset |
|---|---:|---:|---:|---:|
| Unchanged, start afresh | 3.04339 | 12,343 | 41.74% | 0 |
| Install the change for everyone | 3.03723 | 12,419 | 42.00% | +76 |
| Call randomly with the same budget, expectation | 3.03877 | 12,400 | 41.94% | +57 |
| Call by hidden-state similarity | 3.03515 | 12,428 | 42.03% | +85 |
| Call by true identity, diagnostic | 3.03404 | 12,443 | 42.08% | +100 |
| Always mix adaptive memory with a small edit | 2.94679 | 12,628 | 42.71% | +285 |
| Always prepend earlier text | 2.85655 | 13,070 | 44.20% | +727 |
| Use the weight rule to choose text | 2.83977 | 13,129 | 44.40% | +786 |
| Preview the text first | **2.83139** | **13,172** | **44.55%** | **+829** |
| Use text by true identity, diagnostic | 2.82070 | 13,200 | 44.64% | +857 |

Loss is mean negative log probability of the actual next token, in nats. The model gets the correct earlier words at each position. The table shows selected comparisons from [22 policies](../results/blind/summary.json), including identity diagnostics a real anonymous service could not use.

**Primary result.** Calling the weight edit selectively saved 0.00209 nats per token against installing it for everyone. The paired 95% interval was 0.00044 to 0.00378. The difference of nine correct answers is 0.030 percentage points with an interval of −0.098 to +0.166. A reliable improvement in top-choice accuracy over sharing remains unproven.

**What the average hides.** The selector called the tool on 153 of 154 returning requests and on 78 of 154 unfamiliar requests. Of these 231 calls, 147 improved the block's loss and 84 made it worse. Skipping the other 77 prevented 45 losses and missed 32 gains. Even with perfect identity, 42 of 154 calls on the enrolled article would have hurt. Knowing where an example came from is only a proxy for knowing whether it helps.

**The practical alternative.** The preview used the earlier text 161 times. It improved 151 blocks and hurt ten of those. Against always using the text, the preview traded 40 correct answers on returning text for 142 recovered on unfamiliar text, a net gain of 102. It saved 0.02516 nats against unconditional text (0.00808 to 0.04023). Its advantage over using similarity to select text was uncertain (−0.00835 to +0.02319 nats).

**The mix of requests matters.** Hold each subgroup’s average performance fixed and vary the fraction of returning requests. On these estimates the selective weight edit breaks even against no edit at about 11% returning traffic. The text preview breaks even against always prepending at about 77%. If you expect almost every request to return, always keeping the text can save both work and loss. These are sensitivity calculations on this sample.

We resampled whole pairs together 10,000 times. The only primary endpoint was loss for callable versus fixed weights. Other intervals are descriptive. Performance on new corpora, long conversations and open-ended generation remains unknown.

## Did skipping calls save time?

The selector took longer in this implementation. A small factorized change costs little compared with running a separate prefix pass. We timed the actual selected path for the first 16 requests on one NVIDIA GeForce RTX 4060 Laptop GPU. The three timed rounds reused those requests. These are median times to score a block at batch size one, excluding enrollment. No text generation was timed.

| Request path | Median | Specialist or text uses in 16 requests |
|---|---:|---:|
| Fresh Qwen | 23.96 ms | 0 |
| Installed weight change | 24.16 ms | Always installed |
| Always call the factorized correction | 24.18 ms | 16 |
| Choose whether to call the correction | 41.13 ms | 9 |
| Always prepend 256 tokens | 52.76 ms | 16 |
| Preview before prepending | 88.04 ms | 8, plus 16 previews |

The [timing record](../results/blind/timing.json) shows a median 47.22 ms to build the whole enrollment bundle. Installing the dense update took a median 0.96 ms and restoring the projection took 0.29 ms. Storing the original text as 256 int64 IDs used 2,048 bytes. The two float32 weight factors used 4,423,680 bytes. The fast and physical weight paths agreed on every top choice in this check. The two live selectors also agreed with the batch test on all 32 decisions and all their top choices. The [timing protocol](timing.md) specifies what the clock includes.

## Can the model do the reading once?

Yes. [Repeating the timing comparison](reuse.md) on exactly the same 16 requests, we stored the attention keys and values for the earlier passage once. Each new request got a private copy. Every routing decision and all 1,536 top predictions matched the full replay for each policy.

| Policy | Read the passage again | Reuse attention | Median reduction |
|---|---:|---:|---:|
| Always prepend | 51.43 ms | 31.47 ms | 38.8% |
| Check the visible prefix first | 85.42 ms | 65.91 ms | 22.8% |

Compare within each row. Device timings can drift between runs. [Storing those 256 tokens as attention](../results/blind/reuse.json) cost 6 MiB per passage in float32 and an average of 33.16 ms upfront. For each policy, the mean saving covered setup on the second request. This estimate assumes the same mix and an available cache. Keeping only the token IDs costs 2 KiB. These are teacher-forced scores at batch size one on the same laptop, with 48 timings per path.
