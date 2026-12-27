# Sixteen tools earned one extra correct answer

**The caller got 1,163 of 2,048 requests right. A second opinion from a self-edited specialist got the system to 1,164.** We would keep the caller. The predeclared test required at least one percentage point of improvement and a win over three simpler alternatives. The gain was 0.05 points.

[Protocol](protocol.md) · [Predictions in order](../results/oncall/predictions.csv) · [All 16 tools](../results/oncall/tools.csv) · [Summary](../results/oncall/summary.json) · [Interactive report](../docs/lab.html#foresight)

## What created a specialist?

Take a refund request. A classifier reads Qwen's representation of the message and ranks 76 possible meanings. Two plausible answers are asking for a refund and asking where a promised refund went. When the same pair of labels occupied the top two places three times, a fixed rule created a tool for that pair. It became available on the fourth occurrence. This happened for 16 pairs before the bank filled up.

Each tool shares the original checkpoint. It uses 32 previously labeled support examples for its two categories. Qwen chooses small changes from eight directions and a separate practice check decides which changes to keep. The test messages never provide examples or correctness feedback. A new tool gets a fresh start. Every specialist starts with the original model. Fifteen tools retained at least one changed coefficient. One retained its calibrated threshold alone.

Our check consults the single most similar original support example. When that example suggests the caller's second choice, the specialist can vote for it. The system switches only when they agree. For instance, on request 1,885 the specialist correctly changed a missing refund to a refund request. On request 705, a specialist turned a correct question about disposable card limits into an incorrect request for a new card. Use `python -I -S replay.py --tool 11` or `--tool 1` to see the sequence around each case. These numbers denote the position in the stream, starting at one.

## Where the extra calls went

All 16 pairs returned. Of 352 return visits, 51 had a wrong top choice and the right second choice. The check reduced this to 66 calls with 24 possible repairs across 15 specialists. There were 14 actual repairs and 13 new mistakes. Every score includes all 2,048 requests.

| Decision rule | Correct | Accuracy | Repairs | New errors | Second passes |
|---|---:|---:|---:|---:|---:|
| Caller alone | 1,163 | 56.79% | 0 | 0 | 0 |
| Nearest example alone | 1,159 | 56.59% | 258 | 262 | 0 |
| Switch to second choice on example vote | 1,158 | 56.54% | 24 | 29 | 0 |
| Threshold only, checked | 1,165 | 56.88% | 15 | 13 | 66 |
| **Qwen writes the edits, checked** | **1,164** | **56.84%** | **14** | **13** | **66** |
| Random edits, checked, mean | 1,167.57 | 57.01% | 14.55 | 9.98 | 66 |
| Threshold only, every return | 1,117 | 54.54% | 30 | 76 | 352 |
| Qwen writes the edits, every return | 1,105 | 53.96% | 23 | 81 | 352 |
| Random edits, every return, mean | 1,117.51 | 54.57% | 26.29 | 71.78 | 352 |

The fractional counts average 100 random searches with the same proposal budget. Every row uses one caller pass per request. Second passes exclude the cost of creating the tools and the extra diagnostics. Creation entails two rounds of eight proposals per pair and practice scoring. A live user can feel this delay.

## What ran on the machine?

For the experiment, we batched independent caller passes, applied the creation rule in order, and recorded every eligible comparison. The [auditor](../tools/audit_oncall.py) reconstructs births and decisions one row at a time. Each of the 16 tools had a live test of the modified weight matrix and its restoration. The recorded scores use the corresponding final-layer expression. The training caches and output tables can be verified separately.

One tool needs **38,928 private bytes** of retained numeric state. The 16 tools plus a single shared axis use **630,016 bytes**. This excludes the Qwen model, caller, examples, temporary merged weights and training buffers. [The compact representation](compact.py) reconstructed all 16 dense changes byte for byte in the original environment.

To try actual online creation on a CPU after [preparing the assets](../docs/reproduce.md#create-a-specialist-on-demand), run `python -m oncall.play`. The following repeats a hand-written question solely to exercise the code. Repeating a request supplies no truth signal. It provides no evidence for accuracy.

```bash
python -m oncall.play --query "What are the charges for an international money transfer?" --query "What are the charges for an international money transfer?" --query "What are the charges for an international money transfer?" --query "What are the charges for an international money transfer?"
```

In the CPU check, the third message created a tool that retained its original coefficients. On the fourth message the session called it, kept the original answer and restored the model. In the same session we tried two more sets of four messages. The last repeated question described an unfamiliar supermarket charge. The third tool retained three changed coefficients. On its first live call it switched from a cash withdrawal fee to a duplicate charge. Both answers missed the concern. This is a concrete limit of letting the specialist see only the two highest scores. A deployment would need a way to reject both.

Use public examples only. The session classifies text locally and cannot take banking actions.

This is one order of fresh requests from Banking77's training split after exclusions, with familiar classes. A different order could fill all 16 slots differently. [The earlier forced-routing study](../routing/README.md) used a separate sample and different pairs.

[Next experiment](../choice/README.md) · We froze these 16 tools and let Qwen read their names and choose one, or keep the first answer. We tested the choice on 1,024 different requests.
