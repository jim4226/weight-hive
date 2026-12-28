# Shrink the write before paying for a router

**Three extra correct predictions in 52,992.** That was the entire net advantage of calling a specialist over sharing the same size of weight change. We could distinguish both approaches from the base on log loss. We could not reliably distinguish them from each other.

[Design fixed before the run](https://github.com/jim4226/weight-hive/commit/cbc88ae22c1702b5a3bcf5afab19435acb0ed646) · [Reproduce](reproduce.md) · [Public measurements](../results/dose/summary.json) · [Illustrated brief](../docs/decision-brief.pdf)

## The control that changed our recommendation

In our [previous test](../shelf/README.md) four changes written together did worse on loss than calling one specialist. Four changes can also be a larger edit. Here we used new positions in the same two collections and compared two actions. Both had to act on every request, including requests from new sources.

* **Write** the sum of four corrections into the shared projection, scaled down to the average size of one correction.
* **Call** the specialist whose earlier activity looks most like the first 32 tokens. Scale that correction to the same size as the write.

Size here means the Frobenius norm of the change to a matrix. The largest relative discrepancy was less than 0.000006%. Equal size leaves the direction, the effect on a specific input, and the storage and routing costs free to differ. Qwen2.5-0.5B-Instruct supplied its own prediction errors for 192 historical transitions per source. A fixed rule turned those errors into changes to the final feed-forward projection. We used the [algebra behind the live replay](../shelf/service.md) to evaluate every branch.

## Prespecified test

Positive numbers in the third column favor the specialist. The endpoint was mean negative log probability of the actual next token in natural units, or nats. Smaller losses are better. We resampled whole groups 10,000 times, keeping the two sources equally represented.

| Test passages | Targets | Loss saved per token, 95% interval | Groups favoring calls | Net correct |
|---|---:|---:|---:|---:|
| Python manuals | 26,496 | +0.00086 [−0.00139, +0.00285] | 15/23 | 0 |
| WikiText-2 articles | 26,496 | −0.00016 [−0.00112, +0.00073] | 11/23 | +3 |
| **Combined, primary** | **52,992** | **+0.00035 [−0.00086, +0.00145]** | **26/46** | **+3** |

The corresponding accuracy difference was +0.006 percentage points [−0.081, +0.098]. The interval includes zero. The study leaves room for small differences in either direction.

On these **same** targets, simply scaling the sum down saved 0.00606 nats per token [0.00394, 0.00849] over adding all four edits at full strength. This is a reason to tune the magnitude of a shared edit before attributing a gain to specialization. The earlier and later studies used different passages and routing rules. This test cannot tell us how much of the earlier difference magnitude explained.

## All 16 policies

| Action | Correct | vs base | Loss |
|---|---:|---:|---:|
| Leave weights alone | 25,049 | 0 | 2.66310 |
| Add all four at 0.003 each | 25,070 | +21 | 2.66536 |
| Average the four | 25,073 | +24 | 2.66007 |
| Call at 0.003 with the old threshold | 25,100 | +51 | 2.65906 |
| Always call at 0.003 | 25,101 | +52 | 2.65904 |
| **Write at matched size** | **25,094** | **+45** | **2.65930** |
| **Call at matched size** | **25,097** | **+48** | **2.65895** |
| Larger matched write | 25,019 | −30 | 2.67817 |
| Larger matched call | 24,964 | −85 | 2.67808 |
| Always call at 0.01 | 24,975 | −74 | 2.67936 |
| Follow the best of three so far | 25,082 | +33 | 2.65942 |
| Blend three by earlier scores | 25,083 | +34 | 2.65888 |
| Fixed equal blend of three | 25,098 | +49 | 2.65928 |
| Scale the 0.01 call by earlier scores | 25,133 | +84 | 2.66022 |
| Fixed half strength at 0.005 | 25,110 | +61 | 2.66073 |
| Prepend the nearest source text | 26,249 | +1,200 | 2.48515 |

The two larger matched actions use the same normalization at 0.01 instead of 0.003. All comparisons other than the combined size-matched test are exploratory. The full [record](../results/dose/summary.json) includes repairs, spoiled predictions, intervals and separate results for returning and unfamiliar sources.

## Can the model change its mind?

We let each option accumulate credit each time it gave high probability to a token that **subsequently appeared**. Each new request started from equal weights. During prediction we used only earlier revealed tokens in that request. These algorithms combine changes upstream of the final normalization and language head. They require actual token feedback and evaluating several alternatives.

* **Choose one.** The leader switched 3,521 times within requests. It kept the base for 13,186 targets, shared for 19,723 and called for 20,083. It lost 15 correct answers to simply calling at the matched size.
* **Blend all three.** Updating a blend from evidence saved 0.00040 nats [0.00017, 0.00064] over a fixed blend, yet cost 15 correct top choices. It showed no clear loss advantage over a matched call.
* **Back off an oversized change.** Mixing the strong 0.01 specialist with the base recovered 158 answers against always using that strong update. Compared with simply using half strength it gained just 23, with an accuracy interval from −0.043 to +0.130 points. That leaves a simpler explanation for much of the recovery.

## The costly mistake was reading the wrong source

The closest source by activation matched **302 of 368** returning requests. We prepended that one 256-token history for every request without testing any alternative. Compared with unchanged Qwen, this gained 1,288 correct answers on returning sources but lost 88 on 184 unfamiliar requests. The net gain was **2.26 percentage points** [1.86, 2.69]. The value of a way to decline a lookup depends on how often unfamiliar requests arrive.

We used positions 512 through 1,023 of 138 [manuals](../shelf/source.md) and 138 [articles](../articles/source.md), with no exact 64-token window shared with the screened openings. Some document identities recur. Pretraining overlap is unknown. Each group starts from the same original checkpoint and uses its own four corrections. The score measures next-token prediction given the observed prefix. It cannot establish the quality of open-ended generated responses.
