# One edit, three other uses of the same model

A banking correction improved the answers it was built for. We saw it [change 118 next-token choices on 512 unrelated passages](prose_results.md). We used those passages to protect the shared model, then [published the criteria](https://github.com/jim4226/weight-hive/commit/6410532828cb7714f1843f13801e6be31b8ab921) before testing on 1,024 different passages.

**The primary shared write failed.** It made zero first-choice changes on the 512 examples we used to constrain it. On new prose it still changed 95 choices. Keeping that change behind a learned switch brought this down to six and preserved most of the banking gain. If your application knows the service already, use that identity instead.

## What the same model did

| How the banking correction was used | Banking correct / 2,658 | Prose top choices changed / 1,024 | Mean KL | Added loss | Other reader predictions changed / 32,710 |
|---|---:|---:|---:|---:|---:|
| Original model | 2,257 | 0 | 0 | 0 | 0 |
| Earlier shared write | 2,359 | 197 | 0.12782 | +0.13668 | 6,206 |
| Also account for sensitivity on prose | 2,359 | 154 | 0.10020 | +0.11451 | 5,775 |
| Also suppress the update on calibration inputs | 2,363 | 95 | 0.05282 | +0.05365 | 5,960 |
| Call the earlier correction when the switch fires | 2,350 | 11 | 0.00787 | +0.01298 | 0 |
| **Call the two-sided correction when the switch fires** | **2,356** | **6** | **0.00331** | **+0.00514** | **0** |
| Use a known banking service key with the earlier correction | 2,359 | 0 | 0 | 0 | 0 |

The switch fits one binary classifier on prior model activations. On test it fired for 2,585 of 2,658 banking requests, 41 of 1,024 prose passages, 81 of 7,004 assistant requests and none of 10,199 reader comments. It sees the same underlying features independently of which correction it calls. The last row uses perfect service identification by construction. These are final-layer calculations. No network API or second transformer pass is required.

### What qualified

We required a 90% reduction in mean forward KL from the earlier write, a paired interval below zero, at most 0.01 nats higher mean loss than unchanged Qwen, at most half a percentage point less banking accuracy than the earlier write and zero changes to two registered assistant classifiers.

* **Protect the shared update.** Both sides together cut mean KL by 58.7%. The loss increase was still 0.05365 nats [0.03500, 0.07315]. The most extreme divergence rose from 1.41 to 1.75 nats. Fitting a perfect constraint on a sample gave a poor guarantee elsewhere.
* **Route the original edit.** The learned switch reduced KL by 93.8%, but the 0.01298-nat increase in mean loss missed the limit.
* **Combine both techniques.** Mean KL fell by **97.4%**. The paired change was −0.12451 nats [−0.13431, −0.11513]. The added loss of 0.00514 nats [−0.00026, +0.01262] cleared the specified **point estimate** limit. The upper endpoint still exceeds it. The combined method scored 88.64% on banking, 0.11 points behind the earlier edit [−0.60, +0.38]. That is 99 more correct banking answers than the original model. That retains 97% of the earlier net gain of 102. It repaired 21 answers and broke 24 relative to that earlier write.

No correction changed the top labels of either registered assistant classifier. The [reader system](../perspective/README.md) had no such protection. The earlier shared write changed 6,206 reader judgments and cost 862 net correct answers. Applying the protected change everywhere cost the same 862 net answers despite changing a different set of decisions. Both learned switches left these decisions alone.

### A changed first choice is not necessarily wrong

The true next token ranked first 466 times under both the original and the combined policy, even though six choices differed. KL measures movement of the full distribution. Log loss measures how much probability went to the observed token. They are recorded in nats over the tokenizer's 151,665 valid entries. The measurement is one selected 65th token per passage. Only the 1,024 passages are new in this comparison. We resampled paragraphs and banking recording groups 10,000 times with paired predictions. Correlations between paragraphs of one article remain possible. A format cue could make it easy to distinguish a banking prompt from ordinary text.

### Did the physical write agree?

On calibration the earlier edit reproduced the live change count of 118. Mean loss differed by less than 0.00000006 nats. On the first 128 fresh prefixes we physically installed the two-sided correction, then restored Qwen. It changed 13 top choices. The cached calculation agreed with every live top choice before and after. The largest difference in true-token loss was below 0.000010 nats. This checks the merged write. We did not run a second live comparison of the switch.

## Reproduction

First complete the prior [speech](speech.md), [refinement](refinement.md), [sensitivity](curvature.md), [prose](prose.md) and [reader](../perspective/reproduce.md) runs. Use the same local assets and private caches. Begin in a fresh working directory. Hashes bind the exact upstream files, including the source snapshot and release choices. Use matching preconditions and local copies of all referenced evidence when rebuilding. The [protocol](context.md) and [sample code](context_samples.py) specify inputs and filters.

```sh
python -m forwarding.context_samples calibration --assets assets --device cuda --pause 0.95
python -m forwarding.context_study freeze --assets assets
python -m forwarding.context_samples test --lock cache/context/lock.json --assets assets --device cuda --pause 0.95
python -m forwarding.context_study score --lock cache/context/lock.json --assets assets
python -m forwarding.context_physical --lock cache/context/lock.json --assets assets --device cuda --pause 0.9
```

To audit just the committed evidence without downloads, use `python -I -S -O tools/audit_context.py`. The original calibration lock and aggregate reports are in [results/guard](../results/guard/). We used the [WikiText-2 raw source](prose.md#attribution) with separate partitions and released only aggregate observations. See the [dataset card note](../articles/source.md) about license metadata.
