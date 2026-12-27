# When the caller already has an answer

**Returning the first answer was better than passing every request to a specialist.** On 1,216 fresh requests, the caller answered 714 correctly. The edited specialist fixed 16 of its mistakes and spoiled 154 good answers. That left 576 correct, a loss of 11.35 percentage points.

[Design fixed before the run](protocol.md) · [Every prediction](../results/routing/predictions.csv) · [Tool checks](../results/routing/tools.csv) · [Statistics](../results/routing/summary.json) · [Reproduce](../docs/reproduce.md#test-a-self-chosen-route)

## Where the 138 answers went

The first Qwen pass represents each request as a vector. A supervised classifier finds the closest average of 16 labeled examples for each of 76 classes. The top class picks one of 38 **randomly paired** two-label tools. The model does not generate the tool name. The second Qwen pass sees just those two label names. It must stay inside the selected pair.

The caller put the right answer in the chosen pair on 732 requests and lost it on 484. Of the 732 it routed correctly, it had **already answered 714 correctly**. That left just 18 possible repairs. Even a perfect specialist could score only 60.20% overall. The edited one was right 78.69% of the time *within the correct pair* and 47.37% across the whole stream.

The column on the right removes the routing problem. It uses the correct pair even when the caller missed, which required 484 extra diagnostic passes. Nobody gets this information in the deployment comparison.

| How we answered | 76 labels, caller chooses | 2 labels, correct pair given |
| --- | ---: | ---: |
| Caller only | **58.72%** | |
| Closest single support example from the first pass | 58.63% | |
| Unedited Qwen, original threshold | 31.00% | 50.00% |
| Original writer and threshold | 33.96% | 54.61% |
| Adjust threshold only | 41.61% | 65.21% |
| Show old scores to the writer, use adjusted scores to choose | 45.89% | 72.37% |
| **Qwen writes with adjusted scores** | **47.37%** | **74.67%** |
| Same budget of random edits, mean of 100 runs | 47.27% | 74.67% |
| Fixed signed correction | 44.82% | 72.12% |
| Nearest of eight keys within the pair | 50.90% | **79.44%** |

## Did Qwen learn to write better edits?

In the [original study](../direct/README.md) Qwen always picked A before editing. Here we subtract the mean B-minus-A margin on the eight original keys. We freeze that threshold even when the weights change. With the correct tool supplied, this adjustment alone recovered 15.21 points over the unedited model. Qwen's edits recovered another 9.46 points. Equal-budget random search recovered almost exactly as much.

The writer beat random by **0.0016 percentage points** with the pair supplied. The paired bootstrap interval over these 38 pairs ran from −3.66 to +3.73 points. The writer won 16 pairs and lost 22. Showing it the adjusted scores gained 2.30 points over showing the original scores, with eight wins, six losses and 24 ties. Neither result cleared the [prespecified rule](protocol.md#decisions).

Thirty-one of 38 centered tools accepted a nonzero change. A physically merged call agreed with numerical replay on one fresh case for each true pair. The largest absolute score difference was 0.000204 or less. All 38 probes restored the original weights.

## How small is a copy?

Once Qwen finishes writing, the eight editing directions can be combined into a single vector. Each interactive specialist retains 4,864 double-precision entries, eight one-byte signed coordinates and a double-precision threshold. That makes **38,928 bytes per specialist**, plus one shared 7,168-byte output direction for the bank. The remaining inference and training machinery is shared.

The [compact representation](../oncall/compact.py) reconstructed the same float32 weight change byte for byte on all 38 tools, including seven that accepted no changes. The eight directions alone would take 11,829,248 bytes in total. The compact numerical payload, including thresholds and shared direction, takes 1,486,432 bytes. The 87.4% reduction applies only to that stored edit data. It excludes the base model, classifier references, Python objects and the full temporary matrix needed at merge time. See the [verification commands](../docs/reproduce.md#create-a-specialist-on-demand).

## What this comparison can establish

The first routing pass had access to all 16 labeled support cases per class. The specialist saw four keys per class for its proposed update and the other twelve per class through its acceptance check. Giving the same labels different roles changes how much each method can extract from them. The classes, support and pairing had been used in the original experiment. The 1,216 requests come from a disjoint, class-balanced subset of the original training partition. The confidence interval describes those pairs, not other corpora, training draws or checkpoints.

These results motivated the [recurring-pair test](../oncall/protocol.md). It gives the specialist the **two answers already competing for first place**. It can keep the first answer, and it must justify the extra pass against a simple lookup.
