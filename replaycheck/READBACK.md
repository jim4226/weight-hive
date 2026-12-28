# Does the fast score survive installation?

We used the final layer's algebra to evaluate a proposed edit from stored features. We also installed the corresponding changes in the live projection, ran the full model and restored the original weights. The verification sample comes from the first scheduled order under both answer mappings. For each policy it includes offers 1, 10, 20 and 30, plus the first shared update and first private correction if present, dropping duplicates within the same history. Each offer contributes four fixed current items for the parent and four for the candidate.

| Model | Offers | Binary answers differing | Menu digits differing | Votes differing | Actions differing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 32 | 5 / 256 | 0 / 384 | 0 / 32 | 0 / 32 |
| Qwen2.5 0.5B | 35 | 0 / 280 | 0 / 420 | 0 / 35 | 0 / 35 |
| SmolLM2 360M | 36 | 0 / 288 | 0 / 432 | 0 / 36 | 0 / 36 |

The 1.5B discrepancy prompted a second check. We kept all sampled offers and questions, restored the original twelve-prompt batches including order and padding, and reran the installed projections. The 120 answers under the first mapping and 136 under the second all agreed with the archive. The largest absolute change in the two-option logit margin was 0.00001271 to four significant figures. These are repeated checks of the same questions. The study retains the original predictions. No conclusion about bitwise agreement for all tasks, devices or batch sizes follows from this sample.

[First sample](../results/replaycheck/large-physical.json) · [Matched batches](../results/replaycheck/large-matched.json) · [Qwen 0.5B](../results/replaycheck/qwen-physical.json) · [SmolLM2](../results/replaycheck/smol-physical.json)

Run `python -I -S paper/journal/update_hardware.py .` for an offline consistency check. The command validates the sampled indices, vote and installation counts, the original source and test-code hashes for the repeat, and the table. For a new measurement use the capture, prediction, installation and matched-batch commands in the [reproduction guide](README.md).
