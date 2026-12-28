# Two different answers from the same request

[Locked plan](plan.md) · [Selection counts](inputs.json) · [Predictions and aggregate scores](../results/paired/) · [One-word study](../fieldtest/README.md) · [Source terms](../docs/sources.md)

Would the single-token result survive a request with more than one possible answer? We reused the starting model and the final parents from three learning policies. No further updates are allowed. Each new request has two different fields with distinct marked spans. The system sees one field description at a time. It has to generate both complete values independently and emit a stop token after each. A request scores zero if it gets either answer wrong. See Section 10.3 and Appendix S of the [preprint](../paper/weight-hive.pdf).

## Read the released counts

Each model's JSON file includes a `records` table. Each row is a domain under one prior fold and order. Each arm gives nine counts for 16 requests and 32 answers. In order they are

1. Requests with both answers exactly correct
2. Requests with both answers correct after stripping surrounding whitespace
3. Correct individual answers
4. Correct individual answers after stripping surrounding whitespace
5. Answers that ended on their own within 16 predictions
6. Requests where the model gave the same trimmed reply to both questions and stopped on each
7. Individual answers with the first token right, even if incomplete
8. New strict pair successes compared to the unedited model
9. Lost strict pair successes compared to the unedited model

For `held`, there are 15 domains with four histories each. The change in strict pair accuracy is the sum of field 8 minus field 9, divided by 960. Only 240 distinct requests contribute. The intervals use paired draws of domains, conditional on the histories. The three `outside` domains were absent from the earlier experiment altogether. Their 48 requests appear in all 16 histories. Do not treat these repetitions as new examples.

`physical` stores [tested token positions, mismatches, affected replies] at fixed prefixes of four answers under each policy in the first eligible history of each domain. `anchors.json` records hashes of the earlier, one-token choices on the unchanged panel. These let us check reconstructed parents without distributing their weights. Neither check establishes bitwise equality.

## Verify without a model

From the repository root use Python 3.11. This verifies the paper's study files and recomputes both groups of paired results from the counts. It cannot recover the private prompts or raw forecasts.

```sh
python -I -S -O tools/audit_fieldtest.py
python -I -S -O tools/audit_paired.py
```

## Exact replay with the models

Start with the [one-word data preparation steps](../fieldtest/README.md#run-the-models) through `python -m fieldtest.data verify` to install both checkpoints and the authenticated archive. From the root of a clean checkout with the same dependencies and GPU configuration, run the following.

```sh
python -m paired.data prepare
python -m paired.data verify
python -m paired.run predict --model large --assets assets
python -m paired.run predict --model qwen --assets assets
python -m paired.run verify
python tools/check_paired_local.py
```

The last command checks the sealed local completions with a second scoring implementation. It caches token decoding and counts correct pairs as sets. To rerun the exact original scorer, use `python -m paired.grade --check` instead. That path queries the tokenizer’s vocabulary size for every token and can be much slower. Both must match the same published bytes.

Predictions are resumable per domain. The runner will rebuild any missing prior feature banks. It uses the published deployment trace to fit only changes that actually reached the parent. It checks all 48 endpoint hashes per model under both original wordings before generating replies. This is an exact reproduction path. If the hardware, numerical kernels or feature cache differ, a changed endpoint can stop the run. Check the original experiment first. Keep independent replications and their hashes in separate checkouts.

The historical `python -m paired.run anchors` command derives the earlier output hashes from the original local `fieldtest` forecasts after checking their seal. For an exact replay the public hashes suffice. The original study used `python -m paired.run register` before inference and `python -m paired.run seal` before grading. Both records ship with this checkout. To grade a new set of predictions from the same fixed endpoints in a separate replication checkout, preserve a backup of the published paired commitment outside that checkout and move its copy out of `results/paired` before creating the new seal. Verify and record the new digest before `python -m paired.grade`. Compare the outputs under `runs/paired`. The offline public verifier checks only the pinned files of this release.
