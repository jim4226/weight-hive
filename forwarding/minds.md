# MInDS-14 transfer split

This is a new split of [PolyAI's MInDS-14](https://huggingface.co/datasets/PolyAI/minds14/tree/c4a4bb7b9037f8cb1e0bb046c635f54d8d445195/data). [Gerz et al., EMNLP 2021](https://aclanthology.org/2021.emnlp-main.591/) collected spoken banking requests in 14 language varieties, including three varieties of English. Use only the original-language automatic transcript (`text_asr`) in the model prompt. The classifier may use the known locale as a routing key. No translation, intent label, filename or source ID belongs in the prompt.

## Source and terms

The [dataset card](https://huggingface.co/datasets/PolyAI/minds14) lists CC BY 4.0. The pinned archive's own `MInDS-14/license.md` specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We follow the more restrictive notice for this noncommercial research. Credit goes to PolyAI and the authors of the linked paper. Changes here consist of selecting transcripts, filtering and creating new partitions. The public split record contains only counts and hashes.

[The loader](minds.py) requests bytes 261 through 469793 inclusive of the 471,355,396-byte archive. This 469,533-byte range contains the text archive and license, ending before the audio. The loader checks the response range before reading and verifies both the range and inner ZIP with SHA-256. It saves the range under ignored `cache/minds/`. It never extracts files to disk or downloads the separate auxiliary data.

## Selection

Assign a stable integer source ID by traversing the locale CSVs in sorted filename order, then their records in file order. Intent IDs and region IDs index the sorted intent names and locale codes. Match text by case-folding and joining Unicode word tokens with one space. Preserve original text for the model.

From 8,168 requests we removed all 559 occurrences of 203 repeated normalized texts. We removed a further 14 matches against earlier datasets. The audit covers every partition of Banking77, CLINC150, HINT3 v2 and all 51 locales in MASSIVE 1.0. The routine loader uses hashes of the corresponding source IDs to reproduce those exclusions without downloading the earlier corpora. Exact matches cannot detect paraphrases or establish what the language model saw in pretraining.

| Stage | Requests | Recording groups | Minimum per locale and intent |
|---|---:|---:|---:|
| Fit | 3,798 | 3,786 | 11 |
| Tune | 1,139 | 1,132 | 3 |
| Hold | 2,658 | 2,650 | 7 |

All 196 locale and intent combinations occur in every stage. Assign 35% to hold and 15% to tune by largest remainder within those strata. The rest enter fit. Use a fixed SHA-256 ordering with prefix `minds14-v1` for quota ties, recording groups and the final order of each stage. Within a stratum fill hold first and tune second, deferring any recording group that would straddle a boundary. Reserve hold for the frozen policy. This split differs from the paper's random cross-validation.

**Speaker overlap remains unknown.** The files provide no documented speaker ID. We conservatively group segments sharing the same opaque recording prefix of the form `CA` followed by 32 hexadecimal digits and a numeric segment suffix. This ties 52 retained messages into 25 groups. Other numeric response counters can repeat across unrelated folders. No claim of speaker independence follows from this split.

## Reproduce

Run from the repository root with the existing Python environment. No new packages, credentials, speech tools or model are required.

```sh
python -m forwarding.minds prepare
python -m forwarding.minds check
python -m unittest discover -s tests -p test_forward_minds.py -v
```

The first command downloads only the pinned range when absent. The other commands run offline. To recheck the prior exclusion mask using the earlier local datasets, run the following after preparing the original assets and HINT3 cache.

```sh
python -m forwarding.minds audit --assets assets --hint cache/transfercase
```

`forwarding.minds.load(Path("cache/minds"))` returns the sorted labels, sorted locales and a dictionary of `scope.data.Entry` lists under `fit`, `tune` and `hold`. Each list must match its pinned count and ordered content hash. For grouped resampling, `forwarding.minds.rows(root)[3]` maps each source ID to its recording group.
