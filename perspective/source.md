# GoEmotions individual ratings

The task is to predict which of 28 choices a known reader made on a new comment, **conditional on that reader selecting exactly one label**. Different readers may choose different labels for the same text. Each eligible choice is its own target. The unit assigned to a split is the entire comment.

## Source and terms

Google Research released GoEmotions. Credit goes to Dorottya Demszky, Dana Movshovitz-Attias, Jeongwoo Ko, Alan Cowen, Gaurav Nemade and Sujith Ravi, [*GoEmotions: A Dataset of Fine-Grained Emotions*](https://aclanthology.org/2020.acl-main.372/), ACL 2020, pp. 4040–4054.

The [Google Research license statement](https://github.com/google-research/google-research/blob/master/README.md) assigns [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) to datasets and [Apache 2.0](https://github.com/google-research/google-research/blob/master/LICENSE) to source files. CC BY requires attribution, a link to the license and notice of changes when sharing adapted material. This study filters ratings, removes duplicate texts, replaces reader identifiers with local ordinals and creates its own partitions. Attribution implies no endorsement by Google or the authors.

The [official project README](https://github.com/google-research/google-research/blob/master/goemotions/README.md#data) describes three original CSV files containing one rating per row. The separate agreement-filtered TSV files lose the reader-level information this study needs. The [loader](data.py) verifies these exact bytes before parsing.

| Google Research file | Bytes | SHA-256 |
|---|---:|---|
| [Part 1](https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_1.csv) | 14,174,600 | `cac049036bad5d68d1081f72b65f2cc51e4df82af05e3e22cfa747051cac1af3` |
| [Part 2](https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_2.csv) | 14,173,154 | `f699ecc5aa425c1720c1d02475f1e41815244b680bd75b282eb770d2c76cd84d` |
| [Part 3](https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_3.csv) | 14,395,164 | `467f1e7191af00f2e76cc7f425885c2dc304bea8aff284b10e8c460d22f2e1af` |

## Selection and grouping

The three pinned files have 211,225 rows from 82 readers and **58,011 distinct comment IDs**. Google's README reports 58,009 examples. We count literal IDs across all three original files and leave that discrepancy explicit.

1. Group by the exact comment ID across files. Require consistent text for each ID and validate the header, row length, IDs, clarity flag and binary indicators. Use the 28 class columns in their original order.
2. Exclude every ID whose normalized text also occurs under another ID, including IDs with no eligible ratings. Normalize with Unicode NFKC followed by case folding. Replace each run of non-alphanumeric characters with a space and trim. This removes 1,220 IDs in 396 groups. Keep the original text for each surviving comment.
3. Skip individual ratings marked very unclear or having zero or multiple choices. Collapse identical eligible ratings from the same reader on the same comment. Discard the entire pair if eligible choices conflict. The pinned data have no repeated reader-comment pairs.
4. Require at least two distinct eligible readers per comment and at least 200 retained assignments per reader. Repeat both filters until stable. Eligibility uses **assignment counts across all partitions**. The readers in this cohort are known in advance. Each appears in all four splits.
5. Map retained reader IDs in numeric order to consecutive integers starting at zero. Sort the pairs of reader index and class index within each comment by reader. The loader ignores author, forum, thread, timestamp and other metadata.

Hash the UTF-8 string `wh-perspective-1:` followed by the exact comment ID with SHA-256. Use the full lowercase hexadecimal digest as the item key. Read the first eight digest bytes as an unsigned big-endian integer and divide by 2⁶⁴ to assign a split. Sort each split by the full key.

| Split | Fractional interval | Comments | Assignments | Readers |
|---|---|---:|---:|---:|
| Fit | [0, 0.45) | 22,460 | 71,890 | 67 |
| Feedback | [0.45, 0.70) | 12,613 | 40,559 | 67 |
| Tune | [0.70, 0.80) | 5,097 | 16,396 | 67 |
| Test | [0.80, 1) | 10,199 | 32,710 | 67 |
| **Total** | | **50,369** | **161,555** | **67** |

An item contains its original text, key and sorted votes. The split fingerprint hashes one compact UTF-8 JSON array `[text,key,votes]` per item in order, with a newline after each. The key is reproducible from public IDs and offers no confidentiality. The original CSVs include personal identifiers and potentially offensive content. Keep them in the ignored local cache. This study publishes no posts, individual annotations, comment keys, reader IDs or fitted weights.

## What the split can establish

Comments and normalized duplicates stay together or are excluded. The grouping does not rule out related comments, shared authors, shared threads or prior exposure during model training. The same reader can occur in every stage. This design measures choices by this reader cohort, with no claim about unseen readers or anyone's internal emotional state. Google documents [limitations of the source population and annotation process](https://github.com/google-research/google-research/blob/master/goemotions/README.md#disclaimer).

## Reproduce

Run from the repository root using Python 3.11 and the standard library.

```sh
python -m perspective.data prepare
python -m perspective.data check
python -m unittest discover -s tests -p test_perspective_data.py
```

The first command downloads missing files into `cache/perspective/` and verifies existing files. The second checks the cache offline. Both print only counts. The [tests](../tests/test_perspective_data.py) use synthetic rows and no network.
