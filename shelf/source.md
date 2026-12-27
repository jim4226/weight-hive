# A shelf of Python manuals

The source is the Python Software Foundation's [3.13.7 release archive](https://www.python.org/ftp/python/doc/3.13.7/). The [plain-text ZIP](https://www.python.org/ftp/python/doc/3.13.7/python-3.13.7-docs-text.zip) is 4,230,521 bytes. Its SHA-256 is `0ba2a63ebe1540246c8fd3139b9522aeca75c993cdb25b20db9f1fc5815a6c80`. The patch version fixes the release independently of future documentation updates.

## Local preparation

Run this once from the project root to opt in to the download.

```sh
python -c "from shelf.source import prepare; prepare()"
```

[The loader](source.py) verifies the length and digest before staging the file at `cache/shelf/manuals.zip`. An existing file must pass the same checks. For a disconnected machine, copy that ZIP to the same location. Selection runs offline. It verifies the bytes before opening the ZIP, bounds the member count and sizes, checks paths and file types, and reads only approved UTF-8 members into memory. No member is unpacked to disk and no example code runs.

## One passage per manual

1. Take 216 fixed candidate paths in ascending order, covering library reference pages, C API pages, language topics, tutorials, HOWTOs and extension guides. This omits whole categories such as release notes, indexes and networking manuals.
2. Remove each document's opening title and underline. Treat source links and paragraphs flagged by the fixed filter as hard boundaries. The filter screens for cryptography, security, networking, medicine and biology, including incidental mentions. This conservative word screen can discard ordinary material and cannot guarantee semantic separation.
3. Encode each contiguous span in order with the study tokenizer and no special tokens. Take the first 512 tokens of the first span long enough. Never join text across a boundary. Split the passage into four consecutive 128-token blocks.
4. Check every 64-token window at every offset, including windows crossing block boundaries. Discard all owners of any repeated window, including an internal repeat. Do not resample a replacement passage. This check still allows shorter boilerplate, paraphrases and related topics.
5. Require at least 144 surviving manuals. Permute their sorted positions with `numpy.random.default_rng(78731).permutation(count)` and use every complete group of six. The first four positions in each group enroll, and the last two supply unfamiliar requests. No manual occurs twice.

`groups, count = select(tokenizer)` returns an int64 array of shape `(count // 6, 6, 4, 128)` and the eligible count before dropping the incomplete final group. The [synthetic tests](../tests/test_shelf_source.py) require neither data nor a model.

## Attribution and scope

Python documentation is covered by the [PSF License Version 2](https://docs.python.org/3.13/license.html). Code examples also carry the Zero-Clause BSD option. Keep the archive's bundled `license.txt` and notices intact. The public record describes the transformations and reports aggregates without reproducing passages or token sequences.

Here “unfamiliar” means the manual supplied no enrollment in this group. These public documents or earlier editions may have appeared in pretraining. A manual can identify itself through vocabulary and code even after its title is removed.
