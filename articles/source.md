# Article streams from WikiText-2

The calibration and evaluation samples both come from the **raw training
partition** of WikiText-2. These are study-specific splits. The loader uses
neither the official validation partition nor the official test partition.

## Reproducing the sample

Call `articles.source.prepare()` once. It downloads the
[pinned train Parquet](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet)
to the ignored path `cache/articles/train.parquet`. The loader checks the
6,357,543-byte length and SHA-256
`e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`
before installing the file atomically. A failed check on an existing file
stops the run. `articles.source.select(tokenizer)` checks the bytes again
before reading the text column and requires no network connection.

1. Read rows in file order. Each level-one heading starts a new article.
   Drop headings of every depth and blank rows. Trim each paragraph's outer
   whitespace and join body paragraphs with two line feeds. Never borrow
   text from a neighboring article.
2. Normalize titles with Unicode NFKC and case folding. Collapse each run of
   nonalphanumeric characters to a space and trim. Count titles across the
   whole partition, including short articles. Exclude every occurrence of
   a repeated title and any empty title.
3. Encode the body with the study's local Qwen tokenizer without special
   tokens or chat formatting. Require at least 512 tokens and use exactly
   the first 512. For every prefix of sufficient length, hash each of its
   385 contiguous 128-token windows, including windows crossing block
   boundaries. Exclude all articles involved in a repeated window, even
   within one article.
4. Keep the remaining articles in file order. Draw 448 indices without
   replacement using NumPy `default_rng(290471).choice`. Take the first 64
   for calibration and the remaining 384 for evaluation. Preserve the order
   of four adjacent 128-token blocks inside each article. The return values
   are two `int64` arrays of shapes `(64, 4, 128)` and `(384, 4, 128)`,
   followed by the eligible count before sampling.

With the local tokenizer, 629 top-level articles yielded 620 distinct
normalized titles. Of 13 articles with repeated titles, 12 were also among
the 26 short articles. No 128-token window repeated among the full-length
prefixes. That left **602 eligible articles**. The sampled prefixes contain
172,480 distinct 128-token windows. Articles can still share topics, shorter
phrases or paraphrases, and the model may have encountered the text during
pretraining. Blocks from one article should stay together in any resampling.

## Attribution and terms

WikiText is drawn from English Wikipedia contributors' work. Stephen Merity,
Caiming Xiong, James Bradbury and Richard Socher describe the corpus in
[Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843).
The [pinned Salesforce dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)
lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and
GFDL in its metadata. Its licensing paragraph instead links to
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Check the
applicable attribution and share-alike terms before redistributing material.
This study keeps the archive, extracted passages, titles and token sequences
local. Only the selection procedure and aggregate counts are published here.
