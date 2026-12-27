# Does the protection travel to a different prompt?

The previous test used assistant requests in the same format as the sensitivity estimate. The weighted edit changed zero out of 1,024 top tokens in that setting. This is a prespecified follow-up after observing that result and checking that enough long validation rows exist. It tests **plain text continuation** using the actual network. Nothing from the new sample enters the correction or its sensitivity estimate.

## Protocol

Use the [WikiText-2 raw validation partition](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). Tokenize each nonblank row separately with the original Qwen tokenizer, without special tokens, chat formatting or added text. Keep at least 65 tokens, discard every repeated 64-token prefix and sample 512 unique rows without replacement, seed 49127. Input is exactly the first 64 tokens, and the observed 65th token is the target. No paragraph, identifier, token or individual prediction is exported.

Use the already chosen [wide all-errors banking edit](refinement_results.md), including its original regularization. Take the same projection bases and sensitivity calibration as the [previous experiment](curvature.md). Evaluate the unmodified model, its minimum-norm change, the edit preserving the registered classifiers and the sensitivity-weighted version. Actually merge each update into the final feed-forward projection using float32. Compute scores for every valid token ID using float64 normalization of the resulting logits. Check the recovered weights after every modification.

Primary question: does the weighted form reduce **mean KL from the original probabilities** relative to the form protecting only old classifiers? Report a paired 95% interval by sampling 512 rows with replacement, 10,000 replicates, seed 71634. Also report top-token changes, exact top-token hits and negative log probability of the true next token. Report the differences in that last quantity against baseline with paired intervals. An edit can move the distribution while improving the observed next-token score. Zero distribution movement alone does not demonstrate helpful adaptation. An explicit banking-only switch retains the unchanged model for this exercise by construction.

This is a fixed prefix sample from one English corpus. Passages may be related or familiar from pretraining. The descriptive intervals resample paragraphs, ignoring dependence among articles. The means are for these selected 65th tokens and must not be presented as standard WikiText perplexity.

## Attribution

Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). WikiText is drawn from English Wikipedia. See the [Salesforce dataset card](https://huggingface.co/datasets/Salesforce/wikitext) and the [CC BY-SA 3.0 terms](https://creativecommons.org/licenses/by-sa/3.0/). This noncommercial check tokenizes and subsamples the input and distributes only aggregate observations. The independent authors and dataset providers have not reviewed these results.
