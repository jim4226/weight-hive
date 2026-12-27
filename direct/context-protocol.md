# A practical alternative to editing

This supplementary comparison was specified after implementing the [direct edit study](protocol.md), before running any Banking77 model inference. Its results cannot alter the primary criterion, candidate budget, edited weights or evaluation pairs.

Would putting the same eight labeled key examples in the question work just as well? Run the identical unedited Qwen on the same official test requests. Keep the two labels, then add eight Message / Answer demonstrations in the original shuffled order, then the target message. Score A versus B using their next-token logits, as in the unedited reference. Include no gate examples. This is a low-setup competitor that uses **less** labeled evidence than the 32 cases available to the gated model.

Keep all pairs even if the model repeats the last answer or responds to label order. Compare aggregate accuracy, wins and paired task bootstrap intervals against both the unedited and edited systems. Count real input tokens with and without the demonstrations. This token difference does not imply an equivalent speedup. Key-value caching, setup cost and edit reuse matter. Treat it as a separate practical comparison. Leave raw queries and internal model activations out of the package.
