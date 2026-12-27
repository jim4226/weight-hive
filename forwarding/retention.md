# Can a shared edit spare an old task?

This is a diagnostic on previously used evaluation data. We set the methods below after seeing the four-language study and all speech placement choices. We have not yet scored the speech tests or measured cross-task interference. There is no independent third test hidden in this exercise.

Imagine one transformer supports two explicitly selected services, a 60-intent assistant and a 14-intent classifier for spoken banking requests. Install the shared part of a banking correction. Is the assistant still the same?

Use the speech model's centered six-order decisions, regardless of their reported accuracy. Use the entire sum of the shared changes for both tasks. Its three optional specialist updates apply only to their own speech locale when the banking service is selected. Do not activate them on the older task. Also report an indiscriminate global write for comparison. A service switch that loads the original weights on the old task is an exact retention baseline, assuming the service is known.

## Fixed comparisons

* Measure all 7,004 earlier language decisions with the ordinary pooled classifier and with the original 12.5% routed policy. Record changes, fixes, breaks and drift in class scores. Compare the new speech classifier on all 2,658 speech requests with and without the constraints.
* Test three forms of the same edit. Start with the ordinary minimum-norm change. Then preserve the old pooled classifier's scores. Finally protect the pooled, shared and four local heads together. The extra cost is an offline solve, with no extra inference head at runtime.
* Check actual transformer runs with the centered policy's shared change. Use 64 random original assistant families (256 messages) and 16 speech messages per locale. Use seed 73517 and iterate in ascending locale order. Select before reading any labels. Check the old task on the shared patch, and include local corrections for the sampled speech cases that need them.
* On the same 256 old prompts compare the language model's own next-token top choice and probability distribution with the original. Measure average KL from the original distribution to each edited distribution in nats. Ignore non-token padding entries beyond the tokenizer vocabulary. This measures collateral change to the next token in one prompt format. It cannot establish the quality of general text generation. Skip reading or exporting predicted words.

## Why preservation is possible here

Let N map the final residual to the banking scores and O collect the old residual-to-score columns. All other inputs to the readouts are upstream of the one parameter changed. For an unconstrained change D to the final down projection, seek X with

    Nᵀ X = Nᵀ D          Oᵀ X = 0

Remove from N the subspace spanned by O, giving B. Solve X = pinv(Bᵀ) Nᵀ D and check both equations. This holds for fixed linear readouts with enough independent residual directions. Deny a permanent edit when the equations cannot both be met. One model's language head or an unknown downstream task does not automatically enjoy this protection. Compare norm growth and test double precision arithmetic separately from float32 inference.

This uses familiar constraints from [orthogonal gradient descent](https://proceedings.mlr.press/v108/farajtabar20a.html) and [AlphaEdit](https://proceedings.iclr.cc/paper_files/paper/2025/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html). Here we protect explicit output directions for a final projection. The additional language-head diagnostic is motivated by [evidence on broader model-editing effects](https://aclanthology.org/2024.emnlp-main.934/).
