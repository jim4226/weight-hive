# Could Qwen write eight numbers to make itself better?

**The weight changes worked mechanically. Qwen was a poor judge of which numbers to write.** The edited model answered 55.07% of the 3,040 held-out requests correctly. With the same 16 attempts and practice check per pair, random search averaged 66.65% over 100 separate runs. Matching a request to the nearest of eight examples scored 80.43%.

[Study design fixed before scoring](protocol.md) · [Prompt comparison](context-protocol.md) · [Full results](../results/direct/summary.json) · [Inspect each tool](../docs/lab.html#direct) · [Run locally](../docs/reproduce.md)

## A real edit with a small interface

Take the choice between a question about disposable card limits and a refund request. Tool 0 gets only those two labels. The system knows the tool number in this experiment. For each pair, eight labeled examples define directions that can move the model's answer toward A or B. The model receives a table of its scores, current coefficients and desired answers. It proposes a step of −1, 0 or +1 for each of the eight coefficients. A fixed formula converts the proposal to a rank-one change in the final MLP down projection. A separate set of 24 labeled practice requests decides whether to keep it.

Each round permits eight proposals including one greedy attempt. Ties retain the current state. The accepted change is physically merged while the model writes a second proposal. Each specialist shares the original model. After the call the software restores the exact starting matrix. The model never writes a program or modifies the saved checkpoint.

Most scores come from replaying cached activations with the exact final normalization. Two real test calls per pair checked the merged matrix. All 76 choices agreed with replay, with a maximum absolute margin difference of 0.000314. All 152 matrix restoration checks passed. A weight change this late can shift a decision boundary without improving reasoning.

## What improved, and at what cost?

| Method | Accuracy |
| --- | ---: |
| Unedited, same pair-specific prompt | 50.00% |
| First greedy edit with no practice gate | 50.00% |
| Best retained after one round | 51.88% |
| **Two rounds of model-written edits** | **55.07%** |
| Original weights used to propose round two | 55.16% |
| [Show eight examples in the prompt](../results/context/summary.json) | 56.81% |
| Tune one constant score offset on practice examples | 62.47% |
| Uniform random proposals with the same gate | 66.65% |
| Move each mistaken key toward its label | 72.60% |
| Nearest of the eight keys in the model's hidden features | 80.43% |

* Compared with the starting model, the writer fixed 229 answers and spoiled 75. Its mean gain was 5.07 percentage points, with a 95% paired bootstrap interval of +2.96 to +7.37 over 38 tasks. Its score improved on 20 pairs, tied on 16 and fell on two.
* Compared with random search, the difference was **−11.58 points**, with an interval of −14.15 to −9.06. The writer beat random on only two pairs. The prespecified test therefore failed. Each random run had its own full budget. The mean includes all 100 runs.
* The demonstration prompt used 691,184 input tokens versus 223,104 for the short prompt across all test calls. It had no practice gate. The writer trailed it by 1.74 points, with an interval of −6.02 to +2.01. Input length alone cannot compare total costs. Editing requires separate proposals, practice labels and verification.
* When we restored the original model only for generating second-round proposals, 42 of 2,432 proposed digits changed. Three of 38 final edits changed, altering 51 final predictions. The adapted proposer got three fewer questions right. The two versions saw the same updated scores, starting coefficients and random numbers. This comparison isolates the effect of editing the proposer itself.

## Why didn't the writer help more?

A [post-score diagnostic](../results/direct/diagnostic.json) found that the unedited system always preferred A. That held on all 1,216 support requests and all 3,040 test requests. Yet its B-minus-A score ranked a random B example above a random A example 71.28% of the time within pairs on average. Useful information survived beneath the threshold. This collapse is specific to the checkpoint, prompt and scoring rule here.

The greedy proposal made no change in **68 of 76 rounds**. Across the original 4,864 proposed digits, 3,723 left a coordinate alone, 855 pushed toward A and just 286 toward B. This is the opposite of the direction a model with a strong A preference often needed. Even the score offset alone beat the writer.

In a live CPU call we asked, *How can I ask a shop for a refund on an order?* Both the original model and tool 0 picked disposable card limits, despite five changed coordinates and a higher aggregate score for that pair. The live test did restore the weights. This is a short illustration outside the scored sample.

The [next test](../routing/README.md) sets the initial threshold using only the eight original keys and asks a separate, practical question. If the system has to identify the right tool from the message, does invoking it earn an extra forward pass?

[All decisions](../results/direct/predictions.csv) · [Task scores](../results/direct/tasks.csv) · [Proposal and gate counts](../results/direct/rounds.csv) · [Random runs](../results/direct/random.csv) · [Data and credits](../docs/sources.md)
