# Can the model find a specialist without a task ID?

The original runs provide a task ID to retrieve each saved copy. That makes every unseen task use its parent, even if an earlier specialist could help it. This secondary study allows a specialist to answer *any* request. It asks what automatic retrieval adds to or takes away from accuracy. We chose this test after seeing the original study and before scoring the extra 1,746 questions. It reuses the same extra questions and paired fit as the answer-order test. We do not change the primary outcome of the paper.

## A fixed bank, two decisions

A question is new to the bank if its source is among the 11 untouched tasks. A return question belongs to one of the 44 earlier tasks. Use the fixed five panels, eight training orders and two evaluation displays, with no transfer of state across runs. Start each run with no specialists. At tasks 11, 22, 33 and 44, evaluate the unchanged panel. At 44, also revisit all trained tasks. Every query sees one display once.

Always keep the shared model fixed. Each arrival deposits the same private correction as the **Both** condition in the [mapping test](../swaptest/plan.md). Each fit uses the first 16 labeled examples of the task in both orders. There is no retrieval during training. This isolates (1) which saved weights to consult and (2) when to decline a match. The answer is always that of a single selected specialist or the unedited model. No ensembles.

* **Base** never calls a specialist. **Key** uses exact matching of the full instruction. We verified that the 55 definitions are unique and repeated on these new queries. This recovers the supplied-key control without a separate ID. A question with a new definition falls back to base. Exact lookup makes recall easy here. It cannot use a related specialist for a new task.
* **Near** uses the language model’s activation entering the final down projection for the query. It includes the unchanged instruction, options and question. For each specialist, average the 32 unit-normalized activation vectors on its fitting set, then normalize the mean. Choose the largest cosine similarity, breaking ties in favor of the earliest arrival.
* **Gate** uses the same nearest specialist only if its similarity strictly exceeds a learned cutoff. Otherwise use base. The model representations supply the similarity. A deterministic rule sets the cutoff.
* **Body** and **Body gate** repeat the last two rules using only the input text for retrieval. Lowercase with Unicode case folding, collapse whitespace, pad with two spaces on each end, and count character trigrams in 4,096 bins using a two-byte BLAKE2b digest modulo 4,096. Use the same normalization and training rows. The duplicated text vectors for the two displays are identical. The answer generator still sees the full prompt. This control changes the representation as well as removing the shared instructions and answer options.

## Calibrate rejection without test tasks

At every checkpoint, use the second block of 16 **unlabeled** examples from each registered task, in both orders. Their source is known. Each row asks two questions. Does the router call the correct specialist when it is present? Does it decline to call any specialist when that one is removed? For a given threshold, count correct calls in the first case plus correct rejections in the second. Maximize their sum. Consider all observed winning and missing-key maximum scores and a threshold below all scores. Choose the largest threshold on ties. The calibration balance is deliberate. It need not match deployment.

Only the first two practice blocks of registered keys supply the centroids, patches or calibration. Each patch, centroid and per-query comparison can be computed independently before forming a bank. Mask all unavailable columns **before** nearest selection and threshold fitting. The learned rules receive no source ID at query time. True keys are available only to the exact-match control and to count routes. The order of the two display conditions does not affect training. Both specialists and centroids cost storage. The gate also needs access to the calibration vectors or their similarities for each new bank.

## Endpoints and checks

For each checkpoint report equal-task mean accuracy on untouched tasks. At the end report return accuracy, call rates and correctly routed returns as a share of all returns. Compare each method on new tasks with the frozen model, and on returns with the frozen model and the exact lookup. Use paired task-level 95% intervals conditional on these histories, 10,000 draws of 55 indices with replacement (Python 3.11, `random.Random(72271).choices`), linear interpolation at the 2.5th and 97.5th percentiles. Exploratory, no multiplicity adjustment.

Freeze both routes and answer predictions for all three models before opening the fresh answer file. No per-example questions or outputs go in the public release. Check both the base and keyed per-task counts against the separately generated answer-order results. These experiments cannot establish robustness to paraphrased instructions or open-ended generation.
