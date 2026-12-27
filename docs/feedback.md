# What can one bit teach an intent classifier?

The nearest-neighbor policy in the [CLINC study](coverage-protocol.md) switched to memory for active predictions after the first block with at least eight accumulated correct guesses. Any active label missing at that point became unreachable. The policy could only store examples of labels it could already predict.

The [replication protocol](../replication/protocol.md) keeps a starting score for every label. We use the American English portion of [MASSIVE, introduced by FitzGerald et al.](https://aclanthology.org/2023.acl-long.235/), a multilingual collection of virtual assistant requests. Each menu contains 16 active and four protected intents. The guard preserves every prediction that the frozen classifier assigns to a protected intent, including mistakes. Training draws include only active intents. We give each active intent represented in the test set equal weight because some intents are much more common than others.

## Where the scores come from

Frozen Qwen encodes each request. The [initial classifier](../hive/online.py) builds one reference vector per intent from its name and six Qwen-generated requests. Its scores are cosine similarities to those vectors. At classification time we use those 20 scores directly, without decoding answer letters from Qwen's next-token logits.

[Zhang et al.](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950487.pdf) add similarity-weighted votes from labeled images to frozen CLIP class logits in Tip-Adapter. [Nie et al.](https://arxiv.org/pdf/2212.02216) interpolate two probability distributions in their text classification preprint, one from labeled neighbors and one from a language model. Both methods use labeled support examples.

Our [retrieval rules](../replication/study.py) work directly with cosine scores. Open nearest takes the higher of the initial score and the closest stored example's score for each class. The blended rules average the initial score with either the closest score or the mean of up to three closest scores within that class. Classes without examples keep their initial scores.

[Proto-Adapter](https://www.mdpi.com/1424-8220/24/11/3624) compresses labeled examples into class means and adds their scores to CLIP logits. Our [confirmed head](../hive/heads.py) sums accepted vectors for each class, normalizes the sum, adds that direction to the initial direction and normalizes again. This last step matters. For two perpendicular unit vectors, a query pointing along the first gets an average score of 0.5. Its cosine with their combined direction is about 0.71.

## Why use two histories?

[Kakade et al.](https://homes.cs.washington.edu/~sham/papers/ml/banditron.pdf) formalize feedback that reveals whether the issued prediction was correct. Their Banditron explores randomly. In our comparison, each feedback policy chooses the highest eligible score. After each block of 32 requests, the evaluator compares guesses with training labels and returns one bit per guess. The confirmed head and retrieval policies keep only correct active guesses. A separate baseline trusts every active guess without feedback. [Falke and Lehnen](https://aclanthology.org/2021.emnlp-main.91/) also study learning from confirmed predictions, with feedback covering domain, intent and slots together.

Each policy's guesses determine which examples it can collect. Running each independently tests the whole learning process. Giving retrieval the confirmed head's exact examples isolates how the methods use the same evidence. That history still reflects the head's choices.

A [third comparison](../replication/collector-protocol.md) gave the compact head and three retrieval methods identical examples from the independent frozen classifier. On MASSIVE, open retrieval averaged 61.24% by intent versus 58.13% for the confirmed head, using about 12 times as much adaptive state. [Results and denominators](../replication/README.md)
