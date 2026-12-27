# Does a specialist still help when Qwen can look things up?

**Yes, but the gain is much smaller than the gain from keeping the text.** After a reset, adding an article-specific weight change to adaptive memory got 71 extra next tokens right in 73,728 attempts. Keeping the preceding text in Qwen's context beat that combination by 2,681.

[Interactive comparison](../docs/when-to-read.html) · [Raw HTML download](https://raw.githubusercontent.com/jim4226/weight-hive/main/docs/when-to-read.html) · [Frozen decision plan](https://github.com/jim4226/weight-hive/blob/5e359d095c7818f2bdaddaf21f36c349b2e8b831/articles/protocol.md) · [Reproduce](reproduce.md) · [Group totals](../results/articles/summary.json)

## What we tested

Give one Qwen2.5-0.5B-Instruct four documents. After reading 128 tokens in each, clear its attention history. Let it learn from the text it just saw. A **specialist** stores the weight change suggested by one article's prediction errors. A **shared write** adds the changes from all four articles into the same projection. The original model generates the gradients for both. No other model teaches Qwen. An external algorithm defines the update and chooses among a fixed set of actions.

We picked each update strength, each retrieval setting and two small selection rules on 64 articles. Then we tested on **384 different articles** in 96 groups. The comparison counts the last 96 positions of each of the final two blocks of each article. All methods predict the same tokens from their true prefixes. An article identifier is available. Everything resets after each group.

## Results

Lower log loss means the model assigned more probability to what appeared next. Accuracy answers a different question. Did its single most likely token match? The two can disagree.

| Direct history | Strategy | Nats per token ↓ | Top choice ↑ | Correct | Net vs reset |
|---|---|---:|---:|---:|---:|
| Current block | Unchanged Qwen | 2.96250 | 42.86% | 31,600 | 0 |
| Current block | Always share, local strength | 3.04932 | 42.68% | 31,470 | −130 |
| Current block | Always share, calibrated | 2.95134 | 43.31% | 31,930 | +330 |
| Current block | Wrong specialist | 2.97643 | 42.84% | 31,584 | −16 |
| Current block | Correct specialist | 2.94590 | 43.45% | 32,035 | +435 |
| Current block | Choose once per round | 2.94689 | 43.39% | 31,988 | +388 |
| Current block | Choose once per token | 2.93782 | 43.56% | 32,116 | +516 |
| Current block | Fixed memory weight | 2.83797 | 43.84% | 32,323 | +723 |
| Current block | Fixed memory + edit | 2.83362 | 44.02% | 32,453 | +853 |
| Current block | Adaptive memory | 2.80787 | 44.53% | 32,828 | +1,228 |
| Current block | Adaptive memory + edit | **2.80573** | **44.62%** | 32,899 | +1,299 |
| Full text | Unchanged Qwen | 2.52945 | 48.26% | 35,580 | +3,980 |
| Full text | Small local edit | 2.52792 | **48.34%** | 35,641 | +4,041 |
| Full text | Small memory weight | **2.52320** | 48.29% | 35,601 | +4,001 |

## When did a weight change earn its keep?

1. **Keep document-specific knowledge local.** The primary test favored the specialist over calibrated sharing by **0.00544 nats per token** (paired 95% interval 0.00264 to 0.00809). The specialist won 71 of 96 groups and got 105 more top choices right, a gain of 0.14 percentage points (0.02 to 0.26). The reduction in perplexity was 0.54%. There was a real tradeoff. The specialist repaired 1,658 original mistakes but spoiled 1,223 correct answers.
2. **Give sharing a fair strength.** Applying four corrections at the local strength of 0.01 lost 130 answers. Using 0.003, selected on development, gained 330. The main difference would have looked much bigger if we gave sharing the same step size and stopped there.
3. **Check the decision frequency.** The rule that followed the best action from previous rounds lost 0.00099 nats relative to always calling the specialist. Its interval included zero. Choosing on each token saved 0.00808 nats (0.00621 to 0.01002) and added 81 correct choices. This selector requires a history lookup. It can choose a shared forecast for one token while retaining the original and local branches.
4. **Give that lookup a vote.** Letting similar earlier contexts vote directly at a fixed 10% weight beat always using the local edit in 95 of 96 groups. A learned weight improved log loss in all 96 groups relative to the fixed mixture. Once this adaptive memory was available, a small local correction saved another 0.00214 nats (0.00155 to 0.00270) and gained 0.096 percentage points of accuracy (0.020 to 0.170).
5. **Preserve context when feasible.** Unchanged Qwen with the preceding blocks beat even adaptive memory plus an edit on loss in every group. Keeping both the text and a local edit added 61 correct answers over the text alone, but the interval for that accuracy difference crossed zero. The best loss came from retaining the text and adding a 1% memory vote.

We resampled whole four-article groups together 10,000 times. Only the specialist-versus-calibrated-sharing log-loss comparison was primary. The rest are descriptive. The [study records](../results/articles) and [audit](../tools/audit_articles.py) preserve the sign, magnitude and uncertainty of every planned comparison.

## Did the weights really change?

For efficiency the main experiment applies the product of two small matrices at Qwen's last feed-forward projection. On the first eight evaluation articles we separately [wrote the dense changes](physical.py) directly into the weight matrix and ran the actual model. We tested 768 positions each for the unchanged, shared and local paths. **All 2,304 top choices agreed** between the direct and factorized runs. The largest absolute log-loss difference was below 0.000059 nats. Each temporary installation restored the original tensor exactly. These checks reuse positions already scored.

## Limits

Before block four, remembering 384 token IDs as 32-bit integers costs 1.5 KiB. Retaining 288 pairs of float32 vectors for one correction costs 6.33 MiB. A float32 memory with 288 hidden vectors and one 32-bit token ID per vector costs about 1 MiB. These payload comparisons exclude inference buffers, attention states and the cost of replay. Storing a factorized update can be cheaper than another model and still be much more expensive than saving the words.

The source is a [study-specific split of WikiText-2 raw training text](source.md). This is an interrupted prediction test with known article identity and a 512-token horizon. It cannot rule out pretraining overlap, establish quality of free-form writing, or show that the model can invent an optimizer. See [related findings](research.md) and the [blind extension](../blind/design.md) for the next question.
