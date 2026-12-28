#import "style.typ": *
#import "tables.typ": *
#let keys=("large","qwen")
#let docs=keys.map(k=>json("../results/paired/"+k+".json"))
#let labels=("Qwen 1.5B","Qwen 0.5B")

#titleline[S][Holding the request fixed and changing the field]

#sub[Distinct turns with two distinct answers]

We went back to the Schema-Guided Dialogue archive. We excluded all 1,280 earlier dialogue IDs and normalized utterances. We used only turns with one frame, distinct field descriptions and two uniquely annotated spans with no overlap. Neither normalized value could contain the other. The sampler capped each value at 12 tokens. The 18 qualifying domains contributed 16 pairs apiece, with one pair per dialogue and normalized utterance. The #link(home + "/blob/main/paired/inputs.json")[manifest] records 530 multi-token values among 576 targets. In 242 pairs both targets spanned multiple tokens.

We preserved the original folds. For each of the 15 domains represented in both tests, we used only the four histories that never practiced it. Travel had no eligible pair. Alarm, Calendar and Homes were absent from all earlier histories. Each of those domains contributes the same 16 turns under all 16 histories. All scores average within domains first.

#sub[Replay the shared decisions, generate from scratch]

We rebuilt the final parent from the recorded shared updates for each order and policy. On each model all 48 sets of final first-token choices matched their original hashes on the earlier panel under both descriptions. This verifies choices on those prompts. Different weights can yield identical choices.

We used the original field descriptions. Each reply began in a fresh context and received no target, length or task key. At each step we appended the highest-scoring token. Equal generated prefixes for the same prompt shared the backbone until they diverged. The edit acts after the final attention operation. We required one of Qwen’s two stop tokens within 16 predictions, leaving at most 15 for content. The strict comparison preserves case, whitespace and punctuation.

#numbers(
 ([Model],[Pairs gained],[Pairs lost],[Model − count],[Model − share all]),
 docs.enumerate().map(((i,d))=>{
  let t=d.summary.held
  let gains=t.sums.values().map(x=>x.checked.strict_gains).sum()
  let losses=t.sums.values().map(x=>x.checked.strict_losses).sum()
  (labels.at(i),str(gains),str(losses),estimate(t.strict_both.checked_vs_count),estimate(t.strict_both.checked_vs_share))
 }),
 (1.45fr,1.15fr,.95fr,2.1fr,2.25fr),(left,right,right,right,right),fs:9.5pt,dy:3.7pt)
#cap[Table S1][Strict pairs gained or lost by the checked policy against frozen across 960 presentations of 240 distinct turns. Paired differences in points compare the checked policy with two other ways to place the edits. All three policies saw the same practice domains.]

#sub[Do installed edits reproduce the replay?]

For the first eligible history per domain we physically installed each of the four end states. We compared each next token on the prefixes of the first four replayed replies and checked restoration. The installed and replayed output heads used batches of eight and 32. Rounding can affect comparisons.

All 1,232 token choices on Qwen 1.5B and 1,368 on Qwen 0.5B agreed. This covers two turns per domain, including stops. Other prefixes could lead to different completions.

#sub[Exploratory comparison across studies]

For each shared domain we subtracted the frozen model’s score under each test. We then subtracted the one-word gain from the complete-value gain. The 95% intervals for this difference were −10.52 to −2.29 and −10.63 to −2.86 points in table order. We resampled the same 15 domains 10,000 times for both scores together. Each domain contributes 32 answers per order to each score from different turns. #link(home + "/blob/main/paper/domain_match.py")[Code and contrasts] include the count rule, unconditional sharing and the two-answer requirement.
