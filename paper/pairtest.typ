#import "style.typ": *
#import "tables.typ": *
#let keys=("large","qwen")
#let docs=keys.map(k=>json("../results/paired/"+k+".json"))
#let labels=("Qwen 1.5B","Qwen 0.5B")
#let controls=(("base","Frozen"),("checked","Model + check"),("count","Count + check"),("share","Share all"))

#titleline[10.3][Can the model finish both answers?]

Suppose the request reads “I’m leaving San Diego for New York.” Asking for the origin and destination separately gives a model two chances to name a city. Repeating the same city twice guarantees a miss. Even a correct first token leaves the model to decide what to say next and where to stop.

After seeing the one-word results, we #link(home + "/blob/b49474e7e7e4b7c3e289179f19cd6918a068a9f9/paired/plan.md")[specified a follow-up] on fresh requests. We held the earlier decisions fixed. For each field the model generated its own reply, one token at a time, without seeing the other query. *A request counts only if both replies match the complete annotated values and stop.* All 288 requests needed more than one token for at least one answer.

#numbers(
  ([Model],[Policy],[First token],[Full value],[Both],[Trimmed],[Same reply],[Outside]),
  docs.enumerate().map(((i,d))=>controls.enumerate().map(((j,arm))=>{
    let r=d.summary.held.percent.at(arm.first())
    let outside=d.summary.outside.percent.at(arm.first())
    (if j==0 {labels.at(i)}else{""},arm.last(),..(r.first_correct,r.strict_single,r.strict_both,r.trimmed_both,r.same_reply,outside.strict_both).map(x=>fixed(x)))
  })).flatten(),
  (1.36fr,1.52fr,1.06fr,1.03fr,.77fr,.99fr,1.09fr,.88fr),
  (left,left,right,right,right,right,right,right),fs:9.4pt,dy:3.9pt)
#cap[Table 10][Percentages on 240 requests across 15 held-out domains. First token and full value count individual answers. Both requires the pair. Trimmed ignores outer whitespace. Same reply counts pairs with identical trimmed replies. Outside gives strict pair accuracy on 48 requests from three domains absent from the one-word study.]

#sub[How much of the gain reaches the end of the answer?]

#numbers(
 ([Model],[Model − frozen],[Count − frozen],[Share all − frozen]),
 docs.enumerate().map(((i,d))=>{
  let t=d.summary.held.strict_both
  (labels.at(i),estimate(t.checked_vs_base),estimate(t.count_vs_base),estimate(t.share_vs_base))
 }),
 (1.48fr,2fr,2fr,2fr),(left,right,right,right),fs:9.5pt,dy:4pt)
#cap[Table 11][Change in strict pair accuracy, in percentage points, after practice on 12 domains. Intervals resample the 15 test domains, keeping all four orders together. The three outside domains are descriptive only (Appendix S).]

On the larger Qwen, first-token accuracy rose from 77.92% to 79.01% on these new turns, yet accuracy on a complete value fell slightly. Across 960 presentations the checked model fixed 59 pairs it had missed and lost 64 it previously solved. Every checked reply from this model stopped within the limit on the 15 held domains. On the three outside domains, both models lost ground. Those estimates come from just 48 requests.

Neither model showed a clear improvement over its starting point. Sharing every edit, the best policy for one word, also failed to show a clear gain. Dropping the requirement to get both fields right did not rescue the effect. Individual answer scores for the checked models changed by −0.26 and −0.36 points.

#sub[Do the results hold on the same 15 domains?]

One domain, Travel, lacked eligible pairs. After grading we #link(home + "/blob/main/paper/domain_match.json")[matched the remaining 15] across studies by domain and training order. The gains on single words were still +5.73 and +6.15 points. Relative to those gains, the changes on individual complete answers were 5.99 points lower on Qwen 1.5B and 6.51 lower on Qwen 0.5B. We changed the examples and the instruction as well as the scoring rule. This checks what the single-word gain predicts about a new request. It cannot tell us whether longer answers alone account for the difference.
