#import "style.typ": *
#import "tables.typ": *

#let data=json("../results/prospect/plain.json")
#let label=("Checked","Share all","Self-labels","Two-view voter")
#let policy=("checked","share","blind","distill")

#titleline[H][Does the edit change unrelated predictions?]

#sub[A check outside the answer menu]

We chose 32 passages from the #link("https://docs.python.org/release/3.13.7/")[Python 3.13.7 manuals] and 32 from #link("https://arxiv.org/abs/1609.07843")[WikiText-2]. These are public sources used in earlier Weight Hive studies. We used a later 128-token window in each document and screened out repeated spans of 64 tokens. We fixed #link(home + "/blob/3e7450f5bd02e46aa32647cf4e446a39a44ada54/prospect/plain.md")[the procedure and passage hashes] before grading. These materials may have occurred in pretraining. Our purpose is to measure whether writing a correction for a binary decision affects another use of the same model.

At 16 evenly spaced locations per passage, we supplied the true prefix and evaluated the model over its full vocabulary of #data.vocabulary output slots. There is no instruction or A/B prompt. The 1,024 target tokens are reused across histories. We compare each endpoint against the original Qwen 0.5B, without calling a specialist. A fork-only policy therefore has zero change by construction.

#numbers(
  ([Source],[Policy],[Loss Δ],[Minimum],[Maximum],[Top-1 Δ],[Changed]),
  ("manuals","articles").enumerate().map(((i,src)) => policy.enumerate().map(((j,tag)) => {
    let row=data.summary.at(src).at(tag)
    (if j==0 {("Manuals","WikiText").at(i)} else {""}, label.at(j),
     ..("mean","low","high").map(k=>fixed(row.nats.at(k),dec:5,signed:true)),
     fixed(row.accuracy.mean,dec:3,signed:true),fixed(row.changed.mean,dec:3))
  })).flatten(),
  (1.14fr,1.74fr,1.28fr,1.28fr,1.28fr,1.01fr,1.05fr),
  (left,left,right,right,right,right,right),fs:9.6pt,dy:4pt)
#cap[Table H1][Loss changes are in nats per token. A positive change means the true token became less probable on average in log space. Minimum and maximum span 80 histories. Top-1 change is the mean accuracy change in points. Changed is the percentage of positions where the most likely token differed from the original.]

#sub[Computing the full distribution]

For a residual vector $r$, let $L$ be the output matrix with the final normalization gains folded into its columns. Set $t=z^top u$. The full vector of updated logits is

$ (L r + t L a) / sqrt(norm(r+t a)^2/h + epsilon). $

We cached $L r$ and $L a$ and normalized each updated vector before computing the full log-softmax. We checked the computation against five live installations, including the starting weights and one endpoint from each arm, on the first passage from each source. Across 160 positions, #data.live.scores.values().map(d=>d.changed_top1).sum() top choices differed. For the main calculation the backbone runs in float32 and the readout in float64. The physical comparison uses float32.

This narrow sample could miss infrequent failures. These are next-token predictions conditioned on correct prefixes. A freely generated continuation could amplify small changes.
