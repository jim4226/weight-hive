#import "style.typ": *
#import "tables.typ": *

#titleline[D][Verification and reproducibility]

#sub[What is stored]

A specialist needs the original checkpoint, a shared left vector and its own right vector. Table D1 counts only additional float64 vectors. It excludes keys, mapping overhead, checkpoints, the optional voting update and activation caches.

#numbers(
  ([*Model*],[*Projection*],[*One fork*],[*44 forks*],[*Mean forks*]),
  (([Qwen 0.5B],[896 × 4,864],[38 KiB],[1,672 KiB],fixed(scores.at(0).decisions.checked.kept.at(2)/80)),
   ([SmolLM2 360M],[960 × 2,560],[20 KiB],[880 KiB],fixed(scores.at(1).decisions.checked.kept.at(2)/80)),
   ([Qwen 1.5B],[1,536 × 8,960],[70 KiB],[3,080 KiB],fixed(scores.at(2).decisions.checked.kept.at(2)/80))),
  (1.5fr,1.3fr,1fr,1fr,1fr),(left,right,right,right,right))
#cap[Table D1][Mean forks under the checked policy across 80 runs. A fork requires no extra forward pass once its key is known. An unrecognized task uses the parent.]

#sub[What was rerun]

For the first scheduled trajectory of each model we physically installed the saved changes for both the checked policy and the trained voter. At every step we recomputed six digit permutations and six controls. Four hidden questions per arriving task were checked with the parent and the candidate, then checked again at the end. One question per untouched task was read at each of five checkpoints. After each installation we restored the edited projection and checked it for exact equality to the original tensor.

#numbers(
  ([*Model*],[*Choice errors*],[*A/B mismatches*],[*Restorations*]),
  models.enumerate().map(((i,m)) => {
    let runs = checks.at(i).policies.values()
    let votes = runs.map(d => d.votes.suggestion_disagreements).sum()
    let disagreements = runs.map(d => d.answers.values().map(a => a.disagreements).sum()).sum()
    (names.at(i),str(votes)+" / 88",str(disagreements)+" / 1,166",str(runs.map(d => d.restores).sum()))
  }),
  (1.4fr,1.15fr,1.35fr,1.1fr),(left,right,right,right))
#cap[Table D2][Installed weights compared with replay. For Qwen 1.5B we matched the A/B batch layouts. For the two smaller models we compared across capture and check layouts. Restorations include the initial state.]

#sub[Changing the batch changes some answers]

#let case = json("../results/prospect/layout.json")
#let items = case.total
With the mixed-precision 1.5B backbone, rearranging the 12-row capture batches into groups of 4 or 11 changed one of 187 unedited choices. The reshaped batches also disagreed with 34 of 1,090 saved answers across the two policies. The remaining 76 checks were on proposals without a saved prediction. Two of those also changed between layouts.

We then #link(home + "/blob/8bfdcbc3b6f400da7f8f9016efad62cb583083d3/prospect/layout.py")[reran all 1,166 comparisons] under both layouts with the actual weights installed. In the original layout, #items.original.saved_disagreements archived answers differed. With the other layout, #items.live_changes choices changed. We kept the original forecasts and treat the 1.5B results as conditional on that configuration.

#note[We used Python 3.11, PyTorch 2.5.1, Transformers 4.51.3 and an NVIDIA GeForce RTX 4060 Laptop GPU. We paused between batches to control heat. We draw no latency or energy conclusions.]
