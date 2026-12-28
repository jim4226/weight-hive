#import "style.typ": *
#import "tables.typ": *

#titleline[D][Verification and reproducibility]

#sub[What is stored]

A specialist needs the original checkpoint, a shared left vector and its own right vector. The table counts additional right-vector storage at the float64 precision used in the experiments. It excludes keys, dictionary overhead, checkpoints, the optional voting update and all activation caches. These are costs for retaining specialists, not peak inference memory.

#numbers(
  ([*Model*],[*Projection*],[*One fork*],[*44 forks*],[*Mean forks*]),
  (([Qwen 0.5B],[896 × 4,864],[38 KiB],[1,672 KiB],fixed(scores.at(0).decisions.checked.kept.at(2)/80)),
   ([SmolLM2 360M],[960 × 2,560],[20 KiB],[880 KiB],fixed(scores.at(1).decisions.checked.kept.at(2)/80)),
   ([Qwen 1.5B],[1,536 × 8,960],[70 KiB],[3,080 KiB],fixed(scores.at(2).decisions.checked.kept.at(2)/80))),
  (1.5fr,1.3fr,1fr,1fr,1fr),(left,right,right,right,right))
#cap[Table D1][Mean forks under the checked policy across 80 runs. A fork requires no extra forward pass once its key is known. An unrecognized task uses the parent.]

#sub[What was rerun]

For the first scheduled trajectory of each model we physically installed the saved changes for both the checked policy and the trained voter. At every step we recomputed six digit permutations and six controls. Four hidden questions per arriving task were checked with the parent and the candidate, then checked again at the end. One question per untouched task was read at each of five checkpoints. The overlay was removed and the underlying checkpoint compared bit for bit after each installation.

#numbers(
  ([*Model*],[*Choice errors*],[*A/B mismatches*],[*Restorations*]),
  models.enumerate().map(((i,m)) => {
    let runs = checks.at(i).policies.values()
    let votes = runs.map(d => d.votes.suggestion_disagreements).sum()
    let disagreements = runs.map(d => d.answers.values().map(a => a.disagreements).sum()).sum()
    (names.at(i),str(votes)+" / 88",str(disagreements)+" / 1,166",str(runs.map(d => d.restores).sum()))
  }),
  (1.4fr,1.15fr,1.35fr,1.1fr),(left,right,right,right))
#cap[Table D2][A choice error is a disagreement between the live and reconstructed votes. The A/B column compares the same edited state under the two implementations. These counts measure numerical fidelity, not question accuracy.]

#sub[How to inspect the evidence]

The #link(home)[public repository] contains the cohort manifest, code, per-task counts, action histories and verification records. The offline audit recomputes the tables from the aggregate counts. Repeating the full study requires separate downloads from the original providers. No weight file, individual question or answer key is redistributed. Some source tasks restrict commercial reuse.

We used Python 3.11, PyTorch 2.5.1, Transformers 4.51.3 and one NVIDIA GeForce RTX 4060 Laptop GPU. We paused between batches to control heat. We draw no timing or energy-efficiency conclusions from these runs.
