#import "style.typ": *
#import "tables.typ": *
#let data = models.map(m => json("../results/keyless/"+m+".json").summary.methods)
#let methods = (("base","Frozen"),("key","Exact"),("near","Nearest"),("gate","With gate"),("body","Text"),("body_gate","Text + gate"))

#titleline[Q][Who should answer an unfamiliar request?]

Jang et al. retrieve a previously trained expert for an unseen task. Arrow dynamically selects adapters for new inputs #ref("jang2023experts","ostapenko2024modular"). We ask when to decline a match. We use the frozen parent and paired specialists from Appendix O. We fixed the #link(home + "/tree/main/keyless")[routes] before scoring the 1,746 questions.

#sub[Call the closest specialist or pass]

*Exact* matches the task definition. The same 55 unique definitions recur verbatim. This recovers the original key without an explicit identifier. *Nearest* compares the last MLP input for the whole prompt with the mean direction of each specialist’s fitting prompts using cosine similarity. *Text* instead compares character trigrams of the input alone. It omits both instructions and answer names. This changes the representation as well as what the router sees.

The optional gate can send a low-scoring match to the frozen parent. On the next 16 unlabeled examples per known task we choose the threshold that maximizes correct calls plus correct rejections when that task’s specialist is hidden. The router gets one display per query. For each representation we repeat the test at 11, 22, 33 and 44 specialists.

#numbers(
 ([Model],[Lookup],[New],[Called],[Return],[Called],[Right ID],[Return vs. exact]),
 data.enumerate().map(((i,d))=>methods.enumerate().map(((j,a))=>{
    let k=d.at(a.first())
    (if j==0 {names.at(i)} else {""},a.last(),fixed(k.new.last()),fixed(k.new_call,dec:1),fixed(k.at("return")),fixed(k.return_call,dec:1),fixed(k.return_right,dec:1),estimate(k.return_vs_key))
 })).flatten(),
 (1.5fr,1.25fr,.79fr,.8fr,.84fr,.8fr,.92fr,2.42fr),
 (left,left,right,right,right,right,right,right),fs:9.2pt,dy:2.55pt)

#cap[Table Q1][Percent correct and percent making a call on unseen and returning tasks after 44 arrivals. Right ID is a fraction of *all* returns, including abstentions. Last column gives paired differences in points and 95% task intervals. The #link(home + "/tree/main/results/keyless")[counts] include earlier checkpoints, transfer contrasts and calling errors.]


#sub[Which mistakes cost the most?]

With 44 specialists, nearest lookup found the intended specialist on at least 97% of returns in every model. Rejecting low similarities blocked most calls on unseen tasks. On the larger Qwen it also sent 17.34% of returns to the parent. Return accuracy dropped from 67.04% to 66.20%. The gate rewards declining a call to an unfamiliar domain even when that specialist could help.

Changing the representation also changed the direction of transfer. On the larger Qwen, always calling the nearest specialist added 1.01 points on new requests [−0.69, 2.59]. With text trigrams it cost 2.21 [0.59, 3.91]. Definitions recur verbatim. Retrieval under paraphrasing remains untested.
