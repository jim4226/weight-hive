#import "style.typ": *
#import "tables.typ": *

#let pairs = models.map(m => json("../results/prospect/" + m + "-paired-stats.json"))
#let variants = (
  ("checked","Checked model"), ("blind","Self-labels"), ("student","Trained voter"),
  ("distill","Two-view voter"), ("arithmetic","Two-view rule"),
  ("broadcast","Two-view share"), ("isolate","Two-view fork"),
  ("pool","Pooled self-fit"),("labeled","Pooled labels"), ("constant","Pooled offset"),
)

#titleline[G][Single-display transfer and reversal checks]

#block[
#set text(size:10pt,number-type:"lining",number-width:"tabular")
#let rows=variants.map(((key,label)) => {
  let row=(label,)
  for d in pairs {
    row.push(fixed(d.scheduled.at(key).last()))
    row.push(fixed(d.returning.at(key)))
  }
  row
})
#table(
  columns:(2.35fr,1fr,1fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right,right,right),inset:(x:4.5pt,y:3.95pt),
  hline, table.header([],..names.map(n=>table.cell(colspan:2,align:center,strong(n))),fine,[*Policy*],..(([*New*],[*Return*])*3)),fine,
  ..rows.slice(0,3).flatten(),fine,..rows.slice(3,7).flatten(),fine,..rows.slice(7).flatten(),hline
)
]
#cap[Table G1][Single-display endpoint accuracy (%). The first three rows reproduce the original runs. Rows 4–7 fit corrections from two displays of the same 16 support inputs. The last three use all earlier support rows. Only the pooled label fit among those seven methods uses practice answer keys.]

#sub[Where did the change come from?]

#let methods=(("checked","Checked"), ("blind","Self-labels"),("distill","Two-view"))
#numbers(
  ([Model],[Policy],[Total],[Direct],[Resolve],[Create],[Midpoint],[Contrast]),
  pairs.enumerate().map(((i,d)) => methods.enumerate().map(((j,a)) => {
    let t=d.transfer.at(a.first())
    (if j==0 {names.at(i)} else {""},a.last(),
      ..("total","consistent","resolved","created","midpoint","contrast").map(k=>signed(t.at(k))))
  })).flatten(),
  (1.71fr,1.32fr,.85fr,.85fr,.99fr,.90fr,1.13fr,1.08fr),
  (left,left,right,right,right,right,right,right),fs:9.6pt,dy:3.8pt)
#cap[Table G2][Endpoint change in points averaged over both displays at each fixed state. Direct switches between two right and two wrong, resolving initial splits and creating new splits add to the total. The last two columns allocate that same total under the fixed scale of Appendix E. Small discrepancies reflect rounding.]

#numbers(
  ([Model],[Teacher right],[Teacher wrong],[Net change],[Contrast alone]),
  pairs.enumerate().map(((i,d)) => {
    let c = d.contrast.distill
    (names.at(i),signed(d.teacher.right_pp),signed(d.teacher.wrong_pp),
      signed(d.transfer.distill.total),signed(c.last()-c.first()))
  }),
  (1.6fr,1.5fr,1.65fr,1.3fr,1.6fr),(left,right,right,right,right),fs:9.8pt)
#cap[Table G3][Two-view voter. Contributions in points from questions the frozen teacher answered correctly or incorrectly. Matching a wrong teacher costs exactly as much accuracy as matching a right teacher earns. The last column grades the sign of the contrast by itself on the same panel, before and after learning. It requires both displays.]
