#import "style.typ": *

#let models = ("qwen","smol","large")
#let names = ("Qwen 0.5B","SmolLM2 360M","Qwen 1.5B")
#let scores = models.map(name => json("../results/prospect/" + name + "-stats.json"))
#let checks = models.map(name => json("../results/prospect/" + name + "-physical.json"))
#let policies = (
  ("checked","Checked model"), ("model","Unchecked model"), ("frozen_checked","Initial voter"),
  ("student","Trained voter"), ("agreement","Agreement"), ("blind","Self-labels"),
  ("rule","Largest count"), ("rule_checked","Largest count + check"),
  ("random_checked","Random + check"), ("share","Share all"),
  ("share_checked","Share + check"), ("fork","Fork all"), ("fork_checked","Fork + check")
)

#let fixed(n, dec:2, signed:false) = {
  let num = calc.round(n * calc.pow(10, dec))
  let sign = if num < 0 {"−"} else if num > 0 and signed {"+"} else {""}
  let u = str(calc.abs(num))
  if dec==0 {return sign+u}
  u = "0"*calc.max(0,dec + 1 - u.len()) + u
  sign+u.slice(0,u.len()-dec)+"."+u.slice(u.len()-dec)
}
#let signed(n) = fixed(n,signed:true)
#let accuracy(n) = fixed(n) + "%"
#let estimate(item) = {
  signed(item.delta)+" ["+fixed(item.interval.first())+", "+fixed(item.interval.last())+"]"
}
#let hline = table.hline(stroke: 0.67pt + ink)
#let fine = table.hline(stroke: 0.5pt + linecol)
#let numbers(head,rows,widths,aligns,fs:10pt,dy:4.5pt) = block(width:100%)[
  #set text(size:fs, number-type:"lining",number-width:"tabular")
  #table(
    columns:widths, align:aligns,inset:(x:4.5pt,y:dy),
    hline,table.header(..head.map(v => strong(v))),fine,
    ..rows.flatten(),hline
  )
]

#let endtable()={
  let rows = ()
  for (key,name) in policies {
    let row = (name,)
    for d in scores {
      row.push(fixed(d.new.at(key).last()))
      row.push(fixed(d.final.at(key)))
    }
    rows.push(row)
  }
  for (key,name) in (("base","Starting model"),("paired","Paired prompts"),
                     ("bias","Offset from earlier tasks"),("offset","Offset within task"),
                     ("local48","All 48 labels"),("two_shot","Two examples")) {
    let row=(name,)
    for d in scores {
      row.push(if key=="bias" {fixed(d.new.bias.last())} else if key in ("base","paired") {fixed(d.final.at(key))} else {"–"})
      row.push(if key=="bias" {"–"} else {fixed(d.final.at(key))})
    }
    rows.push(row)
  }
  set text(size:10pt,number-type:"lining",number-width:"tabular")
  table(
    columns:(2.48fr,1fr,1fr,1fr,1fr,1fr,1fr),
    align:(left,right,right,right,right,right,right), inset:(x:4.5pt,y:3.45pt),
    hline,
    table.header([], ..names.map(n=>table.cell(colspan:2,align:center,strong(n))),
                 fine,[*Policy*], ..(([*New*],[*Return*])*3)),
    fine,
    ..rows.slice(0,6).flatten(),fine,
    ..rows.slice(6,13).flatten(),fine,
    ..rows.slice(13).flatten(),hline
  )
}
