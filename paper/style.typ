// The text fonts are bundled with Typst.
#let ink = rgb("#172735")
#let accent = rgb("#06635e")
#let quiet = rgb("#455a69")
#let linecol = rgb("#b4c7ce")
#let refs = json("references.json")
#let home = "https://github.com/jim4226/weight-hive"
#let protocol = home + "/blob/52783188cee62d93c247dddded26ddddf4b6cb4e/prospect/protocol.md"
#let supplement = home + "/blob/c48c8dfb6a0b6fa7459321edd6b55a0aa424a1b2/prospect/scale.md"

#let smallcaps(body, color: accent) = text(fill: color, size: 8.8pt, weight: 650, tracking: 0.8pt, upper(body))
#let ref(..keys) = {
  let entries = keys.pos().map(k => {
    let idx = refs.position(x => x.key == k)
    assert(idx != none, message: k)
    link(refs.at(idx).url, str(idx + 1))
  })
  text(fill: accent, size: 0.94em)[\[#entries.join([, ])\]]
}
#let titleline(num, body) = heading(level: 1, outlined: true, bookmarked: true)[#text(fill: accent)[#num] #h(6pt)#body]
#let sub(body) = heading(level: 2, outlined: false, bookmarked: false, body)
#let note(body) = block(width: 100%,above: 6pt,below: 7pt)[
  #set par(leading: 0.49em,justify: false)
  #set text(fill: quiet, size: 9.4pt)
  #body
]
#let cap(n,body) = note([#text(fill: ink, weight: "bold")[#n.] #body])
#let rule = line(length: 100%,stroke: 0.55pt+linecol)
#let regular(body) = {
  set page(
    paper: "us-letter",
    margin:(top: 61pt, bottom: 56pt, left: 73.5pt,right:73.5pt),
    header: context {
      if counter(page).get().first() > 1 {
        set text(size: 9pt,fill:quiet)
        [*Weight Hive* #h(1fr) Sharing a weight edit #h(8pt) / #h(8pt)Jaron Mohammed]
        v(4pt)
        rule
      }
    },
    footer: context {
      set text(size: 8.9pt,fill:quiet)
      rule
      v(4pt)
      [Working preprint #h(6pt)·#h(6pt) December 2026 #h(6pt)·#h(6pt) Not peer reviewed
      #h(1fr) #counter(page).display("1") #h(2pt)/#h(2pt) #counter(page).final().first()]
    },
  )
  set text(font: "Libertinus Serif", size: 11.5pt,fill:ink, lang:"en", ligatures:true)
  set par(leading: 0.63em,spacing:1.12em, justify:true)
  show link: set text(fill:accent)
  show heading.where(level: 1): it => block(above: 0.6pt, below: 16pt, sticky:true)[
    #text(size: 17pt, weight: "bold", font:"Libertinus Serif", fill:ink)[#it.body]
  ]
  show heading.where(level: 2): it => block(above: 16pt, below: 10pt, sticky:true)[
    #text(size: 12.5pt, weight: "bold", font:"Libertinus Serif", fill:ink)[#it.body]
  ]
  show raw: set text(size:0.84em)
  show math.equation.where(block: true): set block(above: 8pt,below:8pt)
  set table(inset:(x:5.4pt,y:4pt), stroke:none)
  body
}

#let bib(i) = {
  let entry=refs.at(i)
  let names = entry.authors.split(", ")
  let authors = if names.len()>5 { names.slice(0,3).join(", ") + ", et al." } else {entry.authors}
  block(width:100%, above:4pt, below:6.45pt, breakable:false)[
    #set text(size: 10.45pt)
    #set par(leading:0.52em,justify:false)
    #grid(columns:(24pt,1fr), [#text(weight:"bold", fill:accent)[\[#(i+1)\]]], [
      #authors (#entry.year).
      #link(entry.url)[#entry.title]#if not entry.title.ends-with("?") and not entry.title.ends-with(".") [.]
      #emph(entry.venue).
    ])
  ]
}
