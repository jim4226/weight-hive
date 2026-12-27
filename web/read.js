"use strict";
function signed(x, decimals) {
  const value = Math.abs(x).toFixed(decimals);
  return (Number(value) === 0 ? "" : x < 0 ? "−" : "+") + value;
}
function summarize(d, key, metric) {
  if (!Object.hasOwn(d.pairs, key) || !["nats", "accuracy"].includes(metric))
    throw new Error("Unknown comparison");
  const first = key.split("_over_")[0],
    second = key.split("_over_")[1],
    nats = metric === "nats";
  const a = d.methods[first],
    b = d.methods[second],
    left = d.labels[first],
    right = d.labels[second];
  const idx = nats ? 0 : 1,
    mul = nats ? -1 : 100;
  const values = d.rows.map(
    (row) => (mul * (row[first][idx] - row[second][idx])) / d.size,
  );
  const gain = values.reduce((s, x) => s + x, 0) / values.length,
    wins = values.filter((x) => x > 0).length,
    losses = values.filter((x) => x < 0).length;
  const equal = d.rows.length - wins - losses;
  const summary = d.pairs[key][metric],
    m = nats ? 1 : 100;
  if (Math.abs(summary.gain * m - gain) > 1e-8)
    throw new Error("Aggregate mismatch");
  const bound = Math.max(...values.map(Math.abs));
  const labels = [left, right];
  const g = summary.gain * m,
    decimals = nats ? 5 : 2,
    unit = nats ? "nats saved per token" : "percentage points gained";
  const better = nats ? "lower log loss" : "higher top-choice accuracy";
  const low = summary.low * m,
    high = summary.high * m;
  const finding =
    low > 0
      ? left + " had " + better + "."
      : high < 0
        ? right + " had " + better + "."
        : "The interval includes zero. This comparison is inconclusive.";
  const note = nats
    ? "Average log loss was " +
      a.nats.toFixed(5) +
      " for " +
      left.toLowerCase() +
      " and " +
      b.nats.toFixed(5) +
      " for " +
      right.toLowerCase() +
      ". Lower is better."
    : "Of " +
      (d.rows.length * d.size).toLocaleString("en-US") +
      " predictions, " +
      left.toLowerCase() +
      " got " +
      a.correct.toLocaleString("en-US") +
      " right and " +
      right.toLowerCase() +
      " got " +
      b.correct.toLocaleString("en-US") +
      " right.";
  return {
    values,
    wins,
    losses,
    equal,
    gain: g,
    unit,
    decimals,
    bound,
    low,
    high,
    labels,
    keys: [first, second],
    finding,
    note,
    caption: nats
      ? "Nats saved per token in each group"
      : "Accuracy gain in points in each group",
  };
}
function readTest(d) {
  const $ = (id) => document.getElementById(id),
    text = (id, x) => ($(id).textContent = x);
  let metric = "nats",
    state;
  const columns = d.rows.map(() => {
    const col = document.createElement("div");
    col.appendChild(document.createElement("i"));
    $("columns").appendChild(col);
    return col;
  });
  function inspect() {
    const at = Number($("group").value) - 1,
      delta = state.values[at],
      [left, right] = state.labels;
    columns.forEach((bar, j) => bar.classList.toggle("here", j === at));
    text("which", at + 1 + " of " + d.rows.length);
    const label = delta > 0 ? left : right;
    const number =
      metric === "nats"
        ? Math.abs(delta).toFixed(5) + " nats per token"
        : String(Math.round((Math.abs(delta) * d.size) / 100)) +
          " correct predictions";
    const msg =
      delta === 0 ? "Both methods tied." : label + " led by " + number + ".";
    text("inspect", "Group " + (at + 1) + " · " + msg);
  }
  function show() {
    const key = $("pair").value;
    state = summarize(d, key, metric);
    const {
      low,
      high,
      caption,
      decimals,
      values,
      labels,
      keys,
      unit,
      wins,
      losses,
      equal,
      gain,
      bound,
      finding,
      note,
    } = state;
    text("advantage", labels[0] + " vs " + labels[1].toLowerCase());
    text("value", signed(gain, decimals));
    $("value").classList.toggle("negative", gain < 0);
    text("unit", unit);
    text(
      "bounds",
      "Paired 95% interval from " +
        signed(low, decimals) +
        " to " +
        signed(high, decimals) +
        ".",
    );
    text(
      "frequency",
      labels[0] +
        " won " +
        wins +
        " of " +
        d.rows.length +
        " groups, lost " +
        losses +
        " and tied " +
        equal +
        ".",
    );
    text("caption", caption);
    text(
      "reading",
      note +
        " " +
        (key === "local_over_shared" && metric === "nats"
          ? "This was the primary comparison."
          : "This is a secondary measure. The intervals do not correct for multiple comparisons."),
    );
    const places = metric === "nats" ? 3 : 1;
    text("upper", signed(bound, places));
    text("lower", signed(-bound, places));
    text("finding", finding);
    columns.forEach((col, j) => {
      const x = values[j];
      const bar = col.firstChild;
      col.classList.toggle("loss", x < 0);
      bar.style.height = (bound ? (50 * Math.abs(x)) / bound : 0) + "%";
      bar.style.minHeight = x === 0 ? "0" : "1px";
      col.title = "Group " + (j + 1) + " · " + signed(x, decimals);
    });
    for (const m of ["accuracy", "nats"])
      $(m).setAttribute("aria-pressed", String(m === metric));
    for (const name of Object.keys(d.methods)) {
      $("row-" + name).classList.toggle("first", name === keys[0]);
      $("row-" + name).classList.toggle("second", name === keys[1]);
    }
    inspect();
  }
  $("group").max = d.rows.length;
  $("group").addEventListener("input", inspect);
  $("columns").addEventListener("click", (e) => {
    const box = $("columns").getBoundingClientRect();
    $("group").value =
      1 + Math.floor((d.rows.length * (e.clientX - box.left)) / box.width);
    inspect();
  });
  $("pair").addEventListener("change", show);
  for (const m of ["accuracy", "nats"])
    $(m).addEventListener("click", () => {
      metric = m;
      show();
    });
  show();
  $("live").hidden = false;
}
if (typeof document !== "undefined")
  readTest(JSON.parse(document.getElementById("evidence").textContent));
if (typeof module !== "undefined") module.exports = { signed, summarize };
