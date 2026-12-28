"use strict";
const COLORS = {
  fresh_dense: "#2b5c96",
  call: "#a14113",
  guard_dense: "#00614b",
};
const NAMES = {
  shared: "Shared model",
  call: "Trust specialist",
  static: "Fixed 50/50 blend",
  fresh_dense: "Learn locally",
  guard: "Fixed update + stop",
  guard_dense: "Learn + call",
};
const THREE = ["fresh_dense", "call", "guard_dense"];
function project(data, which, feedback, p) {
  if (!(Number.isFinite(p) && p >= 0 && p <= 1))
    throw RangeError("Invalid assignment reliability");
  const d = data[which][feedback];
  const values = {};
  for (const id of Object.keys(NAMES)) {
    const [lo, hi] = d[id];
    const [accuracy, loss, calls] = lo.map((v, i) => (1 - p) * v + p * hi[i]);
    values[id] = { accuracy, loss, calls, start: lo[0], end: hi[0] };
  }
  const highest = (x) => THREE.reduce((a, b) => (x(b) > x(a) ? b : a));
  const winner = highest((k) => values[k].accuracy);
  const roots = [0, 1];
  for (let i = 0; i < THREE.length; i++)
    for (let j = i + 1; j < THREE.length; j++) {
      const a = values[THREE[i]],
        b = values[THREE[j]];
      const t = (b.start - a.start) / (a.end - a.start - (b.end - b.start));
      if (t > 0 && t < 1) roots.push(t);
    }
  roots.sort((a, b) => a - b);
  const regions = [];
  for (let j = 1; j < roots.length; j++) {
    const a = roots[j - 1],
      b = roots[j];
    if (b - a < 1e-12) continue;
    const x = (a + b) / 2;
    const key = highest(
      (id) => (1 - x) * values[id].start + x * values[id].end,
    );
    const last = regions[regions.length - 1];
    if (last && last.key === key) last.end = b;
    else regions.push({ start: a, end: b, key });
  }
  return { values, winner, regions, p };
}
function example(trace) {
  if (trace.length > 31 || trace.some((x) => ![-1, 0, 1].includes(x)))
    throw Error("Expected at most 31 responses");
  let mass = [0.25, 0.25, 0.5],
    bias = 0,
    active = true,
    calls = 0;
  let forecast, truth;
  for (let i = 0; i <= trace.length; i++) {
    if (mass[2] < 0.05 && active) {
      active = false;
      mass[2] = 0;
      const q = mass[0] + mass[1];
      mass = mass.map((x) => x / q);
    }
    const local = 1 / (1 + Math.exp(-(Math.log(4) + bias)));
    truth = [0.8, local, 0.1];
    forecast = truth.reduce((acc, x, j) => acc + x * mass[j], 0);
    if (active) calls++;
    if (i === trace.length) break;
    const y = trace[i];
    if (y < 0) continue;
    const prob = y === 1 ? forecast : 1 - forecast;
    mass = mass.map((x, j) => (x * (y === 1 ? truth[j] : 1 - truth[j])) / prob);
    bias += y - local;
  }
  return { forecast, active, mass, local: truth[1], calls };
}
if (typeof module !== "undefined" && module.exports)
  module.exports = { project, example, THREE, NAMES };
else {
  const $ = (id) => document.getElementById(id);
  const data = JSON.parse($("record").textContent);
  const pct = (x, n = 1) => (100 * x).toFixed(n) + "%";
  const svg = (text) =>
    '<svg aria-hidden="true" xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 640 320">' +
    text +
    "</svg>";
  function chart(a) {
    const x = (q) => 64 + 558 * q;
    const ends = THREE.flatMap((id) => [a.values[id].start, a.values[id].end]);
    const min = Math.floor((Math.min(...ends) * 100) / 2) * 2 - 1,
      max = Math.ceil((Math.max(...ends) * 100) / 2) * 2 + 1;
    const y = (q) => 267 - 243 * ((q * 100 - min) / (max - min));
    let body = "";
    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      const h = min + t * (max - min);
      body +=
        '<path d="M64 ' +
        y(h / 100) +
        'h558" stroke="#cbd8ce"/><text x="50" y="' +
        (y(h / 100) + 6) +
        '" text-anchor="end">' +
        +h.toFixed(1) +
        '%</text><text x="' +
        x(t) +
        '" y="300" text-anchor="' +
        (i === 4 ? "end" : "middle") +
        '">' +
        pct(t, 0) +
        "</text>";
    }
    body +=
      '<line x1="' +
      x(a.p) +
      '" x2="' +
      x(a.p) +
      '" y1="12" y2="270" stroke="#496057" stroke-width="1.6" stroke-dasharray="4 5"/>';
    for (const k of THREE) {
      const m = a.values[k],
        color = COLORS[k];
      const d = k === "fresh_dense" ? "9 5" : k === "call" ? "3 6" : "none";
      body +=
        '<path fill="none" d="M64 ' +
        y(m.start) +
        "L622 " +
        y(m.end) +
        '" stroke="' +
        color +
        '" stroke-width="' +
        (k === "guard_dense" ? 5 : 3.7) +
        '" stroke-linecap="round" stroke-dasharray="' +
        d +
        '"/>';
    }
    for (const k of THREE) {
      const m = a.values[k];
      body +=
        '<circle cx="' +
        x(a.p) +
        '" cy="' +
        y(m.accuracy) +
        '" r="7" fill="' +
        COLORS[k] +
        '" stroke="white" stroke-width="2.5"/>';
    }
    $("plot").innerHTML = svg(body);
    $("plot").setAttribute(
      "aria-label",
      "Accuracy at zero to 100% correct assignment. " +
        THREE.map(
          (k) =>
            NAMES[k] +
            " changes from " +
            pct(a.values[k].start, 2) +
            " to " +
            pct(a.values[k].end, 2),
        ).join(". "),
    );
  }
  function render() {
    const p = +$("reliable").value / 100;
    const set = $("sample").value,
      mode = $("mode").value;
    const a = project(data, set, mode, p);
    $("proportion").textContent = pct(p, 0);
    $("reliable").setAttribute(
      "aria-valuetext",
      pct(p, 0) + " of sessions match",
    );
    $("legend").innerHTML = THREE.map(
      (id, i) =>
        '<span style="--clr:' +
        COLORS[id] +
        ";--type:" +
        ["dashed", "dotted", "solid"][i] +
        '">' +
        NAMES[id] +
        "</span>",
    ).join("");
    chart(a);
    const best = a.values[a.winner];
    $("best").textContent = NAMES[a.winner];
    $("big").textContent = pct(best.accuracy, 2);
    $("caption").textContent =
      NAMES[a.winner] +
      " gets about " +
      Math.round(1000 * best.accuracy) +
      " of 1,000 right and uses about " +
      Math.round(best.calls * 1000) +
      " specialist calls.";
    $("cut").innerHTML =
      "<strong>Where each of the three leads</strong>" +
      a.regions
        .map(
          (g) =>
            "<div><span>" +
            pct(g.start, 0) +
            " – " +
            pct(g.end, 0) +
            "</span><b>" +
            NAMES[g.key] +
            "</b></div>",
        )
        .join("");
    $("list").innerHTML =
      '<table><thead><tr><th scope="col">Policy</th><th scope="col">Correct</th><th scope="col">Calls</th><th scope="col">Loss</th></tr></thead><tbody>' +
      Object.keys(NAMES)
        .map(
          (k) =>
            "<tr" +
            (a.winner === k ? ' class="winner"' : "") +
            '><th scope="row">' +
            NAMES[k] +
            "</th><td>" +
            (a.values[k].accuracy * 1000).toFixed(1) +
            "</td><td>" +
            Math.round(a.values[k].calls * 1000) +
            "</td><td>" +
            a.values[k].loss.toFixed(3) +
            "</td></tr>",
        )
        .join("") +
      "</tbody></table>";
    $("note").textContent =
      "The highlight compares only the three plotted rules. We hold the initial trust and stopping threshold fixed. The ranges are point estimates rounded to the nearest percent. Loss is in nats per answer. These are " +
      (set === "new"
        ? "separately scored comments."
        : "the original replayed judgments.") +
      " " +
      (mode === "every"
        ? "The model receives feedback on every request."
        : "The first correction arrives after request four.");
  }
  let trace = [];
  function demo() {
    const o = example(trace);
    const done = trace.length === 31;
    $("round").textContent =
      "PREDICTION " + String(trace.length + 1).padStart(2, "0") + " / 32";
    $("forecast").textContent = pct(o.forecast, 1) + " for B";
    $("which").textContent = o.active
      ? "The specialist was called."
      : "The specialist was skipped.";
    $("status").textContent =
      $("round").textContent +
      ". " +
      $("forecast").textContent +
      ". " +
      $("which").textContent;
    $("strength").innerHTML = ["Shared model", "Learning head", "Specialist"]
      .map(
        (s, i) =>
          '<div class="meter"><span>' +
          s +
          "</span><b>" +
          pct(o.mass[i]) +
          '</b><i><u style="width:' +
          pct(o.mass[i], 3) +
          '"></u></i></div>',
      )
      .join("");
    $("reason").textContent =
      (o.active
        ? "Below 5%, the specialist will be skipped for the rest of the session."
        : "The specialist fell below 5% and stays off for this session.") +
      " The learning head now gives B " +
      pct(o.local) +
      ".";
    $("undo").disabled = trace.length === 0;
    $("startover").disabled = trace.length === 0;
    document
      .querySelectorAll("[data-reply]")
      .forEach((btn) => (btn.disabled = done));
    $("history").textContent = done
      ? "Session limit reached. Start a new session or undo."
      : trace.length
        ? "Observed  " +
          trace.map((t) => (t < 0 ? "·" : t ? "B" : "A")).join(" ")
        : "No feedback yet.";
  }
  $("sample").onchange = $("mode").onchange = $("reliable").oninput = render;
  $("reset").onclick = () => {
    $("reliable").value = 50;
    $("sample").value = "new";
    $("mode").value = "every";
    render();
  };
  document.querySelectorAll("[data-reply]").forEach(
    (btn) =>
      (btn.onclick = () => {
        trace.push(+btn.dataset.reply);
        demo();
      }),
  );
  $("undo").onclick = () => {
    trace.pop();
    demo();
  };
  $("startover").onclick = () => {
    trace = [];
    demo();
  };
  render();
  demo();
}
