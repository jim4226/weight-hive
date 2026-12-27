"use strict";
(function () {
  const el = (id) => document.getElementById(id);
  const ev = JSON.parse(el("evidence").textContent);
  const pct = (f) => (100 * f).toFixed(2) + "%";
  const sign = (n) =>
    (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n).toLocaleString("en-US");
  const fmt = (n) => n.toLocaleString("en-US");
  const set = (id, s) => {
    el(id).textContent = s;
  };
  const budget = el("budget");
  let rows = [],
    pin = 0,
    good = 0,
    gain = [],
    loss = [],
    x,
    y;
  function reset() {
    const l = Number(el("lang").value);
    const chosen = ev[el("which").value];
    rows = chosen.points.filter((r) => l === -1 || r[0] === l);
    set("studyinfo", chosen.info);
    good = pin = 0;
    gain = [0];
    loss = [0];
    for (const [_, a, b, c] of rows) {
      good += a;
      pin += c;
      gain.push(gain[gain.length - 1] + (b > a ? 1 : 0));
      loss.push(loss[loss.length - 1] + (b < a ? 1 : 0));
    }
    budget.max = rows.length;
    budget.value = pin;
    chart();
  }
  const net = (i) => gain[i] - loss[i];
  function chart() {
    const box = el("curve"),
      w = Math.max(box.clientWidth, 220),
      h = 213;
    const L = 31,
      R = w - 14,
      T = 18,
      B = h - 19;
    const spread = gain.map((_, i) => net(i));
    const lo = Math.min(...spread, 0),
      hi = Math.max(...spread, 0);
    const step = Math.max(1, Math.ceil((hi - lo) / 4));
    const min = Math.floor(lo / step) * step,
      max = Math.max(min + step, Math.ceil(hi / step) * step);
    x = (i) => L + ((R - L) * i) / rows.length;
    y = (n) => B - ((n - min) * (B - T)) / (max - min);
    box.setAttribute("viewBox", "0 0 " + w + " " + h);
    let out = "";
    for (let i = min; i <= max; i += step) {
      out +=
        '<text text-anchor="end" x="' +
        (L - 8) +
        '" y="' +
        (y(i) + 4) +
        '">' +
        i +
        '</text><path stroke="' +
        (i === 0 ? "#7a8983" : "#d7dcd4") +
        '" d="M' +
        L +
        " " +
        y(i) +
        "H" +
        R +
        '"/>';
    }
    let path = "";
    for (let i = 0; i <= rows.length; i++) {
      if (i === 0) path += "M" + x(i) + " " + y(net(i));
      else if (net(i) !== net(i - 1) || i === rows.length)
        path += "H" + x(i).toFixed(2) + "V" + y(net(i)).toFixed(2);
    }
    out +=
      '<path fill="none" stroke="#00654e" stroke-width="2.5" d="' +
      path +
      '"/>';
    out +=
      '<path stroke="#82431f" stroke-width="1.4" stroke-dasharray="4 4" d="M' +
      x(pin) +
      " " +
      T +
      "V" +
      B +
      '"/><circle fill="white" stroke="#82431f" stroke-width="2" r="5" cx="' +
      x(pin) +
      '" cy="' +
      y(net(pin)) +
      '"/>';
    out +=
      '<line id="needle" y1="' +
      T +
      '" y2="' +
      B +
      '" stroke="#162d29" stroke-width="1.4"/><circle id="dot" r="5.5" stroke="white" stroke-width="1.5" fill="#132e28"/>';
    el("drawing").innerHTML = out;
    update();
  }
  function update() {
    const i = Number(budget.value),
      t = rows.length;
    set("calls", fmt(i));
    set("callrate", pct(i / t) + " of " + fmt(t));
    set("fixed", fmt(gain[i]));
    set("broken", fmt(loss[i]));
    set("accuracy", pct((good + net(i)) / t));
    set("change", sign(net(i)) + " net correct");
    set(
      "mode",
      i === pin ? "Preselected rule" : "Exploring · preset at " + fmt(pin),
    );
    budget.setAttribute("aria-valuetext", fmt(i) + " of " + fmt(t) + " calls");
    for (const e of ["x1", "x2"]) el("needle").setAttribute(e, x(i));
    el("dot").setAttribute("cx", x(i));
    el("dot").setAttribute("cy", y(net(i)));
    for (const [k, a] of Object.entries({ all: t, none: 0, reset: pin }))
      el(k).setAttribute("aria-pressed", i === a);
    set(
      "chartDesc",
      "The dashed marker is the preselected cap of " +
        pin +
        " calls. At " +
        i +
        " calls, " +
        gain[i] +
        " errors are fixed and " +
        loss[i] +
        " correct answers are lost. Calling on all changes the total by " +
        sign(net(t)) +
        ".",
    );
    const stops = new Set([i, pin]);
    for (let j = 0; j <= 10; j++) stops.add(Math.round((t * j) / 10));
    el("steps").tBodies[0].innerHTML = Array.from(stops)
      .sort((a, b) => a - b)
      .map(
        (k) =>
          "<tr" +
          (k === i ? ' class="marked"' : "") +
          '><th scope="row">' +
          fmt(k) +
          "</th><td>" +
          gain[k] +
          "</td><td>" +
          loss[k] +
          "</td><td>" +
          sign(net(k)) +
          "</td><td>" +
          pct((good + net(k)) / t) +
          "</td></tr>",
      )
      .join("");
  }
  function traffic() {
    const s = Number(el("mix").value) / 300;
    const business = ev.mix[el("focus").value];
    set("share", (s * 100).toFixed(1) + "%");
    el("mix").setAttribute("aria-valuetext", el("share").value);
    set("source", el("focus").selectedOptions[0].textContent);
    const scores = {};
    for (const id of ["base", "shared", "specialist"]) {
      const [local, rest] = business[id];
      const rate = local * s + rest * (1 - s);
      scores[id] = rate;
      set(id, pct(rate));
      el(id).nextElementSibling.style.width = rate * 100 + "%";
    }
    const d = (scores.specialist - scores.shared) * 100;
    set(
      "switch",
      Math.abs(d) < 0.005
        ? "At this mix, the shared and specialist choices tie to two decimal places."
        : "At this mix, the specialist scores " +
            Math.abs(d).toFixed(2) +
            " percentage points " +
            (d > 0 ? "above" : "below") +
            " the shared update." +
            (scores.base > Math.max(scores.shared, scores.specialist)
              ? " Leaving the model alone scores higher than either."
              : ""),
    );
  }
  for (const [button, fn] of [
    ["none", () => 0],
    ["all", () => rows.length],
    ["reset", () => pin],
  ])
    el(button).onclick = () => {
      budget.value = fn();
      update();
    };
  function vote() {
    const id = Number(el("round").value),
      obj = ev.rounds[id];
    const names = ["Leave alone", "Share update", "Call locally"],
      actions = [
        "Skipped the update",
        "Changed shared weights",
        "Kept a local specialist",
      ];
    const best = Math.max(...obj.correct),
      chosen = obj.pick;
    const delta = best - obj.correct[chosen];
    set(
      "decisionTitle",
      "Update " + (id + 1) + " of " + ev.rounds.length + " · " + obj.name,
    );
    set("voted", actions[chosen]);
    set(
      "why",
      delta > 0
        ? "The chosen option got " +
            delta +
            " fewer practice answers right than the best alternative."
        : obj.correct.filter((n) => n === best).length > 1
          ? "This tied for the most correct practice answers."
          : "This got the most practice answers right.",
    );
    el("voteTable").tBodies[0].innerHTML = names
      .map(
        (label, i) =>
          "<tr" +
          (i === chosen ? ' class="marked"' : "") +
          '><th scope="row">' +
          label +
          (i === chosen ? " ✓" : "") +
          "</th><td>" +
          obj.correct[i] +
          "</td><td>" +
          obj.scores[i].toFixed(5) +
          "</td></tr>",
      )
      .join("");
  }
  el("round").onchange = vote;
  vote();
  el("which").onchange = reset;
  el("lang").onchange = reset;
  el("mix").oninput = traffic;
  el("focus").onchange = traffic;
  el("equal").onclick = () => {
    el("mix").value = 100;
    traffic();
  };
  budget.oninput = update;
  window.addEventListener("resize", chart);
  reset();
  traffic();
})();
