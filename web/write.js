"use strict";
(function () {
  // Accuracy units are fractions throughout. Conversion happens at display.
  function placements(a, b, q, c) {
    if (
      ![a, b, q, c].every(Number.isFinite) ||
      Math.abs(a) > 1 ||
      Math.abs(b) > 1 ||
      q < 0 ||
      q > 1 ||
      c < 0 ||
      c > 1
    )
      throw new RangeError("Invalid effects or traffic mix");
    const write = q * a + (1 - q) * b,
      call = q * c * a,
      leave = 0;
    const high = Math.max(write, call, leave);
    const winners = Object.entries({ write, call, leave })
      .filter(([, v]) => Math.abs(v - high) < 1e-12)
      .map(([k]) => k);
    const threshold = a > 0 && b < 0 ? -b / ((1 - c) * a - b) : null;
    return { write, call, leave, winners, threshold };
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { placements };
    return;
  }
  const ev = JSON.parse(document.getElementById("evidence").textContent);
  const el = (id) => document.getElementById(id);
  const set = (id, s) => (el(id).textContent = s);
  const pct = (x, p = 2) => (100 * x).toFixed(p) + "%";
  const pp = (x, p = 2) =>
    (Math.abs(100 * x) < 0.5 * 10 ** -p ? "" : x > 0 ? "+" : "−") +
    (100 * Math.abs(x)).toFixed(p);
  const num = (x) => x.toLocaleString("en-US");
  const entries = {
    write: "Writing",
    call: "Calling",
    leave: "Leaving the model alone",
  };
  let source = "readers";

  function chart(d, q, c, t) {
    const target = el("map"),
      w = Math.max(190, Math.round(target.clientWidth)),
      h = target.clientHeight;
    const small = w < 370;
    const a = d.match * 100,
      b = d.other * 100;
    const upper = Math.max(0, a, b),
      lower = Math.min(0, a, b);
    const spread = Math.max(0.01, upper - lower);
    const limit = Math.pow(10, Math.floor(Math.log10(spread / 4)));
    const step =
      limit * [1, 2, 2.5, 5, 10].find((i) => limit * i >= spread / 4);
    const minTick = Math.floor(lower / step);
    const maxTick = Math.max(minTick + 1, Math.ceil(upper / step));
    const precision =
      step >= 1 && Number.isInteger(step)
        ? 0
        : step >= 0.1 && Number.isInteger(step * 10)
          ? 1
          : 2;
    const left = small ? 43 : 52,
      right = w - 15;
    const y = (n) =>
      11 + ((h - 44) * (maxTick * step - n)) / ((maxTick - minTick) * step);
    const x = (n) => left + (right - left) * n;
    const raw = [];
    const path = (a, b, c, d, stroke, dash, width = 1) =>
      raw.push(
        '<line x1="' +
          a +
          '" y1="' +
          b +
          '" x2="' +
          c +
          '" y2="' +
          d +
          '" stroke="' +
          stroke +
          '" stroke-width="' +
          width +
          '" stroke-dasharray="' +
          dash +
          '"/>',
      );
    const label = (x, y, text, anchor) =>
      raw.push(
        '<text x="' +
          x +
          '" y="' +
          y +
          '" text-anchor="' +
          anchor +
          '" fill="#465d57" font-size="' +
          (small ? 11 : 13) +
          '">' +
          text +
          "</text>",
      );
    for (let i = minTick; i <= maxTick; i++) {
      const v = i * step;
      path(
        left,
        y(v),
        right,
        y(v),
        i === 0 ? "#657872" : "#d9ded8",
        "none",
        i === 0 ? 1.5 : 1,
      );
      label(left - 8, y(v) + 4, v === 0 ? "0" : pp(v / 100, precision), "end");
    }
    for (const value of small ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]) {
      label(x(value), h - 8, pct(value, 0), "middle");
    }
    path(left, y(b), right, y(a), "#00614b", "none", 3);
    path(left, y(0), right, y(c * a), "#9c411a", "7 4", 3);
    path(x(q), 7, x(q), h - 28, "#344c47", "3 3", 1.3);
    for (const item of [
      ["write", "#00614b", 6],
      ["call", "#9c411a", 4],
    ]) {
      raw.push(
        '<circle cx="' +
          x(q) +
          '" cy="' +
          y(t[item[0]] * 100) +
          '" r="' +
          item[2] +
          '" stroke="white" stroke-width="1.5" fill="' +
          item[1] +
          '"/>',
      );
    }
    target.setAttribute("viewBox", "0 0 " + w + " " + h);
    target.setAttribute(
      "aria-label",
      "At " +
        pct(q, 0) +
        " matching requests and " +
        pct(c, 0) +
        " context coverage, writing changes accuracy by " +
        pp(t.write) +
        " and calling by " +
        pp(t.call) +
        " percentage points. The horizontal line is no change.",
    );
    target.innerHTML = raw.join("");
  }
  function report() {
    const d = ev.sources[source],
      q = Number(el("match").value) / 100,
      c = Number(el("coverage").value) / 100;
    const t = placements(d.match, d.other, q, c);
    const isReader = source === "readers";
    set(
      "context",
      isReader
        ? "One reader’s feedback can teach a 28-label classifier which choices that person favors. Should other readers inherit the change?"
        : "A correction learned from one language variety can change the interpretation of a banking request in any of 14 varieties. How often should it apply?",
    );
    set(
      "group",
      isReader
        ? "The original reader is the intended user."
        : "The request matches the update’s language variety.",
    );
    set("share", pct(q, 0));
    set("known", pct(c, 0));
    for (const k of Object.keys(entries)) {
      set(k + "Pct", pct(d.base + t[k]));
      el(k + "Choice").classList.toggle("best", t.winners.includes(k));
    }
    set("writePp", pp(t.write) + " pp");
    set("callPp", pp(t.call) + " pp");
    const winners = t.winners.map((k) => entries[k]);
    const verdict =
      winners.length === 1
        ? winners[0] + " gives the highest estimate."
        : winners.length === 3
          ? "All three estimates tie."
          : winners[0] + " and " + winners[1].toLowerCase() + " tie.";
    set(
      "recommend",
      verdict + " Local calls would run on " + pct(q * c, 2) + " of requests.",
    );
    let change =
      "The measured effect was " +
      pp(d.match) +
      " points within the group and " +
      pp(d.other) +
      " points elsewhere.";
    if (t.threshold !== null) {
      change +=
        c === 1
          ? " With full context, calling avoids the loss elsewhere and ties writing if every request matches."
          : " At this coverage, writing overtakes calling above " +
            pct(t.threshold, 1) +
            " matching traffic.";
    } else if (d.match >= 0 && d.other >= 0) {
      change +=
        " The measured update helps on average in both settings, so sharing cannot score lower in this calculation.";
    }
    set("switch", change);
    set(
      "dataNote",
      num(d.rows) +
        (isReader
          ? " judgments across 67 known readers. The edit is a rank-one implementation of a personal preference."
          : " banking requests across 14 language varieties. This reuses the earlier speech benchmark.") +
        " The paired 95% intervals are " +
        pp(d.ownCI[0]) +
        " to " +
        pp(d.ownCI[1]) +
        " points for a matching update and " +
        pp(d.otherCI[0]) +
        " to " +
        pp(d.otherCI[1]) +
        " points for the others.",
    );
    chart(d, q, c, t);
  }
  function history() {
    const k = el("cap").value;
    const stats = ev.history[k];
    set("historyTitle", num(stats.count) + " training judgments");
    set(
      "historyBody",
      stats.enabled +
        " of " +
        ev.people +
        " readers qualified for the extra correction. Compared with offsets alone, it fixed " +
        num(stats.fixed) +
        " errors and introduced " +
        num(stats.broken) +
        " new ones. The paired 95% interval for the change runs from " +
        pp(stats.low) +
        " to " +
        pp(stats.high) +
        " points.",
    );
    for (const [key, value] of Object.entries(stats.rates)) {
      set(key + "Rate", pct(value));
      el(key + "Fill").style.width = pct(value, 4);
    }
  }
  for (const key of ["banking", "readers"]) {
    el(key).onclick = () => {
      source = key;
      for (const id of ["banking", "readers"])
        el(id).setAttribute("aria-pressed", String(id === key));
      report();
    };
  }
  el("match").oninput = report;
  el("coverage").oninput = report;
  el("cap").onchange = history;
  el("reset").onclick = () => {
    el("match").value = 50;
    el("coverage").value = 75;
    report();
  };
  window.addEventListener("resize", report);
  report();
  history();
})();
