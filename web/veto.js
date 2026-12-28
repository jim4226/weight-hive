"use strict";

const ACTIONS = [
  ["write", "Share the update", 0, "One shared change"],
  ["call", "Call one specialist", 0, "One local change"],
  ["forced", "Read the nearest source", 1, "Always add the text"],
  ["check", "Check that source first", 1, "Can decline"],
  ["nearby", "Keep reconsidering it", 1, "Two paths"],
  ["preview", "Preview all four once", 4, "Pick one or decline"],
  ["revisit", "Reconsider the best", 4, "Two paths"],
  ["all", "Blend all four with Qwen", 4, "Five paths"],
  ["all_write", "Blend all four with a write", 4, "Five paths"],
];
const PLAY = [
  ["leave", "Stay with the base", "No history or weight changes"],
  ["write", "Use the shared edit", "One update learned from four sources"],
  [
    "call",
    "Call the closest specialist",
    "A weight change for this request only",
  ],
  [
    "forced",
    "Read the closest passage",
    "Always include it, even with weak evidence",
  ],
  ["preview", "Choose once", "Use the best preview if it clears the cutoff"],
  ["revisit", "Reconsider", "Keep checking the best preview against the base"],
];
const nameOf = (id) => "ABCD"[id - 1];
const integer = (x) => Math.round(x).toLocaleString("en-US");
const signed = (x, places = 0) =>
  (Math.abs(x) < 0.5 * 10 ** -places ? "" : x < 0 ? "−" : "+") +
  Math.abs(x).toLocaleString("en-US", {
    minimumFractionDigits: places,
    maximumFractionDigits: places,
  });
const percent = (rate) => (rate * 100).toFixed(2) + "%";

function project(data, fresh, budget) {
  if (
    !Number.isInteger(fresh) ||
    fresh < 0 ||
    fresh > 432 ||
    ![0, 1, 4].includes(budget)
  )
    throw new RangeError("Invalid scenario");
  const observed = fresh === 144;
  const acc = (key) =>
    observed
      ? data.summary.all[key].accuracy
      : (data.summary.returning[key].accuracy * (432 - fresh) +
          data.summary.new[key].accuracy * fresh) /
        432;
  const baseline = acc("leave");
  const rows = ACTIONS.filter((x) => x[2] <= budget).map(
    ([key, title, cap, desc]) => {
      const accuracy = acc(key);
      return {
        key,
        title,
        cap,
        desc,
        accuracy,
        gain: (accuracy - baseline) * 100,
      };
    },
  );
  return { observed, baseline, rows, share: fresh / 432 };
}

function example(rows, key, threshold) {
  let value = -Infinity,
    selected = -1;
  rows.forEach((r, i) => {
    let score = -Infinity;
    if (
      key === "wrong" &&
      !r.owner &&
      r.gains[r.best - 1] < threshold &&
      r.out.forced[1] < r.out.leave[1]
    )
      score = 0;
    if (key === "close" && r.switches > 0) score = -Math.abs(0.5 - r.start);
    if (
      key === "right" &&
      r.best === r.owner &&
      r.gains[r.best - 1] >= threshold &&
      r.out.preview[1] > r.out.leave[1]
    )
      score = 0;
    if (score > value) {
      value = score;
      selected = i;
    }
  });
  if (selected === -1) throw new RangeError("No matching request");
  return selected;
}

function report(row, key) {
  if (!PLAY.some((entry) => entry[0] === key))
    throw new RangeError("Action not present");
  const chosen = row.out[key],
    base = row.out.leave;
  return {
    correct: chosen[1],
    net: chosen[1] - base[1],
    gain: (base[0] - chosen[0]) / 96,
    fixed: chosen[2],
    spoiled: chosen[3],
  };
}

function drawApp(data) {
  const get = (id) => document.getElementById(id);
  const set = (id, t) => {
    get(id).textContent = t;
  };
  function drawChart() {
    const budget = Number(get("budget").value);
    const s = project(data, Number(get("share").value), budget);
    const caption = (s.share * 100).toFixed(1).replace(/\.0$/, "") + "%";
    set("fraction", caption);
    get("share").setAttribute(
      "aria-valuetext",
      caption + " unfamiliar requests",
    );
    set("basepct", percent(s.baseline));
    set(
      "basecount",
      (s.observed ? "" : "About ") + integer(s.baseline * 41472) + " correct",
    );
    let min = Math.min(0, ...s.rows.map((r) => r.gain));
    let max = Math.max(0, ...s.rows.map((r) => r.gain));
    const left = (-min * 100) / (max - min || 1);
    const markup = s.rows
      .map((r) => {
        const len = (Math.abs(r.gain) * 100) / (max - min || 1);
        const tone = r.gain < 0 ? "neg" : "";
        const pos = Math.max(0, r.gain < 0 ? left - len : left);
        return `<div role="listitem" class="score">
       <div class="keylabel"><b>${r.title}</b><small>${r.desc}</small></div>
       <div class="rail" aria-hidden="true"><i style="left:${left}%"></i><span class="${tone}" style="left:${pos}%;width:${len}%"></span></div>
       <div class="rate"><b>${percent(r.accuracy)}</b><span class="${tone}">${signed(r.gain, 3)}<span class="sr"> points versus base</span></span></div>
       </div>`;
      })
      .join("");
    get("bars").innerHTML = markup;
    const find = (k) => s.rows.find((r) => r.key === k).gain;
    const pts = (x) => Math.abs(x).toFixed(3);
    let message;
    if (budget === 0) {
      const d = find("call") - find("write");
      message = `${d < 0 ? "Sharing" : "Calling"} leads by ${pts(d)} points in this mix. At the observed mix, the 20-answer gap between the two is within sampling uncertainty.`;
    } else if (budget === 1) {
      const d = find("check") - find("forced");
      message = `Checking a single source first ${d >= 0 ? "adds" : "costs"} ${pts(d)} points compared with always reading it. Reconsidering requires running two continuations.`;
    } else {
      const d = find("all_write") - find("all");
      message = `The shared edit ${d >= 0 ? "adds" : "costs"} ${pts(d)} points on top of the four-history blend. The extra 12 correct answers at the observed mix are within sampling uncertainty.`;
    }
    set("insight", message);
  }

  let current = 0;
  function open(index) {
    if (!Number.isInteger(index)) index = current;
    current = Math.max(0, Math.min(index, data.samples.length - 1));
    get("index").value = current + 1;
    get("prev").disabled = current === 0;
    get("next").disabled = current === data.samples.length - 1;
    const r = data.samples[current];
    set(
      "requestlabel",
      (r.domain === "manuals" ? "Python manuals" : "WikiText-2 articles") +
        "   /   Group " +
        r.group,
    );
    const hi = Math.max(...r.gains.map(Math.abs), data.cut);
    get("signals").innerHTML = r.gains
      .map(
        (v, i) =>
          `<div class="signal"><b>${nameOf(i + 1)}</b><div aria-hidden="true"><i class="${v < 0 ? "neg" : ""}" style="width:${(Math.abs(v) * 50) / hi}%;${v < 0 ? "right" : "left"}:50%"></i></div><span>${signed(v, 3)}</span></div>`,
      )
      .join("");
    set(
      "explain",
      `Activation similarity points to ${nameOf(r.nearest)}. Passage ${nameOf(r.best)} has the best preview. It ${r.gains[r.best - 1] >= data.cut ? "clears" : "falls short of"} the +${data.cut.toFixed(3)} nats per token cutoff.`,
    );
    get("outcome").replaceChildren();
    get("options")
      .querySelectorAll("button")
      .forEach((b) => b.setAttribute("aria-pressed", "false"));
    get("trial").dataset.state = "pending";
  }
  function reveal(key) {
    const row = data.samples[current],
      result = report(row, key);
    const origin = row.owner
      ? `The source was ${nameOf(row.owner)}.`
      : "The source was unfamiliar.";
    const how =
      key === "revisit"
        ? `The earlier passage received ${percent(row.mass[0])} of the weight on average.`
        : key === "preview"
          ? row.gains[row.best - 1] >= data.cut
            ? `The preview used passage ${nameOf(row.best)}.`
            : "The preview declined all four."
          : key === "call"
            ? `The specialist came from ${nameOf(row.nearest)}.`
            : key === "forced"
              ? `The model read passage ${nameOf(row.nearest)}.`
              : key === "write"
                ? "The shared update combined all four corrections."
                : "The model used only the request.";
    const outcome = `<div class="report"><div class="big">${result.correct}<small> / 96</small></div><div><h3>${origin} ${how}</h3><p>The base got ${row.out.leave[1]} right. Your choice fixed ${result.fixed} and spoiled ${result.spoiled} with a net change of ${signed(result.net)}. Loss saved was ${signed(result.gain, 4)} nats per token. Higher savings are better.</p></div></div>`;
    get("outcome").innerHTML = outcome;
    get("options")
      .querySelectorAll("button")
      .forEach((b) =>
        b.setAttribute("aria-pressed", b.dataset.id === key ? "true" : "false"),
      );
    get("trial").dataset.state = "revealed";
  }
  get("options").innerHTML = PLAY.map(
    ([k, title, note]) =>
      `<button type="button" aria-pressed="false" data-id="${k}"><b>${title}</b><small>${note}</small></button>`,
  ).join("");
  get("options")
    .querySelectorAll("button")
    .forEach((b) => b.addEventListener("click", () => reveal(b.dataset.id)));
  get("index").addEventListener("change", () =>
    open(get("index").valueAsNumber - 1),
  );
  get("index").addEventListener("keydown", (e) => {
    if (e.key === "Enter") open(get("index").valueAsNumber - 1);
  });
  get("prev").onclick = () => open(current - 1);
  get("next").onclick = () => open(current + 1);
  document
    .querySelectorAll("[data-case]")
    .forEach(
      (b) =>
        (b.onclick = () =>
          open(example(data.samples, b.dataset.case, data.cut))),
    );
  get("share").oninput = drawChart;
  get("budget").onchange = drawChart;
  get("reset").onclick = () => {
    get("share").value = 144;
    drawChart();
  };
  drawChart();
  open(0);
}

if (typeof module !== "undefined" && module.exports)
  module.exports = { project, example, report, ACTIONS, PLAY };
if (typeof document !== "undefined")
  drawApp(JSON.parse(document.getElementById("record").textContent));
