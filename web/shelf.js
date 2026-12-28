"use strict";
const names = { 0: "no match", 1: "A", 2: "B", 4: "C", 8: "D" };
function label(m) {
  if (m < 0) return "all updates disabled";
  if (m === 0) return "all four on call";
  return (
    [1, 2, 4, 8]
      .filter((k) => m & k)
      .map((k) => names[k])
      .join(" + ") + " shared"
  );
}
function sign(x, digits = 0) {
  const val = Math.abs(x).toFixed(digits);
  return (Number(val) === 0 ? "" : x < 0 ? "−" : "+") + val;
}
function simulate(group, mask) {
  if (
    !Number.isInteger(mask) ||
    mask < -1 ||
    mask > 15 ||
    group.routing.length !== 12
  )
    throw new Error("Invalid configuration");
  const lines = group.routing.map((bit, i) => {
    const call = mask >= 0 && !(bit & mask) ? bit : 0;
    const used = Math.max(mask, 0) | call;
    const [nats, hits, better, worse] = group.table[i][used];
    const [base, initial] = group.table[i][0];
    if (hits - initial !== better - worse) throw new Error("Broken score cell");
    return {
      owner: group.owner[i],
      bit,
      call,
      used,
      nats,
      hits,
      better,
      worse,
      gain: hits - initial,
      saved: base - nats,
    };
  });
  const total = (key) => lines.reduce((v, l) => v + l[key], 0);
  return {
    lines,
    correct: total("hits"),
    net: total("gain"),
    calls: lines.filter((l) => l.call).length,
    saved: total("saved") / 1152,
  };
}
function detail(l, mask) {
  let action = "The router found no match.";
  if (mask < 0) action = "Both calls and writes are off.";
  else if (l.call) action = "The router called " + names[l.call] + ".";
  else if (l.bit)
    action =
      "The prefix matched " +
      names[l.bit] +
      ", already shared. No second copy was added.";
  const applied = l.used
    ? " Updates used " + label(l.used).replace(" shared", "") + "."
    : " No corrections applied.";
  return (
    action +
    applied +
    " " +
    l.hits +
    " of 96 correct. " +
    l.better +
    " fixed, " +
    l.worse +
    " spoiled."
  );
}
function stats(data, key) {
  if (!["all", "returning", "new"].includes(key))
    throw new Error("Unknown subset");
  const base = data.methods.leave[key];
  return Object.entries(data.labels).map(([slug, name]) => {
    const value = data.methods[slug][key];
    return [
      name,
      value.correct.toLocaleString("en-US"),
      sign(value.correct - base.correct),
      value.nats.toFixed(4),
    ];
  });
}
function start() {
  const el = (id) => document.getElementById(id);
  const all = (q) => Array.from(document.querySelectorAll(q));
  const data = JSON.parse(el("evidence").textContent);
  const paint = (id, label) => {
    el(id).textContent = label;
  };
  const active = (item, value) =>
    item.setAttribute("aria-pressed", String(value));
  const shelves = el("group");
  let group,
    index = 0,
    mask,
    mode,
    request = 0;
  const tiles = [];
  for (let i = 0; i < 12; i++) {
    const tile = document.createElement("button");
    tile.type = "button";
    const s = document.createElement("span"),
      u = document.createElement("strong");
    tile.append(s, u);
    tile.addEventListener("click", () => {
      request = i;
      paintGroup();
    });
    tiles.push(tile);
    el("tape").append(tile);
  }
  function paintGroup() {
    const d = simulate(group, mask);
    all("[data-bit]").forEach((item) => {
      const bit = Number(item.dataset.bit),
        held = mask > 0 && !!(bit & mask);
      item.lastElementChild.textContent =
        mask < 0 ? "Disabled" : held ? "Shared" : "On call";
      active(item, held);
      item.setAttribute(
        "aria-label",
        "Share update " +
          names[bit] +
          ". Currently " +
          item.lastElementChild.textContent,
      );
    });
    all("[data-mode]").forEach((item) =>
      active(item, item.dataset.mode === mode),
    );
    paint(
      "placement",
      "Current setting · " +
        label(mask) +
        "     /     Model’s pick · " +
        label(group.chosen),
    );
    paint("accuracy", d.correct.toLocaleString("en-US"));
    paint("net", sign(d.net));
    paint("calls", d.calls + " / 12");
    paint("saved", sign(d.saved, 5));
    d.lines.forEach((l, i) => {
      const tile = tiles[i];
      tile.firstElementChild.textContent = String(i + 1).padStart(2, "0");
      tile.lastElementChild.textContent = sign(l.gain);
      tile.dataset.direction =
        l.gain < 0 ? "loss" : l.gain > 0 ? "gain" : "flat";
      active(tile, i === request);
      tile.setAttribute(
        "aria-label",
        "Request " + (i + 1) + ". Net change " + sign(l.gain) + ".",
      );
    });
    const detailLine = d.lines[request];
    paint(
      "where",
      "Request " +
        (request + 1) +
        " · " +
        (detailLine.owner
          ? "Source " + names[detailLine.owner]
          : "Unfamiliar source"),
    );
    paint("trace", detail(detailLine, mask));
  }
  function select(which) {
    mask = {
      chosen: group.chosen,
      simple: group.simple,
      tools: 0,
      shared: 15,
      leave: -1,
    }[which];
    mode = which;
    paintGroup();
  }
  function change(i) {
    index = (i + data.groups.length) % data.groups.length;
    shelves.value = String(index);
    group = data.groups[index];
    request = 0;
    select("chosen");
  }
  el("before").addEventListener("click", () => change(index - 1));
  el("after").addEventListener("click", () => change(index + 1));
  shelves.addEventListener("change", () => change(Number(shelves.value)));
  all("[data-mode]").forEach((item) =>
    item.addEventListener("click", () => select(item.dataset.mode)),
  );
  all("[data-bit]").forEach((item) =>
    item.addEventListener("click", () => {
      mode = "manual";
      mask = Math.max(mask, 0) ^ Number(item.dataset.bit);
      paintGroup();
    }),
  );
  all("[data-key]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const key = btn.dataset.key;
      const base = data.methods.leave[key];
      const values = stats(data, key);
      all("#ranked tbody tr").forEach((row, i) =>
        Array.from(row.children).forEach((cell, j) => {
          cell.textContent = values[i][j];
        }),
      );
      paint(
        "splitNote",
        base.requests +
          " requests · " +
          base.targets.toLocaleString("en-US") +
          " scored tokens",
      );
      all("[data-key]").forEach((b) => active(b, b === btn));
    }),
  );
  change(0);
  el("lab").hidden = false;
  el("splits").hidden = false;
}
if (typeof module !== "undefined" && module.exports)
  module.exports = { simulate, detail, label, stats };
else start();
