"use strict";
const { strict: assert } = require("node:assert");
const fs = require("node:fs"),
  path = require("node:path");
const { example, project, THREE, NAMES } = require("./learn.js");
const read = (...f) =>
  fs.readFileSync(path.join(__dirname, "..", ...f), "utf8");
const html = read("docs", "when-to-learn.html");
const data = JSON.parse(
  html.match(
    /<script type="application\/json" id="record">([^<]+)<\/script>/,
  )[1],
);
const [original, meta, held] = ["handoff", "metastep", "single"].map(
  (s) => JSON.parse(read("results", s, "summary.json")).groups,
);
const near = (a, b) =>
  assert.ok(Math.abs(a - b) < 1e-10, `${a} and ${b} differ`);
// Check against totals, independently of the generator's summary tables.
function aggregate(sample, mode, id) {
  const sums = [
    [0, 0, 0],
    [0, 0, 0],
  ];
  let size = 0;
  const raw = sample === "new" ? held : id.endsWith("_dense") ? meta : original;
  for (const row of raw[mode]) {
    const count = (m, r) => {
      for (let j = 0; j < 3; j++) sums[m][j] += r[[1, 0, r.length - 1][j]];
    };
    if (raw === original) {
      size += row.judgments;
      for (const group of Object.values(row.stages)) {
        count(0, group.wrong[id]);
        count(1, group.right[id]);
      }
    } else {
      size += row.n;
      count(0, row[id][1]);
      count(1, row[id][0]);
    }
  }
  assert.equal(size, sample === "new" ? 4952 : 32710);
  return sums.map((s, i) => s.map((v) => v / size / (i === 0 ? 66 : 1)));
}
let choices = 0;
for (const sample of ["new", "old"])
  for (const mode of ["every", "quarter"]) {
    const raw = Object.fromEntries(
      Object.keys(NAMES).map((id) => [id, aggregate(sample, mode, id)]),
    );
    for (let i = 0; i <= 100; i++) {
      const p = i / 100;
      const result = project(data, sample, mode, p);
      for (const [key, [lo, hi]] of Object.entries(raw)) {
        ["accuracy", "loss", "calls"].forEach((metric, j) =>
          near(result.values[key][metric], lo[j] + (hi[j] - lo[j]) * p),
        );
      }
      assert.equal(result.regions[0].start, 0);
      assert.equal(result.regions[result.regions.length - 1].end, 1);
      const top = Math.max(...THREE.map((k) => result.values[k].accuracy));
      near(result.values[result.winner].accuracy, top);
      const span = result.regions.find((t) => p >= t.start && p <= t.end);
      near(result.values[span.key].accuracy, top);
      for (let j = 1; j < result.regions.length; j++) {
        const a = result.regions[j - 1],
          b = result.regions[j];
        near(a.end, b.start);
        const intersect = project(data, sample, mode, b.start).values;
        near(intersect[a.key].accuracy, intersect[b.key].accuracy);
      }
      choices++;
    }
  }
assert.equal(choices, 404);
for (const v of [-1, 1.1, NaN, "0.5", null])
  assert.throws(() => project(data, "old", "quarter", v));
// Forecast probabilities from the Python handoff.policy.Guard example, including skips.
for (const [seq, prob, alive] of [
  [[], 0.45, true],
  [[1], 0.735597380764402, true],
  [[1, 1], 0.8268533333119997, false],
  [[1, 1, 0, -1, 0, 0], 0.5231087818187746, false],
  [[0, 1, 0, 0, 0], 0.1208220970900285, true],
  [[0, -1, 0, -1], 0.13210759919035087, true],
]) {
  const r = example(seq);
  near(r.forecast, prob);
  assert.equal(r.active, alive);
  near(
    r.mass.reduce((a, b) => a + b, 0),
    1,
  );
}
assert.equal(example([1, 1, ...Array(29).fill(0)]).calls, 2);
assert.equal(example(Array(31).fill(-1)).calls, 32);
assert.throws(() => example([2]));
assert.throws(() => example(Array(32).fill(0)));
console.log(
  "Session calculator checks passed for 404 scenarios and the interactive prediction example.",
);
