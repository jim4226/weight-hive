"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { simulate, stats, label, detail } = require("./shelf.js");
const html = fs.readFileSync(
  path.join(__dirname, "../docs/who-inherits.html"),
  "utf8",
);
const d = JSON.parse(html.match(/id="evidence">(.+)<\/script>/)[1]);
const raw = JSON.parse(
  fs.readFileSync(
    path.join(__dirname, "../results/shelf/summary.json"),
    "utf8",
  ),
);
assert.equal(d.groups.length, 33);
let count = 0;
for (const [i, g] of d.groups.entries()) {
  const r = raw.rows[i];
  assert.equal(g.chosen, r.decisions.chosen[0]);
  assert.equal(g.simple, r.decisions.simple[0]);
  for (let mask = -1; mask <= 15; mask++) {
    const result = simulate(g, mask);
    let correct = 0,
      calls = 0,
      net = 0,
      saved = 0;
    for (let j = 0; j < 12; j++) {
      const match = r.routed[j];
      const subsets = [1, 2, 4, 8].filter(
        (k) => mask >= 0 && (mask & k || k === match),
      );
      const applied = subsets.reduce((a, k) => a + k, 0);
      const expected = r.weights[j][applied];
      const choice = result.lines[j];
      if (match && mask >= 0 && (mask | match) !== mask) calls++;
      correct += expected[1];
      net += expected[1] - r.weights[j][0][1];
      saved += r.weights[j][0][0] - expected[0];
      assert.equal(choice.used, applied);
      assert.equal(choice.owner, r.owner[j]);
      assert.ok(!detail(choice, mask).includes("undefined"));
      assert.ok(label(mask).length > 0);
      count++;
    }
    assert.equal(result.net, net);
    assert.equal(result.correct, correct);
    assert.equal(result.calls, calls);
    assert.ok(Math.abs(result.saved - saved / 1152) < 1e-12);
  }
}
for (const k of ["all", "returning", "new"]) {
  const table = stats(d, k);
  for (const [i, method] of Object.keys(d.labels).entries()) {
    const record = raw.summary.methods[method][k];
    assert.equal(table[i][1], record.correct.toLocaleString("en-US"));
    assert.equal(table[i][3], record.nats.toFixed(4));
  }
}
assert.throws(() => simulate(d.groups[0], 16));
assert.throws(() => stats(d, "missing"));
console.log(
  "Verified " +
    count +
    " request outcomes across 561 configurations and three result views.",
);
