"use strict";
// Check the independent budget generator against published archive summaries.
const { strict: assert } = require("node:assert");
const fs = require("node:fs"),
  path = require("node:path");
const { choose, RULE } = require("./budget.js");
const read = (...p) =>
  fs.readFileSync(path.join(__dirname, "..", ...p), "utf8");
const raw = read("docs", "call-budget.html");
const all = JSON.parse(
  raw.match(
    /<script id="dataset" type="application\/json">([^<]+)<\/script>/,
  )[1],
);
const from = (n) => JSON.parse(read("results", n, "summary.json")).summary;
const a = from("carry"),
  b = from("relay");
const same = (x, y) =>
  assert.ok(
    Number.isFinite(x) && Math.abs(x - y) < 1e-8,
    String(x) + " differs from " + y,
  );
let tries = 0;
assert.equal(Object.keys(all).length, 8);
for (const [id, item] of Object.entries(all)) {
  const [kind, schedule] = id.split("_");
  const c = schedule ? a[kind][schedule] : a[kind],
    r = schedule ? b[kind][schedule] : undefined;
  const expected = Object.assign({}, r ? r.tables.half : {}, c.methods);
  const t = item.rows;
  assert.deepEqual(Object.keys(t).sort(), Object.keys(expected).sort());
  assert.equal(item.n, c.n);
  assert.equal(item.sessions, c.sessions);
  for (const [k, v] of Object.entries(t)) {
    assert.ok(RULE[k]);
    const value = expected[k];
    same(v.accuracy, 100 * value.accuracy);
    same(v.calls, 1000 * value.rate);
    same(v.diff, 100 * (value.accuracy - expected.live.accuracy));
    if (schedule) same(v.loss, value.nats);
    else assert.equal(v.loss, null);
    const effect = c.effects[k + "_over_live"];
    if (effect) {
      [v.diff, v.lo, v.hi].forEach((x, j) => same(x, effect[1][j]));
    }
    if (k === "live") assert.deepEqual([v.diff, v.lo, v.hi], [0, 0, 0]);
    assert.ok(v.hi >= v.lo);
  }
  for (let budget = 0; budget <= 1000; budget++) {
    const eligible = Object.values(t).filter((v) => v.calls <= budget);
    const highest = Math.max(...eligible.map((v) => v.accuracy));
    const least = Math.min(
      ...eligible.filter((v) => v.accuracy === highest).map((v) => v.calls),
    );
    const result = choose(t, budget);
    const winning = t[result.winner];
    same(winning.calls, least);
    same(winning.accuracy, highest);
    assert.equal(result.keys.length, Object.keys(t).length);
    tries++;
  }
}
assert.throws(() => choose({}, 5));
for (const invalid of [-1, 1001, 1.5, NaN, "3"])
  assert.throws(() => choose(all.bank.rows, invalid));
const two = {
  x: { accuracy: 62, calls: 100.01 },
  y: { accuracy: 51, calls: 0 },
};
assert.equal(choose(two, 100).winner, "y");
assert.equal(choose(two, 101).winner, "x");
assert.equal(
  choose(
    { x: { accuracy: 60, calls: 200 }, y: { accuracy: 60, calls: 10 } },
    500,
  ).winner,
  "y",
);
assert.equal(tries, 8008);
console.log(
  "Checked all 8,008 budgets, score intervals, reference totals and tie handling.",
);
