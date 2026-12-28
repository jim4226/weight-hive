"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  path = require("node:path");
const { project, report, example, ACTIONS, PLAY } = require("./veto.js");
const html = fs.readFileSync(
  path.join(__dirname, "../docs/when-to-trust.html"),
  "utf8",
);
const raw = JSON.parse(
  fs.readFileSync(path.join(__dirname, "../results/veto/summary.json")),
);
assert.ok(!html.includes("src="));
assert.ok(!html.includes("fetch("));
const data = JSON.parse(
  html.match(
    /<script type="application\/json" id="record">([^<]+)<\/script>/,
  )[1],
);
assert.equal(data.samples.length, 432);
const rows = [...raw.groups.manuals, ...raw.groups.articles].flat();
for (const cap of [0, 1, 4]) {
  for (let n = 0; n <= 432; n++) {
    const p = project(data, n, cap);
    const expected = (key) =>
      (((432 - n) * raw.summary.returning.methods[key].correct) / (288 * 96) +
        (n * raw.summary.new.methods[key].correct) / (144 * 96)) /
      432;
    assert.ok(Math.abs(p.baseline - expected("leave")) < 1e-12);
    assert.deepEqual(
      p.rows.map((r) => r.key),
      ACTIONS.filter((a) => a[2] <= cap).map((a) => a[0]),
    );
    for (const r of p.rows) {
      assert.ok(Math.abs(r.accuracy - expected(r.key)) < 1e-12);
      assert.ok(
        Math.abs(r.gain - 100 * (expected(r.key) - expected("leave"))) < 1e-10,
      );
      if (p.observed)
        assert.equal(
          Math.round(41472 * r.accuracy),
          raw.summary.all.methods[r.key].correct,
        );
    }
  }
}
for (const k of [-1, 1.2, NaN, 433, true])
  assert.throws(() => project(data, k, 1));
for (const k of [2, "4", null]) assert.throws(() => project(data, 1, k));
for (let j = 0; j < 432; j++) {
  const row = data.samples[j];
  const r = rows[j];
  for (const k of [
    "gains",
    "nearest",
    "best",
    "owner",
    "mass",
    "start",
    "final",
    "extra",
    "switches",
  ])
    assert.deepEqual(row[k], r[k]);
  assert.equal(row.group, Math.floor((j % 216) / 12) + 1);
  assert.equal(row.domain, j < 216 ? "manuals" : "articles");
  for (const [k] of PLAY) {
    const values = report(row, k);
    const cell = r.metrics[k];
    assert.equal(values.correct, cell[1]);
    assert.equal(values.fixed, cell[2]);
    assert.equal(values.spoiled, cell[3]);
    assert.equal(values.net, values.fixed - values.spoiled);
    assert.equal(values.gain, (r.metrics.leave[0] - cell[0]) / 96);
  }
  assert.throws(() => report(row, "identity"));
}
const find = (k) => data.samples[example(data.samples, k, data.cut)];
assert.equal(find("wrong").owner, 0);
assert.ok(report(find("wrong"), "forced").net < 0);
assert.ok(report(find("right"), "preview").net > 0);
assert.ok(find("close").switches > 0);
assert.throws(() => find("fake"));
console.log(
  "Checked all 1,299 traffic and access settings and 2,592 individual choices.",
);
