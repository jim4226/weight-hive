"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { placements } = require("./write.js");
let tested = 0;
for (const m of [-0.05, 0, 0.025]) {
  for (const other of [-0.04, 0, 0.01]) {
    for (let q = 0; q <= 100; q++) {
      for (let c = 0; c <= 100; c++) {
        const v = placements(m, other, q / 100, c / 100);
        const alternatives = {
          write: (q * m + (100 - q) * other) / 100,
          call: (q * c * m) / 10000,
          leave: 0,
        };
        for (const key of Object.keys(alternatives)) {
          assert.ok(Math.abs(v[key] - alternatives[key]) < 1e-14);
          const high = Math.max(...Object.values(alternatives));
          assert.equal(
            v.winners.includes(key),
            Math.abs(alternatives[key] - high) < 1e-12,
          );
        }
        if (v.threshold !== null) {
          const x = placements(m, other, v.threshold, c / 100);
          assert.ok(Math.abs(x.call - x.write) < 1e-14);
        }
        tested++;
      }
    }
  }
}
for (const bad of [-0.01, 1.01, NaN, Infinity, null, "1"])
  assert.throws(() => placements(0.1, 0, bad, 1), RangeError);
assert.deepEqual(placements(-0.2, -0.2, 0.5, 0.9).winners, ["leave"]);
const html = fs.readFileSync(
  path.join(__dirname, "../docs/when-to-write.html"),
  "utf8",
);
const metadata = html.match(
  /<script id="evidence" type="application\/json">(.+)<\/script>/,
);
const data = JSON.parse(metadata[1]);
const outcome = JSON.parse(
  fs.readFileSync(path.join(__dirname, "../results/reader/placement.json")),
);
for (const [key, study] of Object.entries(data.sources)) {
  const values = placements(study.match, study.other, 0.5, 0.75);
  const row = outcome[key];
  for (const term of ["leave", "write", "call"])
    assert.ok(
      Math.abs(values[term] + study.base - row.programs[term].accuracy) < 1e-12,
    );
  for (const term of ["own", "others"]) {
    const item = row[term];
    assert.ok(
      Math.abs(
        (item.fixed - item.broken) /
          row.rows /
          (term === "own" ? 1 : row.groups - 1) -
          study[term === "own" ? "match" : "other"],
      ) < 1e-12,
    );
  }
}
assert.deepEqual(Object.keys(data.history), ["4", "16", "64", "256", "full"]);
assert.ok(!html.includes("@@"));
console.log(
  "Checked",
  tested,
  "mixes, both fixed scenarios, repair counts and curve labels.",
);
