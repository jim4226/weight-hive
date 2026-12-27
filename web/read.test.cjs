"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { signed, summarize } = require("./read");
const html = fs.readFileSync(
  path.join(__dirname, "../docs/when-to-read.html"),
  "utf-8",
);
const d = JSON.parse(
  html.match(
    /<script type="application\/json" id="evidence">([^<]+)<\/script>/,
  )[1],
);
assert.equal(d.size, 768);
assert.equal(d.rows.length, 96);
assert.equal(Object.keys(d.labels).length, 14);
assert.equal(Object.keys(d.pairs).length, 19);
assert.ok(!/<(?:img|script).*?src=|<link .*?href=/i.test(html));
assert.equal(signed(-0.00001, 3), "0.000");
assert.equal(signed(-1, 3), "−1.000");
assert.equal(signed(0.0001, 4), "+0.0001");
for (const [name, ref] of Object.entries(d.pairs)) {
  const [a, b] = name.split("_over_");
  for (const which of ["accuracy", "nats"]) {
    const s = summarize(d, name, which);
    assert.equal(s.wins + s.losses + s.equal, 96);
    assert.equal(s.values.length, 96);
    assert.ok(s.bound >= Math.abs(s.gain) - 1e-9);
    const x = d.methods[a],
      y = d.methods[b];
    if (which === "accuracy") {
      assert.ok(
        Math.abs((s.gain * (768 * 96)) / 100 - (x.correct - y.correct)) < 1e-6,
      );
    } else {
      assert.equal(s.wins, ref.groups_lower);
      assert.equal(s.losses, ref.groups_higher);
      assert.ok(Math.abs(y.nats - x.nats - s.gain) < 1e-9);
    }
  }
}
const demo = structuredClone(d);
demo.rows[1].local[1] += 1;
assert.throws(
  () => summarize(demo, "local_over_shared", "accuracy"),
  /mismatch/,
);
assert.throws(() => summarize(d, "not_a_contrast", "nats"));
assert.throws(() => summarize(d, "local_over_shared", "nonsense"));
console.log("Checked all nineteen paired comparisons in both units.");
