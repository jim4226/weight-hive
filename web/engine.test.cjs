"use strict";
const assert = require("node:assert/strict");
const { run } = require("./engine.js");
const episode = require("./episode.json");
const standard = run(episode);
assert.equal(standard.length, 40);
assert.deepEqual(
  standard.map((t) => [t.slot, t.fresh, t.evicted, t.right, t.alone]),
  episode.checks,
);
assert.equal(standard.at(-1).correct, 2205);
assert.equal(standard.at(-1).other, 1969);
const altered = {
  ...episode,
  cases: episode.cases.map((t) => ({
    ...t,
    id: 8,
    x: t.x.map((v) => v.map(() => 0)),
    y: t.y.map((k) => 1 - k),
  })),
};
for (const threshold of [7, 8, 9, 10, 11, 12, 13]) {
  for (const capacity of [1, 2, 4, 6]) {
    const original = run(episode, threshold, capacity);
    const changed = run(altered, threshold, capacity);
    const view = (t) => [t.slot, t.fresh, t.evicted, t.w];
    assert.deepEqual(original.map(view), changed.map(view));
    const last = original.at(-1);
    assert(last.matched <= last.reused && last.reused <= 39);
    assert(last.evictions <= 40 - capacity);
    assert(!last.snapshot.some((s) => s && s.w.some((v) => !Number.isFinite(v))));
    if (threshold === 13) assert.equal(last.reused, 0);
    const shorter = run({ ...episode, cases: episode.cases.slice(0, 10) }, threshold, capacity);
    assert.deepEqual(shorter, original.slice(0, 10));
  }
}
console.log(
  "Verified 40 Python choices and 80 scores, 28 alternate settings, hidden-label isolation and causal replay.",
);
