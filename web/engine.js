/* Exact hand-written rule from stream/model.py, evaluated on a held-out world.
   Signed calibration rows are the only data available when choosing and writing.
   The true rule is used after writing to explain whether a reuse was appropriate. */
(function (root) {
  "use strict";
  const dot = (a, b) => a.reduce((v, n, i) => v + n * b[i], 0);
  const zeros = () => [0, 0, 0, 0, 0];
  const update = (old, rows, keep, step) => {
    const gradients = rows.map((r) => 1 / (1 + Math.exp(dot(old, r))));
    return old.map(
      (w, j) =>
        w * keep + (step * rows.reduce((a, r, i) => a + gradients[i] * r[j], 0)) / rows.length,
    );
  };
  const score = (weights, test) =>
    test.x.reduce((n, q, i) => n + (Number(dot(weights, q) >= 0) === test.y[i] ? 1 : 0), 0);
  const decide = (slots, rows, threshold) => {
    const ranked = [];
    slots.forEach((slot, i) => {
      if (!slot) return;
      const margins = rows.map((r) => dot(slot.w, r));
      ranked.push({
        i,
        hits: margins.filter((n) => n > 0).length,
        loss: margins.reduce((x, m) => x + Math.log1p(Math.exp(-m)), 0),
      });
    });
    ranked.sort((a, b) => b.hits - a.hits || a.loss - b.loss || a.i - b.i);
    const best = ranked[0];
    if (best && best.hits >= threshold) return { slot: best.i, best, fresh: false };
    const empty = slots.indexOf(null);
    const oldest =
      empty >= 0 ? empty : slots.reduce((k, s, i) => (s.last < slots[k].last ? i : k), 0);
    return { slot: oldest, best, fresh: true };
  };
  function run(data, threshold = data.hand[0], capacity = 6) {
    const slots = Array(capacity).fill(null);
    let simple = zeros(),
      correct = 0,
      other = 0,
      reused = 0,
      matched = 0,
      evictions = 0;
    return data.cases.map((task, i) => {
      // Only calibration products s = y*x and earlier weights enter this operation.
      const { slot, best, fresh } = decide(slots, task.s, threshold);
      const previous = slots[slot];
      const old = fresh ? zeros() : previous.w;
      const w = update(old, task.s, data.hand[1], data.hand[2]);
      simple = update(simple, task.s, ...data.single);
      const evicted = fresh && previous !== null;
      if (evicted) evictions++;
      slots[slot] = { w, last: i, used: fresh ? 1 : previous.used + 1 };
      // These post-decision measurements cannot change the stored weights.
      const right = score(w, task),
        alone = score(simple, task);
      const same = !fresh && task.id === data.cases[previous.last].id;
      correct += right;
      other += alone;
      if (!fresh) reused++;
      if (same) matched++;
      return {
        i,
        slot,
        best,
        fresh,
        evicted,
        same,
        old,
        w,
        right,
        alone,
        correct,
        other,
        matched,
        reused,
        evictions,
        previous,
        snapshot: slots.slice(),
      };
    });
  }
  if (typeof module === "object" && module.exports) module.exports = { run };
  else root.WeightReplay = { run };
})(globalThis);
