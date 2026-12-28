"use strict";
const RULE = {
  shared: ["Shared model", "Use the original classifier on every request."],
  live: [
    "Live specialist",
    "Request the real specialist scores whenever the controller still trusts that profile.",
  ],
  local: [
    "Local learning",
    "Start with the shared model and adjust 28 temporary class scores from revealed answers.",
  ],
  once: [
    "Copy once",
    "On the first call, subtract the shared scores from the specialist’s scores. Reuse that correction on later requests.",
  ],
  prior: [
    "Shared correction",
    "Apply the input-dependent correction learned from other specialists. Skip live advice entirely.",
  ],
  unshrunk: [
    "Keep the full remainder",
    "Ask once. Remove the part predicted from other specialists, then reuse everything left over.",
  ],
  carry: [
    "Keep a learned fraction",
    "Ask once. On the next request, apply what other specialists usually change. Keep a fraction of the first specialist’s remaining correction.",
  ],
  retry: [
    "Up to four calls",
    "Use the learned fraction, with up to four total calls. After the first, call when a typical score error could change the winning label.",
  ],
  gate: [
    "Recheck close calls",
    "Keep part of the first correction. Call again when the estimated error in the copy could change the top answer.",
  ],
  simple: [
    "Copy with fixed updates",
    "Reuse the first correction. Update the separate local head with a constant step of 0.5 after each disclosed label.",
  ],
  repeat: [
    "Repeat the first answer",
    "Reuse the entire initial specialist distribution. This ignores how the new input differs from the first.",
  ],
  drop: [
    "Ask once and drop",
    "Use the first live answer, then discard the specialist and rely on the two local heads.",
  ],
  four: [
    "First four calls",
    "Request up to four corrections in succession and then reuse their average.",
  ],
  disagree: [
    "Ask on disagreement",
    "Call once, then up to three more times whenever the cached correction would change the local winner.",
  ],
};
function choose(table, budget) {
  if (!Number.isInteger(budget) || budget < 0 || budget > 1000)
    throw new RangeError("Invalid call budget");
  const keys = Object.keys(table).sort(
    (a, b) =>
      table[a].calls - table[b].calls ||
      table[b].accuracy - table[a].accuracy ||
      a.localeCompare(b, "en"),
  );
  const winner = keys.reduce((prev, key) => {
    const v = table[key];
    return v.calls <= budget && (!prev || v.accuracy > table[prev].accuracy)
      ? key
      : prev;
  }, null);
  if (winner === null) throw new Error("No eligible rule");
  return { keys, winner };
}
const fmt = (x, n = 2) => x.toFixed(n);
const sign = (x) =>
  Math.abs(x) < 0.00005
    ? "0.000"
    : (x < 0 ? "−" : "+") + fmt(Math.abs(x), Math.abs(x) < 0.001 ? 4 : 3);
const call = (v) => (v === 0 || v === 1000 ? v.toString() : fmt(v, 1));
if (typeof module !== "undefined" && module.exports)
  module.exports = { choose, RULE };
else {
  const $ = (id) => document.getElementById(id);
  const db = JSON.parse($("dataset").textContent);
  let table, native;
  function info(k) {
    if (native && k === "live")
      return "Obtain the correct specialist’s scores on every request. No outcomes are shown to the model.";
    return RULE[k][1];
  }
  function inspect(k) {
    const row = table[k];
    const details = $("details");
    const control = document.querySelector('[data-key="' + k + '"]');
    const hide = control.getAttribute("aria-expanded") === "true";
    document
      .querySelectorAll(".statrow")
      .forEach((btn) =>
        btn.setAttribute(
          "aria-expanded",
          String(!hide && btn.dataset.key === k),
        ),
      );
    details.hidden = hide;
    if (hide) return;
    control.insertAdjacentElement("afterend", details);
    $("details").innerHTML =
      "<h3>" +
      RULE[k][0] +
      "</h3><p>" +
      info(k) +
      "</p><p>" +
      fmt(row.accuracy, 3) +
      "% accuracy · " +
      call(row.calls) +
      " calls per 1,000" +
      (row.loss != null ? " · " + fmt(row.loss, 5) + " nats per answer" : "") +
      "</p><p>" +
      comparison(k) +
      "</p>";
  }
  function comparison(k) {
    const r = table[k];
    if (k === "live")
      return "The live policy is the reference for this comparison.";
    return (
      "Compared with the live policy, accuracy changes by " +
      sign(r.diff) +
      " points. The paired 95% interval runs from " +
      sign(r.lo) +
      " to " +
      sign(r.hi) +
      "."
    );
  }
  function draw() {
    const src = $("sample").value;
    native = src === "readers" || src === "bank";
    if (native) $("feedback").value = "silent";
    $("feedback").disabled = native;
    const condition = native ? src : src + "_" + $("feedback").value;
    const data = db[condition];
    table = data.rows;
    const count = +$("count").value;
    const { keys, winner } = choose(table, count);

    const v = table[winner];
    $("cap").textContent = count.toLocaleString("en-US");
    $("count").setAttribute("aria-valuetext", count + " per 1,000");
    document
      .querySelectorAll("[data-max]")
      .forEach((btn) =>
        btn.setAttribute("aria-pressed", String(count === +btn.dataset.max)),
      );
    $("context").textContent =
      data.n.toLocaleString("en-US") +
      " requests · " +
      data.sessions.toLocaleString("en-US") +
      " sessions · " +
      (native ? "Correct key every time" : "Half of assignments correct");
    $("name").textContent = RULE[winner][0];
    $("description").textContent = info(winner);
    $("accuracy").textContent = fmt(v.accuracy, 3) + "%";
    $("calls").textContent = call(v.calls);
    $("difference").textContent = comparison(winner);
    $("basis").textContent = native
      ? "Each method makes the entire decision using a known key. No feedback is revealed."
      : "The live controller can stop calling a weak specialist. Most alternatives replace its advice with a local estimate.";
    const lo = Math.floor(Math.min(-0.1, ...keys.map((k) => table[k].lo)));
    const hi = Math.ceil(Math.max(0.1, ...keys.map((k) => table[k].hi)));
    const scale = (x) => (100 * (x - lo)) / (hi - lo);
    $("rows").style.setProperty("--zero", scale(0) + "%");
    $("details").hidden = true;
    $("explore").appendChild($("details"));
    $("rows").innerHTML = keys
      .map((k) => {
        const t = table[k],
          color = k === winner ? "win" : t.calls <= count ? "ok" : "over";
        const badge =
          k === winner
            ? "selected"
            : t.calls <= count
              ? "within budget"
              : "over budget";
        return (
          '<button type="button" aria-expanded="false" aria-controls="details" class="statrow ' +
          color +
          '" data-key="' +
          k +
          '" aria-label="' +
          RULE[k][0] +
          ", " +
          badge +
          ", " +
          fmt(t.accuracy, 3) +
          " percent, " +
          call(t.calls) +
          " calls per thousand. " +
          comparison(k) +
          '"><span class="rname">' +
          RULE[k][0] +
          '</span><span class="rcalls">' +
          call(t.calls) +
          '</span><span class="rscore">' +
          fmt(t.accuracy, 3) +
          '%</span><span class="range"><i style="left:' +
          scale(t.lo) +
          "%;width:" +
          (scale(t.hi) - scale(t.lo)) +
          '%"></i><u style="left:' +
          scale(t.diff) +
          '%"></u></span></button>'
        );
      })
      .join("");
    $("axis").innerHTML =
      "<span>" +
      lo +
      '</span><span style="left:' +
      scale(0) +
      '%">0</span><span>+' +
      hi +
      "</span>";
  }
  $("rows").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-key]");
    if (btn) inspect(btn.dataset.key);
  });
  $("count").oninput = draw;
  $("sample").onchange = () => {
    if (native && ["original", "additional"].includes($("sample").value))
      $("feedback").value = "every";
    draw();
  };
  $("feedback").onchange = draw;
  document.querySelectorAll("[data-max]").forEach(
    (btn) =>
      (btn.onclick = () => {
        $("count").value = btn.dataset.max;
        draw();
      }),
  );
  $("reset").onclick = () => {
    $("sample").value = "additional";
    $("feedback").value = "every";
    $("count").value = 600;
    draw();
  };
  draw();
}
