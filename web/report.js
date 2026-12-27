(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const data = JSON.parse($("data").textContent);
  const text = (id, x) => ($(id).textContent = x);
  const children = (id, els) => $(id).replaceChildren(...els);
  const elem = (tag, value, cls = "") => {
    const el = document.createElement(tag);
    el.className = cls;
    if (value !== undefined) el.textContent = value;
    return el;
  };
  const buttons = (name, cb) => {
    const group = document.querySelectorAll("[data-" + name + "]");
    group.forEach((b) => b.addEventListener("click", () => cb(b.dataset[name])));
    return (key) =>
      group.forEach((b) =>
        b.setAttribute("aria-pressed", String(b.dataset[name] === String(key))),
      );
  };
  const pct = (n, k = 2) => (100 * n + 1e-10).toFixed(k) + "%";
  const signed = (x, k = 2) =>
    (x > 0 ? "+" : x < 0 ? "−" : "") + (Math.abs(x) + 1e-10).toFixed(k);
  const points = (fraction, k = 2) => signed(100 * fraction, k) + " pp";
  function chart(id, series) {
    children(
      id,
      series.map(([label, x, type]) => {
        const wrap = elem("div"),
          cap = elem("div", undefined, "bar-label"),
          bar = elem("div", undefined, "bar");
        cap.append(
          elem("span", label, type === "focus" ? "focus-title" : ""),
          elem("strong", pct(x)),
        );
        const fill = elem("b", undefined, type || "");
        fill.style.width = pct(x);
        bar.append(fill);
        wrap.append(cap, bar);
        return wrap;
      }),
    );
  }
  const s = data.stream;
  $("repeat-score").append(signed((s.bank - s.trained_single) * 100), elem("small", " points"));
  chart("repeat-chart", [
    ["One model, learned update", s.trained_single],
    ["One model, can reset", s.resettable_single],
    ["Six slots, learned rule", s.bank, "focus"],
    ["Six slots, hand-written rule", s.hand_bank, "signal"],
  ]);

  const ep = data.episode;
  const jump = buttons("jump", (n) => {
    $("visit").value = n;
    draw();
  });
  ["visit", "capacity", "threshold"].forEach((id) => $(id).addEventListener("input", draw));
  $("next").onclick = () => {
    $("visit").stepUp();
    draw();
  };
  $("prev").onclick = () => {
    $("visit").stepDown();
    draw();
  };
  $("reset").onclick = () => {
    $("visit").value = 8;
    $("capacity").value = 6;
    $("threshold").value = 8;
    draw();
  };
  function draw() {
    const trial = +$("visit").value,
      cap = +$("capacity").value,
      cutoff = +$("threshold").value;
    const q = WeightReplay.run(ep, cutoff, cap)[trial - 1],
      n = trial * 64;
    const max = Math.max(
      0.01,
      ...q.snapshot.flatMap((slot) => (slot ? slot.w.map(Math.abs) : [])),
    );
    jump(trial);
    text("pos", trial + " / 40");
    $("prev").disabled = trial <= 1;
    $("next").disabled = trial >= 40;
    text(
      "phase",
      trial <= 4
        ? "First encounters"
        : trial <= 20
          ? "Recurring tasks"
          : trial <= 32
            ? "Changed rules"
            : "Original rules return",
    );
    const idx = q.slot + 1;
    text("what", (q.evicted ? "Replace" : q.fresh ? "Create" : "Update") + " copy " + idx);
    let why = "The bank is empty. Start from five zeros and update them using the 12 examples.";
    if (q.best) {
      why = "Copy " + (q.best.i + 1) + " got " + q.best.hits + " of 12 examples right. ";
      if (q.fresh)
        why +=
          "That falls below your threshold of " +
          cutoff +
          ". " +
          (q.evicted ? "Replace the least recently used copy." : "Start a fresh copy.");
      else
        why += "That clears your threshold of " + cutoff + ". Keep its weights and adjust them.";
    }
    text("why", why);
    const room = "ABCDEF"[ep.cases[q.i].id] || ep.cases[q.i].id + 1;
    text(
      "match",
      "After the choice, we reveal rule " +
        room +
        ". " +
        (q.fresh
          ? "This copy starts with no memory."
          : q.same
            ? "It was also the last rule this copy saw."
            : "The copy last saw a different rule. Similar examples can mislead it."),
    );
    text(
      "this-score",
      "This visit • " + q.right + "/64 right with the bank, " + q.alone + "/64 with one model.",
    );
    children(
      "slots",
      q.snapshot.map((item, i) => {
        const card = elem(
          "div",
          undefined,
          "slot" + (i === q.slot ? " chosen" : "") + (item ? "" : " empty"),
        );
        card.append(elem("b", "Copy " + (i + 1) + (i === q.slot ? " · called" : "")));
        if (!item) {
          card.append(elem("em", "Available"));
          return card;
        }
        const bars = elem("div", undefined, "pulse");
        bars.setAttribute("aria-hidden", "true");
        item.w.forEach((x) => {
          const bar = elem("i", undefined, x >= 0 ? "pos" : "neg"),
            h = (49 * Math.abs(x)) / max;
          bar.style.height = h + "%";
          bar.style.top = (x >= 0 ? 50 - h : 50) + "%";
          bars.append(bar);
        });
        card.append(
          bars,
          elem(
            "small",
            item.used + " edit" + (item.used === 1 ? "" : "s") + " · visit " + (item.last + 1),
          ),
        );
        return card;
      }),
    );
    text("bank", pct(q.correct / n, 1));
    text(
      "bank-desc",
      q.correct.toLocaleString("en-US") + " of " + n.toLocaleString("en-US") + " correct",
    );
    text("single", pct(q.other / n, 1));
    text(
      "one-desc",
      q.other.toLocaleString("en-US") + " of " + n.toLocaleString("en-US") + " correct",
    );
    text("matched", q.reused ? q.matched + " / " + q.reused : "None yet");
    text("evicted", q.evictions + " replacement" + (q.evictions === 1 ? "" : "s") + " so far");
    children(
      "weights",
      q.w.map((x, j) => {
        const cell = elem("div", "Weight " + (j + 1));
        cell.append(elem("span", signed(q.old[j], 3) + " → " + signed(x, 3)));
        return cell;
      }),
    );
  }
  draw();

  if (data.direct) {
    const { summary: d, context, pairs: tasks, rounds } = data.direct;
    $("direct").hidden = false;
    const a = d.accuracy;
    text("direct-title", points(a.writer - a.base) + " against the original model");
    text(
      "direct-findings",
      "The final edit changed " +
        d.decisions_changed +
        " answers. It fixed " +
        d.repaired +
        " and spoiled " +
        d.spoiled +
        ". Against random edits it scored " +
        points(a.writer - a.random) +
        ". " +
        (d.criterion
          ? "It passed both predefined comparisons."
          : "It missed the predefined threshold for a reliable advantage."),
    );
    text(
      "direct-control",
      "Would the same prompt have worked with the original weights? Restoring the original model for the second proposal changed " +
        d.changed_proposal_digits +
        " of 2,432 proposed digits, " +
        d.changed_final_edits +
        " final edits and " +
        d.different_predictions +
        " test decisions. The prompt and random draws stayed identical.",
    );
    const diagnostic = data.direct.diagnostic;
    text(
      "direct-bias",
      "The original prompt picked A on every test question. Even so, the scores ranked a B example above an A example " +
        pct(diagnostic.test.mean_pair_auc, 1) +
        " of the time across pairs. In " +
        diagnostic.greedy_no_op +
        " of " +
        diagnostic.greedy_total +
        " greedy proposals the model left every coefficient unchanged.",
    );
    chart("binary-bars", [
      ["Original Qwen", a.base],
      ["First proposal, no check", a.greedy],
      ["One round with checks", a.round_one],
      ["Two rounds with checks", a.writer, "focus"],
      ["Original model as editor in round 2", a.frozen_editor],
      ["Random proposals", a.random],
      ["Fixed correction rule", a.correction],
      ["One score offset", a.bias],
      ["Nearest example", a.nearest],
      ["Eight examples in the prompt", context, "signal"],
    ]);
    const label = (t, j) =>
      "Tool " +
      String(j).padStart(2, "0") +
      "   /   " +
      t.label_a.replaceAll("_", " ") +
      "   or   " +
      t.label_b.replaceAll("_", " ");
    children(
      "pair-select",
      tasks.map((t, j) => {
        const opt = elem("option", label(t, j));
        opt.value = String(j);
        return opt;
      }),
    );
    const picker = $("pair-select");
    function inspect() {
      const j = +picker.value,
        t = tasks[j],
        one = rounds[j * 2],
        two = rounds[j * 2 + 1];
      text("before-after", one.before + " → " + one.after + " → " + two.after);
      text("actual-test", t.base + " → " + t.round_one + " → " + t.writer);
      text(
        "edit-trace",
        "Round one produced " +
          one.distinct +
          " distinct proposals. Round two produced " +
          two.distinct +
          ". " +
          (t.changed === "True"
            ? "The final tool retained " + two.nonzero + " nonzero coefficients."
            : "The final tool uses the original weights."),
      );
      text(
        "trial-trace",
        t.fixed +
          " corrected, " +
          t.broke +
          " spoiled. Random search averaged " +
          Number(t.random).toFixed(2) +
          " correct. The fixed rule got " +
          t.correction +
          " right.",
      );
      const desc = "Initial score, first accepted setting and final score, each out of ";
      $("before-after").title = desc + "24";
      $("actual-test").title = desc + "80";
    }
    picker.addEventListener("change", inspect);
    const step = (k) => {
      picker.selectedIndex = (picker.selectedIndex + k + tasks.length) % tasks.length;
      inspect();
    };
    $("tool-prev").onclick = () => step(-1);
    $("tool-next").onclick = () => step(1);
    inspect();
  }
  if (data.routes) {
    const d = data.routes,
      a = d.accuracy;
    $("routed").hidden = false;
    const choose = buttons("route", updateRoutes);
    function updateRoutes(key) {
      choose(key);
      const actual = key === "routed",
        prefix = key + "_";
      text("route-label", actual ? "76 labels · two model passes" : "2 labels · diagnostic");
      text(
        "route-title",
        actual
          ? points(a.routed_writer - a.caller) + " from the extra call"
          : points(a.given_writer - a.given_center) + " from writing weights",
      );
      text(
        "route-body",
        actual
          ? "The classifier selected the correct pair on " +
              d.routed_correctly.toLocaleString("en-US") +
              " of 1,216 requests. The specialist repaired " +
              d.fixed +
              " answers and spoiled " +
              d.broken +
              ". Even a perfect specialist could have fixed only " +
              (d.routed_correctly - Math.round(a.caller * d.cases)) +
              " of the original mistakes."
          : "Give every question to the right specialist. Now a mistake can come only from choosing the wrong label in that pair. This measures what the weight change adds after correcting the initial preference for A.",
      );
      text(
        "route-note",
        actual
          ? "To earn the extra call, the writer had to beat the caller and the unedited calibrated model by at least two points each, with consistent wins across pairs. It " +
              (d.deployment ? "passed." : "missed that test.")
          : "With the right pair supplied, the centered writer beat calibration alone by 9.46 points. It tied random edits to two decimal places and missed the second requirement.",
      );
      chart("routed-bars", [
        ...(actual
          ? [
              ["Caller alone", a.caller],
              ["Nearest single reference", a.memory],
            ]
          : []),
        ["Original model", a[prefix + "raw"]],
        ["Original writer", a[prefix + "old"]],
        ["Correct threshold only", a[prefix + "center"]],
        ["Blind writer", a[prefix + "blind"]],
        ["Centered writer", a[prefix + "writer"], "focus"],
        ["Random proposals", a[prefix + "random"]],
        ["Fixed correction", a[prefix + "correction"]],
        ["Nearest key in selected pair", a[prefix + "nearest"]],
      ]);
    }
    updateRoutes("routed");
  }
  if (!data.direct) {
    for (const a of document.querySelectorAll('a[href="#direct"]')) {
      a.href = "#language";
      if (a.closest("nav")) a.textContent = "Language";
    }
  }
  let intentIndex;
  function showLabels(stop) {
    const cases = data.per_label[stop].flat();
    const change = (r) => r.fixes - r.losses;
    const better = cases.filter((r) => change(r) > 0).length,
      worse = cases.filter((r) => change(r) < 0).length;
    text(
      "distribution",
      better +
        " labels improved (+), " +
        (cases.length - better - worse) +
        " tied (=) and " +
        worse +
        " got worse (−) with confirmation. Each group covers one menu of 16 active labels.",
    );
    const items = cases.map((r, i) => {
      const diff = change(r);
      const cell = elem(
        "button",
        diff === 0 ? "=" : diff > 0 ? "+" : "−",
        diff === 0 ? "even" : diff > 0 ? "up" : "down",
      );
      const name = "Menu " + (Math.floor(i / 16) + 1) + " · " + r.name;
      cell.setAttribute("aria-label", name + " " + points(diff / r.total));
      cell.title = name;
      cell.onclick = () => choose(i);
      cell.onkeydown = (e) => {
        const stride = matchMedia("(max-width:520px)").matches ? 8 : 16;
        const steps = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: stride, ArrowUp: -stride };
        if (e.key in steps) {
          e.preventDefault();
          const k = (i + steps[e.key] + cases.length) % cases.length;
          choose(k);
          items[k].focus({ preventScroll: true });
        }
      };
      return cell;
    });
    function choose(i) {
      intentIndex = i;
      const r = cases[i];
      text("intent-name", "Menu " + (Math.floor(i / 16) + 1) + " · " + r.name);
      text(
        "intent-details",
        r.fixes +
          " corrected and " +
          r.losses +
          " spoiled over 30 questions, each evaluated five times.",
      );
      text(
        "intent-score",
        pct(r.base / r.total, 1) + " → " + pct((r.base + change(r)) / r.total, 1),
      );
      items.forEach((e, j) => {
        e.setAttribute("aria-pressed", String(i === j));
        e.tabIndex = i === j ? 0 : -1;
      });
    }
    children(
      "heat",
      Array.from({ length: 5 }, (_, j) => {
        const block = elem("div");
        block.setAttribute("role", "group");
        block.setAttribute("aria-label", "Menu " + (j + 1));
        block.append(...items.slice(j * 16, j * 16 + 16));
        return block;
      }),
    );
    choose(
      intentIndex ??
        cases.reduce((best, x, i) => (change(x) < change(cases[best]) ? i : best), 0),
    );
  }
  const stages = {
    heads: {
      sample: "New split · 320 active requests",
      title: "A small output layer did better.",
      body: "After each batch, keep a running sum of the features behind correct guesses. Updating 16 class centers took 57,408 bytes of additional state. Splitting them into four callable heads gave the same answers as one classifier.",
      foot: "Control accuracy fell from 77.50% to 73.75%. That exceeded the allowed loss of two points and motivated a rule that protects some answers.",
      bars: [
        ["frozen", "Frozen class centers"],
        ["trust", "Trust every guess"],
        ["shuffled", "Shuffled feedback"],
        ["confirmed", "One bit per guess", "focus"],
        ["labels", "True labels supplied"],
      ],
    },
    online: {
      sample: "New topics · 480 active requests",
      title: "Believing every guess backfired.",
      body: "A wrong answer could become training material for the next wrong answer. Accepting only confirmed guesses helped, but updating class centers worked better than changing Qwen’s final feed-forward layer.",
      foot: "On this split, holding the specialist’s confirmed examples fixed, the underlying classifier scored 56.29%. Applying the final layer edits fixed 84 decisions and spoiled 312 over five draws.",
      bars: [
        ["frozen", "Frozen class centers"],
        ["self", "Edits trusting every guess", "signal"],
        ["hive", "Edits with confirmation", "focus"],
        ["same_centroid", "Centers, same evidence"],
        ["centroid", "Centers, own feedback"],
      ],
    },
    calibrated: {
      sample: "Fresh split · 320 active requests",
      title: "The specialist helped the caller.",
      body: "Use the model’s own generated examples and the class names to pick a topic. Restricting edits to that topic improves on its first guess. A shared update across topics still wins.",
      foot: "The caller got the topic right on 71.25% of requests. Restricting the shared model to that same topic brings the two within half a point.",
      bars: [
        ["caller", "Caller alone"],
        ["hive", "Four specialists", "focus"],
        ["shared_route", "Shared, same route"],
        ["shared16", "Shared, all topics"],
        ["oracle", "Specialists given true topic"],
      ],
    },
    intent: {
      sample: "First menu · 480 active requests",
      title: "The initial answer was biased.",
      body: "Qwen chose restaurant reservation on 354 of 480 requests. Writing weights from its own guesses improved accuracy by just 1.42 points. Asking the original model three ways and voting did better.",
      foot: "This is a deliberately small language model choosing letters from a 20-label menu. Both the unedited model and the specialists got all 120 control questions wrong.",
      bars: [
        ["base", "Unedited Qwen"],
        ["hive", "Self-labeled edits", "focus"],
        ["shared16", "One shared edit"],
        ["vote", "Three-way vote"],
      ],
    },
  };
  let stage = data.coverage ? "coverage" : "heads",
    stop = 384;
  const stageSel = buttons("stage", (name) => {
    stage = name;
    drawStage();
  });
  const stopSel = buttons("stop", (n) => {
    stop = +n;
    drawStage();
  });
  if (!data.coverage) document.querySelector('[data-stage="coverage"]').hidden = true;
  function drawStage() {
    stageSel(stage);
    stopSel(stop);
    const broad = stage === "coverage";
    $("menu-detail").hidden = !broad;
    if (!broad) {
      const t = stages[stage];
      text("stage-title", t.title);
      text("sample", t.sample);
      text("stage-body", t.body);
      text("stage-foot", t.foot);
      chart(
        "results",
        t.bars.map(([m, title, cls]) => [title, data.language[stage][m][0], cls]),
      );
      return;
    }
    showLabels(stop);
    const d = data.coverage[stop],
      a = d.accuracy,
      b = d.by_menu,
      f = d.differences.frozen,
      score = d.differences.trust,
      ctrl = d.control_accuracy;
    text("sample", "5 disjoint menus · 2,400 active requests");
    text("stage-title", "What do confirmed guesses buy?");
    text(
      "stage-body",
      "After " +
        stop +
        " training requests, the updated heads scored " +
        pct(a.confirmed) +
        ". That is " +
        points(f.mean) +
        " against frozen class centers and " +
        points(score.mean) +
        " against trusting its own guesses. The first lookup rule could lose access to labels. A separate test below keeps them available.",
    );
    text(
      "stage-foot",
      (stop === 384
        ? (d.criterion ? "Passed" : "Missed") + " the preset test. "
        : "Early checkpoint. ") +
        "At 384 requests the heads must beat each of four alternatives by two points overall and win at least four menus per comparison. Control accuracy can fall by at most two points.",
    );
    chart("results", [
      ["Frozen class centers", a.frozen],
      ["Trust every guess", a.trust],
      ["Shuffled feedback", a.shuffled],
      ["Nearest confirmed case", a.nearest],
      ["Confirmed class centers", a.confirmed, "focus"],
      ["True labels supplied", a.labels],
    ]);
    text(
      "menu-note",
      "Accuracy with confirmation and change against the frozen model. The estimate uses 480 active test questions per menu. These menus are all from one dataset.",
    );
    children(
      "menu-grid",
      b.confirmed.map((value, i) => {
        const node = elem("div"),
          delta = value - b.frozen[i];
        node.append(
          elem("b", "Menu " + (i + 1)),
          elem("strong", pct(value, 1)),
          elem("span", points(delta), delta >= 0 ? "gain" : "loss"),
        );
        return node;
      }),
    );
    text(
      "guard",
      "If the original model picks a protected label, the answer stays fixed. Control accuracy is " +
        pct(ctrl.confirmed) +
        " with the rule and " +
        pct(ctrl.unguarded) +
        " without it. " +
        (stop === 384
          ? "Removing just the final guard would rescue " +
            data.blocked +
            " active predictions out of 12,000 repeated decisions. "
          : "") +
        "The controls are known labels. New kinds of requests could behave differently.",
    );
  }
  drawStage();
  let kind = "fixed",
    i = 0;
  const change = buttons("outcome", (mode) => {
    kind = mode;
    i = 0;
    showCase();
  });
  for (const [m, label] of [
    ["fixed", "Fixed"],
    ["broke", "Broke"],
  ])
    document.querySelector('[data-outcome="' + m + '"]').textContent =
      label + " " + data.pairs[m].length;
  $("case-next").onclick = () => {
    i++;
    showCase();
  };
  $("case-prev").onclick = () => {
    i--;
    showCase();
  };
  function showCase() {
    const list = data.pairs[kind];
    i = (i + list.length) % list.length;
    change(kind);
    const [seed, row, target, caller, specialist, shared] = list[i];
    text(
      "case-label",
      i + 1 + " of " + list.length + "   /   Seed " + seed + "   /   Request " + row,
    );
    children(
      "case",
      [
        ["Actual intent", target],
        ["First answer", caller],
        ["Specialist", specialist],
        ["Shared update", shared],
      ].map(([title, n], j) => {
        const pair = elem("div");
        pair.append(
          elem("dt", title),
          elem(
            "dd",
            data.pairs.labels[n].replaceAll("_", " ") + (j ? (n === target ? " ✓" : " ×") : ""),
            !j ? "" : n === target ? "gain" : "loss",
          ),
        );
        return pair;
      }),
    );
  }
  showCase();
  if (data.replication) {
    $("replication").hidden = false;
    const d = data.replication;
    const select = buttons("pool", pool);
    function pool(key) {
      select(key);
      const neutral = key === "neutral",
        both = key === "matched";
      const pre = both ? "logged_" : "";
      const s = neutral ? data.collector.scores : d.scores;
      const compare = [s[pre + "open"].macro, s[pre + "blend"].macro, s[pre + "top3"].macro];
      const names = ["Open nearest", "Blended nearest", "Blended top three"];
      const best = Math.max(...compare);
      text("pool-label", d.active_classes + " represented active labels · American English");
      text("pool-title", points(s.confirmed.macro - best) + " against the best lookup");
      text(
        "pool-body",
        neutral
          ? "The frozen model decides which examples to keep. Every method learns from the same record, so none can collect a more favorable set."
          : both
            ? "Each retrieval rule can search every example the updating classifier kept. A difference here depends on what the method does with the same evidence."
            : "All four methods make their own guesses and keep the ones that were right. Early decisions change which evidence they have later.",
      );
      text(
        "pool-note",
        "Each class gets equal weight, even the one with just one test example. " +
          d.unique_active.toLocaleString("en-US") +
          " active requests and " +
          d.unique_control.toLocaleString("en-US") +
          " controls appear across three groups. One active label has no test examples.",
      );
      chart("pool-bars", [
        ["Frozen classifier", s.frozen.macro],
        ...(!neutral && !both ? [["Trust own guesses", s.trust.macro]] : []),
        ...names.map((name, i) => [name, compare[i]]),
        ["Updated class vectors", s.confirmed.macro, "focus"],
      ]);
    }
    pool("own");
  }
  if (data.oncall) {
    $("foresight").hidden = false;
    const d = data.oncall,
      m = d.methods;
    const choose = buttons("invoke", display);
    function display(key) {
      choose(key);
      const check = key === "checked",
        suffix = check ? "_checked" : "";
      const a = m["writer" + suffix];
      text("call-label", a.calls + " extra passes · " + d.tools + " tools created");
      text("call-title", points(a.accuracy - m.caller.accuracy) + " against the first answer");
      const rule = check
        ? "Call only if the nearest example favors the runner-up."
        : "Call whenever those same two labels return, regardless of the nearest example.";
      text(
        "call-body",
        rule +
          " Across " +
          d.eligible +
          " return visits, this policy fixed " +
          a.fixed +
          " mistakes and spoiled " +
          a.broken +
          " correct answers.",
      );
      text(
        "call-note",
        check
          ? "The simple switch uses the runner-up whenever that example favors it. To justify its cost, the edited tool had to beat the first answer by one point and outperform all three alternatives. It " +
              (d.passed ? "passed." : "missed that test.")
          : "This comparison removes the second vote. A tool still needs three earlier visits before its first use. The simple switch stays the same for reference.",
      );
      chart("call-bars", [
        ["First answer", m.caller.accuracy],
        ["Nearest example alone", m.memory.accuracy],
        ["Simple switch", m.switch.accuracy],
        ["Correct threshold only", m["center" + suffix].accuracy],
        ["Random edits", m["random" + suffix].accuracy],
        ["Qwen writes the edits", a.accuracy, "focus"],
      ]);
    }
    display("checked");
    const tools = $("new-tool");
    const name = (i) => d.labels[i].replaceAll("_", " ");
    for (const [i, tool] of d.details.entries()) {
      const opt = elem(
        "option",
        String(i + 1).padStart(2, "0") + " · " + name(tool.first) + " / " + name(tool.second),
      );
      opt.value = i;
      tools.append(opt);
    }
    function showTool() {
      const t = d.details[Number(tools.value)];
      if (!t) return;
      text(
        "tool-story",
        `Created after request ` +
          t.born +
          ". The edit changed " +
          t.edits +
          " of eight coefficients. The pair returned " +
          t.uses +
          " times. The system called the specialist " +
          t.calls +
          (t.calls === 1 ? " time. " : " times. ") +
          "It fixed " +
          t.fixed +
          (t.fixed === 1 ? " mistake" : " mistakes") +
          " and spoiled " +
          t.broken +
          (t.broken === 1 ? " correct answer." : " correct answers."),
      );
    }
    tools.addEventListener("change", showTool);
    showTool();
  } else {
    document.querySelector('a[href="#foresight"]').hidden = true;
  }
  function showProgress(corpus, d) {
    const name = corpus === "clinc" ? "CLINC150" : "MASSIVE";
    const { blocks, per_block: total } = d;
    const sum = (k) => blocks.reduce((acc, r) => acc + r[k], 0);
    const number = (v) => v.toLocaleString("en-US");
    const gain = sum("confirmed") - sum("frozen");
    text(
      "gain-total",
      "Over " +
        number(total * 12) +
        " " +
        name +
        " decisions, the classifier with confirmation got " +
        number(Math.abs(gain)) +
        " " +
        (gain >= 0 ? "more" : "fewer") +
        " right than the frozen one.",
    );
    const g = $("trajectory"),
      slider = $("batch");
    const layers = [
      ["frozen", "#495963", "3 4", "Frozen"],
      ["trust", "#a54325", "8 4", "Trust guesses"],
      ["confirmed", "#046b57", "", "Confirmed"],
    ];
    const rates = blocks.flatMap((r) => Object.values(r).map((v) => (100 * v) / total));
    const bottom = Math.max(0, Math.floor((Math.min(...rates) - 2) / 10) * 10);
    const top = Math.min(100, Math.ceil((Math.max(...rates) + 2) / 10) * 10);
    const x = (i) => 49 + i * 34.3,
      y = (v) => 13 + (143 * (top - v)) / (top - bottom);
    function add(tag, a, label = "") {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [k, v] of Object.entries(a)) node.setAttribute(k, v);
      if (label) node.textContent = label;
      g.append(node);
      return node;
    }
    function draw() {
      g.replaceChildren();
      const i = Number(slider.value) - 1;
      for (let tick = bottom; tick <= top; tick += 10) {
        add("line", { x1: 44, x2: 432, y1: y(tick), y2: y(tick), stroke: "#bfcebf" });
        add(
          "text",
          { x: 37, y: y(tick) + 5, "text-anchor": "end", fill: "#425854", "font-size": 14 },
          tick + "%",
        );
      }
      add("line", { x1: x(i), x2: x(i), y1: 6, y2: 165, stroke: "#133a36", "stroke-width": 1 });
      const lines = [];
      for (const [k, color, dash, caption] of layers) {
        const value = (n) => (blocks[n][k] * 100) / total;
        add("polyline", {
          points: blocks.map((_, n) => [x(n), y(value(n))].join(",")).join(" "),
          stroke: color,
          "stroke-width": k === "confirmed" ? 3 : 2.1,
          fill: "none",
          "stroke-dasharray": dash,
        });
        add("circle", {
          cx: x(i),
          cy: y(value(i)),
          r: 4,
          fill: color,
          stroke: "#fff",
          "stroke-width": 1.5,
        });
        const item = elem("span", caption + " " + pct(blocks[i][k] / total));
        item.style.color = color;
        item.style.borderTop =
          "2px " + (dash ? (k === "trust" ? "dashed" : "dotted") : "solid") + " " + color;
        lines.push(item);
      }
      text("batch-id", i + 1 + " of 12 · requests " + (32 * i + 1) + " to " + (32 * i + 32));
      children("trend-values", lines);
    }
    slider.oninput = draw;
    draw();
  }
  if (data.decision) {
    $("decision").hidden = false;
    const { fields, info, trails, pairs } = data.decision;
    const { methods, cases, covered, raw_agreement, cal_agreement } = info;
    const name = (k) => data.oncall.labels[k].replaceAll("_", " ");
    const bank = new Set(pairs.flat());
    const originalKey = (slot) => String.fromCharCode(65 + slot);
    const rotatedKey = (slot) => originalKey((slot + 17 - 8) % 17);
    const sameLetter = (picks) => originalKey(picks[2]) === rotatedKey(picks[3]);
    const grouped = trails.reduce((n, t) => n + Number(sameLetter(t[3])), 0);
    const explain = {
      raw0: "Take Qwen’s first choice in the original menu. The option to keep the general answer is last.",
      raw1: "Take Qwen’s first choice when the entire list has moved. Keeping the general answer is now option I.",
      cal0: "Adjust scores for the original menu, then choose the highest score.",
      cal1: "Adjust scores for the rotated menu, then choose the highest score.",
      average: "Add the two adjusted scores for each option, then take the highest total.",
      agree:
        "Our planned test. Call a tool only when both adjusted choices pick the same specialist. On a disagreement, keep the first answer.",
      checked:
        "Start with agreement. The selected pair must also match the caller’s two favorites, and the closest example must favor the runner-up.",
      unedited:
        "Use exactly the same calls as the agreement rule. Apply the same threshold, leaving the model weights as they were.",
    };
    let index = 0,
      cursor = 0,
      selection = [];
    const choose = buttons("policy", display);
    const show = (k) =>
      k === 16
        ? "Keep general answer"
        : "Tool " + (k + 1) + " · " + pairs[k].map(name).join(" / ");
    function display(policy) {
      choose(policy);
      index = fields.indexOf(policy);
      const d = methods[policy];
      text(
        "select-caption",
        d.calls + " specialist calls · " + d.fixed + " fixed · " + d.broken + " spoiled",
      );
      text(
        "select-effect",
        points((d.correct - methods.caller.correct) / cases) + " against the general answer",
      );
      text("select-summary", explain[policy]);
      text(
        "select-explain",
        "In " +
          d.contains +
          " of " +
          d.calls +
          " calls, the chosen tool could give the right answer. In " +
          d.outside +
          " calls none of the 16 tools could. Across all requests, " +
          covered +
          " had an answer in the bank.",
      );
      chart("select-bars", [
        ["General answer", methods.caller.correct / cases],
        ["Selected policy", d.correct / cases, "focus"],
        [
          "Best possible with these calls",
          trails.filter(([, y, first, p]) =>
            p[index] === 16 ? y === first : pairs[p[index]].includes(y),
          ).length / cases,
          "signal",
        ],
      ]);
      text(
        "select-order",
        "The two orders gave the same choice on " +
          raw_agreement +
          " of " +
          cases +
          " requests before adjustment and " +
          cal_agreement +
          " afterward. After adjustment the model picked the same letter for two different options " +
          grouped +
          " times. The ceiling assumes a perfect choice within each called pair.",
      );
      filter();
    }
    function filter() {
      const kind = $("scenario").value;
      selection = trails.filter(([id, y, first, picks, output]) => {
        if (kind === "fix") return first !== y && output[index] === y;
        if (kind === "loss") return first === y && output[index] !== y;
        if (kind === "missing") return !bank.has(y);
        if (kind === "moved") return picks[2] !== picks[3];
        if (kind === "letter") return sameLetter(picks);
        if (kind === "asked") return picks[index] !== 16;
        return true;
      });
      cursor = 0;
      inspect();
    }
    function inspect() {
      $("earlier").disabled = selection.length < 2;
      $("later").disabled = selection.length < 2;
      if (!selection.length) {
        text("decision-flow", "No requests match this filter for the selected policy.");
        return;
      }
      const [id, y, first, picks, output] = selection[cursor];
      const answer = output[index],
        slot = picks[index];
      const verdict =
        first === answer
          ? answer === y
            ? "Kept a correct answer"
            : "Same error"
          : answer === y
            ? "Mistake fixed"
            : first === y
              ? "Good answer spoiled"
              : "Different error";
      const head = elem(
        "p",
        cursor + 1 + " of " + selection.length + " · Source row " + id + " · " + verdict,
        "kicker",
      );
      const panel = elem("div", undefined, "decision-parts");
      for (const [title, val] of [
        ["General answer", name(first)],
        ["Choice", show(slot)],
        ["Final answer", name(answer)],
        ["Correct label", name(y)],
      ]) {
        const part = elem("div");
        part.append(elem("span", title, "label"), elem("strong", val));
        panel.append(part);
      }
      const note = elem(
        "p",
        "Adjusted original · " +
          originalKey(picks[2]) +
          " · " +
          show(picks[2]) +
          ". Adjusted rotation · " +
          rotatedKey(picks[3]) +
          " · " +
          show(picks[3]) +
          ".",
        "small",
      );
      children("decision-flow", [head, panel, note]);
    }
    $("case1205").onclick = () => {
      $("scenario").value = "all";
      display("agree");
      cursor = Math.max(
        0,
        selection.findIndex((row) => row[0] === 1205),
      );
      inspect();
    };
    $("scenario").addEventListener("change", filter);
    $("earlier").onclick = () => {
      if (selection.length) cursor = (cursor + selection.length - 1) % selection.length;
      inspect();
    };
    $("later").onclick = () => {
      if (selection.length) cursor = (cursor + 1) % selection.length;
      inspect();
    };
    display("agree");
  }

  if (data.rejection) {
    $("rejection").hidden = false;
    const { test, train, selected, passed } = data.rejection;
    const actions = {
      reject:
        "Reduce the score for the label we guessed on requests like the ones we got wrong. A confirmation changes nothing.",
      confirm:
        "Raise a label’s score near the requests it got right. A rejection changes nothing.",
      signed: "Move toward the requests the model got right and away from the ones it got wrong.",
      trust: "Reinforce every guess. This version never hears whether the answer was right.",
      recent:
        "Keep only the most recent mistake for each label, giving it the same total weight as that label’s full error history.",
      scalar:
        "Give a label the same penalty on every message. Only the number of times it was rejected matters.",
      ridge:
        "Fit all 76 outputs together with regularized least squares on the original labeled examples. It receives no new feedback.",
    };
    const controls = { mean: "reject", recent: "recent", scalar: "scalar" };
    const select = buttons("correction", display);
    function display(key) {
      select(key);
      const control = key.startsWith("tuned_") ? key.slice(6) : "";
      const model = test[key];
      const n = 2048;
      const strength = ["0", "1/64", "1/32", "1/16", "1/8", "1/4", "1/2", "1"];
      text(
        "correction-caption",
        model.correct + " correct · " + model.fixed + " fixed · " + model.broken + " spoiled",
      );
      text(
        "correction-gain",
        points((model.correct - test.frozen.correct) / n) + " against the original",
      );
      text("correction-method", actions[controls[control] || key]);
      let note =
        "The first policy had to gain 21 answers and beat keeping successes, the latest mistake and the flat penalty. It " +
        (passed ? "met" : "missed") +
        " that threshold.";
      if (control)
        note =
          "The selected strength was " +
          strength[selected[control]] +
          ". A value of zero keeps the original classifier.";
      else if (key in train && key !== "reject")
        note =
          "During practice, this rule got " +
          train[key] +
          " of " +
          n +
          " right. It made its own guesses before receiving any feedback.";
      else if (key === "ridge")
        note =
          "A stronger initial fit is a reason to question whether online learning is needed.";
      else if (key !== "reject")
        note =
          "These predictions use recorded mistakes. The comparison holds the available feedback fixed.";
      text("correction-note", note);
      chart(
        "correction-bars",
        [
          ["Original classifier", test.frozen.correct / n],
          ["Selected method", model.correct / n, "focus"],
          ["Learn from errors", test.reject.correct / n, "signal"],
        ].slice(0, key === "reject" ? 2 : 3),
      );
      text(
        "correction-result",
        "If each represented label gets the same weight, the selected method scores " +
          (100 * model.macro).toFixed(2) +
          "% and the original scores " +
          (100 * test.frozen.macro).toFixed(2) +
          "%.",
      );
    }
    display("reject");
  }

  if (data.reserve && data.ridge) {
    $("reserve").hidden = false;
    const pick = buttons("setcheck", display);
    function display(key) {
      pick(key);
      const fresh = key === "reserve",
        study = fresh ? data.reserve : data.ridge;
      const cases = fresh ? study.cases : 2048;
      const m = study.test;
      const start = fresh ? m.frozen : m.s0;
      const after = fresh ? m.quarter : m.s5;
      const full = fresh ? m.full : m.s7;
      const gain = after.correct - start.correct;
      const series = [
        ["Ridge, no feedback", start.correct / cases],
        ["Quarter strength", after.correct / cases, "focus"],
        ["Full strength", full.correct / cases, "signal"],
      ];
      if (fresh) series.push(["Flat penalty", m.scalar.correct / cases]);
      text("ridge-stage", fresh ? "New sample · fixed settings" : "Earlier sample · exploratory");
      text("ridge-change", points(gain / cases) + " at quarter strength");
      text(
        "ridge-message",
        "The adjusted model got " +
          after.correct.toLocaleString("en-US") +
          " right. It fixed " +
          after.fixed +
          " errors and spoiled " +
          after.broken +
          " good answers. The full update fixed " +
          full.fixed +
          " and spoiled " +
          full.broken +
          ".",
      );
      text(
        "ridge-detail",
        fresh
          ? "The test required 24 net fixes and a win over full strength and the flat penalty. The smaller update " +
              (study.passed ? "met" : "missed") +
              " that target."
          : "The exploratory result fell one answer short of a one-point gain. We did not use this sample to retune the multiplier.",
      );
      text(
        "ridge-cost",
        fresh
          ? "The flat penalty learned which labels were often wrong. Only the vector adjustment also knows what those requests were like."
          : "Eight strengths competed on a separate set of 1,216 messages. Quarter strength scored 891. No change scored 879.",
      );
      chart("ridge-bars", series);
    }
    display("reserve");
  }
  if (data.budget) {
    $("equal-bytes").hidden = false;
    const choose = buttons("budget", display);
    function display(key) {
      choose(key);
      const study = data.budget[key],
        m = study.scores,
        label = key === "clinc" ? "CLINC150" : "MASSIVE";
      const wins = m.packed.menus.filter((v, i) => v > m.head.menus[i]).length;
      text(
        "byte-name",
        label + " · " + wins + " of " + m.packed.menus.length + " menus favor four examples",
      );
      text("byte-title", points(m.packed.macro - m.head.macro) + " for four compressed examples");
      text(
        "byte-text",
        "Compared with the weight update, lookup fixed " +
          m.packed.fixed +
          " answers and spoiled " +
          m.packed.lost +
          " over five draws. Giving each request equal weight, lookup scored " +
          pct(m.packed.micro) +
          " and the weight update scored " +
          pct(m.head.micro) +
          ".",
      );
      text(
        "byte-note",
        "Compression changed " +
          study.changed +
          " of " +
          study.records.toLocaleString("en-US") +
          " decisions compared with keeping the same four examples in full precision. These totals include protected labels.",
      );
      chart("byte-bars", [
        ["Latest example", m.latest.macro],
        ["Updated weight vector", m.head.macro],
        ["Four compressed examples", m.packed.macro, "focus"],
        ["Four full examples · larger", m.exact.macro, "signal"],
        ["All examples · larger", m.all.macro, "signal"],
      ]);
    }
    display("clinc");
  }
  if (data.feedback?.clinc) {
    $("feedback").hidden = false;
    if (!data.feedback.massive) document.querySelector('[data-source="massive"]').hidden = true;
    const choose = buttons("source", display);
    let index = 5;
    function display(key) {
      choose(key);
      showProgress(key, data.feedback[key].progress);
      const f = data.feedback[key],
        nodes = [];
      function detail(i) {
        index = i;
        for (const [n, b] of nodes.entries()) b.setAttribute("aria-pressed", String(i === n));
        const r = f.cells[i];
        text(
          "sweep-label",
          pct(r.coverage, r.coverage === 0.125 ? 1 : 0) +
            " feedback · " +
            pct(r.error, 0) +
            " flipped",
        );
        text("sweep-title", points(r.macro - f.trust) + " vs. trusting guesses");
        text(
          "sweep-body",
          "With feedback, accuracy averaged " +
            pct(r.macro) +
            " across active labels. Trusting every guess reached " +
            pct(f.trust) +
            ", and freezing the model gave " +
            pct(f.frozen) +
            ".",
        );
        text(
          "sweep-note",
          "The classifier updated about " +
            Math.round(r.writes) +
            " times per 384 requests. Averaging across training draws, feedback simulations ranged from " +
            pct(r.low) +
            " to " +
            pct(r.high) +
            ". Accuracy by request was " +
            pct(r.micro) +
            ".",
        );
      }
      const body = $("sweep-rows");
      body.replaceChildren();
      let row;
      for (const [i, r] of f.cells.entries()) {
        const rate = pct(r.coverage, r.coverage === 0.125 ? 1 : 0);
        if (i % 4 === 0) {
          row = elem("tr");
          const head = elem("th", rate);
          head.scope = "row";
          row.append(head);
          body.append(row);
        }
        const td = elem("td"),
          b = elem("button", pct(r.macro));
        b.setAttribute(
          "aria-label",
          rate + " replies, " + pct(r.error, 0) + " flipped, " + pct(r.macro) + " accuracy",
        );
        b.addEventListener("click", () => detail(i));
        nodes.push(b);
        td.append(b);
        row.append(td);
      }
      detail(index);
    }
    display("clinc");
  } else {
    document.querySelector('a[href="#feedback"]').hidden = true;
  }
  const history = data.history,
    present = history.present_pct;
  text(
    "history-text",
    "Only one of the nine wearers benefited. Five tied and three did worse when their own earlier recording was included. The best alternative kept all 72 earlier examples. The compact lookup matched the bank’s storage.",
  );
  chart("history-bars", [
    ["One new update", present.fresh / 100],
    ["Earlier visit absent", history.absent_pct.bank / 100],
    ["Earlier visit included", present.bank / 100, "focus"],
    ["Equal-size lookup", present.centers / 100],
    ["Full example lookup", present.examples / 100],
  ]);
  const m = data.micro,
    t = data.transfer,
    r = data.recall,
    h = data.field;
  const error = (x, y) => x.toFixed(4) + " → " + y.toFixed(4);
  children(
    "trials-list",
    [
      [
        "Simulated sensors  /  320 held out",
        "Write a child from nine readings",
        error(m.unedited, m.emitted),
        "A neural writer emits ten new coefficients for a copy of its small model. The 26 numbers needed to run it alone occupy 104 bytes in float32. A simpler linear writer scored " +
          m.linear.toFixed(4) +
          ".",
        "Root mean square error • lower is better",
      ],
      [
        "Simulated transfer  /  640 new devices",
        "Improve the writer itself",
        error(t.reset, t.persistent),
        "One measurement arrives after each device is served. Updating 320 parameters of the parent improves its next children. A one-slope correction still does better at " +
          t.slope.toFixed(4) +
          ".",
        "Error on new devices after 128 updates • lower is better",
      ],
      [
        "Hidden switches  /  120 returns",
        "Bring back an earlier writer",
        error(r.single[1], r.recall[1]),
        "Remembering an old set of weights helps over eight devices. With no warning, error on the first device actually rises from " +
          r.single[0].toFixed(4) +
          " to " +
          r.recall[0].toFixed(4) +
          ".",
        "Mean error on the first eight • lower is better",
      ],
      [
        "Phone sensors  /  9 new people",
        "Adapt to a real wearer",
        h.shared.toFixed(2) + "% → " + h.personal.toFixed(2) + "%",
        "With 12 labeled windows per person, three improved, four tied and two got worse. The participant bootstrap interval for the change spans −0.92 to +2.22 points. The evidence is inconclusive.",
        "Balanced accuracy on UCI HAPT • higher is better",
      ],
    ].map(([label, title, amount, description, note]) => {
      const article = elem("article");
      article.append(
        elem("div", label, "kicker"),
        elem("h3", title),
        elem("div", amount, "reading"),
        elem("p", description),
        elem("small", note),
      );
      return article;
    }),
  );
})();
