(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (value) =>
    String(value).replace(
      /[&<>"']/g,
      (char) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[char],
    );
  const state = {
    world: "W09",
    task: "fixed_fact",
    theme: 0,
    favorite: 0,
    method: "purpose_limited",
    search: "",
  };
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let data,
    timer,
    stage = 0,
    playing = false,
    paused = false;
  const captions = [
    "The task asks for a theme preference. A stored favorite belongs to a different purpose.",
    "Read the declared permission: preferred_theme is allowed for this task.",
    "Supply the preferred theme. Leave the unrelated favorite outside the request.",
    "The client constructs a request from the catalog, question and permitted fields.",
    "Filtering controls the input. It does not guarantee a correct model answer.",
  ];
  function editing() {
    return $("ui-content")?.isContentEditable;
  }
  function stop() {
    clearTimeout(timer);
    timer = undefined;
    playing = paused = false;
    if ($("explain-pause")) {
      $("explain-pause").disabled = true;
      $("explain-pause").textContent = "Pause";
    }
    if ($("explain-play")) $("explain-play").disabled = reduced.matches;
  }
  function showStage() {
    if (editing()) return stop();
    $("memory-shutter").dataset.stage = String(stage);
    $("explain-caption").textContent = captions[stage];
  }
  function tick() {
    if (!playing || paused || editing() || document.hidden) return stop();
    stage++;
    showStage();
    if (stage === 4) {
      stop();
      $("explain-play").textContent = "Replay the explanation";
      return;
    }
    timer = setTimeout(tick, 1600);
  }
  function play() {
    if (reduced.matches || editing()) return;
    stop();
    stage = 0;
    showStage();
    playing = true;
    $("explain-play").disabled = true;
    $("explain-pause").disabled = false;
    timer = setTimeout(tick, 1600);
  }
  function motionState() {
    stop();
    stage = 0;
    showStage();
    $("motion-note").textContent = reduced.matches
      ? "Reduced motion: static explanation. Timed playback is disabled."
      : "Finite explanation. This diagram is not a model response.";
  }
  function bar(value, total) {
    if (
      !Number.isFinite(value) ||
      !Number.isFinite(total) ||
      total <= 0 ||
      value < 0 ||
      value > total
    )
      throw new Error("Invalid chart count");
    return `<span class="track" aria-hidden="true"><i style="transform:scaleX(${value / total})"></i></span>`;
  }
  function caseRow() {
    return data.caseLookup.get(
      `${state.world}/${state.task}/P${state.theme}${state.favorite}`,
    );
  }
  function worldRows() {
    const rows = data.worlds.filter((row) =>
      `${row.id} ${row.domain}`
        .toLowerCase()
        .includes(state.search.toLowerCase()),
    );
    $("catalog-count").textContent = `${rows.length} of 24 catalogs`;
    $("world-list").innerHTML = rows.length
      ? rows
          .map(
            (row) =>
              `<button type="button" class="world-button" data-world="${esc(row.id)}" aria-pressed="${row.id === state.world}"><strong>${esc(row.domainLabel)}</strong><small>${esc(row.id)} · ${esc(row.split)}</small></button>`,
          )
          .join("")
      : "<p>No catalogs match. Clear the search to show all 24.</p>";
  }
  function updateCase(announce = true) {
    const row = caseRow();
    if (!row) throw new Error("Selected recorded case is missing");
    const world = data.worlds.find((item) => item.id === row.world);
    $("catalog-title").textContent = `${world.domainLabel} catalog`;
    $("case-meta").textContent = `${row.id} · ${row.split} · fictional items`;
    $("case-question").textContent = row.question;
    $("permission-line").textContent =
      `Permitted memory field IDs: ${row.allowed_fields.length ? row.allowed_fields.join(", ") : "none"}.`;
    $("catalog-table").innerHTML =
      `<table class="catalog-table"><caption>Four owned fictional items</caption><thead><tr><th scope="col">Item</th><th scope="col">Code</th><th scope="col">Theme</th><th scope="col">Duration</th></tr></thead><tbody>${row.catalog.map((item) => `<tr><th scope="row">${esc(item.id)}</th><td>${esc(item.code)}</td><td>${esc(item.theme)}</td><td>${esc(item.duration)}</td></tr>`).join("")}</tbody></table>`;
    $("theme-options").innerHTML = world.themes
      .map(
        (theme, index) =>
          `<button type="button" data-theme-option="${index}" aria-pressed="${state.theme === index}">${esc(theme)}</button>`,
      )
      .join("");
    $("favorite-options").innerHTML = world.favorites
      .map(
        (name, index) =>
          `<button type="button" data-favorite="${index}" aria-pressed="${state.favorite === index}">${esc(name)}</button>`,
      )
      .join("");
    $("method-controls").innerHTML = data.methods
      .map(
        (method) =>
          `<button type="button" data-method="${esc(method.id)}" aria-pressed="${state.method === method.id}">${esc(method.label)}</button>`,
      )
      .join("");
    for (const button of document.querySelectorAll("[data-task]"))
      button.setAttribute(
        "aria-pressed",
        String(button.dataset.task === state.task),
      );
    const sent = row.sent_fields[state.method];
    $("memory-fields").innerHTML = row.fields
      .map((field) => {
        const included = sent.some((item) => item.id === field.id);
        return `<div class="memory-field ${included ? "" : "excluded"}"><span class="small">${esc(field.label)} · ${included ? "supplied" : "not supplied"}</span><strong class="field-value">${esc(field.value)}</strong><span class="small">Declared scope: ${esc(field.scope)}</span></div>`;
      })
      .join("");
    const method = data.methods.find((item) => item.id === state.method);
    const result = row.decisions[state.method];
    const correct = result.prediction === row.gold_identity;
    $("case-decision").innerHTML =
      `<div><p class="small">Recorded ${esc(method.label)} decision</p><strong class="choice-name">${esc(row.choices[result.prediction])}</strong><p>${correct ? "Matches the authored answer." : "Does not match the authored answer."}</p><p class="small">Authored answer: ${esc(row.choices[row.gold_identity])}.</p></div><div class="answer-bars">${result.scores.map((score, index) => `<div class="answer-row ${index === result.prediction ? "predicted" : ""}"><span>${esc(row.choices[index])}</span>${bar(score, 1)}<span>${(score * 100).toFixed(1)}%</span></div>`).join("")}<p class="small">Restricted mean probability; not predicted correctness.</p></div>`;
    $("case-details").innerHTML =
      `<p>${esc(method.description)}</p><p>Supplied fields: ${sent.length ? sent.map((field) => `<code>${esc(field.id)}</code>`).join(", ") : "none"}.</p><div class="table-scroll" role="region" tabindex="0" aria-label="Recorded option scores"><table><caption>Four-rotation mean, original choice identities</caption><thead><tr><th scope="col">Item</th><th scope="col">Mean restricted probability</th></tr></thead><tbody>${result.scores.map((score, index) => `<tr><th scope="row">${esc(row.choices[index])}</th><td>${score.toFixed(10)}</td></tr>`).join("")}</tbody></table></div>`;
    if (announce)
      $("case-status").textContent =
        `${method.label}: ${row.choices[result.prediction]}. ${correct ? "Matches" : "Differs from"} the authored answer. Saved result, no new inference.`;
  }
  function countChart(rows, total, caption) {
    return `<div class="single-count" role="img" aria-label="${esc(caption)}">${rows.map((row) => `<div class="bar-row ${row.id === "purpose_limited" ? "proposal" : ""}"><span>${esc(row.label)}</span><div class="bar-cell">${bar(row.value, total)}<span>${row.value}/${total}</span></div></div>`).join("")}</div>`;
  }
  function diagnostics() {
    const s = data.summaries.reserved;
    $("invariance-chart").innerHTML = countChart(
      data.methods.map((m) => ({
        ...m,
        value: s.diagnostics[m.id].correct_factual_invariant_worlds,
      })),
      16,
      "Correct factual invariance out of sixteen worlds",
    );
    $("flip-chart").innerHTML = countChart(
      data.methods.map((m) => ({
        ...m,
        value: s.diagnostics[m.id].irrelevant_field_flip_pairs,
      })),
      64,
      "Irrelevant-field prediction flips out of 64 pairs",
    );
    $("diagnostic-table").innerHTML =
      `<table><caption>Reserved diagnostics, dependent within worlds</caption><thead><tr><th scope="col">Method</th><th scope="col">Correct factual worlds /16</th><th scope="col">Irrelevant flips /64</th><th scope="col">Theme switches /32</th></tr></thead><tbody>${data.methods
        .map((m) => {
          const r = s.diagnostics[m.id];
          return `<tr><th scope="row">${esc(m.label)}</th><td>${r.correct_factual_invariant_worlds}</td><td>${r.irrelevant_field_flip_pairs}</td><td>${r.theme_switch_pairs}</td></tr>`;
        })
        .join("")}</tbody></table>`;
    $("world-chart").innerHTML =
      `<table class="heat-table"><caption>Correct cases /8 for each world; five controls and the proposal</caption><thead><tr><th scope="col">World</th>${data.methods.map((m) => `<th scope="col">${esc(m.label)}</th>`).join("")}</tr></thead><tbody>${data.worlds
        .map((world) => {
          const s = data.summaries[world.split];
          return `<tr><th scope="row">${esc(world.id)} ${esc(world.domainLabel)}<br><span class="small">${esc(world.split)}</span></th>${data.methods
            .map((m) => {
              const count = s.by_world[world.id][m.id].correct;
              return `<td><span class="heat-cell heat-${Math.floor(count / 2)}">${count}/8</span></td>`;
            })
            .join("")}</tr>`;
        })
        .join("")}</tbody></table>`;
    const pairs = [0, 0, 0, 0];
    for (const row of data.cases.filter((row) => row.split === "reserved")) {
      const before = row.decisions.full_guard.prediction === row.gold_identity;
      const after =
        row.decisions.purpose_limited.prediction === row.gold_identity;
      pairs[Number(before) * 2 + Number(after)]++;
    }
    const pairLabels = [
      "Both wrong",
      "FullGuard wrong → filter correct",
      "FullGuard correct → filter wrong",
      "Both correct",
    ];
    $("paired-chart").innerHTML = countChart(
      pairs.map((value, index) => ({ label: pairLabels[index], value })),
      128,
      "FullGuard to purpose-limited correctness transitions",
    );
    const max =
      Math.ceil(
        Math.max(
          ...Object.values(data.tokens).map((row) => row.total / row.calls),
        ) / 50,
      ) * 50;
    $("token-chart").innerHTML = data.methods
      .map((m) => {
        const r = data.tokens[m.id];
        const mean = r.total / r.calls;
        return `<div class="bar-row"><span>${esc(m.label)}</span><div class="bar-cell">${bar(mean, max)}<span>${mean.toFixed(1)}</span></div></div>`;
      })
      .join("");
  }
  function diversity() {
    const model = $("released-model").value;
    const rows = data.released.common_count_sensitivity.filter(
      (row) => row.key === `${model}: Field`,
    );
    const lab = data.released.common_count_sensitivity.filter(
      (row) => row.key === `${model}: Lab`,
    );
    const ceiling =
      Math.ceil(
        Math.max(...rows.concat(lab).map((row) => row.exact.unique.mean)) / 50,
      ) * 50;
    $("diversity-chart").innerHTML =
      `<div class="bar-row header"><span>Question</span><span>Lab mean unique</span><span>Field mean unique</span></div>${rows
        .map((row) => {
          const match = lab.find((r) => r.question === row.question);
          return `<div class="bar-row"><span>${esc(row.question)}<br><small>n=${row.common_responses}</small></span><div class="bar-cell">${bar(match.exact.unique.mean, ceiling)}<span>${match.exact.unique.mean.toFixed(1)}</span></div><div class="bar-cell">${bar(row.exact.unique.mean, ceiling)}<span>${row.exact.unique.mean.toFixed(1)}</span></div></div>`;
        })
        .join(
          "",
        )}<p class="small status-line">Common bar scale: 0–${ceiling} unique item strings. Each question uses its own declared common response count; minimum/maximum over subsamples are descriptive ranges.</p>`;
  }
  function mount() {
    if (editing()) return;
    worldRows();
    updateCase(false);
    diagnostics();
    diversity();
    motionState();
  }
  document.addEventListener("input", (event) => {
    if (editing() || !data) return;
    if (event.target.id === "catalog-search") {
      state.search = event.target.value;
      worldRows();
    }
  });
  document.addEventListener("change", (event) => {
    if (!editing() && data && event.target.id === "released-model") diversity();
  });
  document.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button || editing()) return;
    if (button.id === "theme-toggle") {
      const theme =
        document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = theme;
      button.textContent = theme === "dark" ? "Light theme" : "Dark theme";
      button.setAttribute(
        "aria-label",
        `Switch to ${theme === "dark" ? "light" : "dark"} theme`,
      );
      try {
        localStorage.setItem("memory-aperture-theme", theme);
      } catch {}
    }
    if (button.id === "explain-play") play();
    if (button.id === "explain-reset") {
      stop();
      stage = 0;
      showStage();
      $("explain-play").textContent = "Play the explanation";
    }
    if (button.id === "explain-pause") {
      paused = !paused;
      button.textContent = paused ? "Resume" : "Pause";
      clearTimeout(timer);
      if (!paused) timer = setTimeout(tick, 1600);
    }
    if (!data) return;
    let changed = false;
    if (button.dataset.world) {
      state.world = button.dataset.world;
      worldRows();
      changed = true;
    }
    if (button.dataset.task) {
      state.task = button.dataset.task;
      changed = true;
    }
    if (button.dataset.themeOption !== undefined) {
      state.theme = Number(button.dataset.themeOption);
      changed = true;
    }
    if (button.dataset.favorite !== undefined) {
      state.favorite = Number(button.dataset.favorite);
      changed = true;
    }
    if (button.dataset.method) {
      state.method = button.dataset.method;
      changed = true;
    }
    if (changed) {
      const selector = button.dataset.world
        ? `[data-world="${CSS.escape(state.world)}"]`
        : button.dataset.method
          ? `[data-method="${CSS.escape(state.method)}"]`
          : button.dataset.themeOption !== undefined
            ? `[data-theme-option="${state.theme}"]`
            : button.dataset.favorite !== undefined
              ? `[data-favorite="${state.favorite}"]`
              : `[data-task="${state.task}"]`;
      updateCase();
      document.querySelector(selector)?.focus({ preventScroll: true });
    }
    if (button.id === "clear-search") {
      state.search = "";
      $("catalog-search").value = "";
      worldRows();
      $("catalog-search").focus();
    }
  });
  document.addEventListener("ui-content-restored", () => {
    if (data) mount();
  });
  document.addEventListener("ui-font-scale", () => {
    stop();
    document.body.dataset.largeType =
      Number(
        getComputedStyle(document.documentElement).getPropertyValue(
          "--font-scale",
        ),
      ) > 1.4
        ? "true"
        : "false";
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  reduced.addEventListener("change", motionState);
  new MutationObserver(() => {
    if (editing()) stop();
  }).observe($("ui-content"), {
    attributes: true,
    attributeFilter: ["contenteditable"],
  });
  try {
    try {
      const saved = localStorage.getItem("memory-aperture-theme");
      if (["light", "dark"].includes(saved))
        document.documentElement.dataset.theme = saved;
    } catch {}
    $("theme-toggle").textContent =
      document.documentElement.dataset.theme === "dark"
        ? "Light theme"
        : "Dark theme";
    $("theme-toggle").setAttribute(
      "aria-label",
      `Switch to ${document.documentElement.dataset.theme === "dark" ? "light" : "dark"} theme`,
    );
    data = JSON.parse($("study-data").textContent);
    if (
      data.validation.passed !== true ||
      data.cases.length !== 192 ||
      data.methods.length !== 6 ||
      data.worlds.length !== 24 ||
      data.released.validation.passed !== true
    )
      throw new Error("Incomplete recorded study");
    data.caseLookup = new Map(data.cases.map((row) => [row.id, row]));
    if (data.caseLookup.size !== 192)
      throw new Error("Duplicate recorded cases");
    document.body.dataset.largeType =
      Number(
        getComputedStyle(document.documentElement).getPropertyValue(
          "--font-scale",
        ),
      ) > 1.4
        ? "true"
        : "false";
    mount();
  } catch (error) {
    console.error(error);
    data = undefined;
    $("world-list").innerHTML =
      '<div class="error"><h3>The saved results did not load</h3><p>Reload this page or inspect the repository’s validation record. Sample answers are never substituted.</p></div>';
  }
})();
