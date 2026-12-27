(() => {
  const $ = (id) => document.getElementById(id);
  const { rates, text: evidence, profiles } = globalThis.STUDY;
  const percent = (x) => `${Math.round(x * 100)}%`;
  const TASKS = Object.fromEntries([...$("task").options].filter((o) => o.value).map((o) => [o.value, o.textContent]));
  const FOUND = [
    ["words", "Words"], ["references", "Files, links, code, numbers, quotes"], ["constraints", "Constraints (only, must, sadece …)"],
    ["example", "Example given"], ["vague", "Vague words (better, biraz …)"], ["pointing", "Pointing words (this, it, bunu …)"],
  ];
  const EXAMPLES = {
    bug: ["The export button in settings.js does nothing. Find out why and fix only that, don't change the layout.", "coding_debugging"],
    mail: ["Write a short e-mail to my landlord. The heating has been off for 3 days and I want a repair date.", "writing_editing"],
    learn: ["Fotosentez ile solunum arasındaki fark nedir? Örneğin gece bitkide hangisi çalışır?", "explanation_learning"],
  };

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function comparison(task, name, value) {
    const { less, equal, more } = globalThis.compare(task, name, value);
    if (name === "example") return `${value ? "yes" : "no"}, like ${percent(equal)} of mine`;
    if (value === 0) return `none, like ${percent(equal)} of mine`;
    if (Math.max(less, more) < 0.5) return "about typical for me";
    return less >= more ? `more than ${percent(less)} of mine` : `fewer than ${percent(more)} of mine`;
  }

  function tips(task, c) {
    const out = [];
    if (c.words < 6) out.push("Say what you want to end up with and why. A few words leave a lot to guess.");
    if (task === "coding_debugging" && !c.references) out.push("Name the file or function, and paste the exact error if there is one.");
    if (task === "writing_editing") out.push("Say who will read it, how long it should be and which tone you want.");
    if (!c.constraints) out.push("Say what must stay the same or what to avoid.");
    if (!c.example) out.push("Show a short example of the result you want.");
    if (c.vague) out.push("Replace words like “better” or “biraz” with something that can be checked.");
    if (c.pointing > 2) out.push("Name the thing instead of writing “it” or “bunu”, especially in a new conversation.");
    return out.slice(0, 3);
  }

  function showTask(task) {
    $("task-text").textContent = task
      ? `${TASKS[task]}: ${percent(rates[task].rate)} of my prompts needed a correction. The average over all tasks is ${percent(rates.all.rate)}.`
      : `On average, ${percent(rates.all.rate)} of my prompts needed a correction. The task makes a clear difference.`;
    for (const li of $("rates").children) li.classList.toggle("chosen", li.dataset.task === task);
  }

  function update() {
    const task = $("task").value;
    const text = $("prompt").value;
    const ready = Boolean(task && text.trim());
    showTask(task);
    $("profile-empty").hidden = ready;
    $("profile").hidden = !ready;
    $("advice").hidden = !ready;
    if (!ready) {
      $("profile-empty").textContent = text.trim() ? "Choose a task to see the comparison." : task ? "Write a prompt to see the comparison." : "Choose a task and write a prompt to see the comparison.";
      return;
    }
    const c = globalThis.countText(text);
    $("profile-note").textContent = `Compared with ${profiles[task].n.toLocaleString("en")} of my prompts for the same kind of task. More or fewer is not better or worse.`;
    $("found").replaceChildren(...FOUND.map(([name, label]) => {
      const row = element("div");
      const dd = element("dd");
      if (name !== "example" && c[name]) dd.append(element("b", c[name].toLocaleString("en")), " ");
      dd.append(comparison(task, name, c[name]));
      row.append(element("dt", label), dd);
      return row;
    }));
    const list = tips(task, c);
    $("tips").replaceChildren(...(list.length ? list : ["Your prompt already covers the usual advice."]).map((t) => element("li", t)));
  }

  const widest = Math.max(...Object.values(rates).map((r) => r.high));
  $("rates").replaceChildren(...Object.keys(TASKS).sort((a, b) => rates[b].rate - rates[a].rate).map((task) => {
    const r = rates[task];
    const li = element("li");
    li.dataset.task = task;
    li.title = `${r.n.toLocaleString("en")} prompts, 95% interval ${percent(r.low)} to ${percent(r.high)}`;
    const bar = element("span", undefined, "bar");
    const fill = element("i");
    fill.style.width = `${(r.rate / widest) * 100}%`;
    bar.append(fill);
    li.append(element("span", TASKS[task]), bar, element("b", percent(r.rate)));
    return li;
  }));
  $("evidence").textContent = `I tested whether the wording can tell apart prompts for the same kind of task. On ${evidence.n.toLocaleString("en")} later prompts it scored ${evidence.auc.toFixed(2)}, where 0.50 is a coin flip and 1.00 is perfect (95% interval ${evidence.low.toFixed(2)} to ${evidence.high.toFixed(2)}). That is too weak to call a prompt good or bad, so this page only describes it.`;

  $("form").addEventListener("input", update);
  $("form").addEventListener("submit", (e) => e.preventDefault());
  for (const button of document.querySelectorAll("[data-example]")) {
    button.addEventListener("click", () => {
      [$("prompt").value, $("task").value] = EXAMPLES[button.dataset.example];
      update();
    });
  }
  update();
})();
