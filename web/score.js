// Text rules. No DOM access here, so tests can run this file in Node.
(() => {
  const { rules } = globalThis.STUDY;
  const rx = Object.fromEntries(Object.entries(rules).filter(([, r]) => r.source).map(([k, r]) => [k, new RegExp(r.source, r.flags)]));
  const references = rules.referents.map((r) => new RegExp(r.source, r.flags));
  const fold = new Map([...rules.fold[0]].map((c, i) => [c, rules.fold[1][i]]));

  const count = (re, text) => (text.match(re) || []).length;
  const lower = (text) => text.replaceAll("İ", "i").toLowerCase().replaceAll("’", "'");
  const foldTurkish = (text) => [...text].map((c) => fold.get(c) ?? c).join("");
  const stripTechnical = (text) => [rx.fence, rx.inlineCode, rx.url, rx.path].reduce((t, re) => t.replace(re, " "), text);

  function countReferences(text) {
    const found = new Set();
    for (const re of references) {
      for (const m of text.match(re) || []) found.add(m);
      text = text.replace(re, " ");
    }
    return found.size;
  }

  globalThis.countText = (text) => {
    const prose = lower(stripTechnical(text));
    const folded = foldTurkish(prose);
    const pointing = count(rx.deictic, folded) + count(rx.deicticExact, prose) - count(rx.thatClause, folded);
    return {
      words: text.split(/\s+/u).filter(Boolean).length,
      references: countReferences(text),
      constraints: count(rx.constraint, folded) + count(rx.negImperative, folded),
      example: +(count(rx.example, foldTurkish(lower(text))) > 0),
      vague: count(rx.vague, folded),
      pointing: count(rx.word, prose) ? Math.max(0, pointing) : 0,
    };
  };

  // Share of my prompts of this task type with a smaller, equal and larger value.
  globalThis.compare = (task, name, value) => {
    const below = globalThis.STUDY.profiles[task][name];
    const less = value < below.length ? below[value] : 1;
    const upTo = value + 1 < below.length ? below[value + 1] : 1;
    return { less, equal: upTo - less, more: 1 - upTo };
  };
})();
