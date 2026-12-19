// Neuron lab explorer: home (search, bookmarks, open work) and neuron pages (both poles).

const $ = (id) => document.getElementById(id);
const NEUTRAL_PROMPT = "The committee met on Tuesday to discuss";

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (v !== false && v != null) el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c != null && c !== false) el.append(c instanceof Node ? c : document.createTextNode(c));
  }
  return el;
}

async function lab(op, body = {}) {
  const res = await fetch(`/api/lab/${op}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(typeof detail.detail === "string" ? detail.detail : res.statusText);
  }
  return res.json();
}

let toastTimer;
function toast(msg, ms = 3500) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}

// Run an async action from a button, disabling it meanwhile and reporting errors.
async function busy(btn, fn) {
  if (btn) btn.disabled = true;
  try { return await fn(); }
  catch (e) { toast(e.message); }
  finally { if (btn) btn.disabled = false; }
}

function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch { return null; }
}

// ---- small renderers --------------------------------------------------------

const REF_RE = /^\s*L?(\d+)\s*[\/:, ]\s*N?(\d+)\s*([+-−])?\s*$/i;
const baseRef = (ref) => ref.replace(/[+\-−]$/, "");
const poleOf = (ref) => (/[\-−]$/.test(ref) ? -1 : /\+$/.test(ref) ? 1 : 0);
const sym = (p) => (p > 0 ? "+" : "−");
const key = (p) => (p > 0 ? "pos" : "neg");

// Labels for every pole that has one (or only a hypothesis), refreshed as work happens.
let LABELS = {};
async function refreshLabels() {
  try { LABELS = await lab("labels"); } catch {}
}

// "+ label (tested)\n− hypothesis: …" for a neuron reference, from LABELS.
function labelTitle(ref) {
  const entry = LABELS[baseRef(ref)];
  if (!entry) return "";
  const p = poleOf(ref);
  const line = (k, x) => `${k === "pos" ? "+" : "−"} ${x.status === "hypothesis" ? `hypothesis (${x.verdict})` : x.status}: ${x.label}`;
  return ["pos", "neg"].filter((k) => entry[k] && (!p || key(p) === k)).map((k) => line(k, entry[k])).join("\n");
}

function refLink(ref, label) {
  const title = labelTitle(ref);
  return h("span", {},
    h("a", { class: "ref" + (title ? " known" : ""), href: `#/n/${baseRef(ref)}`, title: title || null }, ref.replace("-", "−")),
    label ? h("span", { class: "label small" }, " ", label) : null,
  );
}

// "before[[hit]]after" → spans, the hit coloured by pole.
function ctx(context, pole = 1) {
  const m = /^(.*?)\[\[(.*?)\]\](.*)$/s.exec(context || "");
  if (!m) return h("span", {}, context || "");
  return h("span", {}, m[1], h("span", { class: `hit ${pole > 0 ? "pos" : "neg"}-hit` }, m[2]), m[3]);
}

function chip(status) {
  return status ? h("span", { class: `chip ${status}`, title: status === "hypothesis" ? "no saved label yet: this is the pole's best hypothesis" : null },
    status.replace("_", " ")) : null;
}

// Bar for a rel value (0..2 shown), with a tick at the 0.3 firing threshold.
function relBar(rel, pole = 1) {
  const w = Math.max(0, Math.min(1, rel / 2)) * 100;
  return h("span", { class: `bar ${pole > 0 ? "pos" : "neg"}`, title: `rel ${rel}` },
    h("span", { style: `width:${w}%` }), h("span", { class: "mark", style: "left:15%" }));
}

function section(title, ...body) {
  return h("section", { class: "panel" }, h("h2", {}, title), ...body);
}

function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

// Kind checkboxes (steering output off by default) and a who-added-it select, remembered per page.
const TEXT_KINDS = ["pasted", "prompt", "probe", "test", "generated"];
const KIND_HELP = { pasted: "pasted in", prompt: "saved prompts", probe: "traced texts", test: "hypothesis tests", generated: "steering output" };

function textFilter(storeKey, onChange) {
  let saved = {};
  try { saved = JSON.parse(store(storeKey)) || {}; } catch {}
  const on = new Set(saved.kinds || TEXT_KINDS.filter((k) => k !== "generated"));
  const who = h("select", {}, h("option", { value: "" }, "anyone"), h("option", { value: "user" }, "you"), h("option", { value: "claude" }, "Claude"));
  who.value = saved.source || "";
  const persist = () => store(storeKey, JSON.stringify({ kinds: [...on], source: who.value }));
  const boxes = TEXT_KINDS.map((k) => {
    const cb = h("input", { type: "checkbox", checked: on.has(k) });
    cb.onchange = () => { if (cb.checked) on.add(k); else on.delete(k); persist(); onChange(); };
    return h("label", { class: "small kind-check", title: KIND_HELP[k] }, cb, ` ${k}`);
  });
  who.onchange = () => { persist(); onChange(); };
  return {
    el: h("div", { class: "row" }, ...boxes, h("span", { class: "small muted" }, "added by"), who),
    params: () => ({ kinds: [...on], source: who.value || null }),
  };
}

// A "From corpus" button that opens a searchable, scrollable list of stored texts;
// picking one calls onPick(content, text).
function textPicker(onPick, label = "From corpus ▾") {
  const q = h("input", { type: "search", placeholder: "contains…", style: "flex:1;min-width:120px" });
  const list = h("div", { class: "picker-list" });
  const filter = textFilter("lab-picker-filter", () => load());
  const box = h("div", { class: "picker", hidden: true },
    filter.el, h("div", { class: "row" }, q, h("a", { class: "navlink small", href: "#/texts" }, "all texts →")), list);
  const load = async () => {
    const r = await lab("list_texts", { ...filter.params(), query: q.value || null, limit: 80 });
    list.replaceChildren(...(r.texts.length ? r.texts.map((t) => h("button", {
      class: "picker-item", type: "button",
      onclick: () => busy(null, async () => {
        const full = await lab("get_text", { text_id: t.id, full: false });
        onPick(full.content, full);
        box.hidden = true;
      }),
    }, h("span", { class: "muted small" }, `#${t.id} · ${t.kind} · ${t.n_tokens} tokens`),
      h("span", { class: "mono small" }, t.preview + (t.preview.length >= 160 ? "…" : ""))))
      : [h("p", { class: "muted small" }, "No texts match.")]));
  };
  q.addEventListener("input", debounce(load, 250));
  const toggle = h("button", { class: "small", type: "button" }, label);
  toggle.onclick = () => busy(toggle, async () => { box.hidden = !box.hidden; if (!box.hidden) await load(); });
  return h("div", { class: "picker-wrap" }, toggle, box);
}

// Saved prompts (texts of kind "prompt") as checkboxes, with a box to add new ones.
// The ticked set persists per storeKey. selected() resolves to the full prompt texts.
function promptPicker(storeKey) {
  const ticked = new Set(JSON.parse(store(storeKey) || "[]"));
  const list = h("div", { class: "prompt-list" }, h("span", { class: "loading" }, "Loading prompts…"));
  const input = h("input", { placeholder: "New prompt, e.g. “The most”", style: "flex:1;min-width:200px" });
  let prompts = [];
  const persist = () => store(storeKey, JSON.stringify([...ticked]));
  const render = () => list.replaceChildren(...(prompts.length ? prompts.map((p) => {
    const cb = h("input", { type: "checkbox", checked: ticked.has(p.id) });
    cb.onchange = () => { if (cb.checked) ticked.add(p.id); else ticked.delete(p.id); persist(); };
    return h("label", { class: "prompt-item" }, cb, h("span", { class: "mono" }, p.preview));
  }) : [h("p", { class: "muted small" }, "No saved prompts yet: add one below.")]));
  const load = async () => {
    let r = await lab("list_texts", { kind: "prompt", limit: 200 });
    if (!r.texts.length) {  // first use: seed the neutral prompt
      await lab("save_prompt", { text: NEUTRAL_PROMPT });
      r = await lab("list_texts", { kind: "prompt", limit: 200 });
    }
    prompts = r.texts.reverse();
    for (const id of [...ticked]) if (!prompts.some((p) => p.id === id)) ticked.delete(id);
    render();
  };
  const add = h("button", {
    type: "button",
    onclick: (e) => busy(e.target, async () => {
      if (!input.value.trim()) return toast("Write a prompt first");
      const r = await lab("save_prompt", { text: input.value });
      ticked.add(r.text_id);
      persist();
      input.value = "";
      await load();
    }),
  }, "Save prompt");
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") add.click(); });
  load().catch((e) => toast(e.message));
  return {
    el: h("div", { class: "stack" }, list, h("div", { class: "row" }, input, add)),
    selected: async () => {
      const ids = prompts.filter((p) => ticked.has(p.id)).map((p) => p.id);
      return Promise.all(ids.map(async (id) => (await lab("get_text", { text_id: id, full: false })).content));
    },
  };
}

// One generated continuation, with the part identical to vanilla dimmed.
function steeredCell(text, vanilla, isVanilla) {
  if (isVanilla) return h("div", { class: "gen-text" }, text);
  if (text === vanilla) return h("div", { class: "gen-text same" }, "= vanilla");
  let k = 0;
  while (k < text.length && k < vanilla.length && text[k] === vanilla[k]) k++;
  return h("div", { class: "gen-text" }, h("span", { class: "same-prefix" }, text.slice(0, k)), h("span", { class: "changed" }, text.slice(k)));
}

// ---- routing ------------------------------------------------------------------

function route() {
  lab("set_view", { view: location.hash || "#/" }).catch(() => {});  // tell Claude where you are
  const hash = decodeURIComponent(location.hash.slice(1));
  let m;
  if ((m = /^\/n\/(.+)$/.exec(hash))) return showNeuron(m[1]);
  if ((m = /^\/x\/(.+)$/.exec(hash))) return showCrossword(m[1]);
  if ((m = /^\/t\/(\d+)$/.exec(hash))) return showText(+m[1]);
  if ((m = /^\/search\/(.+)$/.exec(hash))) return showSearch(m[1]);
  if (hash === "/analyze") return showAnalyze();
  if (hash === "/texts") return showTexts();
  if (hash === "/steer") return showSteer();
  return showHome();
}

function setView(...nodes) {
  $("view").replaceChildren(...nodes.filter((n) => n != null && n !== false));
  window.scrollTo(0, 0);
}

// ---- home ---------------------------------------------------------------------

function neuronRow(n) {
  return h("div", { class: "list-item" },
    h("div", { class: "row" }, refLink(n.neuron), n.bookmarked ? h("span", { class: "small muted" }, "★") : null),
    n.label_pos ? h("div", { class: "small" }, h("b", { style: "color:rgb(var(--pos))" }, "+ "), n.label_pos, " ", chip(n.status_pos)) : null,
    n.label_neg ? h("div", { class: "small" }, h("b", { style: "color:rgb(var(--neg))" }, "− "), n.label_neg, " ", chip(n.status_neg)) : null,
  );
}

function journalItem(j) {
  return h("div", { class: "list-item" },
    h("div", { class: "small muted" }, `${j.created} · ${j.author} `, ...(j.refs || []).flatMap((r) => [refLink(r), " "])),
    h("div", {}, j.body));
}

async function showHome(refresh = false) {
  const y = window.scrollY;
  if (!refresh) setView(h("p", { class: "loading" }, "Loading…"));
  const o = await lab("overview");
  const ix = o.reference_index;
  const s = o.stats;
  const next = h("div", {}, h("p", { class: "loading" }, "Finding cells connected to labelled ones…"));
  lab("suggestions", { top: 12 }).then((r) => next.replaceChildren(
    h("p", { class: "small muted" }, `Unlabelled poles with the strongest weight links to the ${r.labelled_poles} labelled poles. Click one to open its crossword.`),
    ...r.suggestions.map((c) => h("div", { class: "list-item" },
      h("div", { class: "row" },
        h("a", { class: "ref", href: `#/x/${c.neuron}` }, c.neuron.replace("-", "−")),
        h("span", { class: "small muted" }, `score ${c.score}`)),
      ...c.via.map((v) => h("div", { class: "small" },
        h("span", { class: "muted" }, `${v.direction} `), refLink(v.neuron), " ", h("span", { class: "muted" }, v.label || "")))))))
    .catch((e) => next.replaceChildren(h("p", { class: "muted" }, e.message)));
  setView(
    h("p", { class: "muted small" },
      `${s.labelled_neurons} labelled neurons · ${s.hypotheses} hypotheses · ${s.links} links · ${s.texts} texts · reference index: `,
      ix.state === "ready" ? `${ix.tokens.toLocaleString()} tokens` : `${ix.state} ${Math.round(ix.progress * 100)}%`),
    h("div", { class: "two" },
      section("Activity", h("p", { class: "small muted" }, "What you and Claude have done, newest first. Updates live."),
        ...(o.recent_activity.length ? o.recent_activity.map(activityItem) : [h("p", { class: "muted" }, "Nothing yet.")])),
      section("Open hypotheses",
        ...(o.open_hypotheses.length ? o.open_hypotheses.map((x) => h("div", { class: "list-item" },
          h("div", { class: "row" }, refLink(x.neuron), chip(x.status)), h("div", { class: "small" }, x.statement)))
          : [h("p", { class: "muted" }, "None open.")])),
    ),
    h("div", { class: "two" },
      section("Bookmarks", ...(o.bookmarks.length ? o.bookmarks.map(neuronRow) : [h("p", { class: "muted" }, "None yet: use ☆ on a neuron page.")])),
      section("Next cells to fill", next),
    ),
    h("div", { class: "two" },
      section("Journal", ...(o.recent_journal.length ? o.recent_journal.map(journalItem) : [h("p", { class: "muted" }, "Empty.")])),
      section("Recently edited neurons", ...o.recent_neurons.map(neuronRow)),
    ),
  );
  if (refresh) window.scrollTo(0, y);
}

async function showSearch(q) {
  $("search").value = q;
  setView(h("p", { class: "loading" }, `Searching “${q}”…`));
  const r = await lab("search", { query: q });
  const neurons = r.neurons.map((n) => neuronRow({ ...n, neuron: `L${n.layer}/N${n.neuron}`, bookmarked: !!n.bookmarked }));
  setView(
    h("h2", {}, `Search: “${q}”`),
    h("div", { class: "two" },
      section("Neurons", ...(neurons.length ? neurons : [h("p", { class: "muted" }, "No labels or notes match.")])),
      section("Hypotheses", ...(r.hypotheses.length ? r.hypotheses.map((x) => h("div", { class: "list-item" },
        h("div", { class: "row" }, refLink(`L${x.layer}/N${x.neuron}${x.pole > 0 ? "+" : "-"}`), chip(x.status)),
        h("div", { class: "small" }, x.statement))) : [h("p", { class: "muted" }, "None.")])),
    ),
    h("div", { class: "two" },
      section("Journal", ...(r.journal.length ? r.journal.map((j) => journalItem({ ...j, refs: [] })) : [h("p", { class: "muted" }, "None.")])),
      section("Texts", ...(r.texts.length ? r.texts.map((t) => h("div", { class: "list-item small" },
        h("span", { class: "muted" }, `#${t.id} ${t.kind} · `), t.preview)) : [h("p", { class: "muted" }, "None.")])),
    ),
  );
}

// ---- neuron page --------------------------------------------------------------

let current = null; // { ref, card, drafts, open, panels }

// Bind an input to a draft that survives redraws (own saves, or live updates from Claude);
// it shows as unsaved until it matches the stored value.
function drafted(el, key, saved) {
  const d = current.drafts;
  const base = saved ?? "";
  el.value = key in d ? d[key] : base;
  const mark = () => el.classList.toggle("unsaved", el.value !== base);
  const keep = () => { d[key] = el.value; mark(); };
  el.addEventListener("input", keep);
  el.addEventListener("change", keep);
  mark();
  return el;
}

function clearDrafts(...keys) { keys.forEach((k) => delete current.drafts[k]); }

async function showNeuron(ref) {
  const m = REF_RE.exec(ref);
  if (!m) return toast(`Not a neuron: ${ref}`);
  ref = `L${m[1]}/N${m[2]}`;
  setView(h("p", { class: "loading" }, `Loading ${ref}…`));
  try {
    const card = await lab("neuron_card", { neuron: ref });
    current = { ref, card, drafts: {}, open: new Set(), panels: null };
    renderNeuron();
  } catch (e) {
    setView(h("p", {}, e.message));
  }
}

async function reloadCard() {
  refreshLabels();
  current.card = await lab("neuron_card", { neuron: current.ref });
  renderNeuron(true);
}

const STATUS_RANK = { guess: 1, unresolved: 1, tested: 2, confident: 3 };

function renderNeuron(keepScroll = false) {
  const { ref, card } = current;
  const y = window.scrollY;
  // the workbench and ladder keep their results across redraws: built once per neuron
  if (!current.panels) {
    const history = h("div", {});
    const wb = workbench(history);
    current.panels = { bench: wb.el, load: wb.load, refreshTargets: wb.refreshTargets, addEdit: wb.addEdit, history, ladder: ladderPanel() };
  }
  current.panels.refreshTargets();
  renderTraceHistory(current.panels.history);
  const star = h("button", {
    class: "star", title: card.bookmarked ? "remove bookmark" : "bookmark",
    onclick: (e) => busy(e.target, async () => { await lab("set_label", { neuron: ref, bookmarked: !card.bookmarked }); await reloadCard(); }),
  }, card.bookmarked ? "★" : "☆");
  $("view").replaceChildren(
    h("div", { class: "neuron-head" }, h("h2", {}, ref), star,
      h("button", { class: "small", title: "add to the Steer page's first variant", onclick: () => addToSteer(ref) }, "steer →"),
      h("span", { class: "muted small" },
        `${card.layer_type === "full" ? "full-attention" : card.layer_type === "linear" ? "linear-attention" : `${card.layer_type} attention`} layer`)),
    current.panels.bench,
    h("div", { class: "poles" }, renderPole(1), renderPole(-1)),
    current.panels.ladder,
    h("div", { class: "two" }, notesPanel(), linksPanel()),
    h("div", { class: "two" }, journalPanel(), outputPanel()),
  );
  if (keepScroll) window.scrollTo(0, y);
}

// Set a pole's label/status; celebrate if its certainty went up a level.
async function setPoleLabel(p, body) {
  const k = key(p);
  const before = STATUS_RANK[current.card.notebook[`status_${k}`]] || 0;
  await lab("set_label", { neuron: `${current.ref}${p > 0 ? "+" : "-"}`, ...body });
  const after = STATUS_RANK[body.status] || before;
  if (after > before && after >= 2) celebrate(after, `${current.ref}${sym(p)} is now ${body.status}!`);
}

// Save the labels and statuses of both poles (whatever was edited).
async function saveLabels() {
  const { card, drafts } = current;
  const nb = card.notebook;
  let saved = 0;
  for (const p of [1, -1]) {
    const k = key(p);
    const label = drafts[`label_${k}`], status = drafts[`status_${k}`];
    const body = {};
    if (label !== undefined && label !== (nb[`label_${k}`] || "")) body.label = label;
    if (status !== undefined && status !== (nb[`status_${k}`] || "guess")) body.status = status;
    if (body.label !== undefined && !nb[`status_${k}`] && body.status === undefined) body.status = status || "guess";
    if (Object.keys(body).length) {
      await setPoleLabel(p, body);
      saved++;
    }
    clearDrafts(`label_${k}`, `status_${k}`);
  }
  if (saved) toast(saved === 2 ? "Saved both poles" : "Label saved");
  else toast("Nothing changed");
  await reloadCard();
}

const VERDICT_RANK = { supported: 3, mixed: 2, open: 1 };
const bestHypothesis = (hyps) => hyps.filter((x) => x.status !== "refuted")
  .sort((a, b) => (VERDICT_RANK[b.status] || 0) - (VERDICT_RANK[a.status] || 0) || b.id - a.id)[0];

function renderPole(p) {
  const { ref, card } = current;
  const k = key(p);
  const ex = card.examples[k];
  const nb = card.notebook;
  const pref = `${ref}${p > 0 ? "+" : "-"}`;

  const hyps = card.hypotheses.filter((x) => (x.pole === "+") === (p > 0));
  const newHyp = drafted(h("textarea", { rows: 2, placeholder: `What do you think the ${sym(p)} pole detects?`, style: "flex:1;min-width:200px" }), `newhyp_${k}`, "");

  const labelInput = drafted(h("input", { placeholder: "short label for this pole" }), `label_${k}`, nb[`label_${k}`]);
  const statusSel = drafted(h("select", {}, ["guess", "tested", "confident", "unresolved"].map((s) => h("option", { value: s }, s))),
    `status_${k}`, nb[`status_${k}`] || "guess");
  const saveLabel = h("button", { title: "saves the labels of both poles", onclick: (e) => busy(e.target, saveLabels) }, "Save");

  const neighbourBox = h("div", {});
  const showNeighbours = (dir, btn) => busy(btn, async () => {
    const r = await lab("neighbours", { neuron: pref, direction: dir, top: 15 });
    neighbourBox.replaceChildren(
      h("h3", {}, dir === "in" ? "Inputs that drive / suppress this pole" : "Later poles this pole drives / suppresses",
        h("span", { class: "muted" }, " (weights)")),
      neighbourTable(r.drives, "drives", dir === "in"), neighbourTable(r.suppresses, "suppresses", dir === "in"));
  });

  return h("section", { class: `panel pole ${k}` },
    h("div", { class: "row" },
      h("h2", {}, h("span", { class: "sym" }, `${sym(p)} pole`), h("span", { class: "muted" }, `  scale ${ex.scale}`)),
      h("span", { class: "spacer" }),
      nb[`label_${k}`] ? h("span", { class: "small" }, nb[`label_${k}`], " ", chip(nb[`status_${k}`] || "guess"))
        : bestHypothesis(hyps) ? h("span", { class: "small muted" }, bestHypothesis(hyps).statement, " ", chip("hypothesis")) : null,
      h("a", { class: "navlink small", href: `#/x/${pref}` }, "crossword →")),

    h("h3", {}, "1 · Hypotheses ", h("span", { class: "muted" }, "(test them with texts in the workbench above)")),
    hyps.length ? hyps.map((x) => hypothesisBox(x, p)) : h("p", { class: "muted small" }, "None yet."),
    h("div", { class: "row", style: "margin-top:6px" }, newHyp,
      h("button", {
        onclick: (e) => busy(e.target, async () => {
          if (!newHyp.value.trim()) return toast("Write the hypothesis first");
          const r = await lab("hypothesize", { neuron: pref, statement: newHyp.value.trim() });
          clearDrafts(`newhyp_${k}`);
          current.open.add(r.hypothesis_id);
          current.target = r.hypothesis_id;
          await reloadCard();
          toast(`Hypothesis #${r.hypothesis_id} added: now trace texts in the workbench and file them under it`, 6000);
        }),
      }, "Add")),

    h("h3", {}, "Real text ", h("span", { class: "muted" }, "(reference index, strongest)")),
    referenceExamples(pref, ex, p),
    ex.typical && ex.typical.length ? [
      h("h3", {}, "Typical firings ", h("span", { class: "muted" }, "(random sample at 0.3–0.6× its scale)")),
      exampleList(ex.typical, p)] : null,
    h("h3", {}, "Our texts"),
    ex.ours.length ? exampleList(ex.ours, p) : h("p", { class: "muted small" }, "Not seen strongly in our texts yet."),

    h("h3", {}, "Top inputs ", h("span", { class: "muted" }, "(weights)")),
    neighbourTable(card.inputs[k], "drives", true),
    h("div", { class: "row", style: "margin-top:6px" },
      h("button", { class: "small", onclick: (e) => showNeighbours("in", e.target) }, "More inputs"),
      h("button", { class: "small", onclick: (e) => showNeighbours("out", e.target) }, "What it feeds")),
    neighbourBox,

    h("h3", {}, "2 · Label ", h("span", { class: "muted" }, "(optional: until you save one, the best hypothesis is used as this pole's label everywhere)")),
    h("div", { class: "label-edit" }, labelInput, statusSel, saveLabel),
  );
}

function exampleList(items, p) {
  return h("div", { class: "examples" }, items.map((x) => h("div", { class: "ex" },
    h("span", { class: "val" }, `${x.rel.toFixed(2)}×`),
    x.source ? h("span", { class: `src src-${x.source.split("-")[0]}`, title: `from the ${x.source} part of the reference corpus` }, x.source) : null,
    ctx(x.context, p),
    x.text_id ? h("span", { class: "muted" }, `  #${x.text_id} ${x.kind}`) : null)));
}

// Strongest reference examples, with a chip per corpus source showing that source's peak (in
// scale units); clicking a chip shows the strongest examples from that source alone.
function referenceExamples(pref, ex, p) {
  const list = h("div", {}, exampleList(ex.reference, p));
  const peaks = Object.entries(ex.source_peaks || {}).sort((a, b) => b[1] - a[1]);
  if (peaks.length < 2) return list;
  const chips = h("div", { class: "row src-chips" });
  const select = (btn, source) => busy(btn, async () => {
    chips.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === btn));
    const items = source ? (await lab("examples", { neuron: pref, corpus: source, k: 8 }))[p > 0 ? "pos" : "neg"].reference : ex.reference;
    list.replaceChildren(items.length ? exampleList(items, p) : h("p", { class: "muted small" }, "No firings in this source."));
  });
  const all = h("button", { class: "small on", onclick: (e) => select(e.target, null) }, "all");
  chips.replaceChildren(all, ...peaks.map(([s, v]) => h("button", {
    class: `small ${v >= 0.3 ? "" : "faint"}`, title: `strongest firing in ${s}: ${v.toFixed(2)}× the scale`,
    onclick: (e) => select(e.target, s),
  }, `${s} ${v.toFixed(1)}`)));
  return h("div", {}, chips, list);
}

function neighbourTable(rows, kind, canAblate = false) {
  if (!rows || !rows.length) return h("p", { class: "muted small" }, "None.");
  return h("table", { class: "compact" },
    h("tr", {}, h("th", {}, kind), h("th", { title: "combined z-score" }, "score"), h("th", { title: "push on the gate (z)" }, "gate"),
      h("th", { title: "push on up (z)" }, "up"), h("th", {}, "label"), canAblate ? h("th", {}, "") : null),
    rows.map((r) => h("tr", {},
      h("td", {}, refLink(r.neuron)),
      h("td", { class: "num" }, r.score.toFixed(1)),
      h("td", { class: "num" }, r.gate_z.toFixed(1)),
      h("td", { class: "num" }, r.up_z.toFixed(1)),
      h("td", { class: "small" }, r.label || "", " ", chip(r.status)),
      canAblate ? h("td", {}, h("button", {
        class: "small", title: "add 'ablate this input' to the workbench, then trace a text to see what it changes",
        onclick: () => current.panels.addEdit({ neuron: baseRef(r.neuron), mode: "clamp", strength: 0 }),
      }, "ablate")) : null)));
}

function hypothesisBox(x, p) {
  const detail = h("div", { class: "hyp-detail", hidden: !current.open.has(x.id) });
  const toggle = h("button", { class: "small" }, current.open.has(x.id) ? "Hide tests" : "Tests");
  toggle.onclick = () => busy(toggle, async () => {
    if (current.open.has(x.id)) { current.open.delete(x.id); detail.hidden = true; toggle.textContent = "Tests"; return; }
    current.open.add(x.id);
    detail.hidden = false;
    toggle.textContent = "Hide tests";
    await renderHypothesisDetail(x.id, detail);
  });
  if (current.open.has(x.id)) renderHypothesisDetail(x.id, detail).catch((e) => toast(e.message));
  return h("div", { class: `hyp ${x.status}` },
    h("div", { class: "row" }, h("span", { class: "spacer" }, h("span", { class: "muted small" }, `#${x.id} `), x.statement),
      chip(x.status), toggle),
    x.summary ? h("div", { class: "summary" }, x.summary) : h("div", { class: "summary" }, "No test texts yet: trace texts in the workbench and file them here."),
    detail);
}

async function renderHypothesisDetail(id, box) {
  if (!box.childElementCount) box.replaceChildren(h("span", { class: "loading" }, "Loading tests…"));
  const hy = await lab("get_hypothesis", { hypothesis_id: id });
  const pole = poleOf(hy.neuron);
  const res = hy.result;
  const full = Object.fromEntries(hy.texts.map((t) => [t.text_id, t.text]));
  const rows = res && res.rows ? res.rows : hy.texts.map((t) => ({ role: t.role, note: t.note, context: t.text, rel: null, text_id: t.text_id }));
  const rerun = async () => {
    const r = await lab("run_test", { hypothesis_id: id });
    announceVerdict(r);
    await reloadCard();
  };
  box.replaceChildren(...[
    res && res.summary ? h("div", { class: "small" }, h("b", {}, res.summary),
      res.mean_rel ? h("span", { class: "muted" }, `  · mean rel: fire ${res.mean_rel.fire}, near miss ${res.mean_rel.near_miss}, control ${res.mean_rel.control}`) : null) : null,
    rows.length ? h("table", { class: "compact hover-rows" },
      h("tr", {}, h("th", {}, "role"), h("th", {}, "rel"), h("th", {}, ""), h("th", {}, "where it peaked · click to open in the workbench"), h("th", {}, "note")),
      rows.map((r) => h("tr", { class: "clickable", title: full[r.text_id] || "", onclick: () => full[r.text_id] && current.panels.load(full[r.text_id]) },
        h("td", {}, chip(r.role)),
        h("td", { class: "num" }, r.rel == null ? "–" : r.rel.toFixed(2)),
        h("td", {}, r.rel == null ? null : relBar(r.rel, pole)),
        h("td", { class: "ctx" }, ctx(r.context, pole)),
        h("td", { class: "small muted" }, r.note || ""))))
      : h("p", { class: "muted small" }, "No test texts yet: trace a text in the workbench, then file it under this hypothesis."),
    h("div", { class: "row" }, h("button", { class: "small", onclick: (e) => busy(e.target, rerun) }, "Re-run test")),
  ].filter(Boolean));
}

function announceVerdict(r) {
  toast(`#${r.hypothesis_id}: ${r.summary}`, 6000);
  if (r.verdict === "supported") celebrate(1, `Hypothesis #${r.hypothesis_id} holds up!`);
}

// ---- workbench: trace a text, see both peaks, file it as a test ----------------------------

function workbench(history) {
  const { ref } = current;
  const area = h("textarea", { rows: 3, placeholder: "Write or paste a text to run this neuron over, or pick one from the corpus…" });
  area.value = store("lab-try-text") || "";
  area.addEventListener("input", () => store("lab-try-text", area.value));
  const out = h("div", {});
  const explainBox = h("div", {});
  const target = h("select", { class: "file-target" });
  target.onchange = () => { current.target = +target.value; };
  const fileBox = h("div", { class: "file-box", hidden: true });
  let traced = null; // the text whose trace is shown

  // interventions: other neurons to ablate / clamp / scale while tracing this one
  const edits = [];
  const editList = h("span", { class: "edit-list" });
  const editRef = h("input", { placeholder: "neuron, e.g. L3/N2831", style: "width:150px" });
  const editMode = h("select", {}, h("option", { value: "ablate" }, "ablate (set to 0)"), h("option", { value: "clamp" }, "clamp to ×scale"),
    h("option", { value: "add" }, "add ×scale"), h("option", { value: "scale" }, "multiply by"));
  const editStrength = h("input", { type: "number", value: 2, step: 0.5, style: "width:64px", title: "strength (× the neuron's scale), or factor for multiply" });
  editMode.onchange = () => { editStrength.disabled = editMode.value === "ablate"; };
  editStrength.disabled = true;
  const editText = (e) => e.mode === "clamp" && e.strength === 0 ? `ablate ${e.neuron}` : e.mode === "scale" ? `${e.neuron} ×${e.strength}` : `${e.neuron} ${e.mode} ${e.strength > 0 ? "+" : ""}${e.strength}`;
  const renderEdits = () => editList.replaceChildren(...(edits.length ? edits.map((e, i) => h("span", { class: "chip edit-chip" }, editText(e), " ",
    h("button", { class: "chip-x", title: "remove", onclick: () => { edits.splice(i, 1); renderEdits(); } }, "×"))) : [h("span", { class: "small muted" }, "none: plain trace")]));
  const addEdit = (e) => {
    const m = REF_RE.exec(e.neuron);
    if (!m) return toast(`Not a neuron: ${e.neuron}`);
    const ref2 = `L${m[1]}/N${m[2]}`;
    if (ref2 === ref) return toast("That's this neuron: pick an input to intervene on");
    const i = edits.findIndex((x) => x.neuron === ref2);
    const edit = { neuron: ref2, mode: e.mode, strength: e.strength };
    if (i >= 0) edits[i] = edit; else edits.push(edit);
    renderEdits();
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    toast(`${editText(edit)} added: trace a text to see what it changes`);
  };
  const addEditFromForm = () => addEdit({
    neuron: editRef.value, mode: editMode.value === "ablate" ? "clamp" : editMode.value,
    strength: editMode.value === "ablate" ? 0 : +editStrength.value || 0,
  });
  editRef.addEventListener("keydown", (ev) => { if (ev.key === "Enter") addEditFromForm(); });
  renderEdits();

  const explainAt = (pos) => busy(null, async () => {
    out.querySelectorAll(".tok.picked").forEach((x) => x.classList.remove("picked"));
    const tok = out.querySelector(`.tok[data-pos="${pos}"]`);
    if (tok) tok.classList.add("picked");
    explainBox.replaceChildren(h("p", { class: "loading" }, "Explaining…"));
    renderExplain(await lab("explain", { text: traced, neuron: ref, pos }), explainBox);
  });

  const run = (btn) => busy(btn, async () => {
    if (!area.value.trim()) return toast("Enter a text first");
    traced = area.value;
    const r = await lab("trace", { text: traced, neurons: [ref], compact: false, edits: edits.length ? edits : null });
    const n = r.neurons[0];
    const scale = (a) => (a >= 0 ? n.scale_pos : n.scale_neg);
    const spans = n.tokens.map((t) => {
      const a = Math.min(1, Math.abs(t.act) / scale(t.act));
      return h("span", {
        class: "tok", "data-pos": t.pos,
        style: `background: rgba(${t.act >= 0 ? "var(--pos)" : "var(--neg)"}, ${(a * 0.8).toFixed(3)})`,
        title: `${t.act.toFixed(3)} (${(Math.abs(t.act) / scale(t.act)).toFixed(2)}×, ${t.regime}) · click to see who drove it`,
        onclick: () => explainAt(t.pos),
      }, t.text);
    });
    const peak = (p) => {
      const pk = n.peaks[key(p)];
      const val = p > 0 ? n.normal.peak_pos : n.normal.peak_neg;
      const rel = Math.max(0, p * val) / scale(val);
      const tok = n.tokens[pk.pos];
      return h("button", {
        class: `peak ${key(p)}${rel >= 0.3 ? " fires" : ""}`, title: "click to see who drove it",
        onclick: () => explainAt(pk.pos),
      }, h("b", {}, `${sym(p)} ${rel.toFixed(2)}×`), " on ", h("span", { class: "mono" }, `“${tok.text.trim() || tok.text}”`));
    };
    out.replaceChildren(...[
      h("div", { class: "row peaks" }, h("span", { class: "small muted" }, "peaks:"), peak(1), peak(-1),
        h("span", { class: "small muted" }, "≥ 0.3× counts as firing · click a peak or token for who drove it")),
      h("div", { class: "tokens" }, spans),
      n.edited ? interventionView(n, r.edits, scale) : null,
    ].filter(Boolean));
    explainBox.replaceChildren();
    showFileBox();
    reloadCard().catch(() => {});  // the trace joins this neuron's history
  });

  const file = (role, btn) => busy(btn, async () => {
    if (!traced) return toast("Trace a text first");
    const id = +target.value;
    await lab("add_test_texts", { hypothesis_id: id, texts: [{ text: traced, role }] });
    const r = await lab("run_test", { hypothesis_id: id });
    announceVerdict(r);
    current.open.add(id);
    await reloadCard();
  });

  function showFileBox() {
    const hs = current.card.hypotheses;
    if (!traced) { fileBox.hidden = true; return; }
    fileBox.hidden = false;
    fileBox.replaceChildren(...(hs.length ? [
      h("span", { class: "small" }, "File this text under"), target,
      h("span", { class: "small muted" }, "as"),
      h("button", { title: "it should fire on this", onclick: (e) => file("fire", e.target) }, "should fire"),
      h("button", { title: "shares surface features but not the concept: it should NOT fire", onclick: (e) => file("near_miss", e.target) }, "near miss"),
      h("button", { title: "unrelated text: it should not fire", onclick: (e) => file("control", e.target) }, "control"),
    ] : [h("span", { class: "small muted" }, "Add a hypothesis in a pole below, then file texts like this one under it as tests.")]));
  }

  function refreshTargets() {
    const hs = current.card.hypotheses;
    if (!hs.some((x) => x.id === current.target)) current.target = hs.length ? hs[hs.length - 1].id : null;
    target.replaceChildren(...hs.map((x) => h("option", { value: x.id, selected: x.id === current.target },
      `#${x.id} (${x.pole === "+" ? "+" : "−"}) ${x.statement.length > 60 ? x.statement.slice(0, 59) + "…" : x.statement}`)));
    showFileBox();
  }

  const traceBtn = h("button", { class: "primary", onclick: (e) => run(e.target) }, "Trace");
  const el = section("Workbench",
    h("p", { class: "small muted" }, "Trace a text to see this neuron's highest + and lowest − point on it, then file it as a test under a hypothesis. Everything traced here is kept in the history below, yours and Claude's."),
    area,
    h("div", { class: "row", style: "margin-top:6px" }, traceBtn,
      textPicker((content) => { area.value = content; store("lab-try-text", content); })),
    h("div", { class: "row intervene" }, h("span", { class: "small" }, h("b", {}, "Intervene"), " while tracing:"), editList,
      editRef, editMode, editStrength, h("button", { class: "small", onclick: addEditFromForm }, "add"),
      h("span", { class: "small muted" }, "or use “ablate” next to an input in the poles below")),
    out, fileBox, explainBox,
    h("details", { class: "history-block", open: true },
      h("summary", {}, h("b", {}, "History"), h("span", { class: "muted small" }, "  texts traced on this neuron, and hypothesis tests · click a row to trace it again")),
      history));
  const load = (content) => { area.value = content; store("lab-try-text", content); run(traceBtn); area.scrollIntoView({ behavior: "smooth", block: "center" }); };
  return { el, load, refreshTargets, addEdit };
}

// Totals before and after an intervention, and the per-token change, for the traced neuron.
function effectLine(normal, edited) {
  // change in firing strength (magnitude), so "−22.9 → −8.9" reads as 61% weaker
  const pct = (a, b) => {
    if (Math.abs(a) < 0.1) return "";
    const d = Math.round(((Math.abs(b) - Math.abs(a)) / Math.abs(a)) * 100);
    return d === 0 ? " (unchanged)" : ` (${Math.abs(d)}% ${d < 0 ? "weaker" : "stronger"})`;
  };
  return [
    h("span", { class: "effect pos" }, `+ total ${normal.sum_pos.toFixed(2)} → ${edited.sum_pos.toFixed(2)}${pct(normal.sum_pos, edited.sum_pos)}`),
    h("span", { class: "effect neg" }, `− total ${normal.sum_neg.toFixed(2)} → ${edited.sum_neg.toFixed(2)}${pct(normal.sum_neg, edited.sum_neg)}`),
  ];
}

function interventionView(n, edits, scale) {
  const changed = n.tokens.filter((t) => Math.abs(t.edited - t.act) >= 0.05)
    .sort((a, b) => Math.abs(b.edited - b.act) - Math.abs(a.edited - a.act)).slice(0, 8);
  const strip = n.tokens.map((t) => {
    const a = Math.min(1, Math.abs(t.edited) / scale(t.edited));
    return h("span", { class: "tok", style: `background: rgba(${t.edited >= 0 ? "var(--pos)" : "var(--neg)"}, ${(a * 0.8).toFixed(3)})`,
      title: `with the intervention: ${t.edited.toFixed(3)} (was ${t.act.toFixed(3)})` }, t.text);
  });
  return h("div", { class: "intervention" },
    h("div", { class: "row" }, h("b", { class: "small" }, "With the intervention"), ...edits.map((e) => h("span", { class: "chip edit-chip" },
      e.mode === "clamp" && e.strength === 0 ? `ablate ${e.neuron}` : `${e.neuron} ${e.mode} ${e.strength}`)), ...effectLine(n.normal, n.edited)),
    h("div", { class: "tokens" }, strip),
    changed.length ? h("div", { class: "small muted" }, "biggest changes: ", ...changed.map((t) => h("span", { class: "delta" },
      `“${t.text.trim() || t.text}” ${t.act.toFixed(2)} → ${t.edited.toFixed(2)}`))) : h("div", { class: "small muted" }, "no token changed by ≥ 0.05"));
}

function renderTraceHistory(box) {
  const t = current.card.texts;
  const loadText = (id) => busy(null, async () => current.panels.load((await lab("get_text", { text_id: id, full: false })).content));
  const peakCell = (rel, context, p) => h("td", { class: `peak-cell${rel >= 0.3 ? " fires" : ""}` },
    h("div", { class: "row" }, h("span", { class: "num" }, rel.toFixed(2)), relBar(rel, p)),
    context && rel >= 0.05 ? h("div", { class: "ctx small" }, ctx(context, p)) : null);
  const traced = t.traced.length ? h("table", { class: "compact hover-rows history" },
    h("tr", {}, h("th", {}, "who"), h("th", {}, "text"), h("th", {}, "+ peak"), h("th", {}, "− peak")),
    t.traced.map((x) => h("tr", { class: "clickable", title: `${x.preview}${x.truncated ? "…" : ""}\n\nclick to trace again`, onclick: () => loadText(x.text_id) },
      h("td", {}, h("span", { class: `chip actor-${x.actor}` }, actorName(x.actor)), h("div", { class: "small muted" }, x.created.slice(5, 16))),
      h("td", { class: "ctx history-text" }, x.preview + (x.truncated ? "…" : ""),
        x.effect ? h("div", { class: "row effect-row" }, ...x.effect.edits.map((e) => h("span", { class: "chip edit-chip" },
          e.mode === "clamp" && +e.strength === 0 ? `ablate ${e.neuron}` : `${e.neuron} ${e.mode} ${e.strength}`)),
          ...effectLine(x.effect.normal, x.effect.edited)) : null),
      peakCell(x.rel_pos, x.ctx_pos, 1),
      peakCell(x.rel_neg, x.ctx_neg, -1))))
    : h("p", { class: "muted small" }, "Nothing traced on this neuron yet.");
  box.replaceChildren(traced);
}

// ---- celebrations: certainty going up -------------------------------------------------------

function celebrate(level, message) {
  const titles = { 1: "Hypothesis holds up", 2: "Pole tested", 3: "Neuron busted" };
  toast(`🎉 ${message || titles[level]}`, 5000);
  const banner = h("div", { class: `celebration level-${level}` }, h("div", {}, titles[level] || "Nice"), message ? h("small", {}, message) : null);
  document.body.append(banner);
  setTimeout(() => banner.remove(), 2400);
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const canvas = h("canvas", { class: "confetti" });
  document.body.append(canvas);
  const ctx2 = canvas.getContext("2d");
  const W = (canvas.width = innerWidth), H = (canvas.height = innerHeight);
  const css = getComputedStyle(document.documentElement);
  const colours = [`rgb(${css.getPropertyValue("--pos")})`, `rgb(${css.getPropertyValue("--neg")})`, css.getPropertyValue("--accent"), css.getPropertyValue("--warn")];
  const n = [0, 60, 140, 260][level] || 60;
  const bits = Array.from({ length: n }, () => ({
    x: W / 2 + (Math.random() - 0.5) * W * 0.3, y: H * 0.35, vx: (Math.random() - 0.5) * 14, vy: -Math.random() * 14 - 4,
    r: Math.random() * 6 + 3, c: colours[Math.floor(Math.random() * colours.length)], spin: Math.random() * 6,
  }));
  const t0 = performance.now();
  const frame = (t) => {
    const age = (t - t0) / 1000;
    ctx2.clearRect(0, 0, W, H);
    for (const b of bits) {
      b.vy += 0.45; b.x += b.vx; b.y += b.vy;
      ctx2.save(); ctx2.translate(b.x, b.y); ctx2.rotate(b.spin * age); ctx2.fillStyle = b.c;
      ctx2.globalAlpha = Math.max(0, 1 - age / 2.2); ctx2.fillRect(-b.r / 2, -b.r / 2, b.r, b.r * 0.6); ctx2.restore();
    }
    if (age < 2.2) requestAnimationFrame(frame); else canvas.remove();
  };
  requestAnimationFrame(frame);
}

function renderExplain(x, box) {
  const pole = x.act >= 0 ? 1 : -1;
  const maxEff = Math.max(...x.blocks.map((b) => Math.abs(b.effect)), 1e-6);
  const blockRows = x.blocks.flatMap((b) => {
    const w = (Math.abs(b.effect) / maxEff) * 50;
    const left = b.effect >= 0 ? 50 : 50 - w;
    return [
      h("span", { class: "small" }, b.source),
      h("div", { class: "track", title: `gate ${b.d_gate}, up ${b.d_up}` },
        h("span", { style: `left:${left}%;width:${w}%;background:rgb(${b.effect >= 0 ? "var(--pos)" : "var(--neg)"})` }),
        h("span", { class: "axis" })),
      h("span", { class: "small mono" }, b.effect.toFixed(2)),
    ];
  });
  const table = (rows) => h("table", { class: "compact" },
    h("tr", {}, h("th", {}, "neuron"), h("th", {}, "its act"), h("th", {}, "rel"), h("th", {}, "effect"), h("th", {}, "label")),
    rows.map((r) => h("tr", {},
      h("td", {}, refLink(r.neuron)), h("td", { class: "num" }, r.act.toFixed(2)),
      h("td", { class: "num" }, r.rel.toFixed(2)), h("td", { class: "num" }, r.effect.toFixed(2)),
      h("td", { class: "small" }, r.label || "", " ", chip(r.status)))));
  box.replaceChildren(
    h("h3", {}, `Who drove ${x.neuron.replace("-", "−")} at `, ctx(x.context, pole)),
    h("p", { class: "small muted" },
      `act ${x.act} (${x.rel}× scale) · gate ${x.gate} · up ${x.up} · ${x.regime} · parts sum to gate ${x.check.gate_from_parts}, up ${x.check.up_from_parts} · `,
      "effect = first-order push on this neuron (green raises it, pink lowers it)"),
    h("div", { class: "blocks" }, blockRows),
    h("div", { class: "two" },
      h("div", {}, h("h3", {}, "Neurons pushing it this way"), table(x.drivers)),
      h("div", {}, h("h3", {}, "Neurons pushing against"), table(x.opposers))),
  );
}

// ---- steering ladder ------------------------------------------------------------

function parseStrengths(text) {
  return text.split(/[,\s]+/).filter(Boolean).map(Number).filter(Number.isFinite);
}

function ladderPanel() {
  const { ref } = current;
  const prompts = promptPicker("lab-ladder-prompts");
  const strengths = h("input", { value: store("lab-ladder-strengths") || "-8, -4, -2, -1, 0, 1, 2, 4, 8", style: "flex:1;min-width:220px" });
  const seeds = h("input", { value: store("lab-ladder-seeds") || "square", style: "width:80px", title: "number of seeds, or 'square' for one per column" });
  const tokens = h("input", { type: "number", value: store("lab-ladder-tokens") || 40, min: 5, max: 200, style: "width:70px" });
  const out = h("div", { class: "ladder" });

  const run = (btn) => busy(btn, async () => {
    const s = parseStrengths(strengths.value);
    if (!s.length) return toast("Give at least one strength");
    const list = await prompts.selected();
    if (!list.length) return toast("Tick at least one prompt");
    store("lab-ladder-strengths", strengths.value);
    store("lab-ladder-seeds", seeds.value);
    store("lab-ladder-tokens", tokens.value);
    const n = /^\d+$/.test(seeds.value.trim()) ? Math.min(16, +seeds.value) : null;
    out.replaceChildren(h("p", { class: "loading" }, `Generating ${list.length} prompt(s) × ${n || s.length + 1} seeds × ${s.length + 1} columns…`));
    const r = await lab("steer_ladder", { neuron: ref, prompts: list, strengths: s, n_samples: n, max_new_tokens: +tokens.value || 40 });
    out.replaceChildren(...r.prompts.map((p) => {
      const names = Object.keys(p.samples[0].columns);
      const changed = (name) => p.samples.filter((smp) => !smp.columns[name].identical).length;
      return h("div", {},
        h("h3", {}, `“${p.prompt}…”`),
        h("table", { class: "compact gen-table" },
          h("tr", {}, h("th", {}, "seed"), names.map((n) => h("th", {}, n))),
          h("tr", { class: "summary-row" }, h("td", { class: "small muted" }, "changed"),
            names.map((n) => h("td", { class: "small muted" }, n === "vanilla" ? "" : `${changed(n)} / ${p.samples.length} seeds`))),
          p.samples.map((smp) => h("tr", {}, h("td", { class: "num" }, smp.seed),
            names.map((n) => h("td", {}, steeredCell(smp.columns[n].text, smp.columns.vanilla.text, n === "vanilla")))))));
    }));
  });

  return section("Steering ladder",
    h("p", { class: "small muted" },
      "Clamps this neuron at every token to strength × its scale (the positive scale for + strengths, the negative scale for −); 0 = ablate, i.e. its contribution removed. ",
      "All cells in a row share the same random draws, so “= vanilla” means the change never flipped a sampled token: a small effect in that context. Dimmed text is identical to vanilla. Late-layer neurons usually need a topical prompt."),
    h("h3", {}, "Prompts"), prompts.el,
    h("div", { class: "row", style: "margin-top:8px" },
      h("label", { class: "small muted" }, "strengths ", strengths),
      h("label", { class: "small muted" }, "seeds ", seeds),
      h("label", { class: "small muted" }, "tokens ", tokens),
      h("button", { class: "primary", onclick: (e) => run(e.target) }, "Run ladder")),
    out);
}

// ---- notes, links, journal, output tokens -----------------------------------------

function notesPanel() {
  const { ref, card } = current;
  const area = drafted(h("textarea", { class: "notes" }), "notes", card.notebook.notes);
  return section("Notes", area,
    h("div", { class: "row", style: "margin-top:6px" },
      h("button", {
        onclick: (e) => busy(e.target, async () => {
          await lab("set_label", { neuron: ref, notes: area.value });
          clearDrafts("notes");
          toast("Notes saved");
          await reloadCard();
        }),
      }, "Save notes")));
}

function linksPanel() {
  const { ref, card } = current;
  const other = h("input", { placeholder: "other neuron, e.g. L2/N478+", style: "width:150px" });
  const mine = h("select", {}, h("option", { value: "+" }, `${ref}+`), h("option", { value: "-" }, `${ref}−`));
  const dir = h("select", {}, h("option", { value: "in" }, "→ this (it feeds this)"), h("option", { value: "out" }, "this → it"));
  const kind = h("select", {}, ["drives", "suppresses", "partner", "contrast", "related"].map((k) => h("option", { value: k }, k)));
  const statement = h("input", { placeholder: "statement", style: "flex:1;min-width:140px" });
  const evidence = h("input", { placeholder: "evidence", style: "flex:1;min-width:140px" });
  return section("Links",
    card.links.length ? card.links.map((l) => h("div", { class: "list-item" },
      h("div", { class: "row" }, refLink(l.src), h("span", { class: "chip" }, l.kind), refLink(l.dst)),
      l.statement ? h("div", { class: "small" }, l.statement) : null,
      l.evidence ? h("div", { class: "small muted" }, l.evidence) : null))
      : h("p", { class: "muted small" }, "No recorded links."),
    h("h3", {}, "Add a link"),
    h("div", { class: "row" }, other, dir, mine, kind),
    h("div", { class: "row", style: "margin-top:6px" }, statement, evidence,
      h("button", {
        onclick: (e) => busy(e.target, async () => {
          if (!REF_RE.exec(other.value) || !poleOf(other.value.trim())) return toast("Give the other neuron with a pole, e.g. L2/N478+");
          const me = `${ref}${mine.value}`;
          const [src, dst] = dir.value === "in" ? [other.value.trim(), me] : [me, other.value.trim()];
          await lab("link", { src, dst, kind: kind.value, statement: statement.value || null, evidence: evidence.value || null });
          await reloadCard();
        }),
      }, "Add")));
}

function journalPanel() {
  const { ref, card } = current;
  const area = drafted(h("textarea", { rows: 2, placeholder: `Finding or open question about ${ref}…`, style: "width:100%" }), "journal", "");
  return section("Journal",
    card.journal.length ? card.journal.map(journalItem) : h("p", { class: "muted small" }, "No entries mention this neuron."),
    area,
    h("div", { class: "row", style: "margin-top:6px" },
      h("button", {
        onclick: (e) => busy(e.target, async () => {
          if (!area.value.trim()) return;
          await lab("journal_add", { body: area.value.trim(), refs: [ref] });
          clearDrafts("journal");
          await reloadCard();
        }),
      }, "Add entry")));
}

function outputPanel() {
  const t = current.card.output_tokens;
  const list = (toks) => h("div", { class: "mono small" }, toks.map((x) => h("span", { class: "chip", style: "margin:2px" }, JSON.stringify(x).slice(1, -1))));
  return section("Output tokens",
    h("p", { class: "small muted" }, "What this neuron directly makes more likely as the next token (logit lens on its output). Mostly meaningful in late layers."),
    h("h3", {}, "When positive"), list(t.when_pos),
    h("h3", {}, "When negative"), list(t.when_neg));
}

// ---- text exploration: analyze, contrast, corpus, one text ---------------------------------

function firingTable(rows, pole, onShade) {
  if (!rows.length) return h("p", { class: "muted small" }, "Nothing above the firing threshold.");
  const where = rows.some((r) => r.context);
  return h("table", { class: "compact" },
    h("tr", {}, h("th", {}, "neuron"), h("th", {}, "rel"), where ? h("th", {}, "where") : null, h("th", {}, "label"), onShade ? h("th", {}, "") : null),
    rows.map((r) => h("tr", {},
      h("td", {}, refLink(r.neuron)),
      h("td", { class: "num" }, r.rel.toFixed(2)),
      where ? h("td", { class: "ctx" }, ctx(r.context, pole)) : null,
      h("td", { class: "small" }, r.label || "", " ", chip(r.status)),
      onShade ? h("td", {}, h("button", { class: "small", title: "shade the text by this neuron", onclick: () => onShade(r.neuron) }, "shade")) : null)));
}

function showAnalyze() {
  const area = h("textarea", { rows: 6, placeholder: "Paste a block of text, or pick one from the corpus…", style: "width:100%" });
  area.value = store("lab-analyze") || "";
  area.addEventListener("input", () => store("lab-analyze", area.value));
  const note = h("input", { placeholder: "note: where it came from (optional)", style: "flex:1;min-width:200px" });

  const box = (k, placeholder) => {
    const t = h("textarea", { rows: 3, placeholder, style: "width:100%" });
    t.value = store(`lab-contrast-${k}`) || "";
    t.addEventListener("input", () => store(`lab-contrast-${k}`, t.value));
    const pick = textPicker((content) => { t.value = content; store(`lab-contrast-${k}`, content); });
    return { t, el: h("div", { class: "stack" }, t, pick) };
  };
  const a = box("a", "Text A, e.g. “The frame is forged from chrome-vanadium steel.”");
  const b = box("b", "Text B, e.g. “It is a strong, well-crafted, persuasive argument.”");
  const out = h("div", {});

  setView(
    section("Analyze a text",
      h("p", { class: "small muted" }, "Stores the text in our corpus (or reuses it if it's already there) and opens it with its strongest firings; click any token there to see what fires on it."),
      area,
      h("div", { class: "row", style: "margin-top:6px" },
        textPicker((content) => { area.value = content; store("lab-analyze", content); }),
        note,
        h("button", {
          class: "primary",
          onclick: (e) => busy(e.target, async () => {
            if (!area.value.trim()) return toast("Paste a text first");
            const r = await lab("analyze_text", { text: area.value, note: note.value || null });
            if (r.existing) toast(`Already in the corpus as #${r.text_id}`);
            location.hash = `#/t/${r.text_id}`;
          }),
        }, "Analyze"))),
    section("Contrast two texts",
      h("p", { class: "small muted" }, "Neurons firing on one text and not the other, per pole. Both texts are stored."),
      h("div", { class: "two" }, a.el, b.el),
      h("div", { class: "row", style: "margin-top:6px" },
        h("button", {
          class: "primary",
          onclick: (e) => busy(e.target, async () => {
            if (!a.t.value.trim() || !b.t.value.trim()) return toast("Fill in both texts");
            const r = await lab("contrast", { text_a: a.t.value, text_b: b.t.value, top: 12 });
            const tbl = (rows, pole) => h("table", { class: "compact" },
              h("tr", {}, h("th", {}, "neuron"), h("th", {}, "A"), h("th", {}, "B"), h("th", {}, "where"), h("th", {}, "label")),
              rows.map((x) => h("tr", {}, h("td", {}, refLink(x.neuron)), h("td", { class: "num" }, x.rel_a.toFixed(2)),
                h("td", { class: "num" }, x.rel_b.toFixed(2)), h("td", { class: "ctx" }, ctx(x.context, pole)),
                h("td", { class: "small" }, x.label || "", " ", chip(x.status)))));
            out.replaceChildren(
              h("p", { class: "small" }, "Stored as ", h("a", { href: `#/t/${r.text_a_id}` }, `#${r.text_a_id}`), " and ",
                h("a", { href: `#/t/${r.text_b_id}` }, `#${r.text_b_id}`), "."),
              h("div", { class: "two" },
                h("div", {}, h("h3", {}, "A only, + pole"), tbl(r.a_only_pos, 1), h("h3", {}, "A only, − pole"), tbl(r.a_only_neg, -1)),
                h("div", {}, h("h3", {}, "B only, + pole"), tbl(r.b_only_pos, 1), h("h3", {}, "B only, − pole"), tbl(r.b_only_neg, -1))));
          }),
        }, "Contrast")),
      out),
  );
}

function conditions(t) {
  const m = t.meta || {};
  const bits = [];
  if (m.steering) bits.push(`steered: ${m.steering.mode} ` + m.steering.neurons.map((n) => `L${n.layer}/N${n.index} ${n.strength > 0 ? "+" : ""}${n.strength}`).join(", "));
  else if (m.column === "vanilla") bits.push("vanilla");
  if (m.seed != null) bits.push(`seed ${m.seed}`);
  if (m.temperature != null) bits.push(`T ${m.temperature}`);
  if (m.role) bits.push(`test ${m.role.replace("_", " ")} for hypothesis #${m.hypothesis_id}`);
  if (m.note) bits.push(m.note);
  return bits.join(" · ");
}

async function showTexts() {
  const query = h("input", { type: "search", placeholder: "contains…", style: "flex:1;min-width:160px" });
  const list = h("div", {});
  const filter = textFilter("lab-texts-filter", () => load());
  const load = async () => {
    const r = await lab("list_texts", { ...filter.params(), query: query.value || null, limit: 150 });
    list.replaceChildren(...(r.texts.length ? r.texts.map((t) => h("div", { class: "list-item" },
      h("div", { class: "row small" }, h("a", { href: `#/t/${t.id}` }, `#${t.id}`),
        h("span", { class: `chip actor-${t.source}` }, actorName(t.source)),
        h("span", { class: "muted" }, `${t.kind} · ${t.created} · ${t.n_tokens} tokens`)),
      h("div", { class: "mono small" }, t.preview + (t.preview.length >= 160 ? "…" : "")),
      conditions(t) ? h("div", { class: "small muted" }, conditions(t)) : null)) : [h("p", { class: "muted" }, "No texts match.")]));
  };
  query.addEventListener("input", debounce(load, 250));
  setView(section("Texts",
    h("p", { class: "small muted" }, "Everything pasted, traced, saved as a prompt, written as a test or generated, newest first, with who added it and how it was made. Steering output (generated) is off by default."),
    filter.el,
    h("div", { class: "row", style: "margin-top:6px" }, query),
    list));
  await load();
}

async function showText(id) {
  setView(h("p", { class: "loading" }, `Loading text #${id}…`));
  const t = await lab("get_text", { text_id: id });
  let shaded = null; // neuron ref the tokens are shaded by
  const tokenBox = h("div", { class: "tokens" });
  const shadeNote = h("p", { class: "small muted" }, "Click a token to see which neurons fire on it.");
  const tokenPanel = h("div", {});

  const spans = t.pieces.map((piece, pos) => {
    const s = h("span", { class: "tok" }, piece);
    s.onclick = () => busy(null, async () => {
      tokenBox.querySelectorAll(".tok.picked").forEach((x) => x.classList.remove("picked"));
      s.classList.add("picked");
      tokenPanel.replaceChildren(h("p", { class: "loading" }, "Reading this token…"));
      const r = await lab("at_token", { text: t.content, pos, top: 12 });
      const explainBox = h("div", {});
      tokenPanel.replaceChildren(...[
        h("h3", {}, "Firing at ", ctx(r.context, 1)),
        h("div", { class: "row" },
          pos > 0 ? h("button", {
            class: "small primary", title: "why the model chose this word: the odds, and the firing trail that led here",
            onclick: (e) => busy(e.target, async () => renderWhy(await lab("why", { text_id: t.id, pos }), explainBox, t)),
          }, `Why “${piece.trim() || piece}”?`) : null,
          shaded ? h("button", {
            class: "small",
            onclick: (e) => busy(e.target, async () => renderExplain(await lab("explain", { text: t.content, neuron: shaded, pos }), explainBox)),
          }, `Who drove ${shaded} here?`) : null),
        h("div", { class: "two" },
          h("div", {}, h("h3", {}, "+ pole"), firingTable(r.top_pos.map((x) => ({ ...x, context: "" })), 1, shade)),
          h("div", {}, h("h3", {}, "− pole"), firingTable(r.top_neg.map((x) => ({ ...x, context: "" })), -1, shade))),
        explainBox].filter(Boolean));
    });
    return s;
  });
  tokenBox.replaceChildren(...spans);

  async function shade(ref) {
    const r = await lab("trace", { text: t.content, neurons: [baseRef(ref)], compact: false });
    const n = r.neurons[0];
    shaded = n.neuron;
    n.tokens.forEach((tok, i) => {
      const scale = tok.act >= 0 ? n.scale_pos : n.scale_neg;
      const a = Math.min(1, Math.abs(tok.act) / scale);
      spans[i].style.background = `rgba(${tok.act >= 0 ? "var(--pos)" : "var(--neg)"}, ${(a * 0.8).toFixed(3)})`;
      spans[i].title = `${n.neuron}: ${tok.act.toFixed(3)} (${(Math.abs(tok.act) / scale).toFixed(2)}×, ${tok.regime})`;
    });
    shadeNote.replaceChildren("Shaded by ", refLink(n.neuron), ` (peak +${n.normal.peak_pos} / ${n.normal.peak_neg}). Click a token for what fires there, or who drove this neuron there. `,
      h("button", { class: "small", onclick: () => { spans.forEach((s) => { s.style.background = ""; s.title = ""; }); shaded = null; shadeNote.textContent = "Click a token to see which neurons fire on it."; } }, "clear"));
    window.scrollTo({ top: tokenBox.getBoundingClientRect().top + window.scrollY - 80, behavior: "smooth" });
  }

  const cond = conditions(t);
  setView(
    h("div", { class: "neuron-head" }, h("h2", {}, `Text #${t.id}`),
      h("span", { class: "muted small" }, `${t.kind} · ${t.source || ""} · ${t.created} · ${t.n_tokens} tokens`)),
    cond ? h("p", { class: "small" }, cond) : null,
    t.meta && t.meta.prompt ? h("p", { class: "small muted" }, "Prompt: ", h("span", { class: "mono" }, t.meta.prompt)) : null,
    section("Text", shadeNote, tokenBox, tokenPanel),
    h("div", { class: "two" },
      section("Strongest + firings", firingTable(t.top_pos, 1, shade)),
      section("Strongest − firings", firingTable(t.top_neg, -1, shade))),
  );
}

// ---- why this word: odds, and the firing trail behind the choice ---------------------------

function renderWhy(x, box, t) {
  const pct = (p) => `${(p * 100).toFixed(1)}%`;
  const maxP = Math.max(...x.candidates.map((c) => c.prob), 1e-6);
  const compare = (alt) => busy(null, async () => renderWhy(await lab("why", { text_id: t.id, pos: x.pos, alternative: alt }), box, t));
  const odds = h("table", { class: "compact hover-rows" },
    h("tr", {}, h("th", {}, "next word"), h("th", {}, "probability"), h("th", {}, "")),
    x.candidates.map((c) => h("tr", {
      class: c.token === x.chosen.token ? "chosen" : c.token === x.alternative.token ? "alt clickable" : "clickable",
      title: c.token === x.chosen.token ? "the word that was written" : "click to compare the written word against this one",
      onclick: c.token === x.chosen.token ? null : () => compare(c.token),
    },
      h("td", { class: "mono" }, JSON.stringify(c.token)),
      h("td", { class: "num" }, pct(c.prob)),
      h("td", {}, h("span", { class: "bar pos" }, h("span", { style: `width:${(c.prob / maxP) * 100}%` }))))));
  const otherAlt = h("input", { placeholder: "or type another word, e.g. chocolate", style: "width:220px" });
  otherAlt.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && otherAlt.value.trim()) compare((x.chosen.token.startsWith(" ") && !otherAlt.value.startsWith(" ") ? " " : "") + otherAlt.value.trim());
  });
  const sampledNote = x.sampled ? h("p", { class: "small" },
    x.chosen.rank === 1 ? "It was the model's top choice" : h("b", {}, `It was the model's #${x.chosen.rank} choice`),
    ` (${pct(x.chosen.prob)}); this run sampled at temperature ${x.sampled.temperature}, seed ${x.sampled.seed}`,
    x.chosen.rank === 1 ? "." : ", so part of the answer is the luck of the draw.") : null;

  // per-block effects in layer order: where the preference was built
  const blocks = x.blocks.filter((b) => Math.abs(b.effect) >= 0.02);
  const maxB = Math.max(...blocks.map((b) => Math.abs(b.effect)), 1e-6);
  const blockRows = blocks.flatMap((b) => {
    const w = (Math.abs(b.effect) / maxB) * 50;
    return [h("span", { class: "small" }, b.source),
      h("div", { class: "track" }, h("span", { style: `left:${b.effect >= 0 ? 50 : 50 - w}%;width:${w}%;background:rgb(${b.effect >= 0 ? "var(--pos)" : "var(--neg)"})` }), h("span", { class: "axis" })),
      h("span", { class: "small mono" }, b.effect.toFixed(2))];
  });
  const trail = (rows, title) => h("div", {}, h("h3", {}, title),
    rows.length ? h("table", { class: "compact" },
      h("tr", {}, h("th", {}, "neuron"), h("th", {}, "at"), h("th", {}, "effect"), h("th", {}, "label"), h("th", {}, "")),
      rows.map((r) => h("tr", {},
        h("td", {}, refLink(r.neuron)),
        h("td", { class: "ctx" }, ctx(r.context, poleOf(r.neuron))),
        h("td", { class: "num" }, r.effect.toFixed(2)),
        h("td", { class: "small" }, r.label || "", " ", chip(r.status)),
        h("td", {}, h("button", {
          class: "small", title: "who drove this neuron at that token",
          onclick: (e) => busy(e.target, async () => {
            const sub = h("div", { class: "why-sub" });
            e.target.closest("tr").after(h("tr", {}, h("td", { colspan: 5 }, sub)));
            renderExplain(await lab("explain", { text: x.text, neuron: r.neuron, pos: r.pos }), sub);
          }),
        }, "explain"))))) : h("p", { class: "muted small" }, "None."));

  box.replaceChildren(h("div", { class: "why" },
    h("h3", {}, "Why ", h("span", { class: "mono" }, JSON.stringify(x.chosen.token)), " and not ", h("span", { class: "mono" }, JSON.stringify(x.alternative.token)), "?"),
    h("p", { class: "small muted" }, ctx(x.context, 1)),
    sampledNote,
    h("div", { class: "two" },
      h("div", {}, h("h3", {}, "The odds at this point"), odds, h("div", { class: "row", style: "margin-top:6px" }, otherAlt)),
      h("div", {},
        h("h3", {}, "Where the preference was built ", h("span", { class: "muted" }, `(logit difference ${x.logit_diff}; parts sum to ${x.check.from_parts}, model ${x.check.from_model})`)),
        h("p", { class: "small muted" }, `Green pushes towards ${JSON.stringify(x.chosen.token)}, pink towards ${JSON.stringify(x.alternative.token)}. Direct writes at the last position, by block.`),
        h("div", { class: "blocks" }, blockRows))),
    h("div", { class: "two" },
      trail(x.trail_for, `Firing trail towards ${JSON.stringify(x.chosen.token)}`),
      trail(x.trail_against, `… and towards ${JSON.stringify(x.alternative.token)}`)),
    h("p", { class: "small muted" }, "Trail = each neuron's total effect at every earlier token (gradient × activation, through all later layers). “explain” opens who drove that neuron there.")));
  box.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---- crossword: one pole's neighbourhood ------------------------------------------------

async function showCrossword(ref) {
  const m = REF_RE.exec(ref);
  if (!m || !m[3]) return toast("The crossword needs a pole, e.g. L3/N3415-");
  ref = `L${m[1]}/N${m[2]}${m[3] === "+" ? "+" : "-"}`;
  setView(h("p", { class: "loading" }, `Loading the neighbourhood of ${ref}…`));
  const cw = await lab("crossword", { neuron: ref, top: 8 });
  const byRef = Object.fromEntries(cw.nodes.map((n) => [n.ref, n]));
  const weightScore = {};
  for (const e of cw.edges) if (e.source === "weights") weightScore[e.src === cw.center ? e.dst : e.src] = e.score;
  const side = (s) => cw.nodes.filter((n) => n.side === s)
    .sort((a, b) => (weightScore[b.ref] ?? 0) - (weightScore[a.ref] ?? 0));
  const left = side("in"), right = side("out");

  const W = 1100, ROW = 30, TOP = 40;
  const H = TOP * 2 + Math.max(left.length, right.length, 1) * ROW;
  const pos = { [cw.center]: { x: 550, y: H / 2 } };
  left.forEach((n, i) => { pos[n.ref] = { x: 395, y: TOP + i * ROW + ROW / 2 }; });
  right.forEach((n, i) => { pos[n.ref] = { x: 705, y: TOP + i * ROW + ROW / 2 }; });
  const maxScore = Math.max(...cw.edges.filter((e) => e.source === "weights").map((e) => Math.abs(e.score)), 1);

  const svg = (tag, attrs, ...kids) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    for (const c of kids) el.append(c instanceof Node ? c : document.createTextNode(c));
    return el;
  };
  const edges = cw.edges.filter((e) => pos[e.src] && pos[e.dst]).map((e) => {
    const a = pos[e.src], b = pos[e.dst];
    const sameCol = a.x === b.x;
    const d = sameCol
      ? `M${a.x},${a.y} Q${a.x + (a.x < 550 ? -90 : 90)},${(a.y + b.y) / 2} ${b.x},${b.y}`
      : `M${a.x},${a.y} L${b.x},${b.y}`;
    const width = e.source === "weights" ? 1 + 4 * Math.abs(e.score) / maxScore : 2;
    const cls = `edge ${e.kind === "suppresses" ? "suppresses" : "drives"} ${e.source}`;
    const title = e.source === "weights" ? `${e.src} ${e.kind} ${e.dst} (score ${e.score})` : `${e.src} ${e.kind} ${e.dst} (recorded): ${e.statement || ""} ${e.evidence || ""}`;
    return svg("path", { d, class: cls, "stroke-width": width, fill: "none" }, svg("title", {}, title));
  });
  const trunc = (s, n) => (s && s.length > n ? s.slice(0, n - 1) + "…" : s || "");
  const nodes = [cw.center, ...left.map((n) => n.ref), ...right.map((n) => n.ref)].map((r) => {
    const n = byRef[r], p = pos[r];
    const isCenter = r === cw.center;
    const pole = poleOf(r);
    const g = svg("g", { class: "node" + (isCenter ? " center" : ""), transform: `translate(${p.x},${p.y})` });
    g.append(svg("circle", { r: isCenter ? 10 : 7, class: n.label ? `filled ${pole > 0 ? "pos" : "neg"}${n.status === "hypothesis" ? " hyp" : ""}` : "hollow" }));
    const text = r.replace("-", "−") + (n.label && !isCenter ? "  " + trunc(n.label, 38) : "");
    if (isCenter) g.append(svg("text", { x: 0, y: -18, "text-anchor": "middle", class: "center-label" }, text));
    else g.append(svg("text", { x: p.x < 550 ? -12 : 12, y: 4, "text-anchor": p.x < 550 ? "end" : "start", class: n.label ? "lab" : "unlab" }, text));
    g.append(svg("title", {}, `${r}${n.label ? ": " + n.label : " (unlabelled)"} · click to recentre`));
    g.addEventListener("click", () => { location.hash = `#/x/${r}`; });
    return g;
  });
  const graph = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "crossword", role: "img", "aria-label": `Neighbourhood of ${cw.center}` },
    svg("text", { x: 395, y: 20, "text-anchor": "end", class: "colhead" }, "inputs (feed it)"),
    svg("text", { x: 705, y: 20, class: "colhead" }, "outputs (it feeds)"),
    ...edges, ...nodes);

  const center = byRef[cw.center];
  const rows = [...left, ...right].map((n) => h("tr", {},
    h("td", {}, n.side === "in" ? "feeds it" : "it feeds"),
    h("td", {}, h("a", { class: "ref", href: `#/x/${n.ref}` }, n.ref.replace("-", "−"))),
    h("td", { class: "num" }, weightScore[n.ref] != null ? weightScore[n.ref].toFixed(1) : "link"),
    h("td", { class: "small" }, n.label || h("span", { class: "muted" }, "unlabelled"), " ", chip(n.status)),
    h("td", {}, h("a", { class: "small navlink", href: `#/n/${baseRef(n.ref)}` }, "card"))));
  setView(
    h("div", { class: "neuron-head" }, h("h2", {}, `Crossword: ${cw.center.replace("-", "−")}`),
      h("a", { class: "navlink", href: `#/n/${baseRef(cw.center)}` }, "open card"),
      h("a", { class: "navlink", href: `#/x/${baseRef(cw.center)}${poleOf(cw.center) > 0 ? "-" : "+"}` }, "other pole")),
    h("p", { class: "small" }, center.label ? center.label : h("span", { class: "muted" }, "This pole is unlabelled."), " ", chip(center.status)),
    section("Neighbourhood",
      h("p", { class: "small muted" }, "Strongest weight links of this pole. Green edges drive, red suppress; thickness = strength; dashed = links we recorded. Filled cells are labelled. Click a cell to recentre."),
      h("div", { class: "graph-wrap" }, graph)),
    section("Cells", h("table", { class: "compact" },
      h("tr", {}, h("th", {}, ""), h("th", {}, "pole"), h("th", {}, "score"), h("th", {}, "label"), h("th", {}, "")), rows)),
  );
}

// ---- steer: several neurons at once, vanilla side by side ----------------------------------

const STEER_KEY = "lab-steer-variants";

function steerVariants() {
  try {
    const v = JSON.parse(store(STEER_KEY));
    if (Array.isArray(v) && v.length) return v;
  } catch {}
  return [{ name: "A", mode: "clamp", neurons: [] }];
}

function saveSteerVariants(v) { store(STEER_KEY, JSON.stringify(v)); }

// From a neuron page: add it to the first variant and open the steer page.
function addToSteer(ref, strength = 2) {
  const v = steerVariants();
  if (!v[0].neurons.some((n) => n.neuron === ref)) v[0].neurons.push({ neuron: ref, strength });
  saveSteerVariants(v);
  location.hash = "#/steer";
}

function specText(v) {
  return `${v.mode} ` + v.neurons.map((n) => `${n.neuron} ${n.strength > 0 ? "+" : ""}${n.strength}`).join(", ");
}

async function showSteer() {
  let variants = steerVariants();
  const prompts = promptPicker("lab-steer-prompts");
  const num = (id, value, attrs = {}) => h("input", { type: "number", value: store(`lab-steer-${id}`) || value, style: "width:72px", ...attrs });
  const samples = num("samples", 4, { min: 1, max: 16 });
  const tokens = num("tokens", 60, { min: 1, max: 512 });
  const temperature = num("temperature", 0.8, { min: 0, max: 2, step: 0.1 });
  const topP = num("top_p", 0.95, { min: 0.05, max: 1, step: 0.05 });
  const seed = num("seed", 0, { min: 0 });
  const steerPrompt = h("input", { type: "checkbox", checked: store("lab-steer-prompt-tokens") !== "0" });
  const variantBox = h("div", {});
  const out = h("div", {});
  let lists = {};
  try { lists = await (await fetch("/api/lists")).json(); } catch {}

  const commit = () => { saveSteerVariants(variants); renderVariants(); };

  function renderVariants() {
    variantBox.replaceChildren(...variants.map((v, vi) => {
      const rows = v.neurons.map((n, i) => {
        const val = h("input", { type: "number", value: n.strength, step: 0.5, style: "width:72px" });
        const slider = h("input", { type: "range", min: -8, max: 8, step: 0.5, value: Math.max(-8, Math.min(8, n.strength)) });
        slider.oninput = () => { n.strength = +slider.value; val.value = slider.value; saveSteerVariants(variants); };
        val.onchange = () => { n.strength = +val.value || 0; slider.value = Math.max(-8, Math.min(8, n.strength)); saveSteerVariants(variants); };
        return h("div", { class: "neuron-row" }, refLink(n.neuron), slider, val,
          h("button", { class: "small", title: "remove", onclick: () => { v.neurons.splice(i, 1); commit(); } }, "×"));
      });
      const addInput = h("input", { placeholder: "e.g. L3/N844", style: "width:120px" });
      const add = () => {
        const m = REF_RE.exec(addInput.value);
        if (!m) return toast(`Not a neuron: ${addInput.value}`);
        v.neurons.push({ neuron: `L${m[1]}/N${m[2]}`, strength: 2 });
        commit();
      };
      addInput.addEventListener("keydown", (e) => { if (e.key === "Enter") add(); });
      const listSel = h("select", {}, h("option", { value: "" }, "load list…"),
        Object.keys(lists).sort().map((name) => h("option", { value: name }, `${name} (${lists[name].length})`)));
      listSel.onchange = () => {
        const l = lists[listSel.value];
        if (!l) return;
        v.neurons = l.map((n) => ({ neuron: `L${n.layer}/N${n.index}`, strength: n.strength }));
        commit();
      };
      return h("div", { class: "variant" },
        h("div", { class: "variant-head" },
          h("input", { class: "name", value: v.name, oninput: (e) => { v.name = e.target.value; saveSteerVariants(variants); } }),
          h("select", { onchange: (e) => { v.mode = e.target.value; saveSteerVariants(variants); } },
            h("option", { value: "clamp", selected: v.mode === "clamp" }, "clamp"),
            h("option", { value: "add", selected: v.mode === "add" }, "add")),
          h("span", { class: "spacer" }),
          h("button", { class: "small", onclick: () => { variants.splice(vi + 1, 0, { ...structuredClone(v), name: `${v.name}′` }); commit(); } }, "dup"),
          h("button", { class: "small", onclick: () => { variants.splice(vi, 1); if (!variants.length) variants = [{ name: "A", mode: "clamp", neurons: [] }]; commit(); } }, "×")),
        rows.length ? rows : h("div", { class: "empty" }, "No neurons yet: add one here, or use “steer” on a neuron page."),
        h("div", { class: "variant-foot" }, addInput, h("button", { onclick: add }, "Add"), listSel,
          h("button", {
            onclick: (e) => busy(e.target, async () => {
              const name = prompt("List name", v.name);
              if (!name) return;
              const body = v.neurons.map((n) => { const m = REF_RE.exec(n.neuron); return { layer: +m[1], index: +m[2], strength: n.strength }; });
              lists = await (await fetch(`/api/lists/${encodeURIComponent(name)}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
              toast(`Saved list “${name}”`);
              commit();
            }),
          }, "Save as list")));
    }));
  }

  const run = (btn) => busy(btn, async () => {
    const list = await prompts.selected();
    if (!list.length) return toast("Tick at least one prompt");
    for (const [k, el] of [["samples", samples], ["tokens", tokens], ["temperature", temperature], ["top_p", topP], ["seed", seed]]) store(`lab-steer-${k}`, el.value);
    store("lab-steer-prompt-tokens", steerPrompt.checked ? "1" : "0");
    const active = variants.filter((v) => v.neurons.length);
    out.replaceChildren(h("p", { class: "loading" }, "Generating…"));
    const blocks = [];
    for (const p of list) {
      const r = await lab("generate", {
        prompt: p, variants: active, n_samples: Math.max(1, Math.min(16, +samples.value || 1)),
        max_new_tokens: Math.max(1, Math.min(512, +tokens.value || 60)), temperature: +temperature.value,
        top_p: Math.max(0.05, Math.min(1, +topP.value || 0.95)), seed: Math.max(0, +seed.value || 0), steer_prompt: steerPrompt.checked,
      });
      blocks.push(h("div", {}, h("h3", {}, `“${p}…”`), ...r.samples.map((s) => {
        const van = s.columns[0].pieces.join("");
        return h("div", { class: "sample" },
          h("div", { class: "sample-head" }, `seed ${s.seed} · shared sampling noise across columns · dimmed = same as vanilla`),
          h("div", { class: "out-grid" }, s.columns.map((c, i) => h("div", { class: "out" },
            h("h3", {}, h("span", {}, c.name), c.text_id ? h("a", { class: "small navlink", href: `#/t/${c.text_id}` }, `#${c.text_id}`) : null),
            i ? h("div", { class: "small muted" }, specText(active[i - 1])) : h("div", { class: "small muted" }, "no steering"),
            steeredCell(c.pieces.join(""), van, i === 0)))));
      })));
      out.replaceChildren(...blocks);
    }
  });

  setView(
    section("Steer",
      h("p", { class: "small muted" },
        "Generate vanilla and steered continuations side by side. Strength is × the neuron's scale (positive or negative by sign); clamp sets the neuron at every token, add adds to it; 0 with clamp = ablate. Every output is stored in the corpus."),
      h("h3", {}, "Prompts"), prompts.el,
      h("div", { class: "row", style: "margin-top:8px" },
        h("label", { class: "small muted" }, "samples ", samples), h("label", { class: "small muted" }, "tokens ", tokens),
        h("label", { class: "small muted" }, "temperature ", temperature), h("label", { class: "small muted" }, "top-p ", topP),
        h("label", { class: "small muted" }, "seed ", seed),
        h("label", { class: "small muted check" }, steerPrompt, " steer prompt tokens too"))),
    section("Variants", variantBox,
      h("div", { class: "row" },
        h("button", { onclick: () => { variants.push({ name: String.fromCharCode(65 + variants.length % 26), mode: "clamp", neurons: [] }); commit(); } }, "+ Variant"),
        h("button", { class: "primary", onclick: (e) => run(e.target) }, "Generate"))),
    out,
  );
  renderVariants();
}

// ---- live: follow each other's work ---------------------------------------------------------

const live = { last: null };
const actorName = (a) => (a === "claude" ? "Claude" : a === "user" ? "You" : a);

function activityItem(e) {
  return h("div", { class: "list-item small" },
    h("div", { class: "row" }, h("span", { class: `chip actor-${e.actor}` }, actorName(e.actor)),
      h("span", { class: "muted" }, e.created.slice(11)),
      ...e.refs.map((r) => refLink(r)), ...e.text_ids.slice(0, 4).map((t) => h("a", { href: `#/t/${t}` }, `#${t}`))),
    h("div", {}, e.summary));
}

function renderPresence(p) {
  const el = $("presence");
  const c = p && p.claude;
  el.replaceChildren(...(c ? [h("span", { class: "chip actor-claude" }, "Claude"), " on ",
    h("a", { href: c.view }, c.view.replace(/^#\/n\//, "").replace(/^#\/?$/, "home") || "home"),
    h("span", { class: "muted" }, ` since ${c.since.slice(11, 16)}`)] : []));
}

async function poll() {
  try {
    const r = await lab("activity", live.last == null ? { limit: 1 } : { since: live.last, limit: 50 });
    renderPresence(r.presence);
    if (live.last == null) live.last = r.last_id;
    else if (r.events.length) {
      live.last = r.events[r.events.length - 1].id;
      await onEvents(r.events);
    }
  } catch {}
  setTimeout(poll, 2500);
}

// Claude's actions: say what happened, and redraw the part of this page they touched.
async function onEvents(events) {
  if (events.some((e) => ["set_label", "hypothesize", "run_test"].includes(e.op))) await refreshLabels();
  const others = events.filter((e) => e.actor !== "user");
  if (!others.length) return;
  const last = others[others.length - 1];
  toast(`${actorName(last.actor)} ${last.summary}` + (others.length > 1 ? ` (+${others.length - 1} more)` : ""), 7000);
  // celebrate Claude's breakthroughs too: the biggest one in this batch
  let best = 0, why = "";
  for (const e of others) {
    const m = e.op === "set_label" && /status (tested|confident)/.exec(e.summary);
    const level = m ? STATUS_RANK[m[1]] : e.op === "run_test" && e.summary.includes(": supported") ? 1 : 0;
    if (level > best) { best = level; why = `${actorName(e.actor)}: ${e.summary}`; }
  }
  if (best) setTimeout(() => celebrate(best, why.length > 120 ? why.slice(0, 119) + "…" : why), 400);
  const hash = decodeURIComponent(location.hash.slice(1));
  if (current && hash.startsWith("/n/") && others.some((e) => e.refs.includes(current.ref))) await reloadCard();
  else if (hash === "" || hash === "/") await showHome(true);
  else if (hash === "/texts" && others.some((e) => e.text_ids.length)) await showTexts();
}

// ---- init ---------------------------------------------------------------------------

async function init() {
  $("search").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const q = e.target.value.trim();
    if (!q) return;
    const m = REF_RE.exec(q);
    location.hash = m ? `#/n/L${m[1]}/N${m[2]}` : `#/search/${encodeURIComponent(q)}`;
  });
  window.addEventListener("hashchange", route);
  try {
    const info = await (await fetch("/api/info")).json();
    const sizes = info.layer_sizes && new Set(info.layer_sizes).size > 1
      ? `${info.n_layers} layers · ${Math.min(...info.layer_sizes)}–${Math.max(...info.layer_sizes)}/layer (${info.total_neurons.toLocaleString()} neurons)`
      : `${info.n_layers} × ${info.n_neurons} neurons`;
    $("model-info").textContent = `${info.model} · ${sizes}`;
  } catch {}
  await refreshLabels();
  route();
  poll();
}

init();
