"""Lab operations shared by the web UI and the MCP. Each returns plain JSON-able dicts.

Neuron references are strings like "L3/N844" or, with a pole, "L3/N844+" / "L3/N3415-".
Activations are reported raw ("act") and relative to the neuron's reference scale for
that pole ("rel": 1.0 ≈ its 8th-strongest document peak in the reference corpus).
"""
import re
import statistics

import torch

from .engine import norm_eps, norm_gain, regime
from .store import pole_key

NEUTRAL_PROMPT = "The committee met on Tuesday to discuss"
FIRE_REL, FIRE_ABS, FIRE_CAP = 0.25, 0.15, 400  # what counts as a stored firing
HIT_REL = 0.15                                  # a fire text counts as firing at ≥ this rel
FA_FRACTION = 0.5                               # a near-miss/control is a false alarm at ≥ this × the fire median

_REF = re.compile(r"^\s*L?(\d+)\s*[/:, ]\s*N?(\d+)\s*([+-]|pos|neg)?\s*$", re.I)


def parse_pole(p):
    if p in (1, "+", "pos", "positive", "1", "+1"):
        return 1
    if p in (-1, "-", "−", "neg", "negative", "-1"):
        return -1
    raise ValueError(f"pole must be + or -, got {p!r}")


def parse_ref(ref, need_pole=False):
    """'L3/N844+' → (3, 844, 1); pole is None if absent."""
    m = _REF.match(str(ref).replace("−", "-"))
    if not m:
        raise ValueError(f"neuron reference should look like L3/N844 or L3/N844+, got {ref!r}")
    pole = parse_pole(m.group(3).lower()) if m.group(3) else None
    if need_pole and pole is None:
        raise ValueError(f"{ref!r} needs a pole: add + or - (e.g. L3/N844+)")
    return int(m.group(1)), int(m.group(2)), pole


def nid(layer, index, pole=None):
    return f"L{layer}/N{index}" + ("" if pole is None else "+" if pole > 0 else "-")


class Lab:
    def __init__(self, engine, store, index):
        self.e, self.s, self.ix = engine, store, index

    # ---- helpers ---------------------------------------------------------------

    def _ref(self, ref, need_pole=False):
        layer, index, pole = parse_ref(ref, need_pole)
        self.e.check(layer, index)
        return layer, index, pole

    def _labels(self, keys):
        return self.s.neuron_labels(list(keys))

    @staticmethod
    def _label_of(rows, layer, index, pole):
        r = rows.get((layer, index))
        if not r:
            return {}
        out = {}
        k = pole_key(pole)
        if r.get(f"label_{k}"):
            out["label"] = r[f"label_{k}"]
            out["status"] = r.get(f"status_{k}") or "guess"
        elif r.get(f"hyp_{k}"):  # no saved label: show the best hypothesis on this pole
            h = r[f"hyp_{k}"]
            out["label"] = h["statement"]
            out["status"] = "hypothesis"
            out["verdict"] = h["status"]
            out["hypothesis_id"] = h["id"]
        if r.get("bookmarked"):
            out["bookmarked"] = True
        return out

    @staticmethod
    def _ctx(pieces, pos, before=12, after=4):
        return "".join(pieces[max(0, pos - before):pos]) + "[[" + pieces[pos] + "]]" + "".join(pieces[pos + 1:pos + 1 + after])

    def _firings(self, acts):
        """Strong firings per neuron and pole, sorted by rel within each pole."""
        p = self.e.peaks(acts)
        N = self.e.n_neurons
        out = []
        for pole, val, at, scale in ((1, p["pos_val"], p["pos_at"], self.e.max_pos),
                                     (-1, -p["neg_val"], p["neg_at"], -self.e.min_neg)):
            rel = val / scale
            ok = (rel >= FIRE_REL) & (val >= FIRE_ABS) & self.e.valid_neurons
            n = min(FIRE_CAP, int(ok.sum()))
            if n == 0:
                continue
            top = torch.where(ok, rel, torch.full_like(rel, -1.0)).flatten().topk(n)
            li, ni = top.indices // N, top.indices % N
            pos = at[li, ni]
            a = acts["act"][li, pos, ni].float()
            g = acts["gate"][li, pos, ni].float()
            for row in zip(li.tolist(), ni.tolist(), pos.tolist(), a.tolist(), top.values.tolist(), g.tolist()):
                l_, n_, pos_, a_, r_, g_ = row
                out.append((l_, n_, pole, pos_, a_, r_, regime(g_, a_)))
        return out

    def _show_firings(self, firings, pole, pieces, top):
        rows = [f for f in firings if f[2] == pole][:top]
        labels = self._labels((f[0], f[1]) for f in rows)
        return [{"neuron": nid(l, n, pole), "rel": round(r, 2), "act": round(a, 3), "regime": rg,
                 "pos": pos, "context": self._ctx(pieces, pos), **self._label_of(labels, l, n, pole)}
                for l, n, _, pos, a, r, rg in rows]

    def _store_text(self, kind, text, source, meta, acts=None):
        acts = acts or self.e.activations(text)
        firings = self._firings(acts)
        tid = self.s.add_text(kind, text, source, meta or {}, len(acts["ids"]), firings)
        return tid, acts, firings

    def _norm_variant(self, v, i):
        neurons = []
        for n in v.get("neurons", []):
            if "neuron" in n:
                layer, index, _ = self._ref(n["neuron"])
            else:
                layer, index = int(n["layer"]), int(n["index"])
                self.e.check(layer, index)
            neurons.append({"layer": layer, "index": index, "strength": float(n.get("strength", 1.0))})
        return {"name": v.get("name") or f"variant {i + 1}", "mode": v.get("mode", "clamp"), "neurons": neurons}

    def _edits(self, edits):
        """[{"neuron": "L2/N644", "mode": "clamp"|"add"|"scale", "strength": x}] → engine edits.
        clamp/add strength is in scale units (as in steering); scale strength is a factor."""
        out = []
        for ed in edits or []:
            layer, index, _ = self._ref(ed["neuron"])
            mode = ed.get("mode", "clamp")
            if mode not in ("clamp", "add", "scale"):
                raise ValueError("edit mode must be clamp, add or scale")
            s = float(ed.get("strength", 0.0))
            val = s if mode == "scale" else self.e.steer_value(layer, index, s)
            out.append((layer, index, val, mode))
        return out

    # ---- activity: the shared feed of who did what ----------------------------------

    LOGGED = {"analyze_text", "save_prompt", "contrast", "trace", "at_token", "explain", "neighbours",
              "output_tokens", "generate", "steer_ladder", "set_label", "hypothesize", "add_test_texts",
              "run_test", "link", "journal_add"}

    def record(self, actor, op, args, result):
        """Log a completed operation in the activity feed (never raises). Claude's presence
        follows the neurons it works on."""
        if op not in self.LOGGED:
            return None
        try:
            summary, refs, text_ids = self._describe(op, args, result or {})
            if actor == "claude" and refs:
                self.s.set_presence("claude", f"#/n/{refs[0]}")
            return self.s.add_event(actor, op, summary, refs, text_ids)
        except Exception:
            return None

    def _describe(self, op, a, r):
        refs, tids = [], []

        def ref(x):
            try:
                l, n, _ = parse_ref(x)
                refs.append(nid(l, n))
            except (ValueError, TypeError):
                pass
            return str(x).replace("-", "−") if str(x).endswith("-") else str(x)

        def short(t, n=60):
            t = (t or "").replace("\n", " ")
            return t[:n] + ("…" if len(t) > n else "")

        if op == "analyze_text":
            tids.append(r.get("text_id"))
            s = f"analyzed text #{r.get('text_id')}: “{short(a.get('text'))}”"
        elif op == "save_prompt":
            tids.append(r.get("text_id"))
            s = f"saved prompt “{short(a.get('text'))}”"
        elif op == "contrast":
            tids += [r.get("text_a_id"), r.get("text_b_id")]
            s = f"contrasted “{short(a.get('text_a'), 40)}” with “{short(a.get('text_b'), 40)}”"
        elif op == "trace":
            tids.append(r.get("text_id"))
            s = f"traced {', '.join(ref(x) for x in a.get('neurons') or [])} on “{short(a.get('text'))}”"
            if a.get("edits"):
                s += " with " + ", ".join(f"{ref(e['neuron'])} {e.get('mode', 'clamp')} {e.get('strength', 0)}" for e in a["edits"])
        elif op == "at_token":
            s = f"looked at what fires on “{r.get('token', '')}” in “{short(a.get('text'))}”"
        elif op == "explain":
            s = f"asked who drove {ref(a.get('neuron'))} at “{short(r.get('context'), 70)}”"
        elif op == "neighbours":
            s = f"looked at the {'inputs' if a.get('direction', 'in') == 'in' else 'outputs'} of {ref(a.get('neuron'))}"
        elif op == "output_tokens":
            s = f"looked at the output tokens of {ref(a.get('neuron'))}"
        elif op == "generate":
            variants = a.get("variants") or []
            for v in variants:
                for n in v.get("neurons", []):
                    ref(n.get("neuron") or f"L{n.get('layer')}/N{n.get('index')}")
            tids += [c.get("text_id") for smp in r.get("samples", []) for c in smp["columns"]]
            s = f"generated on “{short(a.get('prompt'), 40)}”: vanilla + {len(variants)} variant(s) × {len(r.get('samples', []))} seed(s)"
        elif op == "steer_ladder":
            s = (f"ran a steering ladder for {ref(a.get('neuron'))} on "
                 + ", ".join(f"“{short(p['prompt'], 30)}”" for p in r.get("prompts", [])) + f", strengths {r.get('strengths')}")
        elif op == "set_label":
            pole = parse_ref(a["neuron"])[2]
            side = "" if pole is None else ("+ " if pole > 0 else "− ")
            bits = []
            if a.get("label") is not None:
                bits.append(f"{side}label “{a['label']}”")
            if a.get("status") is not None:
                bits.append(f"{side}status {a['status']}")
            if a.get("notes") is not None:
                bits.append("edited notes")
            if a.get("bookmarked") is not None:
                bits.append("bookmarked" if a["bookmarked"] else "removed bookmark")
            s = f"updated {ref(a['neuron'])}: " + "; ".join(bits)
        elif op == "hypothesize":
            s = f"added hypothesis #{r['hypothesis_id']} on {ref(r['neuron'])}: “{short(a.get('statement'), 80)}”"
            if r.get("texts_added"):
                s += f" with {r['texts_added']} test texts"
        elif op == "add_test_texts":
            h = self.s.hypothesis(a["hypothesis_id"])
            ref(nid(h["layer"], h["neuron"], h["pole"]))
            s = f"added {r.get('added')} test text(s) to hypothesis #{a['hypothesis_id']}"
        elif op == "run_test":
            s = f"ran hypothesis #{a['hypothesis_id']} on {ref(r['neuron'])}: {r.get('summary')}"
        elif op == "link":
            s = f"linked {ref(r['src'])} {r['kind']} {ref(r['dst'])}"
        elif op == "journal_add":
            for x in a.get("refs") or []:
                ref(x)
            s = f"wrote in the journal: “{short(a.get('body'), 100)}”"
        else:
            s = op
        return s, refs, [t for t in tids if t]

    def activity(self, limit=30, since=None):
        """Where each collaborator is looking, and what each did (newest first, or after `since`)."""
        return {"presence": self.s.presence, "last_id": self.s.last_event_id(),
                "events": self.s.events(since, limit)}

    def set_view(self, view, source="user"):
        """Report which page a collaborator is on (the web UI calls this on navigation)."""
        self.s.set_presence(source, view)
        return {"ok": True}

    # ---- overview ----------------------------------------------------------------

    def overview(self):
        """Start-of-session summary: model, index, notebook stats, bookmarks, open work, recent journal."""
        neurons = self.s.list_neurons()
        brief = lambda r: {"neuron": nid(r["layer"], r["neuron"]), "label_pos": r["label_pos"],
                           "label_neg": r["label_neg"], "status_pos": r["status_pos"],
                           "status_neg": r["status_neg"], "bookmarked": bool(r["bookmarked"])}
        open_h = [h for n in neurons for h in self.s.hypotheses_for(n["layer"], n["neuron"])
                  if h["status"] in ("open", "mixed")]
        return {
            "model": self.e.info(),
            "reference_index": self.ix.status(),
            "stats": self.s.stats(),
            "bookmarks": [brief(r) for r in neurons if r["bookmarked"]],
            "recent_neurons": [brief(r) for r in neurons[:15]],
            "open_hypotheses": [{"id": h["id"], "neuron": nid(h["layer"], h["neuron"], h["pole"]),
                                 "statement": h["statement"], "status": h["status"]} for h in open_h],
            "recent_journal": self.s.journal(limit=8),
            "presence": self.s.presence,
            "recent_activity": self.s.events(limit=12),
        }

    # ---- text exploration --------------------------------------------------------

    def analyze_text(self, text, source="user", kind="pasted", note=None, top=15):
        """Store a text (or reuse an identical stored one) and report which neurons fired most
        strongly at each pole."""
        existing = self.s.find_text(text, ("pasted", "prompt"))
        if existing:
            t = self.get_text(existing, top)
            return {"text_id": existing, "existing": True, "n_tokens": t["n_tokens"],
                    "top_pos": t["top_pos"], "top_neg": t["top_neg"]}
        tid, acts, firings = self._store_text(kind, text, source, {"note": note} if note else {})
        pieces = self.e.pieces(acts["ids"])
        return {"text_id": tid, "n_tokens": len(acts["ids"]), "n_firings": len(firings),
                "top_pos": self._show_firings(firings, 1, pieces, top),
                "top_neg": self._show_firings(firings, -1, pieces, top)}

    def save_prompt(self, text, source="user"):
        """Keep a prompt in the corpus (kind 'prompt') so it can be picked instead of retyped."""
        if not text.strip():
            raise ValueError("prompt is empty")
        existing = self.s.find_text(text, ("prompt",))
        if existing:
            return {"text_id": existing, "existing": True}
        tid, _, _ = self._store_text("prompt", text, source, {})
        return {"text_id": tid}

    def contrast(self, text_a, text_b, top=12, source="user"):
        """Neurons that fire on text A but not B, and vice versa, at each pole."""
        ids = {}
        rel = {}
        pieces = {}
        where = {}
        for key, text in (("a", text_a), ("b", text_b)):
            tid, acts, _ = self._store_text("pasted", text, source, {"note": f"contrast {key}"})
            p = self.e.peaks(acts)
            ids[key] = tid
            pieces[key] = self.e.pieces(acts["ids"])
            rel[key] = {1: (p["pos_val"] / self.e.max_pos).clamp_min(0),
                        -1: (p["neg_val"] / self.e.min_neg).clamp_min(0)}
            where[key] = {1: p["pos_at"], -1: p["neg_at"]}
        out = {"text_a_id": ids["a"], "text_b_id": ids["b"]}
        N = self.e.n_neurons
        for pole in (1, -1):
            diff = rel["a"][pole] - rel["b"][pole]
            for side, sign, own in (("a_only", 1, "a"), ("b_only", -1, "b")):
                masked = torch.where(self.e.valid_neurons, diff * sign, torch.full_like(diff, float("-inf")))
                t = masked.flatten().topk(top)
                keys = [divmod(i, N) for i in t.indices.tolist()]
                labels = self._labels(keys)
                out[f"{side}_{pole_key(pole)}"] = [
                    {"neuron": nid(l, n, pole), "rel_a": round(rel["a"][pole][l, n].item(), 2),
                     "rel_b": round(rel["b"][pole][l, n].item(), 2),
                     "context": self._ctx(pieces[own], where[own][pole][l, n].item()),
                     **self._label_of(labels, l, n, pole)}
                    for l, n in keys]
        return out

    def trace(self, text, neurons, edits=None, compact=True, source="claude"):
        """Per-token activations of watched neurons, optionally also under edits (ablate/force/scale
        other neurons) to measure causal effects. compact=True returns only the strongest tokens.
        The text is kept in the corpus (kind 'probe' unless already stored) and the trace is
        remembered on each watched neuron, so both collaborators see it in its history."""
        watch = [self._ref(r)[:2] for r in neurons]
        base = self.e.activations(text)
        engine_edits = self._edits(edits)
        edited = self.e.activations(text, edits=engine_edits) if engine_edits else None
        pieces = self.e.pieces(base["ids"])
        text_id = self.s.find_text(text, ("pasted", "prompt", "probe", "test", "generated"))
        if text_id is None:
            text_id, _, _ = self._store_text("probe", text, source, {"note": "traced"}, acts=base)
        out = {"text_id": text_id, "n_tokens": len(pieces), "edits": edits or [], "neurons": []}
        for layer, index in watch:
            a = base["act"][layer, :, index].float()
            entry = {"neuron": nid(layer, index), "scale_pos": round(self.e.scale(layer, index, 1), 3),
                     "scale_neg": round(self.e.scale(layer, index, -1), 3)}

            def summary(x):
                y = x[1:] if len(x) > 1 else x
                return {"peak_pos": round(y.max().item(), 3), "peak_neg": round(y.min().item(), 3),
                        "sum_pos": round(y.clamp_min(0).sum().item(), 3),
                        "sum_neg": round(y.clamp_max(0).sum().item(), 3)}

            entry["normal"] = summary(a)
            if edited is not None:
                entry["edited"] = summary(edited["act"][layer, :, index].float())
            body = a[1:] if len(a) > 1 else a
            off = 1 if len(a) > 1 else 0
            at_pos, at_neg = int(body.argmax()) + off, int(body.argmin()) + off
            entry["peaks"] = {"pos": {"pos": at_pos, "context": self._ctx(pieces, at_pos, 10, 4)},
                              "neg": {"pos": at_neg, "context": self._ctx(pieces, at_neg, 10, 4)}}
            effect = {"edits": edits, "normal": entry["normal"], "edited": entry["edited"]} if edited is not None else None
            self.s.add_trace(source, text_id, layer, index, entry["normal"]["peak_pos"], entry["normal"]["peak_neg"],
                             entry["peaks"]["pos"]["context"], entry["peaks"]["neg"]["context"], effect)
            g = base["gate"][layer, :, index].float()
            order = range(len(pieces))
            if compact:
                order = sorted(order, key=lambda i: -abs(a[i].item()))[:10]
            entry["tokens"] = [
                {"pos": i, "act": round(a[i].item(), 3), "regime": regime(g[i].item(), a[i].item()),
                 **({"edited": round(edited["act"][layer, i, index].item(), 3)} if edited is not None else {}),
                 **({"context": self._ctx(pieces, i, 8, 3)} if compact else {"text": pieces[i]})}
                for i in order]
            out["neurons"].append(entry)
        return out

    def labels(self):
        """Every pole with a saved label or a (non-refuted) hypothesis: {"L3/N844": {"pos": {...}, "neg": {...}}}."""
        out = {}
        for (l, n), row in self.s.all_labels().items():
            entry = {k: self._label_of({(l, n): row}, l, n, p) for k, p in (("pos", 1), ("neg", -1))}
            entry = {k: v for k, v in entry.items() if v.get("label")}
            if entry:
                out[nid(l, n)] = entry
        return out

    def neuron_texts(self, neuron, limit=40):
        """Texts this neuron has been traced on (by either collaborator, latest first) with its
        peaks there, and the test texts of its hypotheses with their stored scores."""
        layer, index, _ = self._ref(neuron)
        sp, sn = self.e.scale(layer, index, 1), self.e.scale(layer, index, -1)
        traced = [{"text_id": t["text_id"], "actor": t["actor"], "created": t["created"], "kind": t["kind"],
                   "preview": t["preview"], "truncated": t["length"] > 240,
                   "ctx_pos": t["ctx_pos"], "ctx_neg": t["ctx_neg"], "effect": t["effect"],
                   "rel_pos": round(max(0.0, t["peak_pos"]) / sp, 2), "rel_neg": round(max(0.0, -t["peak_neg"]) / sn, 2)}
                  for t in self.s.traces_for(layer, index, limit)]
        tests = []
        for h in self.s.hypotheses_for(layer, index):
            rows = {r["text_id"]: r for r in ((h["result"] or {}).get("rows") or [])}
            tests.append({"hypothesis_id": h["id"], "pole": "+" if h["pole"] > 0 else "-", "statement": h["statement"],
                          "texts": [{"text_id": t["text_id"], "role": t["role"], "note": t["note"],
                                     "preview": t["content"][:240], "rel": rows.get(t["text_id"], {}).get("rel")}
                                    for t in self.s.test_texts(h["id"])]})
        return {"neuron": nid(layer, index), "traced": traced, "tests": tests}

    def at_token(self, text, pos, top=12):
        """Which neurons fire at one token position, per pole, relative to their scales."""
        acts = self.e.activations(text)
        pieces = self.e.pieces(acts["ids"])
        if not 0 <= pos < len(pieces):
            raise ValueError(f"position {pos} is outside the text (0..{len(pieces) - 1})")
        a = acts["act"][:, pos, :].float()
        g = acts["gate"][:, pos, :].float()
        N = self.e.n_neurons
        out = {"pos": pos, "token": pieces[pos], "context": self._ctx(pieces, pos, 16, 6)}
        for pole, scale in ((1, self.e.max_pos), (-1, self.e.min_neg)):
            rel = (a / scale).clamp_min(0)
            rel = torch.where((a.abs() >= FIRE_ABS) & self.e.valid_neurons, rel, torch.zeros_like(rel))
            t = rel.flatten().topk(top)
            keys = [divmod(i, N) for i in t.indices.tolist()]
            labels = self._labels(keys)
            out[f"top_{pole_key(pole)}"] = [
                {"neuron": nid(l, n, pole), "rel": round(r, 2), "act": round(a[l, n].item(), 3),
                 "regime": regime(g[l, n].item(), a[l, n].item()), **self._label_of(labels, l, n, pole)}
                for (l, n), r in zip(keys, t.values.tolist()) if r > 0]
        return out

    def why(self, text=None, pos=None, alternative=None, top=12, text_id=None):
        """Why the model chose the token at `pos` (default: the last) over an alternative (default:
        its strongest rival). Gives the candidates and their probabilities at that point, an exact
        direct split of the logit difference (token embedding, each attention block, each MLP
        neuron), and the firing trail: every neuron's total effect at every earlier token
        (gradient × activation, through all later layers)."""
        if text_id is not None:
            text = self.s.get_text(text_id)["content"]
        if not text:
            raise ValueError("give a text or a text_id")
        ids = self.e._encode(text)
        T = ids.shape[1]
        pos = T - 1 if pos is None else int(pos)
        if not 1 <= pos < T:
            raise ValueError(f"position must be between 1 and {T - 1} (the first token has no prediction)")
        at = pos - 1  # the position whose output predicts the token at `pos`
        acts = self.e.activations(text, full=True)
        pieces = self.e.pieces(acts["ids"])

        # rebuild the final residual at `at` from its parts, then the model's own logits
        L = self.e.n_layers
        parts = [("token embedding", acts["embed"][at].float() * self.e.scalar_prod(0, L))]
        parts += [(f"attention L{k}", acts["attn"][k, at].float() * self.e.scalar_prod(k, L)) for k in range(L)]
        if self.e.has_ple:
            parts += [(f"PLE L{k}", acts["ple"][k, at].float() * self.e.scalar_prod(k, L)) for k in range(L)]
        w_downs = [
            self.e._write_weights(k, post_rms_inv=acts["post_mlp_rms_inv"][k, at] if self.e.has_post_mlp_norm else None)
            * self.e.scalar_prod(k, L)
            for k in range(L)
        ]
        mlp_out = [w_downs[k] @ acts["act"][k, at, :self.e.layer_sizes[k]].float() for k in range(L)]
        resid = sum(x for _, x in parts) + sum(mlp_out)
        norm = self.e.backbone.norm
        rinv = torch.rsqrt(resid.pow(2).mean() + norm_eps(norm))
        gain = norm_gain(norm)
        W_U = self.e.model.get_output_embeddings().weight
        raw_logits = W_U.float() @ (resid * rinv * gain)
        logits = self.e.logit_cap * torch.tanh(raw_logits / self.e.logit_cap) if self.e.logit_cap else raw_logits
        probs = logits.softmax(-1)
        order = probs.argsort(descending=True)
        rank = lambda t: int((order == t).nonzero()[0, 0]) + 1
        dec = lambda t: self.e.tok.decode([t])

        chosen = int(acts["ids"][pos])
        if alternative:
            alt_ids = self.e.tok(alternative, add_special_tokens=False).input_ids
            if not alt_ids:
                raise ValueError("alternative is empty")
            alt = alt_ids[0]
            if alt == chosen and len(alt_ids) > 1:
                alt = alt_ids[1]
        else:
            alt = next(int(t) for t in order[:2].tolist() if t != chosen)
        if alt == chosen:
            raise ValueError("the alternative is the same token as the chosen one")
        direction = W_U[chosen].float() - W_U[alt].float()

        def contrib(x):  # exact share of the logit difference written by residual piece x
            return (x * rinv * gain) @ direction

        blocks = [(name, contrib(x).item()) for name, x in parts]
        blocks += [(f"MLP L{k}", contrib(mlp_out[k]).item()) for k in range(L)]
        N = self.e.n_neurons
        def contrib_cols(w):  # the same, for every neuron's write column of w (d, n_k) at once
            return ((w * (rinv * gain)[:, None]).T @ direction)

        direct = torch.zeros(L, N, device="cuda")
        for k in range(L):
            n_k = self.e.layer_sizes[k]
            direct[k, :n_k] = acts["act"][k, at, :n_k].float() * contrib_cols(w_downs[k])

        def neuron_rows(values, k, with_pos=None):
            mask = self.e.valid_neurons if with_pos is None else self.e.valid_neurons[:, None, :]
            masked = torch.where(mask, values, torch.full_like(values, float("-inf")))
            t = masked.flatten().topk(min(k, int(mask.sum().item())))
            keys = []
            for flat in t.indices.tolist():
                if with_pos is None:
                    keys.append((flat // N, flat % N, at))
                else:
                    li, rem = divmod(flat, with_pos * N)
                    keys.append((li, rem % N, rem // N))
            labels = self._labels({(l, n) for l, n, _ in keys})
            out = []
            for (l, n, p), v in zip(keys, t.values.tolist()):
                a = acts["act"][l, p, n].item()
                sp = 1 if a >= 0 else -1
                out.append({"neuron": nid(l, n, sp), "pos": p, "token": pieces[p],
                            "context": self._ctx(pieces, p, 8, 2), "act": round(a, 3),
                            "rel": round(abs(a) / self.e.scale(l, n, sp), 2), "effect": round(v, 3),
                            **self._label_of(labels, l, n, sp)})
            return out

        score, grads = self.e.logit_gradients(ids, at, direction)
        effect = torch.zeros(L, at + 1, N, device="cuda")
        for k in range(L):
            n_k = self.e.layer_sizes[k]
            effect[k, :, :n_k] = grads[k][0][:at + 1] * grads[k][1][:at + 1]
        if at > 0:
            effect[:, 0] = 0  # position 0 carries outsized activations in every text; leave it out of the trail
        sampled = None
        if text_id is not None:
            meta = self.s.get_text(text_id)["meta"]
            if meta.get("temperature") is not None:
                sampled = {"temperature": meta["temperature"], "top_p": meta.get("top_p"), "seed": meta.get("seed")}
        return {
            "text": text, "pos": pos, "context": self._ctx(pieces, pos, 16, 2),
            "chosen": {"token": dec(chosen), "prob": round(probs[chosen].item(), 4), "rank": rank(chosen)},
            "alternative": {"token": dec(alt), "prob": round(probs[alt].item(), 4), "rank": rank(alt)},
            "candidates": [{"token": dec(t), "prob": round(probs[t].item(), 4)} for t in order[:10].tolist()],
            "logit_diff": round((raw_logits[chosen] - raw_logits[alt]).item(), 3),
            "check": {"from_parts": round(sum(b for _, b in blocks), 3), "from_model": round(score, 3)},
            "sampled": sampled,
            "blocks": [{"source": name, "effect": round(v, 3)} for name, v in blocks],
            "direct_for": neuron_rows(direct, top),
            "direct_against": neuron_rows(-direct, top // 2),
            "trail_for": neuron_rows(effect, top, with_pos=at + 1),
            "trail_against": neuron_rows(-effect, top // 2, with_pos=at + 1),
            "note": "positive effects favour the chosen token over the alternative; 'trail' = gradient × activation "
                    "at every earlier token (total, first-order), 'direct' = exact write into the logit difference",
        }

    def explain(self, text, neuron, pos=None, top=12):
        """Exact direct-path attribution of a neuron's gate and up at one position: how much each
        earlier neuron, each attention block and the token embedding pushed it, here."""
        layer, index, pole = self._ref(neuron)
        acts = self.e.activations(text, full=True)
        a_all = acts["act"][layer, :, index].float()
        if pos is None:
            body = a_all[1:] if len(a_all) > 1 else a_all
            if pole is None:
                pos = int(body.abs().argmax()) + (1 if len(a_all) > 1 else 0)
            else:
                pos = int((body * pole).argmax()) + (1 if len(a_all) > 1 else 0)
        pieces = self.e.pieces(acts["ids"])
        g = acts["gate"][layer, pos, index].float().item()
        u = acts["up"][layer, pos, index].float().item()
        a = a_all[pos].item()
        wg, wu = self.e._read_weights(layer)
        wg, wu = wg[index], wu[index]
        rinv = acts["rms_inv"][layer, pos].item()
        act_val, d_act = self.e.mlp_act_and_grad(layer, g)

        def effect(dg, du):  # first-order change in the neuron's activation
            return d_act * u * dg + act_val * du

        blocks = []
        x = acts["embed"][pos].float() * self.e.scalar_prod(0, layer)
        blocks.append(("token embedding", (wg @ x).item() * rinv, (wu @ x).item() * rinv))
        for k in range(layer + 1):
            x = acts["attn"][k, pos].float() * self.e.scalar_prod(k, layer)
            blocks.append((f"attention L{k}", (wg @ x).item() * rinv, (wu @ x).item() * rinv))
        if self.e.has_ple:
            for k in range(layer):
                x = acts["ple"][k, pos].float() * self.e.scalar_prod(k, layer)
                blocks.append((f"PLE L{k}", (wg @ x).item() * rinv, (wu @ x).item() * rinv))
        N = self.e.n_neurons
        dg_all = torch.zeros(layer, N, device="cuda")
        du_all = torch.zeros(layer, N, device="cuda")
        for k in range(layer):
            n_k = self.e.layer_sizes[k]
            post_r = acts["post_mlp_rms_inv"][k, pos] if self.e.has_post_mlp_norm else None
            w_down = self.e._write_weights(k, post_rms_inv=post_r) * self.e.scalar_prod(k, layer)
            ak = acts["act"][k, pos, :n_k].float()
            dg_k = ak * (wg @ w_down) * rinv
            du_k = ak * (wu @ w_down) * rinv
            blocks.append((f"MLP L{k} (all neurons)", dg_k.sum().item(), du_k.sum().item()))
            dg_all[k, :n_k] = dg_k
            du_all[k, :n_k] = du_k
        eff = effect(dg_all, du_all)
        direction = 1 if a >= 0 else -1
        valid_prev = self.e.valid_neurons[:layer]

        def rows(scores, k):
            if layer == 0:
                return []
            masked = torch.where(valid_prev, scores, torch.full_like(scores, float("-inf")))
            t = masked.flatten().topk(min(k, int(valid_prev.sum().item())))
            keys = [divmod(i, N) for i in t.indices.tolist()]
            labels = self._labels(keys)
            out = []
            for (l, n), flat in zip(keys, t.indices.tolist()):
                src_act = acts["act"][l, pos, n].item()
                sp = 1 if src_act >= 0 else -1
                out.append({"neuron": nid(l, n, sp), "act": round(src_act, 3),
                            "rel": round(abs(src_act) / self.e.scale(l, n, sp), 2),
                            "d_gate": round(dg_all[l, n].item(), 3), "d_up": round(du_all[l, n].item(), 3),
                            "effect": round(eff[l, n].item(), 3), **self._label_of(labels, l, n, sp)})
            return out

        gate_sum = sum(b[1] for b in blocks)
        up_sum = sum(b[2] for b in blocks)
        return {
            "neuron": nid(layer, index, direction), "text_pos": pos, "context": self._ctx(pieces, pos),
            "act": round(a, 3), "rel": round(abs(a) / self.e.scale(layer, index, direction), 2),
            "gate": round(g, 3), "up": round(u, 3), "regime": regime(g, a),
            "check": {"gate_from_parts": round(gate_sum, 3), "up_from_parts": round(up_sum, 3)},
            "note": "effect = first-order change in this neuron's activation; positive pushes it up",
            "blocks": [{"source": name, "d_gate": round(dg, 3), "d_up": round(du, 3),
                        "effect": round(effect(dg, du), 3)} for name, dg, du in blocks],
            "drivers": rows(eff * direction, top),
            "opposers": rows(-eff * direction, top // 2),
        }

    # ---- weights ---------------------------------------------------------------

    def neighbours(self, neuron, direction="in", top=12):
        """Strongest weight-based links for one pole. direction='in': which earlier neurons (at
        their typical activation) drive or suppress this pole. direction='out': which later
        neurons' poles this pole drives or suppresses. Scores are z-scores of gate + up pushes."""
        layer, index, pole = self._ref(neuron, need_pole=True)
        N = self.e.n_neurons
        cands = []  # (layer, pole, dg (n_l,), du (n_l,))
        if direction == "in":
            for src, (vg, vu) in self.e.input_weights(layer, index).items():
                n_src = self.e.layer_sizes[src]
                for s in (1, -1):
                    a = self.e.max_pos[src, :n_src] if s > 0 else self.e.min_neg[src, :n_src]
                    cands.append((src, s, a * vg, a * vu))
        elif direction == "out":
            a = self.e.scale(layer, index, pole) * pole
            for dst, (vg, vu) in self.e.output_weights(layer, index).items():
                for q in (1, -1):
                    cands.append((dst, q, a * vg, a * vu))
        else:
            raise ValueError("direction must be 'in' or 'out'")
        if not cands:
            return {"neuron": nid(layer, index, pole), "direction": direction, "drives": [], "suppresses": []}
        C = len(cands)
        dg = torch.zeros(C, N, device="cuda")
        du = torch.zeros(C, N, device="cuda")
        valid_c = torch.zeros(C, N, dtype=torch.bool, device="cuda")
        for ci, (l_, _, v_g, v_u) in enumerate(cands):
            n_l = v_g.shape[0]
            dg[ci, :n_l], du[ci, :n_l] = v_g, v_u
            valid_c[ci, :n_l] = True
        sg, su = dg[valid_c].std().clamp_min(1e-9), du[valid_c].std().clamp_min(1e-9)
        # the pole whose up sign matters: the target's for 'in', each candidate's for 'out'
        up_sign = torch.tensor([pole if direction == "in" else c[1] for c in cands], device="cuda")[:, None]
        score = dg / sg + up_sign * du / su

        def rows(sc, k):
            masked = torch.where(valid_c, sc, torch.full_like(sc, float("-inf")))
            t = masked.flatten().topk(min(k, int(valid_c.sum().item())))
            out = []
            keys = []
            for flat in t.indices.tolist():
                ci, n = divmod(flat, N)
                keys.append((cands[ci][0], n))
            labels = self._labels(keys)
            for flat, (l, n) in zip(t.indices.tolist(), keys):
                ci = flat // N
                p = cands[ci][1]
                out.append({"neuron": nid(l, n, p), "score": round(score[ci, n].item(), 2),
                            "gate_z": round((dg[ci, n] / sg).item(), 2), "up_z": round((du[ci, n] / su).item(), 2),
                            **self._label_of(labels, l, n, p)})
            return out

        return {"neuron": nid(layer, index, pole), "direction": direction,
                "how": ("inputs at their typical activation; gate_z>0 opens the gate, up_z with this pole's sign "
                        "drives this pole" if direction == "in" else
                        "this pole at its typical activation, projected into later neurons' gate and up"),
                "drives": rows(score, top), "suppresses": rows(-score, max(4, top // 2))}

    def crossword(self, neuron, top=8):
        """The neighbourhood of one pole for the crossword view: strongest weight inputs and
        outputs (drives and suppresses), plus recorded links touching any of these cells."""
        layer, index, pole = self._ref(neuron, need_pole=True)
        center = nid(layer, index, pole)
        ins = self.neighbours(center, "in", top)
        outs = self.neighbours(center, "out", top)
        nodes = {center: {"side": "center"}}
        edges = []
        for side, res in (("in", ins), ("out", outs)):
            for kind in ("drives", "suppresses"):
                for r in res[kind][: top if kind == "drives" else max(3, top // 2)]:
                    nodes.setdefault(r["neuron"], {"side": side})
                    src, dst = (r["neuron"], center) if side == "in" else (center, r["neuron"])
                    edges.append({"src": src, "dst": dst, "score": r["score"], "kind": kind, "source": "weights"})
        refs = set(nodes)
        for l in self.s.all_links():
            src = nid(l["src_layer"], l["src_neuron"], l["src_pole"])
            dst = nid(l["dst_layer"], l["dst_neuron"], l["dst_pole"])
            if src in refs or dst in refs:
                nodes.setdefault(src, {"side": "in"})   # a new cell sits on the side it links from
                nodes.setdefault(dst, {"side": "out"})
                edges.append({"src": src, "dst": dst, "kind": l["kind"], "source": "recorded",
                              "statement": l["statement"], "evidence": l["evidence"]})
        labels = self._labels({parse_ref(r)[:2] for r in nodes})
        out_nodes = []
        for ref, info in nodes.items():
            l, n, p = parse_ref(ref)
            out_nodes.append({"ref": ref, "layer": l, "side": info["side"], **self._label_of(labels, l, n, p)})
        return {"center": center, "nodes": out_nodes, "edges": edges}

    def suggestions(self, top=15, per=8):
        """Next cells to fill: unlabelled poles with strong weight links to several labelled poles."""
        labelled = set()
        for r in self.s.list_neurons():
            for p in (1, -1):
                if r[f"label_{pole_key(p)}"]:
                    labelled.add(nid(r["layer"], r["neuron"], p))
        cand = {}
        for ref in labelled:
            for direction in ("in", "out"):
                for x in self.neighbours(ref, direction, per)["drives"]:
                    if x["neuron"] in labelled:
                        continue
                    c = cand.setdefault(x["neuron"], {"neuron": x["neuron"], "score": 0.0, "via": []})
                    c["score"] += x["score"]
                    c["via"].append({"neuron": ref, "direction": "feeds it" if direction == "in" else "fed by it",
                                     "score": x["score"]})
        ranked = sorted(cand.values(), key=lambda c: (-len(c["via"]), -c["score"]))[:top]
        labels = self._labels({parse_ref(r)[:2] for c in ranked for r in [c["neuron"]] + [v["neuron"] for v in c["via"]]})
        for c in ranked:
            c.update(self._label_of(labels, *parse_ref(c["neuron"])))
            c["score"] = round(c["score"], 1)
            for v in c["via"]:
                v["label"] = self._label_of(labels, *parse_ref(v["neuron"])).get("label")
        return {"labelled_poles": len(labelled), "suggestions": ranked}

    def output_tokens(self, neuron, k=20):
        layer, index, _ = self._ref(neuron)
        return {"neuron": nid(layer, index), **self.e.output_tokens(layer, index, k)}

    # ---- examples and cards ----------------------------------------------------------

    @staticmethod
    def _degenerate(ids):
        """Repetition loops ("cooking baking cooking baking …"): few distinct 3-grams."""
        if len(ids) < 30:
            return False
        grams = {tuple(ids[i:i + 3]) for i in range(len(ids) - 2)}
        return len(grams) / (len(ids) - 2) < 0.5

    def examples(self, neuron, k=8, corpus=None, include_degenerate=False):
        """Strongest examples per pole: real text from the reference index (overall, or within one
        corpus source such as "books" or "code"), a random sample of typical firings (0.3–0.6 of the
        scale), each source's peak, and our own texts (repetition loops left out by default)."""
        layer, index, pole = self._ref(neuron)
        out = {"neuron": nid(layer, index), "sources": self.ix.sources}
        for p in ([pole] if pole else [1, -1]):
            scale = self.e.scale(layer, index, p)
            ours, seen = [], set()
            for f in self.s.neuron_firings(layer, index, p, limit=k * 6):
                t = self.s.get_text(f["text_id"])
                if t["content"] in seen:  # the same text stored for several hypotheses
                    continue
                seen.add(t["content"])
                ids = self.e.encode_ids(t["content"])
                if not include_degenerate and self._degenerate(ids):
                    continue
                pieces = self.e.pieces(ids)
                ours.append({"text_id": f["text_id"], "kind": f["kind"], "rel": round(f["rel"], 2),
                             "act": round(f["act"], 3), "context": self._ctx(pieces, f["pos"]) if f["pos"] < len(pieces) else ""})
                if len(ours) == k:
                    break

            def ref(items, n):  # overlapping book excerpts can repeat a passage: keep each context once
                out, seen = [], set()
                for x in items:
                    context = x["before"] + "[[" + x["token"] + "]]" + x["after"]
                    if context not in seen and len(out) < n:
                        seen.add(context)
                        out.append({"act": round(x["act"], 3), "rel": round(abs(x["act"]) / scale, 2),
                                    "source": x["source"], "context": context})
                return out

            out[pole_key(p)] = {
                "scale": round(scale, 3),
                "reference": ref(self.ix.examples(layer, index, p, k=24, source=corpus), k),
                "typical": [] if corpus else ref(self.ix.examples(layer, index, p, k=8, typical=True), min(k, 6)),
                "source_peaks": {s: round(v / scale, 2) for s, v in self.ix.source_peaks(layer, index, p).items()},
                "ours": ours,
            }
            if corpus:
                out[pole_key(p)]["corpus"] = corpus
        return out

    def neuron_card(self, neuron):
        """Everything known about one neuron: notebook entry, hypotheses and tests, links, journal,
        examples per pole, top weight neighbours per pole, and output-token effects."""
        layer, index, _ = self._ref(neuron)
        base = nid(layer, index)
        row = self.s.neuron(layer, index) or {}
        links = []
        for k in self.s.links_for(layer, index):
            links.append({"id": k["id"], "src": nid(k["src_layer"], k["src_neuron"], k["src_pole"]),
                          "dst": nid(k["dst_layer"], k["dst_neuron"], k["dst_pole"]), "kind": k["kind"],
                          "statement": k["statement"], "evidence": k["evidence"]})
        card = {
            "neuron": base, "layer_type": self.e.layer_types[layer],
            "notebook": {k: row.get(k) for k in ("label_pos", "status_pos", "label_neg", "status_neg", "notes", "updated")},
            "bookmarked": bool(row.get("bookmarked")),
            "hypotheses": [{"id": h["id"], "pole": "+" if h["pole"] > 0 else "-", "statement": h["statement"],
                            "status": h["status"], "summary": (h["result"] or {}).get("summary")}
                           for h in self.s.hypotheses_for(layer, index)],
            "links": links,
            "journal": self.s.journal(limit=10, ref=base),
            "examples": self.examples(base, k=6),
            "inputs": {pole_key(p): self.neighbours(nid(layer, index, p), "in", top=6)["drives"] for p in (1, -1)},
            "output_tokens": self.e.output_tokens(layer, index, 12),
            "texts": self.neuron_texts(base),
        }
        return card

    # ---- generation ----------------------------------------------------------------

    def generate(self, prompt, variants=(), n_samples=1, max_new_tokens=60, temperature=0.8, top_p=0.95,
                 seed=0, steer_prompt=True, source="user", store=True):
        """Vanilla plus steered continuations with shared sampling noise. Each column is stored as
        a text (with its conditions) and analysed unsteered, so it joins our corpus."""
        variants = [self._norm_variant(v, i) for i, v in enumerate(variants)]
        res = self.e.generate(prompt, variants, n_samples, max_new_tokens, temperature, top_p, seed, steer_prompt)
        if store:
            specs = [None] + variants
            for s in res["samples"]:
                for c, spec in zip(s["columns"], specs):
                    meta = {"prompt": prompt, "column": c["name"], "steering": spec, "seed": s["seed"],
                            "temperature": temperature, "top_p": top_p, "max_new_tokens": max_new_tokens,
                            "steer_prompt": steer_prompt, "diverge_at": c["diverge_at"],
                            "note": "firings recorded on the unsteered model"}
                    c["text_id"], _, _ = self._store_text("generated", prompt + "".join(c["pieces"]), source, meta)
        return res

    def steer_ladder(self, neuron, prompts=None, strengths=None, n_samples=None, max_new_tokens=40, seed=0,
                     source="claude"):
        """Dose-response: clamp one neuron at each strength (× its scale for that sign; 0 = ablate)
        on each prompt. Default strengths -8 … +8; default seeds = number of columns ("square").
        Each column reports whether it is identical to vanilla for that seed."""
        layer, index, _ = self._ref(neuron)
        strengths = list(strengths) if strengths is not None else [-8, -4, -2, -1, 0, 1, 2, 4, 8]
        if not 1 <= len(strengths) <= 12:
            raise ValueError("give 1 to 12 strengths")
        n_samples = n_samples or min(16, len(strengths) + 1)
        out = {"neuron": nid(layer, index), "units": "clamp to strength × the neuron's scale for that sign; 0 = ablate",
               "strengths": strengths, "prompts": []}
        for prompt in prompts or [NEUTRAL_PROMPT]:
            variants = [{"name": "ablate" if s == 0 else f"{s:+g}", "mode": "clamp",
                         "neurons": [{"layer": layer, "index": index, "strength": s}]} for s in strengths]
            res = self.generate(prompt, variants, n_samples, max_new_tokens, 0.8, 0.95, seed, True, source)
            out["prompts"].append({"prompt": prompt, "samples": [
                {"seed": s["seed"], "columns": {c["name"]: {"text": "".join(c["pieces"]), "diverge_at": c["diverge_at"],
                                                            "identical": c["name"] != "vanilla" and c["diverge_at"] is None}
                                                for c in s["columns"]}}
                for s in res["samples"]]})
        return out

    # ---- notebook ----------------------------------------------------------------

    def set_label(self, neuron, label=None, status=None, notes=None, bookmarked=None):
        layer, index, pole = self._ref(neuron)
        row = self.s.set_label(layer, index, pole, label, status, notes, bookmarked)
        return {"neuron": nid(layer, index), **{k: row[k] for k in ("label_pos", "status_pos", "label_neg",
                                                                    "status_neg", "notes", "bookmarked")}}

    def hypothesize(self, neuron, statement, texts=None, source="claude"):
        layer, index, pole = self._ref(neuron, need_pole=True)
        hid = self.s.add_hypothesis(layer, index, pole, statement)
        added = self.add_test_texts(hid, texts, source)["added"] if texts else 0
        return {"hypothesis_id": hid, "neuron": nid(layer, index, pole), "texts_added": added}

    def add_test_texts(self, hypothesis_id, texts, source="claude"):
        """texts: [{"text": ..., "role": "fire"|"near_miss"|"control", "note": ...}]"""
        self.s.hypothesis(hypothesis_id)
        for t in texts:
            if t.get("role") not in ("fire", "near_miss", "control"):
                raise ValueError("each test text needs role fire, near_miss or control")
        for t in texts:
            tid, _, _ = self._store_text("test", t["text"], source,
                                         {"hypothesis_id": hypothesis_id, "role": t["role"], "note": t.get("note")})
            self.s.add_test_text(hypothesis_id, tid, t["role"], t.get("note"))
        return {"hypothesis_id": hypothesis_id, "added": len(texts)}

    def get_hypothesis(self, hypothesis_id):
        """A hypothesis with its test texts and the stored result of its latest run."""
        h = self.s.hypothesis(hypothesis_id)
        return {"hypothesis_id": h["id"], "neuron": nid(h["layer"], h["neuron"], h["pole"]),
                "statement": h["statement"], "status": h["status"], "updated": h["updated"],
                "result": h["result"],
                "texts": [{"text_id": t["text_id"], "role": t["role"], "note": t["note"], "text": t["content"]}
                          for t in self.s.test_texts(hypothesis_id)]}

    def run_test(self, hypothesis_id):
        """Score a hypothesis: peak (in scale units) at its pole on every test text, then
        - separation: AUC of fire vs near-miss/control texts (the main criterion);
        - hit rate: fire texts that really fire (rel ≥ HIT_REL);
        - false-alarm rate: near-miss/control texts reaching FA_FRACTION × the median fire text;
        - strength (median fire rel), reported beside the verdict rather than deciding it.
        Supported: AUC ≥ 0.9, hits ≥ 60%, false alarms ≤ 20%. Refuted: AUC < 0.7, or the fire
        texts don't fire (median < HIT_REL). Otherwise mixed."""
        h = self.s.hypothesis(hypothesis_id)
        layer, index, pole = h["layer"], h["neuron"], h["pole"]
        scale = self.e.scale(layer, index, pole)
        rows = []
        for tt in self.s.test_texts(hypothesis_id):
            acts = self.e.activations(tt["content"])
            a = acts["act"][layer, :, index].float() * pole
            body = a[1:] if len(a) > 1 else a
            at = int(body.argmax()) + (1 if len(a) > 1 else 0)
            pieces = self.e.pieces(acts["ids"])
            rows.append({"role": tt["role"], "rel": round(a[at].item() / scale, 2),
                         "act": round(a[at].item() * pole, 3), "context": self._ctx(pieces, at, 8, 3),
                         "note": tt["note"], "text_id": tt["text_id"]})
        fire = [r["rel"] for r in rows if r["role"] == "fire"]
        other = [r["rel"] for r in rows if r["role"] != "fire"]
        result = {"n": len(rows), "rows": sorted(rows, key=lambda r: (r["role"] != "fire", -r["rel"]))}
        if fire and other:
            median = statistics.median(fire)
            hit = sum(x >= HIT_REL for x in fire) / len(fire)
            fa = sum(x >= max(HIT_REL, FA_FRACTION * median) for x in other) / len(other)
            auc = sum((f > o) + 0.5 * (f == o) for f in fire for o in other) / (len(fire) * len(other))
            if auc >= 0.9 and hit >= 0.6 and fa <= 0.2:
                verdict = "supported"
            elif auc < 0.7 or median < HIT_REL:
                verdict = "refuted"
            else:
                verdict = "mixed"
            strength = "strong" if median >= 0.5 else "moderate" if median >= 0.25 else "weak"
            means = {role: round(sum(r["rel"] for r in rows if r["role"] == role) /
                                 max(1, sum(r["role"] == role for r in rows)), 2)
                     for role in ("fire", "near_miss", "control")}
            result.update({"hit_rate": round(hit, 2), "false_alarm_rate": round(fa, 2), "auc": round(auc, 2),
                           "mean_rel": means, "median_fire_rel": round(median, 2), "strength": strength,
                           "verdict": verdict,
                           "summary": f"{verdict}: AUC {auc:.2f}, hits {hit:.0%}, false alarms {fa:.0%}; "
                                      f"{strength} firing ({median:.2f}× scale)"})
        else:
            verdict = "open"
            result["summary"] = "needs both fire texts and near_miss/control texts"
        self.s.save_result(hypothesis_id, verdict, result)
        return {"hypothesis_id": hypothesis_id, "neuron": nid(layer, index, pole),
                "statement": h["statement"], **result}

    def link(self, src, dst, kind, statement=None, evidence=None):
        s = self._ref(src, need_pole=True)
        d = self._ref(dst, need_pole=True)
        lid = self.s.add_link(s, d, kind, statement, evidence)
        return {"link_id": lid, "src": nid(*s), "dst": nid(*d), "kind": kind}

    def journal_add(self, body, refs=None, author="claude"):
        base = []
        for r in refs or []:
            layer, index, _ = self._ref(r)
            base.append(nid(layer, index))
        return {"journal_id": self.s.add_journal(author, body, base)}

    def journal(self, limit=20, neuron=None):
        ref = None
        if neuron:
            layer, index, _ = self._ref(neuron)
            ref = nid(layer, index)
        return {"entries": self.s.journal(limit, ref)}

    def search(self, query, limit=20):
        return self.s.search(query, limit)

    def list_texts(self, kind=None, query=None, limit=30, kinds=None, source=None):
        """Stored texts, newest first. kinds: list of kinds to include (pasted, prompt, probe, test,
        generated); source: 'user' or 'claude'."""
        return {"texts": self.s.list_texts(kind, query, limit, kinds, source)}

    def get_text(self, text_id, top=15, full=True):
        """A stored text with its conditions; with full=True also its tokens and strongest firings."""
        t = self.s.get_text(text_id)
        if not full:
            return t
        pieces = self.e.pieces(self.e.encode_ids(t["content"]))
        firings = [(f["layer"], f["neuron"], f["pole"], f["pos"], f["act"], f["rel"], f["regime"])
                   for f in self.s.text_firings(text_id, limit=2 * FIRE_CAP)]
        return {**t, "pieces": pieces, "top_pos": self._show_firings(firings, 1, pieces, top),
                "top_neg": self._show_firings(firings, -1, pieces, top)}
