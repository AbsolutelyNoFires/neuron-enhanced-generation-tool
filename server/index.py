"""Reference index: per neuron and pole, the strongest firings over a sample of real text.

Gives each neuron a robust scale (the K_SCALE-th strongest document peak), its top examples
overall and per corpus source (web, books, code, …), and a random sample of typical firings
(document peaks between 0.3 and 0.6 of the scale). Built once per model and corpus in a
background thread; ~1M tokens take about 20 seconds.
"""
import gzip
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

TOP_K = 24        # examples kept per neuron and pole (one per document)
K_SCALE = 8       # the scale is the K_SCALE-th strongest document peak
K_SOURCE = 6      # examples kept per neuron, pole and source
K_TYPICAL = 8     # typical firings kept per neuron and pole
TYPICAL_BAND = (0.3, 0.6)       # document peak / scale
TYPICAL_TOKENS = 4_000_000      # the typical sample is drawn from this many tokens
MAX_LEN = 512     # tokens per document
MIN_LEN = 32
BATCH = int(os.environ.get("NEG_INDEX_BATCH", "32"))


class ReferenceIndex:
    def __init__(self, engine, corpus_path, out_dir, target_tokens=1_000_000, tag=""):
        self.engine = engine
        self.corpus_path = Path(corpus_path)
        self.dir = Path(out_dir) / (f"{engine.name}-{tag}" if tag else engine.name)
        self.target_tokens = target_tokens
        self.state = "missing"
        self.progress = 0.0
        self.tokens = None      # flat uint32 token array
        self.offsets = None     # doc start offsets, len n_docs + 1
        self.top = None         # {"pos"/"neg": {"val","doc","at"}: (L, K, N) arrays}
        self.by_source = None   # same, (S, L, K_SOURCE, N)
        self.typical = None     # same, (L, K_TYPICAL, N)
        self.doc_source = None  # source id per document
        self.sources = ["web"]
        if (self.dir / "top.npz").exists():
            self._load()

    # ---- building --------------------------------------------------------------

    def build_in_background(self):
        if self.state in ("ready", "building"):
            return
        self.state = "building"
        threading.Thread(target=self._build_safely, daemon=True).start()

    def _build_safely(self):
        try:
            self._build()
            self._load()
        except Exception as e:  # surfaced through status()
            self.state = f"failed: {e}"

    def _documents(self):
        """(token ids, source name) per document from JSONL or JSONL.GZ ({"text": ..., "source": ...})."""
        total = 0
        max_len = min(MAX_LEN, self.engine.ctx)
        opener = gzip.open if self.corpus_path.suffix == ".gz" else open
        with opener(self.corpus_path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                ids = self.engine.encode_ids(d["text"], max_len=max_len)
                if len(ids) < MIN_LEN:
                    continue
                yield ids, d.get("source", "web")
                total += len(ids)
                if total >= self.target_tokens:
                    return

    @staticmethod
    def _empty(*shape):
        return {"val": torch.full(shape, float("nan"), device="cuda"),
                "doc": torch.full(shape, -1, dtype=torch.int32, device="cuda"),
                "at": torch.zeros(shape, dtype=torch.int16, device="cuda")}

    @staticmethod
    def _merge(t, key, val, doc_ids, at, k):
        """Keep the k best of the current entries plus a batch's (B, N) candidates; key orders them."""
        cur = torch.nan_to_num(t["key"] if "key" in t else t["val"], nan=float("-inf"))
        allk = torch.cat([cur, key])
        keep = allk.topk(k, dim=0).indices
        t["val"] = torch.cat([t["val"], val]).gather(0, keep)
        t["doc"] = torch.cat([t["doc"], doc_ids[:, None].expand(-1, val.shape[1])]).gather(0, keep)
        t["at"] = torch.cat([t["at"], at.to(torch.int16)]).gather(0, keep)
        if "key" in t:
            t["key"] = allk.gather(0, keep)

    @torch.no_grad()
    def _build(self):
        e = self.engine
        L, N = e.n_layers, e.n_neurons
        sizes = e.layer_sizes
        docs, names = [], []
        for ids, name in self._documents():
            docs.append(ids)
            names.append(name)
        sources = sorted(set(names))
        src_of = torch.tensor([sources.index(n) for n in names], dtype=torch.int8)
        S = len(sources)
        # one source per batch where possible (cheap per-source merges), similar lengths within it
        order = sorted(range(len(docs)), key=lambda i: (src_of[i].item(), len(docs[i])))
        top = {p: [self._empty(TOP_K, sizes[li]) for li in range(L)] for p in ("pos", "neg")}
        by_src = {p: [[self._empty(K_SOURCE, sizes[li]) for li in range(L)] for _ in range(S)] for p in ("pos", "neg")}
        t0 = time.time()

        def run(batches, capture, share):
            for b, batch in enumerate(batches):
                ids, valid = self._batch(docs, batch)
                e.analyse(ids, lambda li, act, gate, rms_inv: capture(li, act, valid, batch))
                self.progress = share[0] + share[1] * (b + 1) / len(batches)

        def doc_peaks(act, valid, sign):
            s = torch.where(valid[:, :, None], act.float() * sign, torch.tensor(float("-inf"), device="cuda"))
            return s.max(dim=1)  # (B, n_li) values and positions

        def capture_top(li, act, valid, batch):
            doc_ids = torch.tensor(batch, dtype=torch.int32, device="cuda")
            srcs = src_of[batch].cuda()
            for p, sign in (("pos", 1.0), ("neg", -1.0)):
                val, at = doc_peaks(act, valid, sign)
                self._merge(top[p][li], val, val, doc_ids, at, TOP_K)
                for si in srcs.unique().tolist():
                    m = (srcs == si)[:, None]
                    v = torch.where(m, val, torch.tensor(float("-inf"), device="cuda"))
                    self._merge(by_src[p][si][li], v, v, doc_ids, at, K_SOURCE)

        batches = [order[b:b + BATCH] for b in range(0, len(order), BATCH)]
        run(batches, capture_top, (0.0, 0.8))

        # typical firings: a random sample of document peaks inside the band, from the first
        # TYPICAL_TOKENS of the (shuffled) corpus
        scale = {p: [torch.nan_to_num(top[p][li]["val"][K_SCALE - 1], nan=0.0).clamp_min(1e-3) for li in range(L)]
                 for p in top}
        typ = {p: [dict(self._empty(K_TYPICAL, sizes[li]),
                        key=torch.full((K_TYPICAL, sizes[li]), float("-inf"), device="cuda"))
                   for li in range(L)] for p in ("pos", "neg")}
        subset, total = [], 0
        for i, d in enumerate(docs):
            if total >= TYPICAL_TOKENS:
                break
            subset.append(i)
            total += len(d)
        subset.sort(key=lambda i: len(docs[i]))
        lo, hi = TYPICAL_BAND

        def capture_typical(li, act, valid, batch):
            doc_ids = torch.tensor(batch, dtype=torch.int32, device="cuda")
            for p, sign in (("pos", 1.0), ("neg", -1.0)):
                val, at = doc_peaks(act, valid, sign)
                rel = val / scale[p][li]
                inside = (rel >= lo) & (rel < hi)
                key = torch.where(inside, torch.rand_like(val), torch.tensor(float("-inf"), device="cuda"))
                self._merge(typ[p][li], key, torch.where(inside, val, torch.tensor(float("nan"), device="cuda")),
                            doc_ids, at, K_TYPICAL)

        run([subset[b:b + BATCH] for b in range(0, len(subset), BATCH)], capture_typical, (0.8, 0.2))

        fill = {"val": float("nan"), "doc": -1, "at": 0}

        def pad_to_n(x, k):
            if x.shape[1] == N:
                return x
            out = torch.full((x.shape[0], N), fill[k], dtype=x.dtype, device=x.device)
            out[:, :x.shape[1]] = x
            return out

        def stack(ts):  # list over layers of {"val","doc","at"} → {k: (L, K, N) numpy}
            return {k: torch.stack([pad_to_n(t[k], k) for t in ts]).cpu().numpy() for k in ("val", "doc", "at")}

        arrays = {}
        for p in ("pos", "neg"):
            for k, v in stack(top[p]).items():
                arrays[f"{p}_{k}"] = v
            for k, v in stack(typ[p]).items():
                arrays[f"typ_{p}_{k}"] = v
            per = [stack(by_src[p][si]) for si in range(S)]
            for k in ("val", "doc", "at"):
                arrays[f"src_{p}_{k}"] = np.stack([x[k] for x in per])
        for k in list(arrays):
            if k.endswith("_val"):
                arrays[k] = arrays[k].astype(np.float16)
        flat = np.concatenate([np.asarray(d, dtype=np.uint32) for d in docs])
        offsets = np.cumsum([0] + [len(d) for d in docs]).astype(np.int64)
        self.dir.mkdir(parents=True, exist_ok=True)
        np.savez(self.dir / "tokens.npz", tokens=flat, offsets=offsets, source=src_of.numpy())
        np.savez(self.dir / "top.npz", **arrays)
        counts = {s: 0 for s in sources}
        for n, d in zip(names, docs):
            counts[n] += len(d)
        (self.dir / "meta.json").write_text(json.dumps({
            "corpus": str(self.corpus_path), "docs": len(docs), "tokens": int(offsets[-1]),
            "sources": sources, "tokens_per_source": counts,
            "seconds": round(time.time() - t0, 1), "top_k": TOP_K, "k_scale": K_SCALE,
            "k_source": K_SOURCE, "k_typical": K_TYPICAL, "typical_band": TYPICAL_BAND}))

    def _batch(self, docs, batch):
        """Right-padded ids and a validity mask (position 0 skipped) for a list of doc indices."""
        e = self.engine
        T = max(len(docs[i]) for i in batch)
        ids = torch.full((len(batch), T), e.eos, dtype=torch.long)
        valid = torch.zeros((len(batch), T), dtype=torch.bool)
        for r, i in enumerate(batch):
            ids[r, :len(docs[i])] = torch.tensor(docs[i])
            valid[r, 1:len(docs[i])] = True  # skip position 0; right padding is causal-safe
        return ids.cuda(), valid.cuda()

    # ---- reading ----------------------------------------------------------------

    def _load(self):
        z = np.load(self.dir / "tokens.npz")
        self.tokens, self.offsets = z["tokens"], z["offsets"]
        self.doc_source = z["source"] if "source" in z else np.zeros(len(self.offsets) - 1, dtype=np.int8)
        t = np.load(self.dir / "top.npz")
        keys = ("val", "doc", "at")
        self.top = {p: {k: t[f"{p}_{k}"] for k in keys} for p in ("pos", "neg")}
        self.by_source = ({p: {k: t[f"src_{p}_{k}"] for k in keys} for p in ("pos", "neg")}
                          if "src_pos_val" in t else None)
        self.typical = ({p: {k: t[f"typ_{p}_{k}"] for k in keys} for p in ("pos", "neg")}
                        if "typ_pos_val" in t else None)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.sources = self.meta.get("sources", ["web"])
        pos = torch.from_numpy(np.nan_to_num(self.top["pos"]["val"][:, K_SCALE - 1].astype(np.float32), nan=0.0))
        neg = torch.from_numpy(np.nan_to_num(self.top["neg"]["val"][:, K_SCALE - 1].astype(np.float32), nan=0.0))
        what = "C4" if self.sources == ["web"] else ", ".join(self.sources)
        self.engine.set_scales(pos, neg, f"reference index: {self.meta['tokens']:,} tokens of {what}, "
                                         f"scale = {K_SCALE}th strongest document peak")
        docs = [self.tokens[self.offsets[d]:self.offsets[d + 1]].tolist()
                for d in range(0, len(self.offsets) - 1, max(1, (len(self.offsets) - 1) // 16))][:16]
        self.engine.measure_rms([self.engine.tok.decode(d) for d in docs])
        self.state = "ready"

    def status(self):
        out = {"state": self.state, "progress": round(self.progress, 3)}
        if self.state == "ready":
            out.update(self.meta)
        return out

    def examples(self, layer, index, pole, k=10, context=24, source=None, typical=False):
        """Real-text examples for a neuron's pole, with the firing token marked: the strongest
        overall, the strongest within one source, or a random sample of typical firings."""
        if self.state != "ready":
            return []
        p = "pos" if pole > 0 else "neg"
        if typical:
            if self.typical is None:
                return []
            t = {key: v[layer, :, index] for key, v in self.typical[p].items()}
        elif source is not None:
            if self.by_source is None or source not in self.sources:
                return []
            si = self.sources.index(source)
            t = {key: v[si, layer, :, index] for key, v in self.by_source[p].items()}
        else:
            t = {key: v[layer, :, index] for key, v in self.top[p].items()}
        dec = self.engine.tok.decode
        out = []
        for j in range(len(t["val"])):
            if len(out) == k:
                break
            doc, val = int(t["doc"][j]), float(t["val"][j])
            if doc < 0 or not np.isfinite(val):
                continue
            at = int(t["at"][j])
            start = int(self.offsets[doc])
            toks = self.tokens[start:int(self.offsets[doc + 1])].tolist()
            out.append({
                "act": val * (1 if pole > 0 else -1),
                "doc": doc, "pos": at, "source": self.sources[int(self.doc_source[doc])],
                "before": dec(toks[max(0, at - context):at]),
                "token": dec(toks[at:at + 1]),
                "after": dec(toks[at + 1:at + 1 + context // 3]),
            })
        if typical:
            out.sort(key=lambda x: -abs(x["act"]))
        return out

    def source_peaks(self, layer, index, pole):
        """Per source, this pole's strongest document peak (raw activation magnitude)."""
        if self.state != "ready" or self.by_source is None:
            return {}
        p = "pos" if pole > 0 else "neg"
        v = self.by_source[p]["val"][:, layer, 0, index].astype(np.float32)
        return {s: float(x) for s, x in zip(self.sources, v) if np.isfinite(x)}
