"""Model engine: loads the LLM, steers MLP neurons, samples with shared noise, and runs
the analyses (activations, neighbours by weight, attribution on a text, output effects).

A neuron is one channel of the MLP's hidden activation, silu(gate) * up, i.e. the
input to down_proj. Steering edits that value for chosen rows of a batch, so vanilla
and steered continuations run side by side in one forward pass.
"""
import os
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# A local copy of Qwen/Qwen3.5-0.8B-Base; its folder name keys the database, index and calibration files.
DEFAULT_MODEL = os.environ.get("NEG_MODEL", str(Path.home() / "Qwen-Qwen3.5-0.8B-Base"))

# Seed prompts for provisional calibration, used until the reference index exists.
CALIB_PROMPTS = [
    "The history of the city begins",
    "def parse_config(path):\n",
    "Breaking news:",
    "Dear Sarah,\n\nI hope",
    "The recipe calls for",
    "Q: What is the derivative of",
    "Once upon a time",
    "在北京的一个早上，",
    "User reviews:\n1.",
    "The patient presented with",
    "SELECT name, COUNT(*) FROM",
    "In 1847, the expedition",
]

EDIT_MODES = {"clamp": 0, "add": 1, "scale": 2}


def _sample(logits, gumbel, temperature, top_p):
    """Gumbel-max sampling; rows sharing `gumbel` noise make common-random-number comparisons."""
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_p < 1:
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(-1)
        sorted_logits[probs.cumsum(-1) - probs > top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return (logits + gumbel).argmax(-1)


def norm_gain(norm):
    """An RMSNorm's per-channel gain: Qwen3.5 scales by 1 + weight, Llama-style norms by weight."""
    w = norm.weight.float()
    return 1.0 + w if type(norm).__name__.startswith("Qwen3_5") else w


def norm_eps(norm):
    return norm.eps if hasattr(norm, "eps") else norm.variance_epsilon


def mlp_in_norm(layer):
    """RMSNorm immediately before the MLP: pre_feedforward_layernorm (Gemma) or post_attention_layernorm."""
    return layer.pre_feedforward_layernorm if hasattr(layer, "pre_feedforward_layernorm") else layer.post_attention_layernorm


def regime(gate, act):
    """Sign regime as gate×up; up's sign follows from act = act_fn(gate) * up."""
    up_pos = (act > 0) == (gate > 0)
    return f"{'+' if gate > 0 else '−'}×{'+' if up_pos else '−'}"


def _eos_ids(model, tok, text_config):
    ids = []
    for val in (tok.eos_token_id, getattr(model.config, "eos_token_id", None),
                getattr(text_config, "eos_token_id", None)):
        if isinstance(val, int):
            ids.append(val)
        elif isinstance(val, (list, tuple)):
            ids.extend(int(x) for x in val if isinstance(x, int))
    return sorted(set(ids)) or [0]


class Engine:
    def __init__(self, model_path, data_dir):
        self.name = Path(model_path).name
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self.text_config = (
            self.model.config.get_text_config()
            if hasattr(self.model.config, "get_text_config")
            else self.model.config
        )
        self.backbone = (
            self.model.model.language_model
            if hasattr(self.model.model, "language_model")
            else self.model.model
        )
        self.layers = self.backbone.layers
        self.n_layers = len(self.layers)
        self.layer_sizes = [l.mlp.down_proj.in_features for l in self.layers]
        self.n_neurons = max(self.layer_sizes)
        self.valid_neurons = torch.zeros(self.n_layers, self.n_neurons, dtype=torch.bool, device="cuda")
        for li, n in enumerate(self.layer_sizes):
            self.valid_neurons[li, :n] = True
        self.hidden_size = self.text_config.hidden_size
        self.logit_cap = getattr(self.text_config, "final_logit_softcapping", None)
        self.has_post_mlp_norm = any(hasattr(l, "post_feedforward_layernorm") for l in self.layers)
        self.has_ple = any(hasattr(l, "post_per_layer_input_norm") for l in self.layers)
        self.layer_scalars = [
            float(l.layer_scalar.item()) if hasattr(l, "layer_scalar") else 1.0
            for l in self.layers
        ]
        cfg_types = getattr(self.text_config, "layer_types", None)
        self.layer_types = []
        for li, l in enumerate(self.layers):
            if hasattr(l, "linear_attn"):
                t = "linear"
            elif cfg_types and li < len(cfg_types):
                t = cfg_types[li].removesuffix("_attention")
                if getattr(getattr(l, "self_attn", None), "is_kv_shared_layer", False):
                    t += " (shared KV)"
            else:
                t = "full"
            self.layer_types.append(t)
        self.eos_ids = _eos_ids(self.model, self.tok, self.text_config)
        self.eos = self.tok.eos_token_id if isinstance(self.tok.eos_token_id, int) else self.eos_ids[0]
        self._eos_tensor = torch.tensor(self.eos_ids, dtype=torch.long, device="cuda")
        self.bos = self.tok.bos_token_id if isinstance(self.tok.bos_token_id, int) else None
        # Models with a distinct BOS token whose tokenizer doesn't auto-prepend it (e.g. Gemma 4)
        # require <bos> at position 0 as an attention sink for coherent predictions and generation.
        self.prepend_bos = (
            self.bos is not None
            and self.bos not in self.eos_ids
            and not getattr(self.tok, "add_bos_token", False)
        )
        self.ctx = getattr(self.text_config, "max_position_embeddings", None) or 1 << 30
        self.lock = threading.Lock()

        self._edits = {}  # layer -> (rows, neuron idx, values, modes)
        self._steer_prompt = True
        self._in_prompt = False
        self._capture = None  # fn(layer, act, gate, rms_inv) during analysis passes
        self._grad_keep = None  # fn(layer, act) during gradient-attribution passes
        self._full = False    # also keep up, attention outputs, PLE, post-MLP rms and the embedding
        self._gate, self._up, self._attn, self._ple = {}, {}, {}, {}
        self._rms_inv, self._post_mlp_rms_inv = {}, {}
        self._embed = None
        self.backbone.embed_tokens.register_forward_hook(self._keep("_embed"))
        for li, layer in enumerate(self.layers):
            if hasattr(layer, "pre_feedforward_layernorm"):
                # Gemma-style 4-norm block: post_attention_layernorm is the attention residual write
                layer.post_attention_layernorm.register_forward_hook(self._keep("_attn", li))
            else:
                attn = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
                attn.register_forward_hook(self._keep("_attn", li))
            mlp_in_norm(layer).register_forward_pre_hook(self._make_norm_hook(li, "_rms_inv", mlp_in_norm(layer)))
            if hasattr(layer, "post_feedforward_layernorm"):
                layer.post_feedforward_layernorm.register_forward_pre_hook(
                    self._make_norm_hook(li, "_post_mlp_rms_inv", layer.post_feedforward_layernorm, full_only=True)
                )
            if hasattr(layer, "post_per_layer_input_norm"):
                layer.post_per_layer_input_norm.register_forward_hook(self._keep("_ple", li))
            layer.mlp.gate_proj.register_forward_hook(self._make_gate_hook(li))
            layer.mlp.up_proj.register_forward_hook(self._keep("_up", li))
            layer.mlp.down_proj.register_forward_pre_hook(self._make_hook(li))

        self.scale_source = "provisional: max/min over the model's own samples"
        self.max_pos, self.min_neg = self._calibration(Path(data_dir))
        self.rms_typ = torch.ones(self.n_layers, device="cuda")
        self.post_mlp_rms_typ = torch.ones(self.n_layers, device="cuda")
        self.measure_rms(["\n".join(CALIB_PROMPTS)])

    # ---- hooks -------------------------------------------------------------

    def _keep(self, attr, li=None):
        """Forward hook that stores a module's output during full analysis passes."""
        def hook(module, args, out):
            if self._capture is not None and self._full:
                out = out[0] if isinstance(out, tuple) else out
                if li is None:
                    setattr(self, attr, out)
                else:
                    getattr(self, attr)[li] = out
        return hook

    def _make_norm_hook(self, li, attr, norm, full_only=False):
        eps = norm_eps(norm)

        def hook(module, args):
            if self._capture is not None and (not full_only or self._full):
                x = args[0].float()
                getattr(self, attr)[li] = torch.rsqrt(x.pow(2).mean(-1) + eps)
        return hook

    def _make_gate_hook(self, li):
        def hook(module, args, out):
            if self._capture is not None:
                self._gate[li] = out
        return hook

    def _make_hook(self, li):
        def hook(module, args):
            x = args[0]
            if self._grad_keep is not None:
                self._grad_keep(li, x)
            edit = self._edits.get(li)
            if edit is not None and not (self._in_prompt and not self._steer_prompt):
                rows, idx, vals, modes = edit
                x = x.clone()
                cur = x[rows, :, idx].float()  # (edits, seq)
                v = vals[:, None]
                new = torch.where(modes[:, None] == 0, v.expand_as(cur),
                                  torch.where(modes[:, None] == 1, cur + v, cur * v))
                x[rows, :, idx] = new.to(x.dtype)
            if self._capture is not None:
                self._capture(li, x, self._gate.pop(li, None), self._rms_inv.pop(li, None))
                if not self._full:
                    self._post_mlp_rms_inv.pop(li, None)
            return (x,) if edit is not None else None
        return hook

    # ---- scales ------------------------------------------------------------

    def _calibration(self, data_dir):
        path = data_dir / "calib" / f"{self.name}.pt"
        if path.exists():
            calib = torch.load(path)
        else:
            calib = self._calibrate()
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(calib, path)
        return calib["max_pos"].cuda(), calib["min_neg"].cuda()

    def set_scales(self, scale_pos, scale_neg, source):
        """Adopt reference scales (positive magnitudes per pole) for steering units and ranking."""
        self.max_pos = scale_pos.float().cuda().clamp_min(1e-3)
        self.min_neg = -scale_neg.float().cuda().clamp_min(1e-3)
        self.scale_source = source

    @torch.no_grad()
    def _calibrate(self, per_prompt=4, length=192):
        """Per-neuron max and min over the model's own samples (position 0 excluded)."""
        max_pos = torch.zeros(self.n_layers, self.n_neurons, device="cuda")
        min_neg = torch.zeros_like(max_pos)

        def capture(li, act, gate, rms_inv):
            a = act[:, 1:].float()
            n = a.shape[-1]
            max_pos[li, :n] = torch.maximum(max_pos[li, :n], a.amax(dim=(0, 1)))
            min_neg[li, :n] = torch.minimum(min_neg[li, :n], a.amin(dim=(0, 1)))

        for i, prompt in enumerate(CALIB_PROMPTS):
            ids = self._encode(prompt).expand(per_prompt, -1)
            seeds = [i * 100 + j for j in range(per_prompt)]
            new = self._sample_loop(ids, length, 1.0, 1.0, seeds, group=1)
            self._capture = capture
            try:
                self.backbone(input_ids=torch.cat([ids, new], dim=1), use_cache=False)
            finally:
                self._capture = None
        return {"max_pos": max_pos.clamp_min(1e-3).cpu(), "min_neg": min_neg.clamp_max(-1e-3).cpu()}

    # ---- helpers -----------------------------------------------------------

    def info(self):
        return {
            "model": self.name,
            "n_layers": self.n_layers,
            "n_neurons": self.n_neurons,
            "layer_sizes": self.layer_sizes,
            "total_neurons": sum(self.layer_sizes),
            "layer_types": self.layer_types,
            "calibration": self.scale_source,
        }

    def encode_ids(self, text, max_len=None):
        """Tokenize text into a list of token ids, prepending BOS when required by the model."""
        ids = self.tok(text).input_ids
        if self.prepend_bos and (not ids or ids[0] != self.bos):
            ids = [self.bos] + ids
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def _encode(self, text):
        ids = self.encode_ids(text)
        if not ids or (self.prepend_bos and len(ids) == 1):
            raise ValueError("text is empty")
        if len(ids) > self.ctx:
            raise ValueError(f"text is {len(ids)} tokens; {self.name} reads at most {self.ctx}")
        return torch.tensor([ids], dtype=torch.long, device="cuda")

    def check(self, layer, index):
        if not (0 <= layer < self.n_layers and 0 <= index < self.layer_sizes[layer]):
            raise ValueError(f"no neuron L{layer}/N{index}")

    def pieces(self, toks):
        """Per-token strings that concatenate to the decoded text (handles multi-byte tokens)."""
        out, prev = [], ""
        for i in range(len(toks)):
            text = self.tok.decode(toks[: i + 1])
            out.append(text[len(prev):])
            prev = text
        return out

    def _trim(self, toks):
        for i, t in enumerate(toks):
            if t in self.eos_ids:
                return toks[:i]
        return toks

    def steer_value(self, layer, index, strength):
        """Strength s>0 → s × the neuron's positive scale; s<0 → |s| × its negative scale; 0 → 0."""
        if strength >= 0:
            return strength * self.max_pos[layer, index].item()
        return -strength * self.min_neg[layer, index].item()

    def scale(self, layer, index, pole):
        return self.max_pos[layer, index].item() if pole > 0 else -self.min_neg[layer, index].item()

    def _edit_tensors(self, items):
        """items: [(row, layer, index, value, mode)] → {layer: tensors} for the hook."""
        per_layer = {}
        for row, li, ni, val, mode in items:
            self.check(li, ni)
            per_layer.setdefault(li, []).append((row, ni, float(val), EDIT_MODES[mode]))
        edits = {}
        for li, rows in per_layer.items():
            r, idx, vals, modes = zip(*rows)
            edits[li] = (
                torch.tensor(r, device="cuda"),
                torch.tensor(idx, device="cuda"),
                torch.tensor(vals, device="cuda"),
                torch.tensor(modes, device="cuda"),
            )
        return edits

    # ---- sampling ----------------------------------------------------------

    @torch.no_grad()
    def _sample_loop(self, input_ids, n_new, temperature, top_p, seeds, group):
        """Sample n_new tokens per row. Each run of `group` consecutive rows shares the
        noise stream of one seed, so they differ only through their steering."""
        n_new = max(1, min(n_new, self.ctx - input_ids.shape[1]))  # stay inside the trained context
        gens = [torch.Generator(device="cuda").manual_seed(int(s)) for s in seeds]
        self._in_prompt = True
        try:
            out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        finally:
            self._in_prompt = False
        past, logits = out.past_key_values, out.logits[:, -1].float()
        new = torch.empty(input_ids.shape[0], n_new, dtype=torch.long, device="cuda")
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device="cuda")
        for t in range(n_new):
            u = torch.stack([torch.rand(logits.shape[-1], generator=g, device="cuda") for g in gens])
            gumbel = -torch.log(-torch.log(u.clamp(1e-10, 1 - 1e-7)))
            nxt = _sample(logits, gumbel.repeat_interleave(group, dim=0), temperature, top_p)
            new[:, t] = nxt
            done |= torch.isin(nxt, self._eos_tensor)
            if done.all() or t == n_new - 1:
                return new[:, : t + 1]
            out = self.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1].float()
        return new

    def generate(self, prompt, variants, n_samples, max_new_tokens, temperature, top_p, seed, steer_prompt):
        ids = self._encode(prompt)
        group = 1 + len(variants)
        seeds = [seed + s for s in range(n_samples)]
        items = []
        for v, variant in enumerate(variants, start=1):
            for n in variant["neurons"]:
                self.check(n["layer"], n["index"])
                val = self.steer_value(n["layer"], n["index"], n["strength"])
                items += [(s * group + v, n["layer"], n["index"], val, variant["mode"]) for s in range(n_samples)]
        with self.lock:
            self._edits = self._edit_tensors(items)
            self._steer_prompt = steer_prompt
            try:
                new = self._sample_loop(
                    ids.expand(group * n_samples, -1), max_new_tokens, temperature, top_p, seeds, group
                ).tolist()
            finally:
                self._edits = {}

        names = ["vanilla"] + [v["name"] for v in variants]
        samples = []
        for s in range(n_samples):
            rows = [self._trim(new[s * group + v]) for v in range(group)]
            base = rows[0]
            columns = []
            for name, toks in zip(names, rows):
                diverge = next((i for i, (a, b) in enumerate(zip(toks, base)) if a != b), None)
                if diverge is None and len(toks) != len(base):
                    diverge = min(len(toks), len(base))
                columns.append({"name": name, "pieces": self.pieces(toks), "diverge_at": diverge})
            samples.append({"seed": seeds[s], "columns": columns})
        return {"samples": samples}

    # ---- analysis ----------------------------------------------------------

    @torch.no_grad()
    def analyse(self, ids, capture, edits=(), full=False):
        """One forward pass over ids (batch × seq) with capture(layer, act, gate, rms_inv),
        optionally under edits [(row, layer, index, value, mode)]. With full=True the
        capture can also read self._up, self._attn, self._ple, self._post_mlp_rms_inv and self._embed."""
        with self.lock:
            self._capture, self._full = capture, full
            self._edits = self._edit_tensors(edits) if edits else {}
            self._steer_prompt = True
            try:
                self.backbone(input_ids=ids, use_cache=False)
            finally:
                self._capture, self._full = None, False
                self._edits = {}
                self._gate, self._up, self._attn, self._ple = {}, {}, {}, {}
                self._rms_inv, self._post_mlp_rms_inv = {}, {}
                self._embed = None

    @torch.no_grad()
    def activations(self, text, edits=(), full=False):
        """All neuron activations for one text: ids (T,), act and gate (L, T, N) bf16, rms_inv (L, T).
        Narrower layers (when MLP widths vary) are zero-padded up to N = max(layer_sizes).
        full=True adds up (L, T, N), attn (L, T, d), embed (T, d), plus post_mlp_rms_inv / ple when present."""
        ids = self._encode(text)
        T = ids.shape[1]
        act = torch.zeros(self.n_layers, T, self.n_neurons, dtype=torch.bfloat16, device="cuda")
        gate = torch.zeros_like(act)
        rms_inv = torch.empty(self.n_layers, T, device="cuda")
        out = {"ids": ids[0].tolist(), "act": act, "gate": gate, "rms_inv": rms_inv}
        if full:
            out["up"] = torch.zeros_like(act)
            out["attn"] = torch.empty(self.n_layers, T, self.hidden_size, dtype=torch.bfloat16, device="cuda")
            if self.has_post_mlp_norm:
                out["post_mlp_rms_inv"] = torch.ones(self.n_layers, T, device="cuda")
            if self.has_ple:
                out["ple"] = torch.zeros(self.n_layers, T, self.hidden_size, dtype=torch.bfloat16, device="cuda")

        def capture(li, a, g, r):
            n = a.shape[-1]
            act[li, :, :n], gate[li, :, :n], rms_inv[li] = a[0], g[0], r[0]
            if full:
                out["up"][li, :, :n] = self._up.pop(li)[0]
                out["attn"][li] = self._attn.pop(li)[0]
                if li == 0:
                    out["embed"] = self._embed[0].clone()

        with self.lock:
            self._capture, self._full = capture, full
            self._edits = self._edit_tensors([(0, *e) for e in edits]) if edits else {}
            self._steer_prompt = True
            try:
                self.backbone(input_ids=ids, use_cache=False)
                if full:
                    if self.has_post_mlp_norm:
                        for li, r in self._post_mlp_rms_inv.items():
                            out["post_mlp_rms_inv"][li] = r[0]
                    if self.has_ple:
                        for li, p in self._ple.items():
                            out["ple"][li] = p[0]
            finally:
                self._capture, self._full = None, False
                self._edits = {}
                self._gate, self._up, self._attn, self._ple = {}, {}, {}, {}
                self._rms_inv, self._post_mlp_rms_inv = {}, {}
                self._embed = None
        return out

    def peaks(self, acts, skip_first=True):
        """Per neuron and pole: peak value and position. Returns dict of (L, N) tensors."""
        a = acts["act"].float()
        if skip_first and a.shape[1] > 1:
            a = a[:, 1:]
            off = 1
        else:
            off = 0
        pos_val, pos_at = a.max(dim=1)
        neg_val, neg_at = a.min(dim=1)
        return {"pos_val": pos_val, "pos_at": pos_at + off, "neg_val": neg_val, "neg_at": neg_at + off}

    def logit_gradients(self, ids, pos, direction):
        """Score = final hidden state at `pos` · direction (e.g. W_U[a] − W_U[b], a logit difference).
        Returns the score and, per layer, (act, d score / d act) over all positions, (T, n_li) each:
        their product is each neuron's first-order total effect, through every later path."""
        kept = {}

        def keep(li, x):
            x.retain_grad()
            kept[li] = x

        with self.lock:
            self._grad_keep = keep
            try:
                with torch.enable_grad():
                    out = self.backbone(input_ids=ids, use_cache=False)
                    score = out.last_hidden_state[0, pos].float() @ direction
                    score.backward()
            finally:
                self._grad_keep = None
                self.model.zero_grad(set_to_none=True)
        grads = {li: (x.detach()[0].float(), x.grad[0].float()) for li, x in kept.items()}
        return score.item(), grads

    # ---- weights -------------------------------------------------------------

    def scalar_prod(self, start, end):
        """Product of layer_scalar over layers [start, end)."""
        p = 1.0
        for j in range(start, end):
            p *= self.layer_scalars[j]
        return p

    def mlp_act_and_grad(self, layer, g_val):
        """Value and derivative of layer.mlp.act_fn at scalar pre-activation g_val."""
        act_fn = self.layers[layer].mlp.act_fn
        t = torch.tensor(float(g_val), dtype=torch.float32, requires_grad=True)
        y = act_fn(t)
        y.backward()
        return y.item(), t.grad.item()

    @torch.no_grad()
    def measure_rms(self, texts):
        """Typical 1/RMS of the residual stream at each MLP input (and post-MLP norm if present)."""
        r_in, r_post = [], []
        for t in texts:
            ids = self._encode(t)
            cur_in = torch.ones(self.n_layers, device="cuda")

            def capture(li, a, g, r):
                cur_in[li] = r[0, 1:].mean() if r.shape[1] > 1 else r[0].mean()

            with self.lock:
                self._capture, self._full = capture, self.has_post_mlp_norm
                self._edits = {}
                self._steer_prompt = True
                try:
                    self.backbone(input_ids=ids, use_cache=False)
                    if self.has_post_mlp_norm:
                        cur_post = torch.stack([
                            self._post_mlp_rms_inv[li][0, 1:].mean()
                            if self._post_mlp_rms_inv[li].shape[1] > 1
                            else self._post_mlp_rms_inv[li][0].mean()
                            for li in range(self.n_layers)
                        ])
                        r_post.append(cur_post)
                finally:
                    self._capture, self._full = None, False
                    self._gate, self._up, self._attn, self._ple = {}, {}, {}, {}
                    self._rms_inv, self._post_mlp_rms_inv = {}, {}
                    self._embed = None
            r_in.append(cur_in)
        self.rms_typ = torch.stack(r_in).mean(0)
        if self.has_post_mlp_norm:
            self.post_mlp_rms_typ = torch.stack(r_post).mean(0)

    def _read_weights(self, layer):
        """Gate and up input weights of a layer with the pre-MLP RMSNorm gain folded in, (n_li, d)."""
        mlp = self.layers[layer].mlp
        gain = norm_gain(mlp_in_norm(self.layers[layer]))
        return mlp.gate_proj.weight.float() * gain, mlp.up_proj.weight.float() * gain

    def _write_weights(self, layer, post_rms_inv=None):
        """MLP output write matrix (d, n_li). If the block has post_feedforward_layernorm, folds in
        its gain and either the exact per-position `post_rms_inv` or the typical scale."""
        w = self.layers[layer].mlp.down_proj.weight.float()  # (d, n_li)
        if hasattr(self.layers[layer], "post_feedforward_layernorm"):
            gain = norm_gain(self.layers[layer].post_feedforward_layernorm)
            r = self.post_mlp_rms_typ[layer] if post_rms_inv is None else post_rms_inv
            w = w * (gain * r)[:, None]
        return w

    @torch.no_grad()
    def input_weights(self, layer, index):
        """Direct-path weights from every neuron in layers < layer into (layer, index):
        {src_layer: (gate_w (n_src,), up_w (n_src,))}."""
        wg, wu = self._read_weights(layer)
        g, u = wg[index] * self.rms_typ[layer], wu[index] * self.rms_typ[layer]
        return {src: (g @ self._write_weights(src) * self.scalar_prod(src, layer),
                      u @ self._write_weights(src) * self.scalar_prod(src, layer))
                for src in range(layer)}

    @torch.no_grad()
    def output_weights(self, layer, index):
        """Direct-path weights from (layer, index) into every neuron of layers > layer:
        {dst_layer: (gate_w (n_dst,), up_w (n_dst,))}."""
        w = self._write_weights(layer)[:, index]
        out = {}
        for dst in range(layer + 1, self.n_layers):
            wg, wu = self._read_weights(dst)
            s = self.rms_typ[dst] * self.scalar_prod(layer, dst)
            out[dst] = ((wg @ w) * s, (wu @ w) * s)
        return out

    @torch.no_grad()
    def output_tokens(self, layer, index, k=20):
        """Tokens this neuron directly promotes when positive / when negative (logit lens on its write)."""
        w = self._write_weights(layer)[:, index] * self.scalar_prod(layer, self.n_layers) * norm_gain(self.backbone.norm)
        logits = self.model.get_output_embeddings().weight.float() @ w
        decode = lambda ids: [self.tok.decode([i]) for i in ids]
        return {"when_pos": decode(logits.topk(k).indices.tolist()),
                "when_neg": decode((-logits).topk(k).indices.tolist())}
