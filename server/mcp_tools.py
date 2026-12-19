"""MCP server exposing the lab, so Claude works on the same database and model as the web UI."""
import inspect
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

INSTRUCTIONS = """\
Neuron lab for one LLM (MLP neurons only). Shared with a human working in the web UI: everything
you store here (texts, labels, hypotheses, tests, links, journal) they see, and vice versa.

Start a session with `overview` (bookmarks, open hypotheses, recent journal, where the user is and what
they did lately). During joint work, call `activity` with since=<last_id> to follow the user's actions;
everything you do here shows up live in their browser.

Conventions
- Neuron references: "L3/N844" (layer 3, neuron 844); add a pole for pole-specific calls:
  "L3/N844+" or "L3/N3415-". A neuron's two poles usually mean different things; label them separately.
- Activations: "act" is raw; "rel" is relative to the neuron's reference scale for that pole
  (1.0 ≈ its 8th-strongest document peak over a ~21M-token mixed corpus: web, Wikipedia, books,
  news, forums, dialogue, code, zh/fr/de/es Wikipedia). rel ≥ 0.3 counts as firing in analyses.
- Steering strengths and clamp/add edits are in scale units: +1 = the positive scale, -1 = the
  negative scale, 0 = ablate. Edit mode "scale" multiplies by a factor instead.
- Regime "+×−" = gate open, up negative: the usual source of a negative firing.

The labelling loop that works
1. Spot: analyze_text / contrast on texts; or examples / neuron_card for a neuron.
2. Hypothesize about one pole; add test texts: role "fire" (should fire), "near_miss" (shares
   surface features but not the concept: same words in another sense, sibling categories,
   made-up names), "control" (unrelated). Then run_test. Expect the first label to be revised.
3. steer_ladder: neutral prompt plus a topical prompt. Early/mid neurons often write their topic;
   late neurons usually only shape the next word in a topical context.
4. Crossword: suggestions for the next cells (unlabelled poles linked to several labelled ones);
   crossword / neighbours (direction in/out) around a pole; at_token for what fires on one token;
   explain for who drove a firing on a specific text; trace with edits for causal checks
   (ablate or force a neighbour, watch the target).
5. Record: set_label, link (with evidence), journal_add. Keep labels short; put evidence in notes.
"""


class _Guarded:
    """Lab proxy that turns input mistakes into ToolErrors, whose messages reach the caller
    (the SDK hides the text of any other exception)."""

    def __init__(self, lab):
        self._lab = lab

    def __getattr__(self, name):
        fn = getattr(self._lab, name)

        def call(*args, **kwargs):
            try:
                result = fn(*args, **kwargs)
            except (ValueError, TypeError) as e:
                raise ToolError(str(e)) from e
            except KeyError as e:
                raise ToolError(f"missing field {e}") from e
            # everything done over the MCP is Claude's; it goes into the shared activity feed
            self._lab.record("claude", name, inspect.signature(fn).bind(*args, **kwargs).arguments, result)
            return result
        return call


def build_mcp(get_lab, allowed_hosts):
    from mcp.server.transport_security import TransportSecuritySettings

    mcp = MCPServer(name="neuron-lab", instructions=INSTRUCTIONS)
    L = lambda: _Guarded(get_lab())

    @mcp.tool()
    def overview() -> dict[str, Any]:
        """Session start: model, reference index status, notebook stats, bookmarks, recently edited
        neurons, open hypotheses and the latest journal entries."""
        return L().overview()

    @mcp.tool()
    def activity(limit: int = 30, since: int | None = None) -> dict[str, Any]:
        """What the user (web UI) and Claude have been doing: which page each is on, and recent
        actions (analyses, traces, steering, labels, hypotheses, tests) with what they touched.
        Pass since=<last_id> to get only newer events. Check this before and during joint work."""
        return L().activity(limit, since)

    @mcp.tool()
    def analyze_text(text: str, note: str | None = None, top: int = 15) -> dict[str, Any]:
        """Store a text in the corpus and list the neurons that fired most strongly at each pole,
        with the token where each peaked (marked [[like this]]) and any existing labels."""
        return L().analyze_text(text, source="claude", note=note, top=top)

    @mcp.tool()
    def contrast(text_a: str, text_b: str, top: int = 12) -> dict[str, Any]:
        """Neurons firing on text A but not B, and on B but not A, per pole. Good for 'where does
        the abstract sense live' questions (e.g. 'forged from steel' vs 'a strong argument')."""
        return L().contrast(text_a, text_b, top, source="claude")

    @mcp.tool()
    def trace(text: str, neurons: list[str], edits: list[dict[str, Any]] | None = None,
              compact: bool = True) -> dict[str, Any]:
        """Per-token activations of watched neurons on a text. The text and each neuron's peaks are
        remembered in that neuron's trace history (shared with the user). With edits, also reruns
        under interventions and reports both, for causal tests. Edit format:
        {"neuron": "L2/N644", "mode": "clamp"|"add"|"scale", "strength": float}
        (clamp/add in scale units, 0 = ablate; scale = multiply)."""
        return L().trace(text, neurons, edits, compact)

    @mcp.tool()
    def at_token(text: str, pos: int, top: int = 12) -> dict[str, Any]:
        """Which neurons fire at one token position (0-based, as in trace), per pole, with labels."""
        return L().at_token(text, pos, top)

    @mcp.tool()
    def crossword(neuron: str, top: int = 8) -> dict[str, Any]:
        """The crossword neighbourhood of one pole ("L3/N3415-"): strongest weight inputs and
        outputs (drives/suppresses) as nodes and edges, plus recorded links, with labels."""
        return L().crossword(neuron, top)

    @mcp.tool()
    def suggestions(top: int = 15) -> dict[str, Any]:
        """Next cells to fill: unlabelled poles with strong weight links to several labelled poles,
        listing which labelled neighbours they connect to."""
        return L().suggestions(top)

    @mcp.tool()
    def why(text: str | None = None, text_id: int | None = None, pos: int | None = None,
            alternative: str | None = None, top: int = 12) -> dict[str, Any]:
        """Why the model chose a token (default: the last of the text, or of stored text `text_id`)
        over an alternative (default: its strongest rival; or give one, e.g. " chocolate"). Returns
        the candidates with probabilities at that point (and sampling settings for stored generations),
        an exact direct split of the logit difference into embedding / attention blocks / MLP neurons,
        and the firing trail: each neuron's total effect at every earlier token (gradient × activation)."""
        if text is None and text_id is None:
            raise ToolError("give text or text_id")
        return L().why(text or "", pos, alternative, top, text_id)

    @mcp.tool()
    def explain(text: str, neuron: str, pos: int | None = None, top: int = 12) -> dict[str, Any]:
        """Who drove this neuron on this text: exact split of its gate and up at one position
        (default: its peak; give a pole to pick that pole's peak) into token embedding, each
        attention block and every earlier MLP neuron, ranked by effect on its activation.
        Shows whether a firing is lexical (embedding, early MLPs) or contextual (attention)."""
        return L().explain(text, neuron, pos, top)

    @mcp.tool()
    def neighbours(neuron: str, direction: Literal["in", "out"] = "in", top: int = 12) -> dict[str, Any]:
        """Weight-based crossword neighbours of one pole (e.g. "L3/N3415-"). 'in': earlier neurons
        whose typical firing drives or suppresses this pole. 'out': later neurons' poles that this
        pole drives or suppresses. Includes labels of neighbours we already know."""
        return L().neighbours(neuron, direction, top)

    @mcp.tool()
    def examples(neuron: str, k: int = 8, corpus: str | None = None) -> dict[str, Any]:
        """Examples per pole (or one pole if given). From the reference index (~21M tokens of web,
        Wikipedia, books, news, forums, dialogue, code and zh/fr/de/es Wikipedia): the strongest
        overall, or within one `corpus` source (e.g. "books", "code", "wiki-zh"); a random sample of typical firings (0.3–0.6 of the
        scale); each source's peak (rel). Plus our own stored texts."""
        return L().examples(neuron, k, corpus)

    @mcp.tool()
    def neuron_texts(neuron: str) -> dict[str, Any]:
        """Texts this neuron has been traced on by either collaborator (latest first, with its peak rel
        per pole there), and the test texts of its hypotheses with their scores."""
        return L().neuron_texts(neuron)

    @mcp.tool()
    def output_tokens(neuron: str, k: int = 20) -> dict[str, Any]:
        """Tokens this neuron directly promotes when positive and when negative (logit lens on its
        output). Most informative for late layers."""
        return L().output_tokens(neuron, k)

    @mcp.tool()
    def neuron_card(neuron: str) -> dict[str, Any]:
        """Everything known about a neuron: labels, notes, hypotheses with test summaries, links,
        journal mentions, examples, top weight inputs per pole, output-token effects."""
        return L().neuron_card(neuron)

    @mcp.tool()
    def generate(prompt: str, variants: list[dict[str, Any]] | None = None, n_samples: int = 1,
                 max_new_tokens: int = 60, temperature: float = 0.8, top_p: float = 0.95, seed: int = 0,
                 steer_prompt: bool = True) -> dict[str, Any]:
        """Vanilla plus steered continuations sharing sampling noise (so differences come only from
        steering). Variant format: {"name": "A", "mode": "clamp"|"add",
        "neurons": [{"neuron": "L3/N844", "strength": 2}]}. Every column is stored as a text."""
        return L().generate(prompt, variants or [], n_samples, max_new_tokens, temperature, top_p,
                            seed, steer_prompt, source="claude")

    @mcp.tool()
    def steer_ladder(neuron: str, prompts: list[str] | None = None, strengths: list[float] | None = None,
                     n_samples: int | None = None, max_new_tokens: int = 40, seed: int = 0) -> dict[str, Any]:
        """Dose-response steering of one neuron: clamp it at each strength (× its scale for that
        sign; 0 = ablate) on each prompt. Default strengths -8,-4,-2,-1,0,1,2,4,8; default seeds =
        number of columns. Each cell says whether it is identical to vanilla for that seed (no
        sampled token changed, i.e. a small effect). Late neurons need a topical prompt."""
        return L().steer_ladder(neuron, prompts, strengths, n_samples, max_new_tokens, seed)

    @mcp.tool()
    def save_prompt(text: str) -> dict[str, Any]:
        """Keep a prompt in the shared corpus (kind 'prompt') so the user can pick it in the UI."""
        return L().save_prompt(text, source="claude")

    @mcp.tool()
    def set_label(neuron: str, label: str | None = None,
                  status: Literal["guess", "tested", "confident", "unresolved"] | None = None,
                  notes: str | None = None, bookmarked: bool | None = None) -> dict[str, Any]:
        """Update the notebook. Label and status need a pole ("L3/N844+"); notes and bookmark are
        per neuron. Notes replace the existing notes, so read neuron_card first and extend them."""
        return L().set_label(neuron, label, status, notes, bookmarked)

    @mcp.tool()
    def hypothesize(neuron: str, statement: str, texts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Create a hypothesis about one pole, optionally with test texts
        [{"text": ..., "role": "fire"|"near_miss"|"control", "note": ...}]. Then call run_test."""
        return L().hypothesize(neuron, statement, texts)

    @mcp.tool()
    def add_test_texts(hypothesis_id: int, texts: list[dict[str, Any]]) -> dict[str, Any]:
        """Add test texts to a hypothesis: [{"text": ..., "role": "fire"|"near_miss"|"control", "note": ...}]."""
        return L().add_test_texts(hypothesis_id, texts)

    @mcp.tool()
    def get_hypothesis(hypothesis_id: int) -> dict[str, Any]:
        """A hypothesis with its test texts and the stored result of its latest run (no re-run)."""
        return L().get_hypothesis(hypothesis_id)

    @mcp.tool()
    def run_test(hypothesis_id: int) -> dict[str, Any]:
        """Score a hypothesis on its test texts: per-text peak rel at its pole, hit rate and false-alarm
        rate, AUC of fire vs near_miss+control, firing strength, and a verdict. The verdict rests on
        separation: supported = AUC ≥ 0.9, ≥ 60% of fire texts at rel ≥ 0.15, ≤ 20% of others reaching half
        the fire median; refuted = AUC < 0.7 or fire texts don't fire; else mixed. Strength (strong /
        moderate / weak by median fire rel) is reported beside it."""
        return L().run_test(hypothesis_id)

    @mcp.tool()
    def link(src: str, dst: str, kind: str, statement: str | None = None, evidence: str | None = None) -> dict[str, Any]:
        """Record a relation between two poles, e.g. src "L2/N478+", dst "L3/N3415-", kind "drives",
        with the evidence (weights rank, ablation result)."""
        return L().link(src, dst, kind, statement, evidence)

    @mcp.tool()
    def journal_add(body: str, refs: list[str] | None = None) -> dict[str, Any]:
        """Add a dated journal entry (finding, open question, plan), tagged with neuron references."""
        return L().journal_add(body, refs, author="claude")

    @mcp.tool()
    def journal(limit: int = 20, neuron: str | None = None) -> dict[str, Any]:
        """Recent journal entries, optionally only those mentioning a neuron."""
        return L().journal(limit, neuron)

    @mcp.tool()
    def search(query: str) -> dict[str, Any]:
        """Search labels and notes, hypotheses, journal and stored texts."""
        return L().search(query)

    @mcp.tool()
    def list_texts(kinds: list[Literal["pasted", "prompt", "probe", "test", "generated"]] | None = None,
                   query: str | None = None, source: Literal["user", "claude"] | None = None,
                   limit: int = 30) -> dict[str, Any]:
        """Browse stored texts (newest first) with how they were made. kinds: e.g. ["pasted", "probe"]
        to skip steering output ("generated"); source: who added them."""
        return L().list_texts(None, query, limit, kinds, source)

    @mcp.tool()
    def get_text(text_id: int, top: int = 15) -> dict[str, Any]:
        """One stored text with its conditions and its strongest firings per pole."""
        return L().get_text(text_id, top)

    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=[f"http://{h}" for h in allowed_hosts] + [f"https://{h}" for h in allowed_hosts],
    )
    return mcp, mcp.streamable_http_app(streamable_http_path="/mcp", transport_security=security)
