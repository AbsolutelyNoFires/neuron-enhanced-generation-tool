"""SQLite store shared by the web UI and the MCP: texts, firings, the neuron notebook,
hypotheses and tests, links, and the journal. One database file per model."""
import json
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS texts (
    id INTEGER PRIMARY KEY,
    created TEXT NOT NULL,
    kind TEXT NOT NULL,             -- pasted | generated | test | prompt
    content TEXT NOT NULL,
    source TEXT,                    -- user | claude | ...
    meta TEXT NOT NULL DEFAULT '{}',-- JSON: how it was made (prompt, steering, seed, sampler, note)
    n_tokens INTEGER
);
CREATE TABLE IF NOT EXISTS firings (
    text_id INTEGER NOT NULL REFERENCES texts(id) ON DELETE CASCADE,
    layer INTEGER NOT NULL,
    neuron INTEGER NOT NULL,
    pole INTEGER NOT NULL,          -- +1 or -1
    pos INTEGER NOT NULL,           -- token position of the peak
    act REAL NOT NULL,              -- raw activation at the peak
    rel REAL NOT NULL,              -- |act| / reference scale for that pole
    regime TEXT NOT NULL,           -- gate×up sign at the peak
    PRIMARY KEY (text_id, layer, neuron, pole)
);
CREATE INDEX IF NOT EXISTS firings_by_neuron ON firings(layer, neuron, pole, rel DESC);
CREATE TABLE IF NOT EXISTS neurons (
    layer INTEGER NOT NULL,
    neuron INTEGER NOT NULL,
    label_pos TEXT, status_pos TEXT,
    label_neg TEXT, status_neg TEXT,
    notes TEXT,
    bookmarked INTEGER NOT NULL DEFAULT 0,
    updated TEXT,
    PRIMARY KEY (layer, neuron)
);
CREATE TABLE IF NOT EXISTS hypotheses (
    id INTEGER PRIMARY KEY,
    layer INTEGER NOT NULL,
    neuron INTEGER NOT NULL,
    pole INTEGER NOT NULL,
    statement TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',   -- open | supported | mixed | refuted
    result TEXT,                            -- JSON of the latest test run
    created TEXT NOT NULL,
    updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS test_texts (
    id INTEGER PRIMARY KEY,
    hypothesis_id INTEGER NOT NULL REFERENCES hypotheses(id) ON DELETE CASCADE,
    text_id INTEGER NOT NULL REFERENCES texts(id),
    role TEXT NOT NULL,                     -- fire | near_miss | control
    note TEXT
);
CREATE TABLE IF NOT EXISTS links (
    id INTEGER PRIMARY KEY,
    src_layer INTEGER NOT NULL, src_neuron INTEGER NOT NULL, src_pole INTEGER NOT NULL,
    dst_layer INTEGER NOT NULL, dst_neuron INTEGER NOT NULL, dst_pole INTEGER NOT NULL,
    kind TEXT NOT NULL,                     -- drives | suppresses | partner | contrast | ...
    statement TEXT,
    evidence TEXT,
    created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY,
    created TEXT NOT NULL,
    actor TEXT NOT NULL,                    -- user | claude
    text_id INTEGER NOT NULL REFERENCES texts(id),
    layer INTEGER NOT NULL,
    neuron INTEGER NOT NULL,
    peak_pos REAL NOT NULL,                 -- raw, position 0 excluded
    peak_neg REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS traces_by_neuron ON traces(layer, neuron, id DESC);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    created TEXT NOT NULL,
    actor TEXT NOT NULL,                    -- user | claude
    op TEXT NOT NULL,
    summary TEXT NOT NULL,
    refs TEXT NOT NULL DEFAULT '[]',        -- JSON list of "L2/N478" strings it touched
    text_ids TEXT NOT NULL DEFAULT '[]'     -- JSON list of text ids it touched
);
CREATE TABLE IF NOT EXISTS journal (
    id INTEGER PRIMARY KEY,
    created TEXT NOT NULL,
    author TEXT NOT NULL,
    body TEXT NOT NULL,
    refs TEXT NOT NULL DEFAULT '[]'         -- JSON list of "L2/N478" strings
);
"""

LABEL_STATUSES = ("guess", "tested", "confident", "unresolved")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def pole_key(pole):
    return "pos" if pole > 0 else "neg"


class Store:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self._migrate()
        self.lock = threading.Lock()
        self.presence = {}

    def _migrate(self):
        """Columns added after a database was created."""
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(traces)")}
        with self.db:
            for col, typ in (("ctx_pos", "TEXT"), ("ctx_neg", "TEXT"), ("effect", "TEXT")):
                if col not in cols:
                    self.db.execute(f"ALTER TABLE traces ADD COLUMN {col} {typ}")

    def _write(self, sql, args=()):
        with self.lock, self.db:
            return self.db.execute(sql, args)

    def _rows(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # ---- texts and firings ---------------------------------------------------

    def add_text(self, kind, content, source, meta, n_tokens, firings):
        """Insert a text and its firings [(layer, neuron, pole, pos, act, rel, regime)]."""
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO texts (created, kind, content, source, meta, n_tokens) VALUES (?,?,?,?,?,?)",
                (now(), kind, content, source, json.dumps(meta), n_tokens))
            text_id = cur.lastrowid
            self.db.executemany(
                "INSERT INTO firings (text_id, layer, neuron, pole, pos, act, rel, regime) VALUES (?,?,?,?,?,?,?,?)",
                [(text_id, *f) for f in firings])
        return text_id

    def find_text(self, content, kinds):
        """Id of an existing text with exactly this content and one of these kinds, else None."""
        q = ",".join("?" * len(kinds))
        rows = self._rows(f"SELECT id FROM texts WHERE content = ? AND kind IN ({q}) ORDER BY id LIMIT 1",
                          (content, *kinds))
        return rows[0]["id"] if rows else None

    def get_text(self, text_id):
        rows = self._rows("SELECT * FROM texts WHERE id = ?", (text_id,))
        if not rows:
            raise ValueError(f"no text {text_id}")
        t = rows[0]
        t["meta"] = json.loads(t["meta"])
        return t

    def list_texts(self, kind=None, query=None, limit=50, kinds=None, source=None):
        """Newest first. kinds: any of these kinds (kind: exactly one); source: who added it."""
        sql, args = "SELECT id, created, kind, source, n_tokens, substr(content, 1, 160) AS preview, meta FROM texts", []
        where = []
        if kind:
            kinds = [kind]
        if kinds:
            where.append(f"kind IN ({','.join('?' * len(kinds))})")
            args += list(kinds)
        if source:
            where.append("source = ?")
            args.append(source)
        if query:
            where.append("content LIKE ?")
            args.append(f"%{query}%")
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ?"
        rows = self._rows(sql, (*args, limit))
        for r in rows:
            r["meta"] = json.loads(r["meta"])
        return rows

    # ---- traces: texts each collaborator ran a neuron over ---------------------------------

    def add_trace(self, actor, text_id, layer, neuron, peak_pos, peak_neg, ctx_pos=None, ctx_neg=None, effect=None):
        """ctx_pos / ctx_neg: the text around each peak, with the peak token marked [[like this]].
        effect: for an intervention, {"edits": [...], "normal": {...}, "edited": {...}}."""
        self._write("INSERT INTO traces (created, actor, text_id, layer, neuron, peak_pos, peak_neg, ctx_pos, ctx_neg, effect) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (now(), actor, text_id, layer, neuron, peak_pos, peak_neg, ctx_pos, ctx_neg,
                     json.dumps(effect) if effect else None))

    def traces_for(self, layer, neuron, limit=40):
        """Latest plain trace per text for this neuron, plus every intervention (trace with
        edits), newest first, with a preview of the text."""
        rows = self._rows(
            "SELECT tr.text_id, tr.actor, tr.created, tr.peak_pos, tr.peak_neg, tr.ctx_pos, tr.ctx_neg, tr.effect, t.kind, "
            "substr(t.content, 1, 240) AS preview, length(t.content) AS length FROM traces tr "
            "JOIN texts t ON t.id = tr.text_id WHERE tr.id IN ("
            "  SELECT MAX(id) FROM traces WHERE layer = ? AND neuron = ? AND effect IS NULL GROUP BY text_id) "
            "OR (tr.layer = ? AND tr.neuron = ? AND tr.effect IS NOT NULL) "
            "ORDER BY tr.id DESC LIMIT ?", (layer, neuron, layer, neuron, limit))
        for r in rows:
            r["effect"] = json.loads(r["effect"]) if r["effect"] else None
        return rows

    def text_firings(self, text_id, pole=None, limit=200):
        sql, args = "SELECT layer, neuron, pole, pos, act, rel, regime FROM firings WHERE text_id = ?", [text_id]
        if pole:
            sql += " AND pole = ?"
            args.append(pole)
        return self._rows(sql + " ORDER BY rel DESC LIMIT ?", (*args, limit))

    def neuron_firings(self, layer, neuron, pole, limit=20):
        """Texts in our own corpus where this neuron fired hardest at this pole."""
        return self._rows(
            "SELECT f.text_id, f.pos, f.act, f.rel, f.regime, t.kind, t.created FROM firings f "
            "JOIN texts t ON t.id = f.text_id WHERE f.layer = ? AND f.neuron = ? AND f.pole = ? "
            "ORDER BY f.rel DESC LIMIT ?", (layer, neuron, pole, limit))

    # ---- notebook --------------------------------------------------------------

    def neuron(self, layer, neuron):
        rows = self._rows("SELECT * FROM neurons WHERE layer = ? AND neuron = ?", (layer, neuron))
        return rows[0] if rows else None

    VERDICT_RANK = {"supported": 3, "mixed": 2, "open": 1}

    def neuron_labels(self, keys):
        """{(layer, neuron): row} for the given keys that have a notebook entry or a hypothesis.
        Each row gets "hyp_pos" / "hyp_neg": the best non-refuted hypothesis on that pole
        (supported > mixed > open, newest first), used when the pole has no saved label."""
        wanted = set(keys)
        if not wanted:
            return {}
        out = {(r["layer"], r["neuron"]): r for r in self._rows("SELECT * FROM neurons")
               if (r["layer"], r["neuron"]) in wanted}
        for h in self._rows("SELECT id, layer, neuron, pole, statement, status FROM hypotheses "
                            "WHERE status != 'refuted' ORDER BY id DESC"):
            k = (h["layer"], h["neuron"])
            if k not in wanted:
                continue
            row = out.setdefault(k, {"layer": k[0], "neuron": k[1], "bookmarked": 0})
            slot = "hyp_pos" if h["pole"] > 0 else "hyp_neg"
            best = row.get(slot)
            if best is None or self.VERDICT_RANK.get(h["status"], 0) > self.VERDICT_RANK.get(best["status"], 0):
                row[slot] = h
        return out

    def all_labels(self):
        """Every neuron with a label or a hypothesis, for display everywhere."""
        keys = {(r["layer"], r["neuron"]) for r in self._rows("SELECT layer, neuron FROM neurons")}
        keys |= {(r["layer"], r["neuron"]) for r in self._rows("SELECT layer, neuron FROM hypotheses")}
        return self.neuron_labels(keys)

    def set_label(self, layer, neuron, pole=None, label=None, status=None, notes=None, bookmarked=None):
        if status is not None and status not in LABEL_STATUSES:
            raise ValueError(f"status must be one of {LABEL_STATUSES}")
        if (label is not None or status is not None) and pole is None:
            raise ValueError("pole is required to set a label or status")
        with self.lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO neurons (layer, neuron, updated) VALUES (?,?,?)",
                            (layer, neuron, now()))
            sets, args = ["updated = ?"], [now()]
            if label is not None:
                sets.append(f"label_{pole_key(pole)} = ?")
                args.append(label)
            if status is not None:
                sets.append(f"status_{pole_key(pole)} = ?")
                args.append(status)
            if notes is not None:
                sets.append("notes = ?")
                args.append(notes)
            if bookmarked is not None:
                sets.append("bookmarked = ?")
                args.append(int(bookmarked))
            self.db.execute(f"UPDATE neurons SET {', '.join(sets)} WHERE layer = ? AND neuron = ?",
                            (*args, layer, neuron))
        return self.neuron(layer, neuron)

    def list_neurons(self, bookmarked=None, query=None):
        sql, where, args = "SELECT * FROM neurons", [], []
        if bookmarked:
            where.append("bookmarked = 1")
        if query:
            where.append("(label_pos LIKE ? OR label_neg LIKE ? OR notes LIKE ?)")
            args += [f"%{query}%"] * 3
        if where:
            sql += " WHERE " + " AND ".join(where)
        return self._rows(sql + " ORDER BY updated DESC", args)

    # ---- hypotheses and tests ----------------------------------------------------

    def add_hypothesis(self, layer, neuron, pole, statement):
        cur = self._write(
            "INSERT INTO hypotheses (layer, neuron, pole, statement, created, updated) VALUES (?,?,?,?,?,?)",
            (layer, neuron, pole, statement, now(), now()))
        return cur.lastrowid

    def hypothesis(self, hid):
        rows = self._rows("SELECT * FROM hypotheses WHERE id = ?", (hid,))
        if not rows:
            raise ValueError(f"no hypothesis {hid}")
        h = rows[0]
        h["result"] = json.loads(h["result"]) if h["result"] else None
        return h

    def hypotheses_for(self, layer, neuron):
        rows = self._rows("SELECT * FROM hypotheses WHERE layer = ? AND neuron = ? ORDER BY id", (layer, neuron))
        for h in rows:
            h["result"] = json.loads(h["result"]) if h["result"] else None
        return rows

    def add_test_text(self, hid, text_id, role, note=None):
        if role not in ("fire", "near_miss", "control"):
            raise ValueError("role must be fire, near_miss or control")
        self._write("INSERT INTO test_texts (hypothesis_id, text_id, role, note) VALUES (?,?,?,?)",
                    (hid, text_id, role, note))

    def test_texts(self, hid):
        return self._rows(
            "SELECT tt.id, tt.text_id, tt.role, tt.note, t.content FROM test_texts tt "
            "JOIN texts t ON t.id = tt.text_id WHERE tt.hypothesis_id = ? ORDER BY tt.id", (hid,))

    def save_result(self, hid, status, result):
        self._write("UPDATE hypotheses SET status = ?, result = ?, updated = ? WHERE id = ?",
                    (status, json.dumps(result), now(), hid))

    # ---- links and journal ---------------------------------------------------------

    def add_link(self, src, dst, kind, statement=None, evidence=None):
        cur = self._write(
            "INSERT INTO links (src_layer, src_neuron, src_pole, dst_layer, dst_neuron, dst_pole, kind, statement, evidence, created) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)", (*src, *dst, kind, statement, evidence, now()))
        return cur.lastrowid

    def links_for(self, layer, neuron):
        return self._rows(
            "SELECT * FROM links WHERE (src_layer = ? AND src_neuron = ?) OR (dst_layer = ? AND dst_neuron = ?) ORDER BY id",
            (layer, neuron, layer, neuron))

    def all_links(self):
        return self._rows("SELECT * FROM links ORDER BY id")

    def add_journal(self, author, body, refs=()):
        cur = self._write("INSERT INTO journal (created, author, body, refs) VALUES (?,?,?,?)",
                          (now(), author, body, json.dumps(list(refs))))
        return cur.lastrowid

    def journal(self, limit=20, ref=None):
        sql, args = "SELECT * FROM journal", []
        if ref:
            sql += " WHERE refs LIKE ?"
            args.append(f'%"{ref}"%')
        rows = self._rows(sql + " ORDER BY id DESC LIMIT ?", (*args, limit))
        for r in rows:
            r["refs"] = json.loads(r["refs"])
        return rows

    # ---- activity: what each collaborator did, and where each is looking ---------------

    def add_event(self, actor, op, summary, refs=(), text_ids=()):
        cur = self._write("INSERT INTO events (created, actor, op, summary, refs, text_ids) VALUES (?,?,?,?,?,?)",
                          (now(), actor, op, summary, json.dumps(sorted(set(refs))), json.dumps(sorted(set(text_ids)))))
        return cur.lastrowid

    def events(self, since=None, limit=50):
        """Events after id `since` (oldest first), or the latest `limit` events (newest first)."""
        if since is not None:
            rows = self._rows("SELECT * FROM events WHERE id > ? ORDER BY id LIMIT ?", (since, limit))
        else:
            rows = self._rows("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["refs"], r["text_ids"] = json.loads(r["refs"]), json.loads(r["text_ids"])
        return rows

    def last_event_id(self):
        return self._rows("SELECT COALESCE(MAX(id), 0) AS n FROM events")[0]["n"]

    def set_presence(self, actor, view):
        """Where a collaborator is looking (e.g. '#/n/L2/N2641'); kept in memory only."""
        if self.presence.get(actor, {}).get("view") != view:
            self.presence[actor] = {"view": view, "since": now()}

    def search(self, query, limit=20):
        like = f"%{query}%"
        return {
            "neurons": self.list_neurons(query=query)[:limit],
            "hypotheses": self._rows(
                "SELECT id, layer, neuron, pole, statement, status FROM hypotheses WHERE statement LIKE ? LIMIT ?",
                (like, limit)),
            "journal": self._rows(
                "SELECT id, created, author, body FROM journal WHERE body LIKE ? ORDER BY id DESC LIMIT ?",
                (like, limit)),
            "texts": [{k: t[k] for k in ("id", "kind", "created", "preview")}
                      for t in self.list_texts(query=query, limit=limit)],
        }

    def stats(self):
        q = lambda sql: self._rows(sql)[0]["n"]
        return {
            "texts": q("SELECT COUNT(*) AS n FROM texts"),
            "labelled_neurons": q("SELECT COUNT(*) AS n FROM neurons WHERE label_pos IS NOT NULL OR label_neg IS NOT NULL"),
            "bookmarked": q("SELECT COUNT(*) AS n FROM neurons WHERE bookmarked = 1"),
            "hypotheses": q("SELECT COUNT(*) AS n FROM hypotheses"),
            "links": q("SELECT COUNT(*) AS n FROM links"),
            "journal": q("SELECT COUNT(*) AS n FROM journal"),
        }
