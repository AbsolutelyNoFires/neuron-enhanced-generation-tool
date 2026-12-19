"""Build the reference index offline for the configured model (NEG_MODEL), then start/restart the server.

Reads a JSONL or JSONL.GZ corpus where each line has {"text": "..."} (and optional "source": "...").

    python tools/build_index.py CORPUS [TOKENS] [TAG]
    NEG_MODEL=/path/to/model NEG_CORPUS=/path/to/corpus.jsonl.gz python tools/build_index.py
"""
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MIX = DATA / "corpus/mix/mix.jsonl.gz"

corpus = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NEG_CORPUS", str(MIX))
if not Path(corpus).exists():
    sys.exit(f"Corpus not found: {corpus}\nUsage: python tools/build_index.py /path/to/corpus.jsonl[.gz] [tokens] [tag]")

is_mix = Path(corpus).resolve() == MIX.resolve() if MIX.exists() else corpus == str(MIX)
tokens = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ.get("NEG_INDEX_TOKENS", "25000000" if is_mix else "1000000"))
tag = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("NEG_INDEX_TAG", "mix" if is_mix else "")

sys.path.insert(0, str(ROOT))
from server.engine import DEFAULT_MODEL, Engine
from server.index import ReferenceIndex

engine = Engine(DEFAULT_MODEL, DATA)
ix = ReferenceIndex(engine, corpus, DATA / "index", target_tokens=tokens, tag=tag)
t = time.time()


def report():
    while True:
        time.sleep(60)
        print(f"{ix.progress:.0%} after {time.time() - t:.0f}s", flush=True)


threading.Thread(target=report, daemon=True).start()
ix._build()
ix._load()
print(f"built {ix.dir} in {time.time() - t:.0f}s:", ix.meta["tokens_per_source"], flush=True)
