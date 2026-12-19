# Neuron Lab

MLP neuron labelling and steering workbench for small LLMs (tested on **Qwen3.5** and **Gemma 4**). A browser UI and a streamable-HTTP **MCP** server share one loaded model and one SQLite database.

This app exists to practice the theory laid out in https://already-clean.goodfire.com/ against local models.

- **Steer:** Clamp or add to neurons vs. vanilla with shared sampling noise, or run single-neuron dose-response ladders.
- **Analyze:** Per-token firings, text contrasts, upstream attribution (`explain`), and logit-difference trails (`why`).
- **Label & test:** Separate positive/negative pole labels, corpus examples, weight neighbours, and hypothesis scoring (hit rate, false alarms, AUC).
- **Crossword:** Weight-link neighbourhood graph suggesting unlabelled poles adjacent to labelled ones.

## Requirements & Setup

NVIDIA GPU (CUDA, `bfloat16`; ~1.5 GB VRAM for 0.8B) and Python 3.12.

```bash
conda create -n neuron python=3.12 && conda activate neuron
pip install torch --index-url https://download.pytorch.org/whl/cu130   # match your CUDA
pip install -r requirements.txt

# Download a model (folder name keys the DB and index)
hf download Qwen/Qwen3.5-0.8B-Base --local-dir ~/Qwen-Qwen3.5-0.8B-Base

cp .env.example .env   # optional overrides
./run.sh               # UI at http://localhost:8000, MCP at http://localhost:8000/mcp
```

## Reference Corpus & Index (Optional)

Without a corpus, activation scales use provisional self-sampled calibration and corpus examples are empty. For real-text examples and robust scales (`1.0` = 8th-strongest document peak):

1. Obtain any `.jsonl` or `.jsonl.gz` corpus where each line is `{"text": "..."}` (optional `"source"` tag for per-source breakdown).
2. Set `NEG_CORPUS=/path/to/corpus.jsonl.gz` (and `NEG_MODEL` for your model) in `.env`.
3. Build offline with `python tools/build_index.py` (writes `data/index/<model>/`), or just start `./run.sh` to build in the background.

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `NEG_MODEL` | `~/Qwen-Qwen3.5-0.8B-Base` | Local HuggingFace model folder (Qwen3.5, Gemma 4, etc.) |
| `NEG_CORPUS` | `data/corpus/mix/mix.jsonl.gz` | Path to `.jsonl` / `.jsonl.gz` reference corpus |
| `NEG_INDEX_TOKENS` | `1000000` (`25000000` for mix) | Max corpus tokens to index |
| `NEG_INDEX_BATCH` | `32` | Batch size during indexing (lower if VRAM-tight) |
| `NEG_DB` | `data/lab-<model>.sqlite` | SQLite notebook database path |
| `NEG_PORT` / `NEG_HOSTS` | `8000` / localhost only | Port and extra allowed `Host` headers (e.g. Tailscale) |
| `NEG_PYTHON` | `python` | Python executable used by `run.sh` |

## MCP & Security

`/mcp` exposes the full lab API to any streamable-HTTP MCP client (`.mcp.json` pre-registers it as `neuron-lab` for Claude Code). The server has no authentication and binds to `127.0.0.1` by default — use it locally or behind a private tailnet, never exposed directly to the public internet.

## Layout

| Path | What |
|---|---|
| `server/engine.py` | Model loading (Qwen3.5 / Gemma 4), MLP hooks, steering, shared-noise sampling, attribution |
| `server/index.py` | Reference corpus index: per-neuron scales, top/typical/per-source examples |
| `server/lab.py`, `store.py` | Labelling workflows, hypothesis scoring, SQLite store |
| `server/app.py`, `mcp_tools.py` | FastAPI HTTP routes, static UI serving, MCP tools |
| `web/` | Plain HTML/CSS/JS UI (no build step) |
| `tools/build_index.py` | Standalone offline reference-index builder |

## License

Public domain — [The Unlicense](LICENSE).
