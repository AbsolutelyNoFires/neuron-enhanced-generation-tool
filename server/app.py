"""HTTP API, static UI and MCP endpoint for the neuron lab: one process, one model, one database."""
import inspect
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import DEFAULT_MODEL, Engine
from .index import ReferenceIndex
from .lab import Lab
from .mcp_tools import build_mcp
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LISTS = DATA / "lists.json"
MODEL = DEFAULT_MODEL
MIX = DATA / "corpus/mix/mix.jsonl.gz"
CORPUS = os.environ.get("NEG_CORPUS", str(MIX if MIX.exists() else DATA / "corpus/c4/c4-validation.00000-of-00008.json.gz"))
INDEX_TOKENS = int(os.environ.get("NEG_INDEX_TOKENS", "25000000" if CORPUS == str(MIX) else "1000000"))
INDEX_TAG = os.environ.get("NEG_INDEX_TAG", "mix" if CORPUS == str(MIX) else "")
HOSTS = ["localhost:*", "127.0.0.1:*"] + [
    h for name in os.environ.get("NEG_HOSTS", "").split(",") if name
    for h in (name, f"{name}:*")]

engine: Engine | None = None
lab: Lab | None = None
index: ReferenceIndex | None = None

mcp, mcp_app = build_mcp(lambda: lab, HOSTS)


@asynccontextmanager
async def lifespan(app):
    global engine, lab, index
    engine = Engine(MODEL, DATA)
    index = ReferenceIndex(engine, CORPUS, DATA / "index", target_tokens=INDEX_TOKENS, tag=INDEX_TAG)
    if index.state != "ready" and Path(CORPUS).exists():
        index.build_in_background()
    db = Path(os.environ.get("NEG_DB") or DATA / f"lab-{engine.name}.sqlite")  # NEG_DB: e.g. a test copy
    lab = Lab(engine, Store(db), index)
    async with mcp.session_manager.run():
        yield


app = FastAPI(lifespan=lifespan)
log = logging.getLogger("uvicorn.error")
app.router.routes.extend(mcp_app.routes)  # MCP streamable HTTP at /mcp


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    """Report bad fields in one readable line, to the client and the log."""
    msg = "; ".join(f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors())
    log.warning("invalid %s: %s", request.url.path, msg)
    return JSONResponse(status_code=422, content={"detail": msg})


@app.get("/api/info")
def info():
    return {**engine.info(), "reference_index": index.status()}


# ---- lab operations: the same calls the MCP offers, for the web UI ------------------

LAB_OPS = {"overview", "analyze_text", "save_prompt", "contrast", "trace", "at_token", "explain", "why", "crossword",
           "suggestions", "neighbours", "output_tokens", "examples", "neuron_card", "neuron_texts", "generate", "steer_ladder",
           "set_label", "hypothesize", "add_test_texts", "get_hypothesis", "run_test", "link", "journal_add",
           "journal", "search", "list_texts", "get_text", "activity", "set_view", "labels"}


@app.post("/api/lab/{op}")
def lab_op(op: str, request: Request, body: dict[str, Any] = Body(default_factory=dict)):
    """Run a lab operation. The caller is the user unless the X-Actor header says otherwise
    (Claude's scripted calls send X-Actor: claude); completed operations go into the activity feed."""
    if op not in LAB_OPS:
        raise HTTPException(404, f"unknown lab operation {op!r}")
    actor = request.headers.get("x-actor", "user")
    fn = getattr(lab, op)
    params = inspect.signature(fn).parameters
    for who in ("source", "author"):
        if who in params and who not in body:
            body[who] = actor
    try:
        result = fn(**body)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    lab.record(actor, op, body, result)
    return result


# ---- saved neuron lists (steering page) -------------------------------------------

class Neuron(BaseModel):
    layer: int
    index: int
    strength: float = Field(1.0, ge=-50, le=50)


def _read_lists():
    return json.loads(LISTS.read_text()) if LISTS.exists() else {}


@app.get("/api/lists")
def get_lists():
    return _read_lists()


@app.put("/api/lists/{name}")
def put_list(name: str, neurons: list[Neuron]):
    lists = _read_lists()
    lists[name] = [n.model_dump() for n in neurons]
    DATA.mkdir(exist_ok=True)
    LISTS.write_text(json.dumps(lists, indent=1))
    return lists


@app.delete("/api/lists/{name}")
def delete_list(name: str):
    lists = _read_lists()
    lists.pop(name, None)
    LISTS.write_text(json.dumps(lists, indent=1))
    return lists


class RevalidatingStatic(StaticFiles):
    """Static files the browser must revalidate, so UI updates show up without a hard refresh."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", RevalidatingStatic(directory=ROOT / "web", html=True), name="web")
