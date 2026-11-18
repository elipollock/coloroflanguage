"""Local web app:  python -m colorlang.server  ->  http://127.0.0.1:8765"""
from __future__ import annotations

import argparse
import os

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .colorize import Colorizer, load_info
from .config import ROOT
from .labels import get_labels

app = FastAPI(title="Color of Language")
MODEL = os.environ.get("COLORLANG_MODEL", "gpt2")
BACKEND = os.environ.get("COLORLANG_BACKEND", "local")
_cz = None


def colorizer():
    """The local model, loaded on first use."""
    global _cz
    if _cz is None:
        _cz = Colorizer(MODEL)
    return _cz


def remote_colorize(text: str) -> dict:
    """Score on the Modal deployment (see modal_app.py). The first call after idling cold-starts a GPU."""
    import modal

    return modal.Cls.from_name("coloroflanguage", "Scorer")(model=MODEL).colorize.remote(text)


class ColorizeRequest(BaseModel):
    text: str


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/info")
def info():
    return {**load_info(MODEL), "backend": BACKEND}


@app.post("/api/colorize")
def colorize(req: ColorizeRequest):
    text = req.text[:8000]
    return remote_colorize(text) if BACKEND == "modal" else colorizer().colorize(text)


class CompareRequest(BaseModel):
    words: list[str]


@app.post("/api/compare")
def compare(req: CompareRequest):
    """Score a set of words relative to each other (see colorlang/compare.py)."""
    words = [w[:60] for w in req.words][:40]
    try:
        if BACKEND == "modal":
            import modal

            return modal.Cls.from_name("coloroflanguage", "Scorer")(model=MODEL).compare.remote(words)
        return colorizer().compare(words)
    except ValueError as e:
        raise HTTPException(400, str(e))


class LabelsRequest(BaseModel):
    ids: list[int]


@app.post("/api/labels")
def labels(req: LabelsRequest):
    """Neuronpedia's descriptions for SAE features (cached on disk after the first lookup)."""
    decomp = load_info(MODEL)["decomp"]
    if not decomp:
        return {}
    np_model, np_source = decomp["neuronpedia"].split("/")
    return get_labels(np_model, np_source, req.ids[:40])


def main():
    global MODEL, BACKEND
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--backend", choices=["local", "modal"], default=BACKEND,
                    help="where the language model runs; 'modal' needs `modal deploy modal_app.py` first")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    args = ap.parse_args()
    MODEL, BACKEND = args.model, args.backend
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
