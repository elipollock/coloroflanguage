"""Neuronpedia auto-interp labels for SAE features, fetched on demand and cached on disk."""
from __future__ import annotations

import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .config import CACHE

_lock = threading.Lock()
_mem: dict[str, dict[str, str | None]] = {}


def _path(np_model: str, np_source: str):
    return CACHE / f"labels_{np_model}_{np_source}.json"


def _load(key: str, np_model: str, np_source: str) -> dict:
    if key not in _mem:
        p = _path(np_model, np_source)
        _mem[key] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _mem[key]


def _fetch(np_model: str, np_source: str, index: int) -> tuple[bool, str | None]:
    """Returns (ok, label). ok is False on a network failure, so the miss is not cached."""
    try:
        url = f"https://www.neuronpedia.org/api/feature/{np_model}/{np_source}/{index}"
        with urllib.request.urlopen(url, timeout=20) as r:
            exps = json.load(r).get("explanations") or []
        return True, (exps[0].get("description") or "").strip() or None if exps else None
    except Exception:
        return False, None


def get_labels(np_model: str, np_source: str, ids: list[int]) -> dict[int, str | None]:
    key = f"{np_model}/{np_source}"
    with _lock:
        cache = _load(key, np_model, np_source)
        missing = [i for i in dict.fromkeys(ids) if str(i) not in cache]
    if missing:
        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(lambda i: _fetch(np_model, np_source, i), missing))
        with _lock:
            for i, (ok, label) in zip(missing, results):
                if ok:
                    cache[str(i)] = label
            CACHE.mkdir(parents=True, exist_ok=True)
            _path(np_model, np_source).write_text(json.dumps(cache), encoding="utf-8")
    return {i: cache.get(str(i)) for i in ids}
