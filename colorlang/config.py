"""Shared constants: the color vocabulary, prompt templates, and file locations."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
# Activation caches are ~100 MB; keep them out of the (possibly cloud-synced) project folder.
CACHE = Path(os.environ.get("COLORLANG_CACHE") or Path.home() / ".cache" / "colorlang")

# Short model name -> Hugging Face repo. Gemma is loaded from an ungated mirror of
# google/gemma-2-2b so no HF token is needed; the Gemma terms of use still apply.
MODELS = {
    "gpt2": "gpt2",
    "gemma-2-2b": "unsloth/gemma-2-2b",
    "gemma-2-2b-it": "unsloth/gemma-2-2b-it",   # instruction-tuned: used for steered generation
}

# Chat models see user text after a turn marker; reading activations with it in place keeps
# them in the distribution the model is later steered in.
PROMPT_PREFIX = {"gemma-2-2b-it": "<start_of_turn>user\n"}

# The eleven basic color terms (Berlin & Kay), with a display hex for each.
COLORS: dict[str, str] = {
    "red": "#e5383b",
    "orange": "#f48c06",
    "yellow": "#ffd60a",
    "green": "#2d9d4f",
    "blue": "#2f6fed",
    "purple": "#8e44d6",
    "pink": "#ff7ab6",
    "brown": "#8b5a2b",
    "black": "#16161a",
    "white": "#f5f5f0",
    "gray": "#8d99a6",
}
COLOR_NAMES = list(COLORS)

# Contexts that never mention color. The concept is always the final word, so the
# activation we read (last token) has seen the whole concept and nothing after it.
TEMPLATES = [
    "{w}",
    "The {w}",
    "Look at the {w}",
    "She thought about the {w}",
    "This is a story about the {w}",
    "He pointed at the {w}",
]

# Held-out transfer test: does a probe trained only on objects fire on the color word?
COLOR_WORD_TEMPLATES = [
    "{w}",
    "The color {w}",
    "It was painted {w}",
    "Her favorite color is {w}",
]


def load_concepts() -> list[tuple[str, str]]:
    """Return [(concept, color), ...] from data/concepts.json."""
    raw = json.loads((DATA / "concepts.json").read_text(encoding="utf-8"))
    out = []
    for color in COLOR_NAMES:
        for concept in raw[color]:
            out.append((concept, color))
    return out


def slug(model_name: str) -> str:
    return model_name.split("/")[-1].replace(".", "-")
