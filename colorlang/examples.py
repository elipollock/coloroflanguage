"""Precompute word-color readings for the static demo page.

    python -m colorlang.examples [--model gemma-2-2b] [--backend modal]

Scores a few fixed passages and sets of similar words with the same code the viewer uses, looks
up Neuronpedia's descriptions for the features involved, and writes docs/words.json. The demo
page then offers the viewer's hover and compare panels with no model behind it.
"""
from __future__ import annotations

import argparse
import json

from .colorize import load_info
from .config import ROOT
from .labels import get_labels

PASSAGES = {
    "Things": "The firetruck screamed past a field of sunflowers while a crow watched from the snow-covered barn. "
              "She ate a banana, then a plum, and washed it down with coffee.",
    "Feelings": "Monday is full of jealousy and envy. Tuesday tastes like hope. Anger, sadness, joy, death, love, money, "
                "silence, danger, innocence, royalty, and wisdom each have a mood of their own.",
    "A poem": "I wandered lonely as a cloud\nThat floats on high o'er vales and hills,\nWhen all at once I saw a crowd,\n"
              "A host, of golden daffodils;",
    "Numbers and letters": "A B C D E F G. One, two, three, four, five, six, seven, eight, nine, ten. "
                           "January, April, July, October.",
}
SETS = {
    "Days": "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday",
    "Months": "January, February, March, April, May, June, July, August, September, October, November, December",
    "Emotions": "joy, anger, sadness, fear, disgust, surprise, love, envy, pride, shame, hope, grief",
    "Seasons": "spring, summer, autumn, winter",
}
TOP_FEATURES = 5


def _round(x, n=3):
    return [round(float(v), n) for v in x]


def build(model_name: str = "gemma-2-2b", backend: str = "modal") -> dict:
    if backend == "modal":
        import modal

        scorer = modal.Cls.from_name("coloroflanguage", "Scorer")(model=model_name)
        colorize, compare = scorer.colorize.remote, scorer.compare.remote
    else:
        from .colorize import Colorizer

        cz = Colorizer(model_name)
        colorize, compare = cz.colorize, cz.compare

    info = load_info(model_name)
    feature_ids: set[int] = set()
    passages = []
    for title, text in PASSAGES.items():
        print("scoring passage:", title, flush=True)
        words: list[dict] = []
        for t in colorize(text)["tokens"]:
            if t["word"] >= len(words):
                words.append({"text": "", "n": 0})
            w = words[t["word"]]
            w["text"] += t["text"]
            w["n"] += 1
            w["probe"] = _round(t["probe"])            # the word's reading is its last token's
            why = t.get("why")
            w["why"] = why and {**{k: round(float(why[k]), 2) for k in ("logit", "features", "constant", "unexplained")},
                                "n_active": why["n_active"],
                                "top": [[f["index"], round(float(f["contrib"]), 2)] for f in why["top"][:TOP_FEATURES]]}
        for w in words:
            feature_ids.update(i for i, _ in (w["why"] or {}).get("top", []))
        passages.append({"title": title, "words": words})

    sets = []
    for title, text in SETS.items():
        print("comparing set:", title, flush=True)
        c = compare([w.strip() for w in text.split(",")])
        sets.append({"title": title, "shared": _round(c["shared"]), "reliability": round(float(c["reliability"]), 2),
                     "n_carriers": c["n_carriers"],
                     "words": [{"word": w["word"], "probs": _round(w["probs"]), "relative": _round(w["relative"], 2),
                                "sem": _round(w["sem"], 2), "top_relative": w["top_relative"],
                                "consistency": round(float(w["consistency"]), 2)} for w in c["words"]]})

    labels = {}
    decomp = info.get("decomp")
    if decomp and feature_ids:
        print(f"looking up {len(feature_ids)} feature descriptions", flush=True)
        np_model, np_source = decomp["neuronpedia"].split("/")
        labels = {str(i): lab for i, lab in get_labels(np_model, np_source, sorted(feature_ids)).items() if lab}
    probe = info["probe"]
    return {"model": model_name, "colors": info["colors"], "neuronpedia": decomp and decomp["neuronpedia"],
            "probe": {"layer": probe["layer"], "heldout_concept_acc": probe["heldout_concept_acc"], "n_concepts": probe["n_concepts"]},
            "passages": passages, "sets": sets, "labels": labels}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-2-2b")
    ap.add_argument("--backend", choices=["local", "modal"], default="modal")
    args = ap.parse_args()
    out = ROOT / "docs" / "words.json"
    out.write_text(json.dumps(build(args.model, args.backend), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes")
