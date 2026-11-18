"""Does the probe read color, or just category?

    python -m colorlang.category [--model gemma-2-2b]

Color and category are tangled in the concept list (most plants are green, most water is blue).
Three numbers pull them apart, all on cached activations:

  category-only   Predict each concept's color from its category alone (the most common color of
                  that category among the training concepts). This is how far category gets you.
  held-out        The usual probe accuracy on unseen concepts (5-fold). The probe has seen other
                  members of the same category.
  category-out    Train the probe with an entire category removed, then test on that category.
                  The probe has never seen any fruit, yet must tell a cherry from a lime. A probe
                  that only reads category cannot beat the best single guess for that category.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .config import ARTIFACTS, COLOR_NAMES, DATA, load_concepts, slug
from .probe import Probe, get_activations

MIN_SIZE = 10  # categories smaller than this are pooled into the totals but not listed


def load_categories() -> list[str]:
    """Category of each concept, in load_concepts() order."""
    raw = json.loads((DATA / "categories.json").read_text(encoding="utf-8"))
    cat_of = {c: cat for cat, members in raw.items() if not cat.startswith("_") for c in members}
    concepts = [c for c, _ in load_concepts()]
    missing = [c for c in concepts if c not in cat_of]
    if missing:
        raise ValueError(f"concepts without a category: {missing}")
    return [cat_of[c] for c in concepts]


def run(model_name: str = "gemma-2-2b") -> dict:
    name = slug(model_name)
    layer = json.loads((ARTIFACTS / f"probe_{name}.json").read_text())["layer"]
    X, y, groups, _, _ = get_activations(model_name)
    X = X[:, layer]
    cats = np.array(load_categories())
    cat = cats[groups]                                   # per prompt
    n_colors = len(COLOR_NAMES)

    # Regular held-out-concept predictions, plus the category-only baseline on the same folds.
    held = np.zeros_like(y)
    cat_only = np.zeros_like(y)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, groups):
        held[te] = Probe().fit(X[tr], y[tr]).predict(X[te])
        overall = np.bincount(y[tr], minlength=n_colors).argmax()
        guess = {c: np.bincount(y[tr][cat[tr] == c], minlength=n_colors).argmax() for c in set(cat[tr])}
        cat_only[te] = [guess.get(c, overall) for c in cat[te]]

    # Leave a whole category out.
    out = np.zeros_like(y)
    for c in sorted(set(cats)):
        te = cat == c
        out[te] = Probe().fit(X[~te], y[~te]).predict(X[te])

    rows = []
    for c in sorted(set(cats), key=lambda c: -(cats == c).sum()):
        m = cat == c
        true_counts = np.bincount(y[m], minlength=n_colors)
        pred_counts = np.bincount(out[m], minlength=n_colors)
        rows.append({
            "category": c, "n_concepts": int((cats == c).sum()),
            "n_colors": int((true_counts > 0).sum()),
            "best_single_guess": float(true_counts.max() / m.sum()),
            "heldout_acc": float((held[m] == y[m]).mean()),
            "category_out_acc": float((out[m] == y[m]).mean()),
            "category_out_top_prediction": COLOR_NAMES[int(pred_counts.argmax())],
            "category_out_top_prediction_share": float(pred_counts.max() / m.sum()),
            "true_colors": {COLOR_NAMES[i]: int(n // (m.sum() // (cats == c).sum())) for i, n in enumerate(true_counts) if n},
        })
    # "Best single guess" pooled: what a pure category-reader could reach at the very most.
    ceiling = float(sum(r["best_single_guess"] * r["n_concepts"] for r in rows) / len(cats))
    summary = {
        "chance": 1 / n_colors,
        "category_only_acc": float((cat_only == y).mean()),
        "heldout_acc": float((held == y).mean()),
        "category_out_acc": float((out == y).mean()),
        "category_reader_ceiling": ceiling,
        "heldout_acc_where_category_guess_wrong": float((held == y)[cat_only != y].mean()),
        "share_where_category_guess_wrong": float((cat_only != y).mean()),
    }

    print(f"{model_name}, layer {layer}: {len(cats)} concepts in {len(set(cats))} categories")
    print(f"  chance                                   {summary['chance']:.3f}")
    print(f"  category only (no activations)           {summary['category_only_acc']:.3f}")
    print(f"  probe, unseen concepts                   {summary['heldout_acc']:.3f}")
    print(f"  probe, unseen *category*                 {summary['category_out_acc']:.3f}"
          f"   (a pure category-reader tops out at {ceiling:.3f})")
    print(f"  probe, where the category guess is wrong {summary['heldout_acc_where_category_guess_wrong']:.3f}"
          f"   ({summary['share_where_category_guess_wrong']:.0%} of prompts)")
    print(f"\n  {'category':10s} {'n':>3s} {'colors':>6s} {'best guess':>10s} {'held-out':>9s} {'category-out':>12s}   most-predicted when left out")
    for r in rows:
        flag = "" if r["n_concepts"] >= MIN_SIZE else "  (small)"
        print(f"  {r['category']:10s} {r['n_concepts']:3d} {r['n_colors']:6d} {r['best_single_guess']:10.2f} {r['heldout_acc']:9.2f} "
              f"{r['category_out_acc']:12.2f}   {r['category_out_top_prediction']} {r['category_out_top_prediction_share']:.0%}{flag}")

    meta = {"model": model_name, "layer": layer, "summary": summary, "categories": rows,
            "category_counts": dict(Counter(cats.tolist()))}
    (ARTIFACTS / f"category_{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"saved artifacts/category_{name}.json")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-2-2b")
    run(ap.parse_args().model)
