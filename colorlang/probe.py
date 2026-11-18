"""Train linear color probes on the residual stream.

    python -m colorlang.probe [--model gpt2]

For every layer we fit an 11-way logistic-regression probe that reads the residual stream at
the last token of a concept ("firetruck") and predicts its prototypical color ("red").
Accuracy is always measured on *concepts the probe never saw*, so it reflects a color
representation that generalizes rather than memorized words.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .config import (ARTIFACTS, CACHE, COLOR_NAMES, COLOR_WORD_TEMPLATES, TEMPLATES,
                     load_concepts, slug)

C_REG = 0.01      # strong L2: ~2k prompts in a 768+-dim space
LAYER_TOL = 0.02  # layers within this accuracy of the best are treated as tied


def build_dataset():
    """Return prompts, labels (color index), and groups (concept index)."""
    prompts, y, groups = [], [], []
    for gi, (concept, color) in enumerate(load_concepts()):
        for t in TEMPLATES:
            prompts.append(t.format(w=concept))
            y.append(COLOR_NAMES.index(color))
            groups.append(gi)
    return prompts, np.array(y), np.array(groups)


def get_activations(model_name: str):
    """Activations for the concept dataset and the color-word test set (cached on disk)."""
    prompts, y, groups = build_dataset()
    cw_prompts = [t.format(w=c) for c in COLOR_NAMES for t in COLOR_WORD_TEMPLATES]
    cw_y = np.repeat(np.arange(len(COLOR_NAMES)), len(COLOR_WORD_TEMPLATES))
    path = CACHE / f"acts_{slug(model_name)}.npz"
    key = json.dumps([prompts, cw_prompts])
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["key"]) == key:
            return z["X"], y, groups, z["X_cw"], cw_y
    from .model import LM

    lm = LM(model_name)
    print(f"extracting activations for {len(prompts)} prompts from {model_name} ...", flush=True)
    X = lm.last_token_states(prompts)
    X_cw = lm.last_token_states(cw_prompts)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X, X_cw=X_cw, key=key)
    return X, y, groups, X_cw, cw_y


class Probe:
    """L2-regularized multinomial logistic regression on standardized activations.

    Same objective as sklearn's LogisticRegression(C=C_REG) after a StandardScaler, but solved
    with full-batch L-BFGS in torch, which is far faster in these high-dimensional spaces.
    """

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int = len(COLOR_NAMES)) -> "Probe":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
        yt = torch.as_tensor(y, dtype=torch.long, device=dev)
        mu, sd = Xt.mean(0), Xt.std(0).clamp_min(1e-6)
        Xs = (Xt - mu) / sd
        W = torch.zeros(n_classes, Xs.shape[1], device=dev, requires_grad=True)
        b = torch.zeros(n_classes, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=500, tolerance_grad=1e-6, line_search_fn="strong_wolfe")
        l2 = 1.0 / (2 * C_REG * len(yt))

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(Xs @ W.T + b, yt) + l2 * (W ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        # Fold the standardization in, so that logits = x @ W.T + b on raw activations.
        Wf = W.detach() / sd
        self.W = Wf.cpu().numpy()
        self.b = (b.detach() - Wf @ mu).cpu().numpy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X @ self.W.T + self.b).argmax(1)


def cv_accuracy(X, y, groups, seed=0, folds=5):
    """Held-out-concept accuracy, per prompt, plus out-of-fold predictions."""
    pred = np.zeros_like(y)
    for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups):
        pred[te] = Probe().fit(X[tr], y[tr]).predict(X[te])
    return float((pred == y).mean()), pred


def run(model_name: str = "gpt2", layer: int | None = None) -> dict:
    X, y, groups, X_cw, cw_y = get_activations(model_name)
    n_layers = X.shape[1]
    counts = np.bincount(y, minlength=len(COLOR_NAMES))
    majority = float(counts.max() / counts.sum())
    print(f"{len(set(groups))} concepts, {len(y)} prompts, {n_layers} layers; majority baseline {majority:.3f}", flush=True)

    per_layer = []
    # The final hidden state is skipped: in HF models it can have the final layer norm applied.
    for L in range(n_layers - 1):
        acc, _ = cv_accuracy(X[:, L], y, groups)
        cw_acc = float((Probe().fit(X[:, L], y).predict(X_cw[:, L]) == cw_y).mean())
        per_layer.append({"layer": L, "heldout_concept_acc": acc, "color_word_transfer_acc": cw_acc})
        print(f"  layer {L:2d}  held-out concepts {acc:.3f}   color-word transfer {cw_acc:.3f}", flush=True)

    # Layer choice: accuracy is usually flat across many layers, so take the earliest layer within
    # LAYER_TOL of the best. Earlier layers describe the current word; later ones increasingly
    # encode the next-token prediction.
    top = max(r["heldout_concept_acc"] for r in per_layer)
    best = layer if layer is not None else next(
        r["layer"] for r in per_layer if r["heldout_concept_acc"] >= top - LAYER_TOL)
    XL = X[:, best]

    # Sanity control: permute which color each concept "is". Must fall to chance.
    rng = np.random.default_rng(0)
    concept_color = {g: c for g, c in zip(groups, y)}
    shuffled = dict(zip(concept_color, rng.permutation(list(concept_color.values()))))
    shuf_acc, _ = cv_accuracy(XL, np.array([shuffled[g] for g in groups]), groups)

    acc, pred = cv_accuracy(XL, y, groups)
    confusion = np.zeros((len(COLOR_NAMES),) * 2, dtype=int)
    for t, p in zip(y, pred):
        confusion[t, p] += 1
    per_color = {c: float(confusion[i, i] / confusion[i].sum()) for i, c in enumerate(COLOR_NAMES)}
    print(f"\nchosen layer {best}: held-out {acc:.3f}, shuffled-label control {shuf_acc:.3f}, majority {majority:.3f}")
    print("per-color recall:", {k: round(v, 2) for k, v in per_color.items()}, flush=True)

    final = Probe().fit(XL, y)
    ARTIFACTS.mkdir(exist_ok=True)
    name = slug(model_name)
    np.savez(ARTIFACTS / f"probe_{name}.npz", W=final.W.astype(np.float32), b=final.b.astype(np.float32))
    meta = {
        "model": model_name, "layer": best, "colors": COLOR_NAMES, "C": C_REG,
        "n_concepts": int(len(set(groups))), "n_prompts": int(len(y)),
        "majority_baseline": majority, "heldout_concept_acc": acc,
        "shuffled_label_control_acc": shuf_acc,
        "color_word_transfer_acc": per_layer[best]["color_word_transfer_acc"],
        "per_color_recall": per_color, "confusion": confusion.tolist(), "per_layer": per_layer,
    }
    (ARTIFACTS / f"probe_{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"saved artifacts/probe_{name}.npz")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--layer", type=int, default=None, help="force a layer instead of the automatic choice")
    a = ap.parse_args()
    run(a.model, a.layer)
