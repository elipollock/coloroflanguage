"""Explain the color probe in terms of SAE features.

    python -m colorlang.decompose [--model gemma-2-2b]

The probe's logit for color c is linear in the residual stream x, and the SAE writes
x = sum_j act_j * d_j + b_dec + error. So the logit splits exactly into

    logit_c(x) = sum_j act_j * (d_j . w_c)   <- one term per feature that actually fired
               + (b_dec . w_c + b_c)          <- constant
               + error . w_c                  <- the part of the signal the SAE does not capture

Only features above their firing threshold contribute, so nothing sub-threshold is amplified.
Probe weights are centered across colors first (softmax ignores a shift shared by all colors),
so a contribution means "pushes toward this color relative to the average color".
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .config import ARTIFACTS, COLOR_NAMES, load_concepts, slug
from .labels import get_labels
from .probe import get_activations
from .sae import encode, load_sae


class Decomposer:
    def __init__(self, sae: dict, W: np.ndarray, b: np.ndarray):
        self.sae = sae
        self.Wc = (W - W.mean(0)).astype(np.float32)          # [n_colors, d]
        self.bc = (b - b.mean()).astype(np.float32)
        self.P = sae["W_dec"] @ self.Wc.T                      # [n_feat, n_colors]: d_j . w_c
        self.const = sae["b_dec"] @ self.Wc.T + self.bc        # [n_colors]

    def __call__(self, x: np.ndarray):
        """x: [n, d] -> feature activations [n, n_feat], and per-color [n, n_colors] arrays:
        total centered logit, the part carried by SAE features, and the unexplained remainder."""
        acts = encode(self.sae, x)
        total = x @ self.Wc.T + self.bc
        feat = acts @ self.P
        return acts, total, feat, total - feat - self.const


def run(model_name: str = "gemma-2-2b", labels: bool = True) -> dict:
    name = slug(model_name)
    probe_meta = json.loads((ARTIFACTS / f"probe_{name}.json").read_text())
    layer = probe_meta["layer"]
    p = np.load(ARTIFACTS / f"probe_{name}.npz")
    X, y, groups, _, _ = get_activations(model_name)
    sae = load_sae(model_name, layer)
    dec = Decomposer(sae, p["W"], p["b"])
    acts, total, feat, resid = dec(X[:, layer])

    # How much of the probe's decision survives if it only sees what the SAE features carry?
    full_pred, sae_pred, resid_pred = total.argmax(1), (feat + dec.const).argmax(1), (resid + dec.const).argmax(1)
    win = np.arange(len(y)), full_pred
    summary = {
        "probe_acc_on_these_prompts": float((full_pred == y).mean()),
        "features_only_acc": float((sae_pred == y).mean()),
        "features_only_agreement_with_probe": float((sae_pred == full_pred).mean()),
        "residual_only_acc": float((resid_pred == y).mean()),
        "mean_winning_logit": float(total[win].mean()),
        "mean_feature_part": float(feat[win].mean()),
        "mean_constant_part": float(dec.const[full_pred].mean()),
        "mean_residual_part": float(resid[win].mean()),
        "mean_active_features": float((acts > 0).sum(1).mean()),
    }
    print(f"{sae['path']} at hidden_states[{layer}]")
    print(f"probe accuracy (training prompts): {summary['probe_acc_on_these_prompts']:.3f}; "
          f"from SAE features alone: {summary['features_only_acc']:.3f}; from the SAE's error alone: {summary['residual_only_acc']:.3f}")
    print(f"winning-color logit {summary['mean_winning_logit']:.2f} = features {summary['mean_feature_part']:.2f} "
          f"+ constant {summary['mean_constant_part']:.2f} + unexplained {summary['mean_residual_part']:.2f}", flush=True)

    # Which features does the probe lean on for each color, averaged over that color's concepts?
    concepts = load_concepts()
    per_color = {}
    for c, color in enumerate(COLOR_NAMES):
        rows = y == c
        contrib = acts[rows].mean(0) * dec.P[:, c]
        top = [int(j) for j in np.argsort(-contrib)[:8] if contrib[j] > 0]
        per_color[color] = []
        for j in top:
            fired = np.unique(groups[rows & (acts[:, j] > 0)])
            strongest = sorted(fired, key=lambda g: -acts[groups == g, j].mean())[:6]
            per_color[color].append({
                "index": j, "mean_contribution": float(contrib[j]),
                "fires_on_share_of_color": float(len(fired) / len(np.unique(groups[rows]))),
                "top_concepts": [concepts[g][0] for g in strongest],
                "url": f"https://www.neuronpedia.org/{sae['np_model']}/{sae['np_source']}/{j}"})
    if labels:
        ids = sorted({f["index"] for fs in per_color.values() for f in fs})
        names = get_labels(sae["np_model"], sae["np_source"], ids)
        for fs in per_color.values():
            for f in fs:
                f["label"] = names.get(f["index"])
    for color, fs in per_color.items():
        print(f"  {color}")
        for f in fs[:4]:
            print(f"      #{f['index']:<6} +{f['mean_contribution']:.2f}  fires on {f['fires_on_share_of_color']:.0%}  "
                  f"[{f.get('label')}] {f['top_concepts'][:4]}")

    meta = {"model": model_name, "layer": layer, "sae": sae["path"], "sae_layer": sae["sae_layer"],
            "sae_folder": sae["folder"], "neuronpedia": f"{sae['np_model']}/{sae['np_source']}",
            "summary": summary, "per_color": per_color}
    (ARTIFACTS / f"decomp_{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"saved artifacts/decomp_{name}.json")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-2-2b")
    ap.add_argument("--no-labels", action="store_true")
    a = ap.parse_args()
    run(a.model, not a.no_labels)
