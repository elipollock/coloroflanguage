"""Map any shade of color to a direction in the model's activation space.

    python -m colorlang.colorspace [--model gemma-2-2b-it]

The 11-color probe cannot tell teal from navy. Here we use ~950 named colors with known RGB
values (the xkcd color survey, public domain) and ask two things of the residual stream:

  decode   Can a linear readout recover a color name's position in perceptual color space
           (OKLab: lightness, green-red, blue-yellow)? If so the model has a color geometry.
  encode   Given an arbitrary shade, can we predict the activation a name for it would have?
           That prediction, minus the average over all colors, is the "patch" used for steering.

Three ways to build a patch are compared on held-out colors:
  knn        blend the activations of the nearest named colors (no assumption about geometry)
  linear     a linear map from the three OKLab coordinates
  quadratic  the same with squares and cross terms

Everything is evaluated two ways: on random held-out names, and with every name that shares a
head word held out together ("dark green", "sea green", "green" all unseen), which is the honest
test of whether the geometry generalizes rather than being read off the word "green".
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ARTIFACTS, CACHE, DATA, PROMPT_PREFIX, slug

# Contexts ending in the color name. Activations are averaged over them.
COLOR_TEMPLATES = [
    "{w}", "The color {w}", "It was painted {w}", "Her favorite color is {w}",
    "a shade of {w}", "The walls were {w}", "Everything looked {w}", "He chose {w}",
]
AXES = ["lightness", "green-red", "blue-yellow"]
KNN_K = 8


# ---------------------------------------------------------------- color space

def hex_to_oklab(hexes: list[str]) -> np.ndarray:
    """sRGB hex strings -> OKLab [n, 3] (Ottosson 2020). Distances are roughly perceptual."""
    rgb = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes], dtype=np.float64) / 255
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = lin @ np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                          [0.2119034982, 0.6806995451, 0.1073969566],
                          [0.0883024619, 0.2817188376, 0.6299787005]]).T
    return np.cbrt(lms) @ np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                                    [1.9779984951, -2.4285922050, 0.4505937099],
                                    [0.0259040371, 0.7827717662, -0.8086757660]]).T


def load_named_colors() -> tuple[list[str], list[str], np.ndarray]:
    """(names, hex codes, OKLab) from data/xkcd/rgb.txt."""
    names, hexes = [], []
    for line in (DATA / "xkcd" / "rgb.txt").read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("\t")]
        if line.startswith("#") or len(parts) < 2 or not parts[1].startswith("#") or len(parts[1]) != 7:
            continue
        names.append(parts[0])
        hexes.append(parts[1].lower())
    return names, hexes, hex_to_oklab(hexes)


# ---------------------------------------------------------------- activations

def get_color_activations(model_name: str) -> np.ndarray:
    """Template-averaged residual stream at the last token of each color name:
    [n_colors, n_layers + 1, d_model]. Cached on disk."""
    names, _, _ = load_named_colors()
    prefix = PROMPT_PREFIX.get(slug(model_name), "")
    key = json.dumps([prefix, COLOR_TEMPLATES, names])
    path = CACHE / f"colors_{slug(model_name)}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["key"]) == key:
            return z["A"]
    from .model import LM

    lm = LM(model_name)
    total = None
    for t in COLOR_TEMPLATES:
        print(f"extracting {len(names)} color names in {t!r} ...", flush=True)
        states = lm.last_token_states([prefix + t.format(w=n) for n in names])
        total = states if total is None else total + states
    A = (total / len(COLOR_TEMPLATES)).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, A=A, key=key)
    return A


# ---------------------------------------------------------------- shade -> patch

def poly_features(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab.T
    return np.stack([L, a, b, L * L, a * a, b * b, L * a, L * b, a * b], axis=1)


class PatchMaker:
    """Predicts the (centered) activation of a shade from named-color anchors."""

    def __init__(self, lab: np.ndarray, vecs: np.ndarray, method: str = "knn"):
        self.method, self.lab = method, lab
        self.mean = vecs.mean(0)
        self.V = vecs - self.mean                                   # what is specific to each color
        if method != "knn":
            F = self._features(lab)
            self.f_mean, self.f_std = F.mean(0), F.std(0) + 1e-9
            self.M, *_ = np.linalg.lstsq((F - self.f_mean) / self.f_std, self.V, rcond=None)

    def _features(self, lab):
        return lab if self.method == "linear" else poly_features(lab)

    def weights(self, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For knn: indices and weights of the nearest named colors, per query shade."""
        d = np.linalg.norm(lab[:, None] - self.lab[None], axis=-1)
        idx = np.argsort(d, axis=1)[:, :KNN_K]
        dk = np.take_along_axis(d, idx, axis=1)
        w = np.exp(-0.5 * (dk / (dk[:, -1:] + 1e-9)) ** 2 * 4)         # bandwidth set by the k-th neighbor
        return idx, w / w.sum(1, keepdims=True)

    def __call__(self, lab: np.ndarray) -> np.ndarray:
        """lab: [m, 3] -> patches [m, d]: predicted activation minus the all-color average."""
        lab = np.atleast_2d(lab)
        if self.method == "knn":
            idx, w = self.weights(lab)
            return np.einsum("mk,mkd->md", w, self.V[idx])
        return ((self._features(lab) - self.f_mean) / self.f_std) @ self.M


# ---------------------------------------------------------------- evaluation

def _folds(n, groups, seed=0):
    if groups is None:
        return list(KFold(5, shuffle=True, random_state=seed).split(np.arange(n)))
    return list(GroupKFold(5).split(np.arange(n), groups=groups))


def decode_r2(X: np.ndarray, lab: np.ndarray, groups=None) -> tuple[np.ndarray, np.ndarray]:
    """Cross-validated ridge readout of OKLab from activations. Returns (R^2 per axis, predictions)."""
    pred = np.zeros_like(lab)
    for tr, te in _folds(len(lab), groups):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(1, 6, 11)))
        pred[te] = model.fit(X[tr], lab[tr]).predict(X[te])
    r2 = 1 - ((lab - pred) ** 2).sum(0) / ((lab - lab.mean(0)) ** 2).sum(0)
    return r2, pred


def encode_eval(X: np.ndarray, lab: np.ndarray, method: str, groups=None, seed=0) -> dict:
    """How well does a patch built from *other* colors match a held-out color's real activation?"""
    rng = np.random.default_rng(seed)
    cos, cos_other, match, chance = [], [], [], []
    for tr, te in _folds(len(lab), groups):
        pm = PatchMaker(lab[tr], X[tr], method)
        P, V = pm(lab[te]), X[te] - pm.mean
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
        Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
        S = Pn @ Vn.T                                               # [patch, real activation]
        cos += list(np.diag(S))
        perm = rng.permutation(len(te))
        cos_other += list(S[np.arange(len(te)), perm])
        # Which held-out color does each patch most resemble, and how far is it from the target?
        match += list(np.linalg.norm(lab[te] - lab[te][S.argmax(1)], axis=1))
        chance += list(np.linalg.norm(lab[te] - lab[te][perm], axis=1))
    return {"cosine": float(np.mean(cos)), "cosine_to_random_color": float(np.mean(cos_other)),
            "match_distance": float(np.mean(match)), "chance_distance": float(np.mean(chance))}


def run(model_name: str = "gemma-2-2b-it") -> dict:
    name = slug(model_name)
    names, hexes, lab = load_named_colors()
    A = get_color_activations(model_name)
    heads = np.array([n.split()[-1] for n in names])
    _, head_groups = np.unique(heads, return_inverse=True)
    n_layers = A.shape[1] - 1            # the final hidden state is skipped (final norm applied)
    print(f"{model_name}: {len(names)} named colors, {len(set(heads))} distinct head words, {n_layers} layers")

    per_layer = []
    for L in range(n_layers):
        r_rand, _ = decode_r2(A[:, L], lab)
        r_head, _ = decode_r2(A[:, L], lab, head_groups)
        per_layer.append({"layer": L, "r2_random": r_rand.tolist(), "r2_head_out": r_head.tolist()})
        print(f"  layer {L:2d}  decode R2  random split {r_rand.mean():.3f}   head word unseen {r_head.mean():.3f} "
              f"(L {r_head[0]:.2f}, a {r_head[1]:.2f}, b {r_head[2]:.2f})", flush=True)
    layer = max(per_layer, key=lambda r: np.mean(r["r2_head_out"]))["layer"]
    X = A[:, layer]

    rng = np.random.default_rng(0)
    r_shuf, _ = decode_r2(X, lab[rng.permutation(len(lab))], head_groups)
    r_head, pred = decode_r2(X, lab, head_groups)
    print(f"\nlayer {layer}: R2 with head word unseen {np.round(r_head, 3).tolist()} (shuffled colors: {r_shuf.mean():.3f})")

    encode = {}
    print(f"\n  {'patch':10s} {'split':16s} {'cosine':>7s} {'vs random':>9s} {'match dist':>10s} {'chance':>7s}")
    for method in ("knn", "linear", "quadratic"):
        for split, g in (("random", None), ("head_out", head_groups)):
            e = encode_eval(X, lab, method, g)
            encode[f"{method}/{split}"] = e
            print(f"  {method:10s} {split:16s} {e['cosine']:7.3f} {e['cosine_to_random_color']:9.3f} "
                  f"{e['match_distance']:10.3f} {e['chance_distance']:7.3f}", flush=True)

    # How much of what distinguishes one color name's activation from another is color at all?
    V = X - X.mean(0)
    lin = PatchMaker(lab, X, "linear")
    explained = 1 - ((V - lin(lab)) ** 2).sum() / (V ** 2).sum()
    print(f"\nshare of between-name activation variance a 3-D color map accounts for (in-sample): {explained:.3f}")

    ARTIFACTS.mkdir(exist_ok=True)
    np.savez(ARTIFACTS / f"colorspace_{name}.npz", anchors=X.astype(np.float16), lab=lab.astype(np.float32),
             decoded=pred.astype(np.float32))
    meta = {"model": model_name, "layer": layer, "n_colors": len(names), "n_head_words": int(len(set(heads))),
            "templates": COLOR_TEMPLATES, "axes": AXES, "r2_head_out": r_head.tolist(),
            "r2_shuffled": float(r_shuf.mean()), "variance_explained_by_linear_map": float(explained),
            "encode": encode, "per_layer": per_layer, "names": names, "hex": hexes}
    (ARTIFACTS / f"colorspace_{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"saved artifacts/colorspace_{name}.npz and .json")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-2-2b-it")
    run(ap.parse_args().model)
