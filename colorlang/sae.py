"""Find color features in an off-the-shelf sparse autoencoder.

    python -m colorlang.sae [--model gpt2] [--layer N]

Nothing is trained here. For each color we look for existing SAE features that
  1. fire on the color *word* itself ("red"), selectively versus the other color words, and
  2. also fire on concepts of that color (firetruck, apple, rose) more than on other concepts.
Condition 1 anchors a feature to the color rather than to a correlated category (a "vegetables"
feature separates green concepts well but is not a color representation). Condition 2 is the
synesthesia question: does the model's "red" feature light up on things that are merely red?
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .config import ARTIFACTS, COLOR_NAMES, load_concepts, slug
from .probe import get_activations

# layer_offset maps our hidden_states index h to the SAE's own layer numbering:
#   GPT-2 res-jb SAEs read resid_pre of block h          -> SAE layer h
#   Gemma Scope SAEs read the output of block h - 1      -> SAE layer h - 1
SAES = {
    "gpt2": dict(kind="relu", repo="jbloom/GPT2-Small-SAEs-Reformatted", layer_offset=0,
                 np_model="gpt2-small", np_source="{L}-res-jb"),
    "gemma-2-2b": dict(kind="jumprelu", repo="google/gemma-scope-2b-pt-res", layer_offset=-1,
                       np_model="gemma-2-2b", np_source="{L}-gemmascope-res-16k"),
}
TOP_K = 4
MIN_COVERAGE = 0.10   # must fire on at least this share of the color's concepts
MAX_BACKGROUND = 0.10  # and on at most this share of other concepts (drops generic features)
WORD_RATIO = 2.0      # activation on its own color word vs. the strongest other color word


def _gemma_scope_path(repo: str, L: int) -> tuple[str, bool]:
    """Folder of the canonical 16k-width SAE for a layer (the one Neuronpedia hosts)."""
    try:
        url = "https://raw.githubusercontent.com/jbloomAus/SAELens/main/sae_lens/pretrained_saes.yaml"
        with urllib.request.urlopen(url, timeout=20) as r:
            text = r.read().decode()
        section = text[text.index("gemma-scope-2b-pt-res-canonical:"):]
        m = re.search(rf"id: layer_{L}/width_16k/canonical\s+path: (\S+)", section)
        if m:
            return m.group(1), True
    except Exception as e:  # fall through to a reasonable default
        print(f"could not read the canonical SAE list ({e}); picking by L0")
    from huggingface_hub import list_repo_files

    opts = [f.rsplit("/", 1)[0] for f in list_repo_files(repo) if f.startswith(f"layer_{L}/width_16k/") and f.endswith("params.npz")]
    return min(opts, key=lambda p: abs(int(p.rsplit("_", 1)[1]) - 80)), False


def load_sae(model_name: str, h: int, folder: str | None = None) -> dict:
    """Load the SAE that reads hidden_states[h]. Returns arrays plus bookkeeping.
    `folder` pins the exact SAE inside the repo (skips the canonical-SAE lookup)."""
    from huggingface_hub import hf_hub_download

    spec = SAES[slug(model_name)]
    L = h + spec["layer_offset"]
    if L < 0:
        raise ValueError("no SAE for the embedding layer")
    if spec["kind"] == "relu":
        from safetensors.numpy import load_file

        path, canonical = f"blocks.{L}.hook_resid_pre", True
        w = load_file(hf_hub_download(spec["repo"], f"{path}/sae_weights.safetensors"))
        # Trained on TransformerLens activations, whose residual stream is mean-centered across
        # d_model (center_writing_weights); the encoder also subtracts b_dec first.
        sae = dict(W_enc=w["W_enc"], b_enc=w["b_enc"], W_dec=w["W_dec"], b_dec=w["b_dec"],
                   sub=w["b_dec"], threshold=np.zeros_like(w["b_enc"]), center=True)
    else:
        path, canonical = (folder, True) if folder else _gemma_scope_path(spec["repo"], L)
        w = np.load(hf_hub_download(spec["repo"], f"{path}/params.npz"))
        sae = dict(W_enc=w["W_enc"], b_enc=w["b_enc"], W_dec=w["W_dec"], b_dec=w["b_dec"],
                   sub=np.zeros_like(w["b_dec"]), threshold=w["threshold"], center=False)
    sae = {k: (v.astype(np.float32) if isinstance(v, np.ndarray) else v) for k, v in sae.items()}
    sae.update(path=f"{spec['repo']}/{path}", folder=path, canonical=canonical, sae_layer=L,
               np_model=spec["np_model"], np_source=spec["np_source"].format(L=L))
    return sae


def encode(sae: dict, x: np.ndarray) -> np.ndarray:
    """Feature activations. Covers both plain ReLU (threshold 0) and JumpReLU SAEs."""
    if bool(sae["center"]):
        x = x - x.mean(-1, keepdims=True)
    pre = (x - sae["sub"]) @ sae["W_enc"] + sae["b_enc"]
    return np.where(pre > sae["threshold"], pre, 0.0).astype(np.float32)


def explained_variance(sae: dict, x: np.ndarray) -> float:
    xc = x - x.mean(-1, keepdims=True) if bool(sae["center"]) else x
    recon = encode(sae, x) @ sae["W_dec"] + sae["b_dec"]
    return float(1 - ((xc - recon) ** 2).sum() / ((xc - xc.mean(0)) ** 2).sum())


def select(A: np.ndarray, color_of: np.ndarray, A_word: np.ndarray, k: int = TOP_K) -> dict:
    """A: [n_concepts, n_feat] mean activation per concept; A_word: [n_colors, n_feat] mean
    activation on each color word. Returns {color idx: [(feature, stats), ...]}."""
    chosen = {}
    for c in range(len(COLOR_NAMES)):
        inn, out = A[color_of == c], A[color_of != c]
        m_in, m_out = inn.mean(0), out.mean(0)
        dprime = (m_in - m_out) / np.sqrt(0.5 * (inn.var(0) + out.var(0)) + 1e-6)
        cov_in, cov_out = (inn > 0).mean(0), (out > 0).mean(0)
        other_words = np.delete(A_word, c, axis=0).max(0)
        anchored = (A_word[c] > 0) & (A_word[c] >= WORD_RATIO * other_words)
        ok = anchored & (cov_in >= MIN_COVERAGE) & (cov_out <= MAX_BACKGROUND) & (dprime > 0)
        top = [j for j in np.argsort(-dprime) if ok[j]][:k]
        chosen[c] = [(int(j), {"dprime": float(dprime[j]), "mean_in": float(m_in[j]), "mean_out": float(m_out[j]),
                               "coverage_in": float(cov_in[j]), "coverage_out": float(cov_out[j]),
                               "act_on_color_word": float(A_word[c, j])}) for j in top]
    return chosen


def color_scores(acts: np.ndarray, chosen: dict) -> np.ndarray:
    """acts: [n, n_feat] -> [n, n_colors]; each feature is scaled by its typical in-class activation."""
    S = np.zeros((acts.shape[0], len(COLOR_NAMES)), dtype=np.float32)
    for c, feats in chosen.items():
        if feats:
            S[:, c] = np.mean([acts[:, j] / max(st["mean_in"], 1e-6) for j, st in feats], axis=0)
    return S


def fetch_explanation(np_model: str, np_source: str, index: int) -> str | None:
    """Best-effort lookup of Neuronpedia's auto-interp label for a feature."""
    try:
        url = f"https://www.neuronpedia.org/api/feature/{np_model}/{np_source}/{index}"
        with urllib.request.urlopen(url, timeout=15) as r:
            exps = json.load(r).get("explanations") or []
        return exps[0].get("description") if exps else None
    except Exception:
        return None


def run(model_name: str = "gpt2", layer: int | None = None, explanations: bool = True) -> dict:
    name = slug(model_name)
    if layer is None:
        layer = max(json.loads((ARTIFACTS / f"probe_{name}.json").read_text())["layer"], -SAES[name]["layer_offset"])

    X, y, groups, X_cw, cw_y = get_activations(model_name)
    sae = load_sae(model_name, layer)
    XL = X[:, layer]
    ev = explained_variance(sae, XL)
    print(f"SAE {sae['path']} (hidden_states[{layer}]): explained variance on our prompts {ev:.3f}", flush=True)

    acts = encode(sae, XL)                                   # [n_prompts, n_features]
    concepts = np.unique(groups)
    A = np.stack([acts[groups == g].mean(0) for g in concepts])
    color_of = np.array([y[groups == g][0] for g in concepts])
    acts_cw = encode(sae, X_cw[:, layer])
    A_word = np.stack([acts_cw[cw_y == c].mean(0) for c in range(len(COLOR_NAMES))])

    # Held-out check: pick features on 4/5 of the concepts, classify the remaining 1/5.
    correct = fired = total = 0
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(A, color_of, concepts):
        S = color_scores(A[te], select(A[tr], color_of[tr], A_word))
        has = S.max(1) > 0
        correct += int(((S.argmax(1) == color_of[te]) & has).sum())
        fired += int(has.sum())
        total += len(te)
    acc, fired_frac = correct / total, fired / total
    print(f"held-out concepts: accuracy {acc:.3f} overall, {correct / max(fired, 1):.3f} where a color feature fired "
          f"({fired_frac:.0%} of concepts); chance {1 / len(COLOR_NAMES):.3f}", flush=True)

    chosen = select(A, color_of, A_word)
    all_concepts = load_concepts()
    features, idx, scale, owner = {}, [], [], []
    for c, feats in chosen.items():
        features[COLOR_NAMES[c]] = []
        for j, st in feats:
            top = np.argsort(-A[:, j])[:8]
            entry = {"index": j, **st,
                     "top_concepts": [all_concepts[concepts[i]][0] for i in top if A[i, j] > 0],
                     "url": f"https://www.neuronpedia.org/{sae['np_model']}/{sae['np_source']}/{j}"}
            if explanations:
                entry["neuronpedia_explanation"] = fetch_explanation(sae["np_model"], sae["np_source"], j)
            features[COLOR_NAMES[c]].append(entry)
            idx.append(j); scale.append(max(st["mean_in"], 1e-6)); owner.append(c)
        print(f"  {COLOR_NAMES[c]:7s} {len(feats)} features", *[
            f"\n      #{f['index']} d'={f['dprime']:.2f} cov {f['coverage_in']:.0%}/{f['coverage_out']:.0%} "
            f"[{f.get('neuronpedia_explanation')}] {f['top_concepts'][:5]}" for f in features[COLOR_NAMES[c]][:3]], flush=True)

    idx = np.array(idx, dtype=int)
    ARTIFACTS.mkdir(exist_ok=True)
    # Only the encoder columns we need, so serving does not require the full SAE.
    np.savez(ARTIFACTS / f"sae_{name}.npz", W_enc=sae["W_enc"][:, idx], b_enc=sae["b_enc"][idx],
             threshold=sae["threshold"][idx], sub=sae["sub"], center=np.array(sae["center"]),
             scale=np.array(scale, dtype=np.float32), owner=np.array(owner, dtype=int), index=idx)
    meta = {
        "model": model_name, "layer": layer, "sae": sae["path"], "canonical": sae["canonical"],
        "neuronpedia": f"{sae['np_model']}/{sae['np_source']}", "explained_variance": ev,
        "heldout_concept_acc": acc, "heldout_fired_frac": fired_frac,
        "heldout_acc_when_fired": correct / max(fired, 1),
        "top_k": TOP_K, "n_features": int(len(idx)), "features": features,
    }
    (ARTIFACTS / f"sae_{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"saved artifacts/sae_{name}.npz")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--layer", type=int, default=None, help="hidden_states index; default: the probe's layer")
    ap.add_argument("--no-explanations", action="store_true")
    a = ap.parse_args()
    run(a.model, a.layer, not a.no_explanations)
