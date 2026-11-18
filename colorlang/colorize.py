"""Score every token of a text with the color probe, and explain each reading with SAE features."""
from __future__ import annotations

import json
import re

import numpy as np

from .config import ARTIFACTS, COLOR_NAMES, COLORS, slug

N_FOR, N_AGAINST = 6, 2  # features reported per token: pushing toward / away from its color


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def load_info(model_name: str) -> dict:
    """Everything the viewer needs to know about a model's probe and its decomposition (no weights)."""
    name = slug(model_name)
    decomp = ARTIFACTS / f"decomp_{name}.json"
    return {"model": model_name, "colors": [{"name": n, "hex": h} for n, h in COLORS.items()],
            "probe": json.loads((ARTIFACTS / f"probe_{name}.json").read_text()),
            "decomp": json.loads(decomp.read_text()) if decomp.exists() else None}


class Colorizer:
    def __init__(self, model_name: str = "gpt2"):
        from .model import LM

        name = slug(model_name)
        self.meta = load_info(model_name)
        self.layer = self.meta["probe"]["layer"]
        self.lm = LM(model_name)
        p = np.load(ARTIFACTS / f"probe_{name}.npz")
        self.W, self.b = p["W"], p["b"]
        self.dec = None
        if self.meta["decomp"]:
            from .decompose import Decomposer
            from .sae import load_sae

            self.dec = Decomposer(load_sae(model_name, self.layer, self.meta["decomp"]["sae_folder"]), self.W, self.b)

    def info(self) -> dict:
        return self.meta

    def colorize(self, text: str, max_tokens: int = 600) -> dict:
        ts = self.lm.token_states(text, max_tokens)
        if not ts.pieces:
            return {"tokens": []}
        x = ts.states[:, self.layer]
        probs = softmax(x @ self.W.T + self.b)
        why = self._explain(x, probs.argmax(1)) if self.dec else None

        # Group tokens into words: a new word starts at whitespace or at punctuation boundaries.
        tokens, word = [], -1
        prev_punct = True
        for i, piece in enumerate(ts.pieces):
            core = piece.strip()
            is_punct = bool(core) and not re.search(r"\w", core)
            if i == 0 or piece[:1].isspace() or is_punct or prev_punct:
                word += 1
            prev_punct = is_punct
            tok = {"text": piece, "word": word, "probe": [round(float(v), 4) for v in probs[i]]}
            if why:
                tok["why"] = why[i]
            tokens.append(tok)
        return {"tokens": tokens}

    def last_token_logits(self, texts: list[str]) -> np.ndarray:
        """Probe logits at the final token of each text: [n_texts, n_colors]."""
        return self.lm.last_token_states(texts)[:, self.layer] @ self.W.T + self.b

    def compare(self, words: list[str]) -> dict:
        from .compare import compare

        return compare(self.last_token_logits, words)

    def _explain(self, x: np.ndarray, top: np.ndarray) -> list[dict]:
        """For each token, split the logit of its top color into SAE-feature contributions."""
        acts, total, feat, resid = self.dec(x)
        out = []
        for i, c in enumerate(top):
            contrib = acts[i] * self.dec.P[:, c]
            order = np.argsort(-contrib)
            pick = [j for j in order[:N_FOR] if contrib[j] > 0] + [j for j in order[::-1][:N_AGAINST] if contrib[j] < 0]
            out.append({
                "logit": round(float(total[i, c]), 3), "features": round(float(feat[i, c]), 3),
                "constant": round(float(self.dec.const[c]), 3), "unexplained": round(float(resid[i, c]), 3),
                "n_active": int((acts[i] > 0).sum()),
                "top": [{"index": int(j), "act": round(float(acts[i, j]), 2), "contrib": round(float(contrib[j]), 3)} for j in pick],
            })
        return out


if __name__ == "__main__":
    import sys

    cz = Colorizer()
    for tok in cz.colorize(" ".join(sys.argv[1:]) or "The firetruck raced past the lemon tree under a stormy sky.")["tokens"]:
        p = np.array(tok["probe"])
        print(f"{tok['text']!r:>14}  {COLOR_NAMES[p.argmax()]:7s} {p.max():.2f}  {[(f['index'], f['contrib']) for f in tok.get('why', {}).get('top', [])[:3]]}")
