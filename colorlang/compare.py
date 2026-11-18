"""Compare a set of similar words by what distinguishes them from each other.

Words of one kind (the days of the week) share most of their color reading: a single
"day of the week" feature pushes all seven toward yellow. Subtracting the set's average score
leaves what is specific to each word. Those differences are small, so each word is scored in many
carrier sentences and we report how consistent the differences are, to separate signal from noise.
"""
from __future__ import annotations

import numpy as np

from .config import COLOR_NAMES

# Neutral contexts ending in the word. None mentions color.
CARRIERS = [
    "{w}", "The word {w}", "I was thinking about {w}", "Let me tell you about {w}",
    "It reminds me of {w}", "What comes to mind is {w}", "She wrote down the word {w}",
    "We talked about {w}", "My answer is {w}", "Consider {w}", "Nothing compares to {w}",
    "He kept mentioning {w}", "The topic today is {w}", "All I remember is {w}",
    "They asked about {w}", "The title was simply {w}", "Everything changed with {w}",
    "A poem about {w}", "Think of {w}", "The first thing I said was {w}",
]
MAX_WORDS = 40


def split_half_reliability(R: np.ndarray, n_splits: int = 50, seed: int = 0) -> float:
    """R: [n_carriers, n_words, n_colors] relative scores. Correlate the word-by-color pattern
    from one random half of the carriers with the other half, then apply the Spearman-Brown
    correction to estimate the reliability of the full-set average. ~0 = noise, ~1 = stable."""
    rng = np.random.default_rng(seed)
    K = R.shape[0]
    rs = []
    for _ in range(n_splits):
        perm = rng.permutation(K)
        a, b = R[perm[: K // 2]].mean(0).ravel(), R[perm[K // 2:]].mean(0).ravel()
        if a.std() > 0 and b.std() > 0:
            rs.append(np.corrcoef(a, b)[0, 1])
    r = float(np.mean(rs)) if rs else 0.0
    return 2 * r / (1 + r) if r > -1 else -1.0


def compare(logit_fn, words: list[str]) -> dict:
    """logit_fn(texts) -> [n, n_colors] probe logits at each text's last token."""
    words = [w.strip() for w in words if w.strip()][:MAX_WORDS]
    words = list(dict.fromkeys(words))
    if len(words) < 2:
        raise ValueError("need at least two different words")
    texts = [c.format(w=w) for c in CARRIERS for w in words]
    Z = np.asarray(logit_fn(texts), dtype=np.float64).reshape(len(CARRIERS), len(words), len(COLOR_NAMES))
    Z = Z - Z.mean(-1, keepdims=True)                 # softmax ignores a shift shared by all colors
    R = Z - Z.mean(1, keepdims=True)                  # relative to the set, within each carrier
    rel, absolute = R.mean(0), Z.mean(0)              # [n_words, n_colors]
    e = np.exp(absolute - absolute.max(-1, keepdims=True))
    probs = e / e.sum(-1, keepdims=True)
    top_rel = rel.argmax(1)
    # In how many of the carrier sentences does the word's relative top color come out the same?
    consistency = (R.argmax(-1) == top_rel[None, :]).mean(0)
    # Noise level of a relative score: standard error across carriers.
    sem = R.std(0, ddof=1) / np.sqrt(len(CARRIERS))
    return {
        "n_carriers": len(CARRIERS),
        "reliability": split_half_reliability(R),
        "shared": [round(float(v), 3) for v in absolute.mean(0)],   # what the whole set has in common
        "words": [{
            "word": w,
            "probs": [round(float(v), 4) for v in probs[i]],
            "relative": [round(float(v), 3) for v in rel[i]],
            "sem": [round(float(v), 3) for v in sem[i]],
            "top_relative": int(top_rel[i]),
            "consistency": round(float(consistency[i]), 3),
        } for i, w in enumerate(words)],
    }
