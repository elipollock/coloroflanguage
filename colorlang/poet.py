"""From a picked shade to a steered poem (the live side of colorspace.py and steer.py).

ShadeMap turns any hex color into a patch: a blend of the activations of the nearest named
colors, minus the all-color average. It needs only the saved anchors, so the viewer can show a
shade's recipe instantly without a GPU. Poet adds the patch while the model writes a poem.
"""
from __future__ import annotations

import json
import re

import numpy as np

from .colorspace import PatchMaker, hex_to_oklab
from .config import ARTIFACTS, COLOR_NAMES, slug

STEER_MODEL = "gemma-2-2b-it"
MAX_STRENGTH = 1.0
# Survey names that are insults or bodily fluids rather than colors. Left out of the anchors, so
# they neither appear in a recipe nor pull a poem toward their subject.
CRUDE = re.compile(r"\b(poo|poop|puke|vomit|snot|shit|booger|barf|diarrhea|bile|piss|pus|sick|sickly|nasty|icky|gross|ugly)\b")
HEX = re.compile(r"#[0-9a-fA-F]{6}")


def available(model_name: str = STEER_MODEL) -> bool:
    return (ARTIFACTS / f"colorspace_{slug(model_name)}.npz").exists()


class ShadeMap:
    def __init__(self, model_name: str = STEER_MODEL):
        name = slug(model_name)
        meta = json.loads((ARTIFACTS / f"colorspace_{name}.json").read_text())
        z = np.load(ARTIFACTS / f"colorspace_{name}.npz")
        keep = [i for i, n in enumerate(meta["names"]) if not CRUDE.search(n)]
        self.model, self.layer = model_name, int(meta["layer"])
        self.names = [meta["names"][i] for i in keep]
        self.hexes = [meta["hex"][i] for i in keep]
        anchors = z["anchors"][keep].astype(np.float32)
        self.scale = float(np.linalg.norm(anchors, axis=1).mean())      # typical activation size at this layer
        self.pm = PatchMaker(z["lab"][keep].astype(np.float64), anchors, "knn")

    @staticmethod
    def check(hex_color: str) -> str:
        if not HEX.fullmatch(hex_color or ""):
            raise ValueError("expected a color like #a1b2c3")
        return hex_color.lower()

    def recipe(self, hex_color: str) -> list[dict]:
        """The named colors blended into this shade's patch, largest share first."""
        idx, w = self.pm.weights(hex_to_oklab([self.check(hex_color)]))
        order = np.argsort(-w[0])
        return [{"name": self.names[idx[0, k]], "hex": self.hexes[idx[0, k]], "weight": float(w[0, k])} for k in order]

    def patch(self, hex_color: str, strength: float) -> np.ndarray:
        """Patch of size strength x the typical activation size."""
        p = self.pm(hex_to_oklab([self.check(hex_color)]))[0]
        return (p / (np.linalg.norm(p) + 1e-9) * (strength * self.scale)).astype(np.float32)


class Poet:
    def __init__(self, model_name: str = STEER_MODEL):
        from .steer import Steerer

        self.shades = ShadeMap(model_name)
        self.st = Steerer(model_name)

    def tidy(self, poem: str, max_new: int) -> str:
        """Drop the unfinished last line of a poem that ran into the length limit."""
        if len(self.st.tok(poem, add_special_tokens=False)["input_ids"]) >= max_new - 2 and "\n" in poem:
            poem = poem[:poem.rindex("\n")]
        return poem.strip()

    def write(self, hex_color: str, strength: float = 0.4, seed: int = 0, max_new: int = 110) -> dict:
        """One poem with the patch and one without, drawn with the same random numbers, each with the
        unsteered model's answer to "which color best matches this poem?"."""
        strength = float(min(max(strength, 0.0), MAX_STRENGTH))
        patch = self.shades.patch(hex_color, strength)
        poems = self.st.generate(self.shades.layer, np.stack([patch, np.zeros_like(patch)]), [int(seed)] * 2, max_new=max_new)
        poems = [self.tidy(p, max_new) for p in poems]
        judged = self.st.judge(poems)
        steered, plain = ({"poem": p, "judge": [round(float(v), 4) for v in j]} for p, j in zip(poems, judged))
        return {"hex": hex_color.lower(), "strength": strength, "seed": int(seed), "layer": self.shades.layer,
                "colors": COLOR_NAMES, "steered": steered, "plain": plain, "recipe": self.shades.recipe(hex_color)}


# ---------------------------------------------------------------- precomputed gallery

def gallery_shades() -> list[str]:
    """A grid over hue, saturation and brightness, plus a ladder of grays: 225 shades."""
    import colorsys

    def hx(h, sat, val):
        return "#" + "".join(f"{round(255 * c):02x}" for c in colorsys.hsv_to_rgb(h, sat, val))

    grid = [hx(h / 18, sat, val) for h in range(18) for sat in (0.3, 0.6, 1.0) for val in (0.25, 0.5, 0.75, 1.0)]
    return grid + [hx(0, 0, v / 8) for v in range(9)]


def run_gallery(model_name: str = STEER_MODEL, strengths=(0.3, 0.45, 0.6), seeds=(0, 1), batch: int = 48,
                max_new: int = 110, limit: int | None = None) -> dict:
    """Poems for every gallery shade at a few strengths and seeds, for the static demo page."""
    poet = Poet(model_name)
    st, sm = poet.st, poet.shades
    shades = gallery_shades()[:limit]
    pct = lambda dist: [int(round(100 * float(v))) for v in dist]

    plain = [poet.tidy(p, max_new) for p in st.generate(None, None, list(seeds), max_new=max_new)]
    out = {"model": model_name, "layer": sm.layer, "strengths": list(strengths), "seeds": list(seeds), "colors": COLOR_NAMES,
           "shades": shades, "plain": [{"t": p, "j": pct(j)} for p, j in zip(plain, st.judge(plain))], "poems": []}
    jobs = [(i, k, d) for i in range(len(shades)) for k in range(len(strengths)) for d in range(len(seeds))]
    for a in range(0, len(jobs), batch):
        chunk = jobs[a:a + batch]
        vecs = np.stack([sm.patch(shades[i], strengths[k]) for i, k, _ in chunk])
        poems = [poet.tidy(p, max_new) for p in st.generate(sm.layer, vecs, [seeds[d] for _, _, d in chunk], max_new=max_new)]
        for (i, k, d), p, j in zip(chunk, poems, st.judge(poems)):
            out["poems"].append({"s": i, "k": k, "d": d, "t": p, "j": pct(j)})
        print(f"{a + len(chunk)}/{len(jobs)} poems", flush=True)
    return out


def export_anchors(model_name: str = STEER_MODEL) -> dict:
    """Names and colors of the anchors, so the static page can show a shade's recipe by itself."""
    sm = ShadeMap(model_name)
    return {"names": sm.names, "hex": sm.hexes}
