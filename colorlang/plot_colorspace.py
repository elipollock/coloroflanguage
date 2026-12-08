"""Picture of the model's color geometry.

    python -m colorlang.plot_colorspace [--model gemma-2-2b-it]

Each dot is one named color, painted in its real color. Left: where it sits in perceptual color
space (OKLab hue plane). Middle: where a linear readout of the model's activations puts it, for
colors whose head word the readout never saw. Right: the same for lightness.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import ARTIFACTS, slug

SURFACE, INK, MUTED, GRID = "#8f9094", "#111214", "#2b2c30", "#a4a5a9"   # mid-gray so pale and dark dots both show


def run(model_name: str = "gemma-2-2b-it") -> str:
    name = slug(model_name)
    meta = json.loads((ARTIFACTS / f"colorspace_{name}.json").read_text())
    z = np.load(ARTIFACTS / f"colorspace_{name}.npz")
    lab, dec, hexes = z["lab"], z["decoded"], meta["hex"]
    r2 = meta["r2_head_out"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.9), facecolor=SURFACE)
    lim = 0.36
    for ax, pts, title in ((axes[0], lab, "Where each named color really is"),
                           (axes[1], dec, "Where the model's activations put it")):
        ax.scatter(pts[:, 1], pts[:, 2], c=hexes, s=26, linewidths=0.3, edgecolors=SURFACE)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
               xlabel="green  ←   →  red", ylabel="blue  ←   →  yellow")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    axes[1].text(0.03, 0.03, f"linear readout, layer {meta['layer']}; head word unseen\n"
                 f"R² = {r2[1]:.2f} (green–red), {r2[2]:.2f} (blue–yellow)",
                 transform=axes[1].transAxes, fontsize=9, color=INK, va="bottom")

    ax = axes[2]
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
    ax.scatter(lab[:, 0], dec[:, 0], c=hexes, s=26, linewidths=0.3, edgecolors=SURFACE)
    ax.set(xlim=(0.1, 1.02), ylim=(0.1, 1.02), aspect="equal", xlabel="true lightness", ylabel="lightness read from the model")
    ax.set_title("Lightness, dark to pale", loc="left", fontsize=12, fontweight="bold", pad=10)
    ax.text(0.03, 0.95, f"R² = {r2[0]:.2f}", transform=ax.transAxes, fontsize=9, color=INK, va="top")

    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"{meta['n_colors']} named colors in {model_name}: the residual stream encodes a color's position, not just its name",
                 x=0.012, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    out = ARTIFACTS / f"colorspace_{name}.png"
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"saved {out}")
    return str(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-2-2b-it")
    run(ap.parse_args().model)
