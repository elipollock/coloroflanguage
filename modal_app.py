"""Run the pipeline on a GPU with Modal (for models too big for a laptop CPU).

    modal run modal_app.py                 # extract activations, train probe, decompose it into SAE features
    modal deploy modal_app.py              # make live scoring available to the local viewer
    python -m colorlang.server --model gemma-2-2b --backend modal

Cost notes: everything runs on a T4 (about $0.60/hour). The training run takes a few minutes.
The deployed scorer has no public URL, only starts when the local viewer calls it, and shuts
down after two idle minutes. `modal app stop coloroflanguage` removes it.
"""
import modal

app = modal.App("coloroflanguage")
vol = modal.Volume.from_name("colorlang-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "safetensors", "huggingface_hub", "scikit-learn", "numpy", "sentencepiece")
    .env({"HF_HOME": "/cache/hf", "COLORLANG_CACHE": "/cache/acts"})
    .add_local_python_source("colorlang")
    .add_local_dir("data", "/root/data")
)
# The scorer also needs the trained artifacts, which only exist after `modal run`.
serve_image = image.add_local_dir("artifacts", "/root/artifacts")


@app.function(image=image, gpu="T4", volumes={"/cache": vol}, timeout=30 * 60)
def train(model: str = "gemma-2-2b", layer: int | None = None) -> dict[str, bytes]:
    """Extract activations (cached in the volume), train the probe, select SAE features."""
    from colorlang import decompose, probe, sae
    from colorlang.config import ARTIFACTS

    probe.run(model, layer)
    vol.commit()
    decompose.run(model)
    sae.run(model, layer)
    return {p.name: p.read_bytes() for p in ARTIFACTS.iterdir()}


@app.function(image=image, gpu="T4", volumes={"/cache": vol}, timeout=30 * 60)
def extract_colors(model: str = "gemma-2-2b-it"):
    """Activations for ~950 named colors, cached in the volume (see colorlang/colorspace.py).
    Fetch them with: modal volume get colorlang-cache acts/colors_<model>.npz <local cache dir>"""
    from colorlang import colorspace

    colorspace.get_color_activations(model)
    vol.commit()


@app.cls(image=serve_image, gpu="T4", volumes={"/cache": vol}, scaledown_window=120, timeout=120, max_containers=1)
class Scorer:
    model: str = modal.parameter(default="gemma-2-2b")

    @modal.enter()
    def load(self):
        from colorlang.colorize import Colorizer

        self.cz = Colorizer(self.model)

    @modal.method()
    def colorize(self, text: str) -> dict:
        return self.cz.colorize(text)

    @modal.method()
    def compare(self, words: list[str]) -> dict:
        return self.cz.compare(words)


# One GPU at most, asleep after 30 idle seconds: the public demo's cost cap (colorlang/gate.py) assumes both.
@app.cls(image=serve_image, gpu="T4", volumes={"/cache": vol}, scaledown_window=30, timeout=180, max_containers=1)
class Poet:
    """Writes a poem under a color patch for the viewer's color picker (see colorlang/poet.py)."""
    model: str = modal.parameter(default="gemma-2-2b-it")

    @modal.enter()
    def load(self):
        from colorlang.poet import Poet as _Poet

        self.poet = _Poet(self.model)

    @modal.method()
    def write(self, hex_color: str, strength: float = 0.4, seed: int = 0) -> dict:
        return self.poet.write(hex_color, strength, seed)


@app.local_entrypoint()
def main(model: str = "gemma-2-2b", layer: int = -1):
    from pathlib import Path

    out = Path(__file__).parent / "artifacts"
    out.mkdir(exist_ok=True)
    for name, data in train.remote(model, None if layer < 0 else layer).items():
        (out / name).write_bytes(data)
        print("wrote", out / name)


@app.function(image=image, gpu="T4", volumes={"/cache": vol}, timeout=40 * 60)
def steer_experiment(kind: str, model: str = "gemma-2-2b-it") -> dict[str, str]:
    """Steered-poem experiments (see colorlang/steer.py). Returns {file name: JSON}.
    coarse: every basic color across layers 4-16 and strengths 0.5-4.
    fine:   low strengths at layers 8 and 12, plus light/dark shades of the same hues."""
    import json

    from colorlang import steer

    if kind == "coarse":
        return {f"steer_sweep_{model}.json": json.dumps(steer.run_sweep(model))}
    st = steer.Steerer(model)
    fine = steer.run_sweep(model, layers=(8, 12), strengths=(0.15, 0.25, 0.35, 0.5, 0.7), st=st)
    shades = steer.run_shades(model, layer=8, strengths=(0.3, 0.5), st=st)
    return {f"steer_fine_{model}.json": json.dumps(fine), f"steer_shades_{model}.json": json.dumps(shades)}


@app.local_entrypoint()
def sweep(kind: str = "fine", model: str = "gemma-2-2b-it"):
    from pathlib import Path

    for name, text in steer_experiment.remote(kind, model).items():
        out = Path(__file__).parent / "artifacts" / name
        out.write_text(text, encoding="utf-8")
        print("wrote", out)


@app.function(image=serve_image, gpu="T4", volumes={"/cache": vol}, timeout=40 * 60)
def gallery_run(model: str = "gemma-2-2b-it", limit: int = 0) -> str:
    """Precomputed poems for the static demo page (see colorlang/poet.py)."""
    import json

    from colorlang import poet

    return json.dumps(poet.run_gallery(model, limit=limit or None), ensure_ascii=False)


@app.local_entrypoint()
def gallery(model: str = "gemma-2-2b-it", limit: int = 0):
    from pathlib import Path

    out = Path(__file__).parent / "docs" / "gallery.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(gallery_run.remote(model, limit), encoding="utf-8")
    print("wrote", out)
