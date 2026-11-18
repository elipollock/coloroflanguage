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


@app.local_entrypoint()
def main(model: str = "gemma-2-2b", layer: int = -1):
    from pathlib import Path

    out = Path(__file__).parent / "artifacts"
    out.mkdir(exist_ok=True)
    for name, data in train.remote(model, None if layer < 0 else layer).items():
        (out / name).write_bytes(data)
        print("wrote", out / name)
