"""Write a poem while a color patch is added to the residual stream.

A patch (see colorspace.PatchMaker) is the direction that separates one shade's activation from
the average color. Here it is added to the residual stream at one layer, on every token, while
the instruction-tuned model answers "Write a short poem."

Each poem is then scored with the *unsteered* model:
  judge      Ask the model which of the eleven basic colors best matches the poem, and read its
             answer distribution. This is independent of the patch: only the poem's text is seen.
  mentions   Does the poem literally name the target color? Separates "says gray" from "feels gray".
  nll        Average negative log-likelihood of the poem. Rises when steering breaks fluency.
"""
from __future__ import annotations

import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import COLOR_NAMES, MODELS

POEM_PROMPT = "<start_of_turn>user\nWrite a short poem.<end_of_turn>\n<start_of_turn>model\n"
JUDGE_PROMPT = ("<start_of_turn>user\nHere is a poem:\n\n{poem}\n\nWhich one color best matches the mood and imagery of "
                "this poem? Answer with one word from: " + ", ".join(COLOR_NAMES) + ".<end_of_turn>\n<start_of_turn>model\n")
TONE_PROMPT = ("<start_of_turn>user\nHere is a poem:\n\n{poem}\n\nIs the imagery of this poem mostly dark or mostly "
               "light? Answer with one word: dark or light.<end_of_turn>\n<start_of_turn>model\n")
SPELLINGS = {c: [c] for c in COLOR_NAMES} | {"gray": ["gray", "grey"]}


class Steerer:
    def __init__(self, model_name: str = "gemma-2-2b-it", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        repo = MODELS.get(model_name, model_name)
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).to(self.device).eval()
        inner = getattr(self.model, "model", None)
        self.body = inner if inner is not None and hasattr(inner, "layers") else self.model.transformer
        self.layers = self.body.layers if hasattr(self.body, "layers") else self.body.h
        self.softcap = getattr(self.model.config, "final_logit_softcapping", None)
        self.bos = self.tok.bos_token_id
        end = self.tok.convert_tokens_to_ids("<end_of_turn>")
        self.stop = {self.tok.eos_token_id} | ({end} if isinstance(end, int) and end >= 0 and end != self.tok.unk_token_id else set())
        self._hook = None
        self.color_ids = [self._answer_ids(SPELLINGS[c]) for c in COLOR_NAMES]

    def _answer_ids(self, words: list[str]) -> list[int]:
        """First-token ids of a word in the forms a model might answer with."""
        forms = [f for w in words for f in (w, w.capitalize(), " " + w, " " + w.capitalize())]
        return sorted({self.tok(f, add_special_tokens=False)["input_ids"][0] for f in forms})

    # ------------------------------------------------------------ patching
    def _patch(self, layer: int | None, vecs: torch.Tensor | None):
        """Add vecs[b] to hidden_states[layer] (the input of block `layer`) on every token but BOS."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        if layer is None or vecs is None:
            return
        v = vecs.to(self.device)[:, None, :]

        def hook(_module, _inputs, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > 1:                       # first call sees the whole prompt: leave BOS alone
                h = torch.cat([h[:, :1], h[:, 1:] + v], dim=1)
            else:
                h = h + v
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        self._hook = self.layers[layer - 1].register_forward_hook(hook)

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        """Logits for selected positions only. The vocabulary is large (256k for Gemma), so
        unembedding every position of a batch would not fit on a small GPU."""
        logits = self.model.lm_head(h)
        if self.softcap:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def _ids(self, text: str) -> list[int]:
        return [self.bos] + self.tok(text, add_special_tokens=False)["input_ids"]

    # ------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, layer: int | None, vecs: np.ndarray | None, seeds: list[int], prompt: str = POEM_PROMPT,
                 max_new: int = 64, temperature: float = 0.8, top_p: float = 0.95) -> list[str]:
        """One completion per row. Row b gets patch vecs[b] and the random stream of seeds[b], so two
        rows with the same seed make identical choices until the patch changes the probabilities."""
        B = len(seeds)
        self._patch(layer, None if vecs is None else torch.as_tensor(vecs, dtype=torch.float32))
        u = torch.tensor(np.stack([np.random.default_rng(s).random(max_new) for s in seeds]), device=self.device)
        ids = torch.tensor([self._ids(prompt)] * B, device=self.device)
        out = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        past, step_in = None, ids
        try:
            for t in range(max_new):
                res = self.body(input_ids=step_in, past_key_values=past, use_cache=True)
                past = res.past_key_values
                probs = torch.softmax(self._head(res.last_hidden_state[:, -1]).double() / temperature, dim=-1)
                sp, si = probs.sort(dim=-1, descending=True)
                keep = (sp.cumsum(-1) - sp) < top_p                      # nucleus: smallest set reaching top_p
                sp = sp * keep
                cdf = (sp / sp.sum(-1, keepdim=True)).cumsum(-1)
                pick = torch.searchsorted(cdf, u[:, t:t + 1].clamp(max=1 - 1e-9)).clamp(max=cdf.shape[1] - 1)
                nxt = si.gather(1, pick)[:, 0]
                for b in range(B):
                    if not done[b]:
                        if int(nxt[b]) in self.stop:
                            done[b] = True
                        else:
                            out[b].append(int(nxt[b]))
                if bool(done.all()):
                    break
                step_in = nxt[:, None]
        finally:
            self._patch(None, None)
        return [self.tok.decode(o, skip_special_tokens=True).strip() for o in out]

    # ------------------------------------------------------------ scoring (always unsteered)
    @torch.no_grad()
    def _states(self, texts: list[str], batch_size: int = 16):
        """Yields (final hidden states [T, d], ids) per text, from right-padded batches."""
        self._patch(None, None)
        for i in range(0, len(texts), batch_size):
            rows = [self._ids(t) for t in texts[i:i + batch_size]]
            T = max(map(len, rows))
            inp = torch.full((len(rows), T), self.bos, dtype=torch.long)
            mask = torch.zeros((len(rows), T), dtype=torch.long)
            for b, r in enumerate(rows):
                inp[b, :len(r)] = torch.tensor(r)
                mask[b, :len(r)] = 1
            hidden = self.body(input_ids=inp.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state
            for b, r in enumerate(rows):
                yield hidden[b, :len(r)], r

    @torch.no_grad()
    def _choose(self, prompts: list[str], option_ids: list[list[int]]) -> np.ndarray:
        """The model's answer distribution over a fixed set of one-word options."""
        out = []
        for hidden, _ in self._states(prompts):
            last = self._head(hidden[-1]).float()
            score = torch.stack([torch.logsumexp(last[ids], dim=0) for ids in option_ids])
            out.append(torch.softmax(score, dim=0).cpu().numpy())
        return np.array(out)

    def judge(self, poems: list[str]) -> np.ndarray:
        """[n, n_colors]: which basic color the model says best matches each poem."""
        return self._choose([JUDGE_PROMPT.format(poem=p) for p in poems], self.color_ids)

    def judge_light(self, poems: list[str]) -> np.ndarray:
        """[n]: probability the model calls the poem's imagery light rather than dark."""
        return self._choose([TONE_PROMPT.format(poem=p) for p in poems],
                            [self._answer_ids(["dark"]), self._answer_ids(["light"])])[:, 1]

    @torch.no_grad()
    def nll(self, poems: list[str], prompt: str = POEM_PROMPT) -> np.ndarray:
        """Mean negative log-likelihood per token of each poem as an answer to the prompt."""
        n_prompt = len(self._ids(prompt))
        out = []
        for hidden, ids in self._states([prompt + p for p in poems]):
            if len(ids) <= n_prompt:
                out.append(float("nan"))
                continue
            lp = torch.log_softmax(self._head(hidden[n_prompt - 1:-1]).float(), dim=-1)
            tgt = torch.tensor(ids[n_prompt:], device=lp.device)
            out.append(float(-lp.gather(1, tgt[:, None]).mean()))
        return np.array(out)


def mentions(poem: str, color: str) -> bool:
    return bool(re.search(r"\b(" + "|".join(SPELLINGS[color]) + r")", poem.lower()))


# ---------------------------------------------------------------- sweep

def run_sweep(model_name: str = "gemma-2-2b-it", layers=(4, 8, 12, 16), strengths=(0.5, 1.0, 2.0, 4.0),
              seeds=(0, 1, 2), method: str = "knn", st: Steerer | None = None) -> dict:
    """Steer toward each of the eleven basic colors at every layer x strength and score the poems.
    Strength is the patch's norm as a multiple of the typical residual norm at that layer."""
    from .colorspace import PatchMaker, get_color_activations, hex_to_oklab, load_named_colors
    from .config import COLORS

    _, _, lab = load_named_colors()
    A = get_color_activations(model_name)
    st = st or Steerer(model_name)
    seeds = tuple(seeds)
    targets = hex_to_oklab(list(COLORS.values()))
    row_color = [c for c in range(len(COLOR_NAMES)) for _ in seeds]
    row_seed = [s for _ in COLOR_NAMES for s in seeds]

    def score(poems, layer, strength):
        probs, nll = st.judge(poems), st.nll(poems)
        return [{"layer": layer, "strength": strength, "color": COLOR_NAMES[c], "seed": s, "poem": p,
                 "judge": [round(float(v), 4) for v in pr], "target_prob": float(pr[c]),
                 "mentions_target": mentions(p, COLOR_NAMES[c]),
                 "mentions_any": any(mentions(p, x) for x in COLOR_NAMES), "nll": float(n)}
                for p, c, s, pr, n in zip(poems, row_color, row_seed, probs, nll)]

    base = st.generate(None, None, list(seeds))
    rows = score([base[seeds.index(s)] for s in row_seed], None, 0.0)
    print(f"baseline: target prob {np.mean([r['target_prob'] for r in rows]):.3f}, nll {np.nanmean([r['nll'] for r in rows]):.2f}", flush=True)
    for L in layers:
        pm = PatchMaker(lab, A[:, L], method)
        P = pm(targets)
        unit = P / np.linalg.norm(P, axis=1, keepdims=True)
        scale = float(np.linalg.norm(A[:, L], axis=1).mean())
        for s in strengths:
            poems = st.generate(L, unit[row_color] * (s * scale), row_seed)
            new = score(poems, L, s)
            rows += new
            print(f"layer {L:2d} strength {s:<4} target prob {np.mean([r['target_prob'] for r in new]):.3f}  "
                  f"names the color {np.mean([r['mentions_target'] for r in new]):.2f}  nll {np.nanmean([r['nll'] for r in new]):.2f}", flush=True)
    return {"model": model_name, "method": method, "prompt": POEM_PROMPT, "layers": list(layers),
            "strengths": list(strengths), "seeds": list(seeds), "colors": COLOR_NAMES, "rows": rows}


# Pairs of one hue at two lightnesses, to test whether a patch carries more than the basic color.
SHADES = {
    "charcoal": "#3f4347", "pale gray": "#d8dcd6", "navy": "#01153e", "sky blue": "#75bbfd",
    "forest green": "#06470c", "mint": "#9ffeb0", "maroon": "#650021", "pale pink": "#ffcfdc",
    "dark purple": "#35063e", "lavender": "#c79fef", "mustard": "#ceb301", "pale yellow": "#ffff84",
}


def run_shades(model_name: str = "gemma-2-2b-it", layer: int = 8, strengths=(0.3, 0.5), seeds=(0, 1, 2, 3, 4),
               method: str = "knn", st: Steerer | None = None) -> dict:
    """Steer toward light and dark versions of the same hues; judge each poem as dark or light."""
    from .colorspace import PatchMaker, get_color_activations, hex_to_oklab, load_named_colors

    _, _, lab = load_named_colors()
    A = get_color_activations(model_name)
    st = st or Steerer(model_name)
    targets = hex_to_oklab(list(SHADES.values()))
    P = PatchMaker(lab, A[:, layer], method)(targets)
    unit = P / np.linalg.norm(P, axis=1, keepdims=True)
    scale = float(np.linalg.norm(A[:, layer], axis=1).mean())
    names = list(SHADES)
    row_shade = [i for i in range(len(names)) for _ in seeds]
    row_seed = [s for _ in names for s in seeds]
    rows = []
    base = st.generate(None, None, list(seeds))
    for p, s, l, n in zip(base, seeds, st.judge_light(base), st.nll(base)):
        rows.append({"shade": None, "strength": 0.0, "seed": s, "poem": p, "light_prob": float(l), "nll": float(n)})
    for strength in strengths:
        poems = st.generate(layer, unit[row_shade] * (strength * scale), row_seed)
        for p, i, s, l, n, j in zip(poems, row_shade, row_seed, st.judge_light(poems), st.nll(poems), st.judge(poems)):
            rows.append({"shade": names[i], "hex": SHADES[names[i]], "lightness": float(targets[i, 0]), "strength": strength,
                         "seed": s, "poem": p, "light_prob": float(l), "nll": float(n),
                         "judge": [round(float(v), 4) for v in j]})
        print(f"strength {strength}: " + ", ".join(
            f"{n} {np.mean([r['light_prob'] for r in rows if r['shade'] == n and r['strength'] == strength]):.2f}" for n in names), flush=True)
    return {"model": model_name, "layer": layer, "strengths": list(strengths), "seeds": list(seeds),
            "shades": SHADES, "colors": COLOR_NAMES, "rows": rows}
