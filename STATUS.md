# Where things stand

Last updated 2026-11-18. See [README.md](README.md) for the method and full results.

## What exists

- **Color probe** (`colorlang/probe.py`): 11-way linear probe on the residual stream, trained on
  378 concrete concepts. Gemma-2-2b layer 8: 63% on unseen concepts (chance 9%). GPT-2 small
  layer 5: 30%.
- **Decomposition** (`colorlang/decompose.py`): splits the probe's score for a word into
  contributions from SAE features that fired on it (Gemma Scope 16k, layer 7; GPT-2 res-jb).
- **Color-vs-category test** (`colorlang/category.py`): Gemma's probe reads more than category
  (54% where the category guess is wrong) but drops to 37% when a whole category is unseen.
  GPT-2's probe is no better than category alone.
- **Relative comparison** (`colorlang/compare.py`): colors of similar words relative to their
  set, across 20 carrier sentences.
- **Viewer** (`web/index.html`, `colorlang/server.py`): hover text to see each word's color and
  the SAE features behind it; "Compare similar words" panel.
- **Modal app** (`modal_app.py`): training run and a live scorer for Gemma.

## Picking it back up

Environment (kept outside this OneDrive folder):

- Python venv: `C:\Users\elibp\.venvs\coloroflanguage` (CPU torch, no local GPU)
- Activation caches: `~/.cache/colorlang/acts_gpt2.npz`, `acts_gemma-2-2b.npz`. With these,
  `probe`, `decompose`, `category` and `sae` all rerun locally at no cost.
- Modal: token in `~/.modal.toml`; `modal` is not on PATH, use `python -m modal`.
- No Hugging Face token; Gemma loads from the ungated mirror `unsloth/gemma-2-2b`.

Start the Gemma viewer (the first request after idling takes about a minute to wake the GPU):

```
C:\Users\elibp\.venvs\coloroflanguage\Scripts\python.exe -m colorlang.server --model gemma-2-2b --backend modal --port 8766
```

GPT-2 viewer, fully local: same command with no `--model`/`--backend` and `--port 8765`.

After changing anything under `colorlang/` or `artifacts/` that the scorer uses, redeploy:
`python -m modal deploy modal_app.py`.

## Modal state

- App `coloroflanguage` is **deployed**. It has no public URL, runs on a T4 only while the viewer
  is calling it, and shuts down after two idle minutes, so it costs nothing while unused.
  Remove it with `python -m modal app stop coloroflanguage`.
- Volume `colorlang-cache` holds the Gemma weights, the SAE and the cached activations.
- Spend so far: an estimated $0.40–0.50 of the $26 credit. This is an estimate from run times,
  not read from the billing page.

## Open questions

1. **Is it color or category?** Partly both. The balanced-dataset and conflict-prompt tests
   below would settle more.
2. **Are relative differences within a set meaningful?** They are stable across sentences, and
   months come out seasonal, but stable is not the same as "about color". Days of the week have
   no external check.
3. **How much does context move a word's color** at layer 8? Not measured.

## Next steps, roughly in order

1. **Category-balanced dataset**: every category containing every color about equally (flowers,
   gems, fruits, birds), retrain, and rerun the decomposition to see whether color features
   replace category features. Needs new activations: one short Modal run (about $0.05).
2. **Conflict prompts** ("a blue banana", "the red grass"): does the reading follow the stated
   color or the object's usual one? Same Modal run as above.
3. **Global baseline**: subtract each color's average score over ordinary text, to remove the
   gray default (about +1.1 of any gray score is baseline).
4. **Feature-level view of relative differences**: which SAE features separate Wednesday from
   Friday, by centering the decomposition within a set.
5. **Compare with human data** on color-emotion and synesthetic associations.
6. Larger steps if the above hold up: steering with color features; attribution/circuit tracing
   from abstract words to the color direction.

## Known rough edges

- The probe gives a color to every token, including function words; low-confidence readings are
  noise and the viewer does not suppress them.
- The split-half reliability number in the compare panel is near 1.0 for every set tried and is
  not informative; the per-word "same in N of 20" count is the useful one.
- `colorlang/sae.py`'s standalone color-feature search is kept as an experiment but is no longer
  used by the viewer. Its `artifacts/sae_*.npz` files are not needed for serving.
- `.claude/launch.json` contains a machine-specific venv path.
- The concept list and category tags are hand-written and small (378 concepts, 11 categories).
- The GPT-2 viewer has not been re-opened since the decomposition and compare features were added.
