# The Color of Language

Do language models have something like synesthesia? Many people associate colors with abstract
concepts (envy is green, Monday is yellow). This project looks for a **color representation
inside an LLM** and reads it off every token of arbitrary text. In the viewer, the page takes on
the color the model most associates with the word under your cursor.

## How color is read, and explained

**The probe.** An 11-way logistic regression on the residual stream, trained on 378 concrete
concepts with a typical color (firetruck → red). Color words are never in the training set. This
is what colors the text in the viewer.

**The explanation.** The probe's score is linear in the residual stream, and a sparse autoencoder
(the ones hosted on Neuronpedia) writes the residual stream as a sum of feature directions. So the
score for a color splits exactly into one term per SAE feature that fired on the word, plus a
remainder the SAE does not capture. Only features above their firing threshold count, so nothing
sub-threshold is amplified. The viewer shows the largest terms for the word under the cursor.

Colors are the eleven basic color terms: red, orange, yellow, green, blue, purple, pink, brown,
black, white, gray.

## Results so far

Accuracy is always on **concepts the probe never saw** (5-fold, split by concept). Chance is 9%.

| Model | Probe layer | Probe, unseen concepts | Shuffled-label control | Object-trained probe on color *words* | SAE features, unseen concepts |
|---|---|---|---|---|---|
| GPT-2 small | 5 | 30% | 10% | 52% | 1% (nothing usable) |
| Gemma-2-2b | 8 | **63%** | 8% | **98%** | 24% (28% when a feature fires) |

- Gemma has a strong, linearly readable color representation. A probe trained only on objects
  transfers almost perfectly to the color words themselves, so it is reading color rather than object category.
- On abstract words the Gemma probe gives recognizably human associations: jealousy and envy →
  green, anger and love → red, death → black, sadness and silence → gray, innocence → white,
  hope → yellow. These words were not in the training data.
- **Why abstract words get colors.** Decomposing the probe shows each association carried mostly
  by one emotion or concept feature whose direction happens to point the same way as a color:

  | Word | Color | Largest contributing feature (Neuronpedia label) | Its share of the feature total |
  |---|---|---|---|
  | jealousy | green | [#3658](https://www.neuronpedia.org/gemma-2-2b/7-gemmascope-res-16k/3658) themes related to jealousy and envy | +1.63 of +2.08 |
  | love | red | [#2472](https://www.neuronpedia.org/gemma-2-2b/7-gemmascope-res-16k/2472) the concept of love and relationships | +1.83 of +2.72 |
  | Anger | red | [#4770](https://www.neuronpedia.org/gemma-2-2b/7-gemmascope-res-16k/4770) expressions of anger and frustration | +0.97 of +2.49 |
  | Monday | yellow | [#16250](https://www.neuronpedia.org/gemma-2-2b/7-gemmascope-res-16k/16250) specific days of the week and dates | +1.27 of +1.84 |
  | hope | yellow | [#5943](https://www.neuronpedia.org/gemma-2-2b/7-gemmascope-res-16k/5943) concepts related to hope and resilience | +0.70 of +0.89 |
  | death | black | [#14335](https://www.neuronpedia.org/gemma-2-2b/7-gemmascope-res-16k/14335) terms associated with death and burial | +0.42 of +0.79 |

  The jealousy feature also fires on the word *green* and on grass, lime and emerald, so that
  association is shared machinery rather than a coincidence of the probe.
- **What the probe reads on concrete objects.** Mostly category features, not color features:
  plants → green, bodies of water → blue, stone and metals → gray, coffee and wood → brown, snow →
  white. A few are genuinely about color (e.g. #438 "references to color and contrasting shades"
  for black, #11233 "references to colors and their descriptions" for orange and yellow). So at
  this layer "color" is largely encoded as "the kind of thing that is that color".
- **How much the SAE captures.** On the training concepts, SAE features alone reproduce 98% of the
  probe's decisions for Gemma (91% for GPT-2), and carry about 70% of the winning score; the rest
  is signal the SAE misses.
- **Standalone SAE color features are too sparse to color text.** Features that fire on a color
  word and on that color's concepts exist (e.g.
  [#10018 "terms related to the color red"](https://www.neuronpedia.org/gemma-2-2b/7-gemmascope-res-16k/10018)
  fires on ruby, rose, lipstick, blush) but cover only about a third of colored concepts
  (`python -m colorlang.sae`). That mode was removed from the viewer.

### Color or category?

Color and category are tangled in the concept list (most plants are green, most water is blue),
so `python -m colorlang.category` tags every concept with one of 11 coarse categories
(`data/categories.json`) and asks how much of the probe's accuracy category could explain.

| | GPT-2 small | Gemma-2-2b |
|---|---|---|
| Chance | 9% | 9% |
| Category alone (most common color of the concept's category) | 31% | 31% |
| Probe, unseen concepts | 30% | 63% |
| Probe, on concepts where the category guess is wrong (69% of them) | 23% | 54% |
| Probe, whole category unseen in training | 17% | 37% |

- **Gemma reads more than category.** It doubles the category-only baseline and is still right
  54% of the time on concepts whose color is not their category's usual one.
- **But much of its accuracy depends on having seen the category.** Removing a whole category
  from training drops it from 63% to 37%. It holds up on fruit (68% with no fruit in training,
  across 8 colors), vegetables (53%) and materials (48%). It collapses on flowers (21%; it calls
  60% of them green), nature (25%), animals (24%) and body parts (17%).
- **GPT-2's probe is no better than category alone**, so its color signal is mostly category.

The categories are coarse and hand-assigned, so finer sub-categories (water vs. weather within
"nature") could still explain part of the within-category accuracy.

### Comparing similar words

Words of one kind share most of their color reading: one "days of the week" feature pushes all
seven days toward yellow. The viewer's **Compare similar words** panel (`colorlang/compare.py`)
scores each word at the end of 20 neutral carrier sentences, subtracts the set's average score,
and shows what is left, together with how many of the 20 sentences agree on each word's color.

On Gemma the months come out seasonally sensible although every month reads blue on its own:
October orange (18 of 20 sentences), February pink (18), March and May green (20, 17), January
gray (20), July blue (16), December brown (17). The days are less interpretable: Monday yellow
(18), Wednesday green (18), Saturday red (17), with Tuesday and Friday unstable (10 and 6).

Two cautions. The relative scores are small (about +0.4 to +1.2, versus +3 to +5 between
differently colored fruits), and a difference that is stable across sentences shows the model
treats the word consistently, not that the difference is about color. The split-half reliability
figure is near 1.0 for every set tried, so the per-word sentence count is the more useful number.

Caveats: the probe always outputs a distribution, even for "the", so low-confidence readings are
noise. Gray is the probe's default: about +1.1 of a gray score is baseline rather than evidence.
Feature descriptions are Neuronpedia's automatic labels and are sometimes wrong. The concept list is hand-written and small. Per-layer numbers and confusion matrices are in
`artifacts/*.json`.

## The inverse: from a shade to a steered poem

The goal is a color picker that turns any shade into a patch on the model's activations and has
the model write a poem under it. Stage 1 is the map from shades to activations
(`python -m colorlang.colorspace`). It uses 949 named colors with known RGB values from the xkcd
color survey (public domain, `data/xkcd/rgb.txt`), read on the instruction-tuned Gemma-2-2b.

![Named colors in true color space and as read from the model](artifacts/colorspace_gemma-2-2b-it.png)

**The model has a color geometry.** A linear readout of the layer-8 residual stream recovers a
color name's position in perceptual color space (OKLab). With every name sharing a head word held
out together ("dark green", "sea green" and "green" all unseen), R² is 0.74 for lightness, 0.78
for green–red and 0.73 for blue–yellow. With shuffled colors it is 0.00. Every layer from 5 up
gives 0.71–0.75.

**Three ways to build a patch for an arbitrary shade**, each scored on held-out colors by how
well the patch matches the color's real activation (cosine), and by how far in color space the
best-matching real color is from the target (chance is about 0.28–0.31):

| Patch | Random names held out: cosine / distance | Head word unseen: cosine / distance |
|---|---|---|
| Blend of the 8 nearest named colors | 0.50 / 0.10 | 0.28 / 0.12 |
| Linear map from 3 color coordinates | 0.38 / 0.12 | 0.23 / 0.15 |
| Quadratic map | 0.46 / 0.09 | 0.29 / 0.13 |

The nearest-names blend is the default: it is as good as the alternatives and comes with a
readable recipe (a dark gray is "30% charcoal grey, 15% dark grey blue, 13% charcoal, …").

A three-coordinate color map accounts for only 12% of what distinguishes one color name's
activation from another; the rest is the wording of the name.

### Stage 2: steering poems (`colorlang/steer.py`)

The patch is added to the residual stream at one layer, on every token, while the model answers
"Write a short poem." Strength is the patch's size relative to the typical activation at that
layer. Each poem is scored by the unsteered model: which of the eleven basic colors it says best
matches the poem, whether the poem names the target color, and how fluent the poem is (average
negative log-likelihood per token; 0.86 unsteered).

| Layer 8, strength | Judged as the target color | Names the color | Fluency (lower is better) |
|---|---|---|---|
| none | 9% | – | 0.86 |
| 0.15 | 17% | 0% | 0.77 |
| 0.25 | 17% | 0% | 0.86 |
| 0.35 | 28% | 6% | 0.97 |
| 0.5 | 36% | 0% | 1.37 |
| 0.7 | 50% | 3% | 2.14 |
| 1.0 | 56% | 0% | 3.79 |

Averages over the eleven basic colors and three random seeds each (33 poems per row).

- **It works, and it evokes rather than names.** At strength 0.5, gray gives "The city sleeps, a
  canvas of stone, / Underneath a sky of endless moan"; yellow gives "The sun dips low, a golden
  gleam, / Across the meadow, a vibrant stream". The color word itself almost never appears.
- **Usable range is about 0.35–0.5 at layer 8.** Below that the effect is faint; above about 0.7
  the poems lose coherence. Layer 12 is stronger per unit of strength (43% at 0.35) at a similar
  cost in fluency. Layers 4 and 16 were only tried at strengths of 0.5 and up.
- **Some colors steer much better than others.** At layer 8, strength 0.5: yellow 99%, gray 70%,
  green 69%, blue 42%, purple 35%, red 34%, orange 33% (usually judged yellow); pink, brown,
  black and white stay under 10%. Black poems are judged gray.
- **Shades of one hue give different poems.** Navy: "The night unfurls, a canvas black, / Stars
  like diamonds"; sky blue: "The clouds drift by, a canvas vast, / With wisps of white". Charcoal
  gives moonlit midnight, pale gray drifting clouds; maroon "a crimson stain upon the sky", pale
  pink "petals unfurl, a whisper of dawn". The automatic check for this is weak: asked "dark or
  light?", the model calls nearly every poem light (dark shades 0.89, light shades 1.00), so the
  evidence for shade sensitivity is mostly from reading the poems.

Caveats: three to five seeds per condition; the judge is the same model that wrote the poems;
unsteered poems are judged "blue", which inflates blue's baseline. All poems and scores are in
`artifacts/steer_*.json`.

### Stage 3: the color picker (`colorlang/poet.py`, top card of the viewer)

Start the Gemma viewer (`python -m colorlang.server --model gemma-2-2b --backend modal`), pick any
shade, set the strength, and press "Write poem". The viewer shows:

- the shade's recipe, the eight nearest named colors and their shares, updated as you move the
  picker (computed locally, no GPU);
- the poem written under the patch next to one written without it from the same random draws,
  so differences are due to the patch;
- for each poem, which basic color the unsteered model matches it to;
- "Another draft" for a different random seed, and a link that sends the poem to the word-by-word
  colorizer.

The patch is applied at layer 8; strength defaults to 0.4. Forty-one survey names that are insults
or bodily fluids ("puke green") are left out of the anchors. Poems run on the deployed Modal class
`Poet` (T4, about 6 seconds a poem once awake, about 40 after idling).

## The public demo (`docs/`, `modal_live.py`, `colorlang/gate.py`)

`docs/` is a static page for GitHub Pages. It needs no server: `docs/gallery.json` holds 1,350
poems written in advance (225 shades, three strengths, two drafts; `modal run modal_app.py::gallery`)
and the page shows the one for the nearest shade.

A "write a fresh poem" button appears when `LIVE_URL` in `docs/index.html` points at the public
endpoint in `modal_live.py`. That endpoint is a separate Modal app holding no GPU and no
credentials. Before a request may wake the GPU it must pass, in order: an on/off switch, input
checks (a hex color, a strength, a seed; the prompt is fixed), an allowed-origin check, a daily
budget, a queue limit and per-visitor limits. The budget is in estimated GPU dollars per UTC day
(default $2): each request is charged for its duration plus the 30 idle seconds the GPU stays
awake afterwards. Tests: `python -m unittest tests.test_gate` (needs `httpx`).

```
modal deploy modal_live.py                        # make the endpoint public
modal run modal_live.py::status                   # today's estimated spend
modal run modal_live.py::switch --enabled false   # pause fresh poems
modal app stop coloroflanguage-live               # remove the endpoint
```

Set a workspace budget in Modal's Usage & Billing page as the backstop.

## Run it

```
python -m venv .venv            # on a cloud-synced folder, put the venv elsewhere
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

GPT-2 small, entirely on a laptop CPU:

```
python -m colorlang.probe            # extract activations, train + evaluate probes per layer
python -m colorlang.decompose --model gpt2   # split the probe into res-jb SAE features
python -m colorlang.server           # viewer at http://127.0.0.1:8765
```

Gemma-2-2b on a Modal GPU (`pip install modal`, `modal token new`):

```
modal run modal_app.py               # ~10 min on a T4, roughly $0.10; writes artifacts/
modal deploy modal_app.py            # live scorer: no public URL, scales to zero after 2 idle minutes
python -m colorlang.server --model gemma-2-2b --backend modal --port 8766
```

Activations are cached in the Modal volume `colorlang-cache`. Copy them down with
`modal volume get colorlang-cache acts/acts_gemma-2-2b.npz ~/.cache/colorlang/` and every later
analysis (`python -m colorlang.decompose`) runs locally for free.
`modal app stop coloroflanguage` removes the deployment.

Gemma is loaded from the ungated mirror `unsloth/gemma-2-2b`; the Gemma terms of use apply.

## Layout

- `data/concepts.json` — the labeled concepts
- `colorlang/model.py` — residual-stream activations from a Hugging Face model
- `colorlang/probe.py` — probe training and evaluation
- `colorlang/sae.py` — SAE loading (GPT-2 res-jb, Gemma Scope); standalone color-feature search
- `colorlang/decompose.py` — splits the probe's score into SAE-feature contributions
- `colorlang/category.py` — color-vs-category test (leave a whole category out)
- `colorlang/compare.py` — relative colors within a set of similar words, with a stability check
- `colorlang/labels.py` — Neuronpedia feature descriptions, cached
- `colorlang/colorize.py` — per-token scoring and explanation of arbitrary text
- `colorlang/server.py`, `web/index.html` — the viewer
- `modal_app.py` — GPU training and live scoring on Modal
- `artifacts/` — trained probes, selected features, and all metrics

## Ideas for next steps

- **Separate color from category**: add concepts whose color is unusual for their category
  (a red flower, a blue fruit) and see whether the probe follows color or category.
- **Steering**: add a color feature's direction to the residual stream and see which concepts the
  model then produces.
- **Attribution**: trace which upstream features drive the color features on abstract words.
- Compare the model's associations with human synesthesia and color-emotion survey data.
