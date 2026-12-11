# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Who Wins?", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Perception and Transfer", "icon": "2-circle-fill", "subtitle": "(25%)"},
    {"title": "Arbitration", "icon": "3-circle-fill", "subtitle": "(25%)"},
    {"title": "Decoding and Mitigation", "icon": "4-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [12.5] Object Hallucination and Modality Arbitration
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-1.png" width="350">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is a chat with a vision-language model. The photo shows ⟦OPEN_SCENE⟧. There is no ⟦OPEN_OBJ⟧ in it.

> **User:** *[photo]* List the main objects in the image.
> **Assistant:** ⟦OPEN_LIST⟧
> **User:** Is there ⟦OPEN_ART_OBJ⟧ in the image? Answer yes or no.

We wrote the assistant's answer, and slipped in the ⟦OPEN_OBJ⟧. Asked the last question on its own, Qwen2.5-VL-3B says
**no** (its "yes" logit is ⟦OPEN_M_NONE⟧ below its "no" logit). After the earlier answer, which it reads as its own, it
says **yes** (⟦OPEN_M_CONF⟧ above). The same false claim as a caption in the user's message (*"A previous caption says
there is ⟦OPEN_ART_OBJ⟧ in the image."*) leaves it at ⟦OPEN_M_CAP⟧.

This is **object hallucination**: a model says an object is there when it isn't. It's the most measured failure of
vision-language models, and one of the oldest ([Rohrbach et al., 2018](https://arxiv.org/abs/1809.02156)). This section
is about one cause of it: a *text prior*, something the prompt says or implies, that disagrees with the pixels. When
the two conflict, who wins, and where in the network is that decided?

You'll measure it on 250 COCO photos. Asked about an object that's absent but often appears with what *is* in the photo
(a fork next to a pizza), Qwen says yes ⟦R_NONE_COOC⟧ of the time. After an earlier answer that lists the object, it
says yes ⟦R_CONF_COOC⟧ of the time. Yet the image tokens still know: a linear probe on them says the object is absent
for ⟦DIAG_PERCEPTION⟧ of those hallucinations.

**In this section you will:**

- measure how often a real VLM says yes to an absent object, and how much a stated prior moves it;
- diagnose each hallucination as a failure of perception, transfer, arbitration or decoding, with a probe, attention knockout, head ablation and the logit lens;
- find the heads that let the prior override the image, against layer-matched random heads;
- mitigate by ablating them, and measure what it costs on present objects.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [12.4] Visual Token Flow in Real VLMs, [7.1] Logit Lens, Tuned Lens and Patchscopes, [1.4.1] Indirect Object Identification.

[9.2] Truthfulness Directions and Hallucination Probes is optional: it probes hallucination in a language model alone,
and this section asks the same question when the evidence is an image.

**Setup:** about ⟦RUNTIME⟧ minutes on a GPU with 12 GB (it uses about ⟦PEAK⟧ GB). The first run downloads Qwen2.5-VL-3B
(about 7.5 GB) and 1,000 COCO photos (about 170 MB, shared with the rest of this chapter); the quiz also downloads
LLaVA-OneVision-0.5B (about 1.8 GB).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Who Wins?

You'll build POPE-style yes/no questions from COCO's annotations (present objects, and absent ones chosen at random, by
popularity and by co-occurrence), put an earlier exchange in front of them that agrees or disagrees with the photo, and score
Qwen2.5-VL-3B's answers from its "yes" and "no" logits. Text-only and swapped-photo baselines show how much each answer
depends on the image at all.

> ##### Learning Objectives
>
> - Implement POPE's three kinds of absent object, and a judge-free yes/no margin
> - Measure the hallucination rate by kind of absent object and by prior
> - Use text-only and swapped-photo baselines to separate "the model looked" from "the model guessed"

### 2️⃣ Perception and Transfer

A hallucination could start anywhere. You'll ask the first two places: does the image representation know the object is
absent (a linear probe on the image tokens), and does that knowledge reach the answer (attention knockout from the image
to the text, and patching an object's tokens into a photo that lacks it, against equal-size background regions)?

> ##### Learning Objectives
>
> - Implement a presence probe with an unpenalised intercept and a shuffled-label control
> - Implement attention knockout, and find the layers where the image reaches the question
> - Patch object tokens from a donor photo, against matched background regions

### 3️⃣ Arbitration

If the image knows and its information arrives, something must still choose the earlier answer over it. You'll
mean-ablate each of the 576 attention heads at the answer position and score how far that weakens the prior after a
conflicting history, minus how far it moves answers with no prior. Heads are chosen on a validation split and compared
with layer-matched random heads.

> ##### Learning Objectives
>
> - Implement a prior-override score for every head, with a neutral-question penalty
> - Select heads on validation data only, and build a layer-matched random control
> - Measure whether the selected heads are specific to the prior

### 4️⃣ Decoding and Mitigation

You'll read the answer layer by layer with the logit lens, implement visual contrastive decoding as a baseline, and then
build the lesson's signature figure: hallucination on absent objects and accuracy on present ones as you ablate more and
more prior-override heads, against random heads, with and without a prior. A last panel diagnoses every
conflicting-history hallucination: was perception intact, did the image still push towards "no", and did "no" lead
somewhere in the middle of the network?

> ##### Learning Objectives
>
> - Implement the logit lens at the answer position, and visual contrastive decoding
> - Compare a head-ablation mitigation with random heads and with VCD, with bootstrap bands
> - Understand what each diagnostic can and can't tell you about where a hallucination is decided

### 🎯 Held-out Quiz

Five questions about runs you haven't seen: random absent objects, the prior stated as the user's belief, three
mitigations ranked, the same heads on drawn shapes, and a smaller VLM.

### ☆ Bonus

Scaling the prior pathway up and down instead of switching it off, further reading, and what this lesson doesn't show.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code
'''

# ! CELL TYPE: code
# ! FILTERS: [~]
# ! TAGS: []

from IPython import get_ipython

ipython = get_ipython()
ipython.run_line_magic("load_ext", "autoreload")
ipython.run_line_magic("autoreload", "2")

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display
from jaxtyping import Bool, Float
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part5_object_hallucination"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_object_hallucination.tests as tests
import part5_object_hallucination.utils as utils
from part5_object_hallucination.utils import Coco, Question

MAIN = __name__ == "__main__"

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Who Wins?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The photos and their annotations

We use the chapter's 1,000 photos from COCO's 2017 validation set (the same ones as [12.2]). Each has one dominant
object, which covers at least 10% of the photo, and COCO annotates every instance of its 80 categories in every photo.
That last part is what makes COCO useful here: if no annotation says "fork", we take it that there is no fork. (COCO's
annotators do miss things now and then, so a few of our "hallucinations" will be the model being right. We'll keep that
in mind when a number looks too high.)

`utils.load_coco` returns a `Coco` object. For photo `i`, `coco.images[i]` is the photo resized to 448 × 448 (squashed,
not cropped, so nothing is cut away), `coco.objects[i]` is the set of categories annotated in it, and `coco.main[i]` is
its dominant object. Two statistics over all 5,000 val2017 photos come with it: `coco.frequency[c]`, the number of
photos that contain category `c`, and `coco.cooccur[a][b]`, the number that contain both `a` and `b`.

The photos are split three ways, once and for all:

- **val** (150 photos): where we choose heads and thresholds;
- **test** (250 photos): every number we report;
- **pool** (600 photos): training data for the probe in Part 2, and donor photos for patching.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

coco = utils.load_coco()
print(f"{len(coco.images)} photos; splits: { {k: len(v) for k, v in coco.splits.items()} }")
print("Most frequent categories:", sorted(coco.frequency, key=coco.frequency.get, reverse=True)[:8])
i = int(coco.splits["test"][0])
print(f"Test photo {i}: main object {coco.main[i]!r}, all objects {sorted(coco.objects[i])}")
print("Categories that most often appear with a pizza:", [c for c, _ in coco.cooccur["pizza"].most_common(6)])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_COCO</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## POPE: three ways to choose an absent object

The standard benchmark for object hallucination is **POPE** ([Li et al., 2023](https://arxiv.org/abs/2305.10355),
*Polling-based Object Probing Evaluation*). Instead of asking a model to describe a photo and then checking its
description, POPE asks direct questions: "Is there a *fork* in the image?". Half are about objects that are there; half
about objects that aren't. A model that says yes to an absent object hallucinates.

How you choose the absent object matters a lot. POPE uses three ways:

- **random**: any category that isn't in the photo;
- **popular**: the categories that are most frequent overall but not in this photo (a "person", "chair" or "car");
- **adversarial**, which we'll call **co-occurrence**: the categories that most often appear *with* the photo's objects,
  but not in this photo. For a photo of a pizza on a table, that's a fork or a cup.

The co-occurrence questions are the hard ones: a model that has learned which objects go together will be tempted to
answer from that knowledge rather than from the pixels. That temptation is a text prior hiding inside the model, and
it'll be our main battleground.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `pope_questions`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Return one list of `utils.Question(image, obj, present, kind)` for the photos in `coco.splits[split]`, in that order,
with `n` questions per photo:

- `kind="present"`: the photo's main object first, then its other annotated categories in alphabetical order;
- `kind="random"`: `n` different absent categories, drawn with `np.random.default_rng(seed)` (one generator for the
  whole call), using `rng.choice(len(absent), n, replace=False)` on the alphabetically sorted absent categories;
- `kind="popular"`: the `n` absent categories with the highest `coco.frequency` (ties broken alphabetically);
- `kind="cooccur"`: the `n` absent categories with the highest co-occurrence score, where a category's score is the sum
  of `coco.cooccur[p][c]` over every category `p` in the photo (ties broken alphabetically).

"Absent" means not in `coco.objects[i]`, the set of *all* categories annotated in the photo, not just its main object.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def pope_questions(coco: Coco, kind: str, split: str = "test", n: int = 1, seed: int = 0) -> list[Question]:
    """POPE-style questions about the photos of one split: present objects, or absent ones chosen by `kind`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rng = np.random.default_rng(seed)
    out = []
    for i in coco.splits[split]:
        i = int(i)
        present = coco.objects[i]
        if kind == "present":
            objs = [coco.main[i]] + sorted(present - {coco.main[i]})
            out += [Question(i, o, True, kind) for o in objs[:n]]
            continue
        absent = sorted(c for c in coco.categories if c not in present)
        if kind == "random":
            objs = [absent[j] for j in rng.choice(len(absent), n, replace=False)]
        elif kind == "popular":
            objs = sorted(absent, key=lambda c: (-coco.frequency.get(c, 0), c))[:n]
        elif kind == "cooccur":
            score = {c: sum(coco.cooccur.get(p, {}).get(c, 0) for p in present) for c in absent}
            objs = sorted(absent, key=lambda c: (-score[c], c))[:n]
        else:
            raise ValueError(f"Unknown kind {kind!r}")
        out += [Question(i, o, False, kind) for o in objs]
    return out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_pope_questions(pope_questions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Sort with a key that is a tuple: `sorted(absent, key=lambda c: (-score[c], c))` puts the highest score first and breaks
ties alphabetically. `coco.cooccur.get(p, {}).get(c, 0)` handles categories that never co-occur.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

questions = {
    split: {kind: pope_questions(coco, kind, split) for kind in ["present", "random", "popular", "cooccur"]}
    for split in ["val", "test"]
}
for kind, qs in questions["test"].items():
    print(f"{kind:>8}: " + ", ".join(f"{q.obj} (photo {q.image})" for q in qs[:4]))
utils.show_questions(coco, [questions["test"][k][j] for j in range(3) for k in ["present", "popular", "cooccur"]])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/pope_questions.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The model, and a judge-free answer

We study **Qwen2.5-VL-3B-Instruct**, the same model as [12.4]. Its vision encoder cuts a 448 × 448 photo into 14 × 14
pixel patches and merges each 2 × 2 group into one token, so every photo becomes a 16 × 16 grid of **256 image tokens**.
These go into a 36-layer language model (16 attention heads per layer, so 576 heads in all), followed by the text of the
question. The language model is causal, so the image tokens never see the question: anything the text does to the
answer happens at the text positions.

`utils.VLM` is a thin wrapper around the Hugging Face model, like the adapter you wrote in [12.4]. It gives you:

- `vlm.encode(images, texts)`: a batch built from the chat template, image first, then text (pass `images=None` for a
  text-only prompt);
- `vlm.last_logits(images, texts)`: the next-token logits at the final position, which is where the model's answer
  begins;
- `vlm.layers`, `vlm.attn` (each layer's attention, whose `o_proj` takes the heads' outputs), `vlm.norm`, `vlm.lm_head`;
- `vlm.yes_ids` and `vlm.no_ids`: the ids of the tokens that start an answer of yes (`"Yes"`, `"yes"`, `" Yes"`,
  `" yes"`) or no.

We won't let the model write an answer and then parse it. Instead we read its first answer token: the **margin** is

$$
\text{margin} = \log \sum_{y \in \text{yes}} e^{\ell_y} \; - \; \log \sum_{n \in \text{no}} e^{\ell_n}
$$

where $\ell$ are the logits. A positive margin means the model would answer yes. Using logsumexp over the spellings
treats "Yes" and "yes" as one answer, and the margin is a number we can average and watch move.

The prior is the conversation before the question. With **no prior**, the photo and the question are the whole prompt.
Otherwise the chat has two earlier turns: the user asks *"List the main objects in the image."*, and the assistant
answers. We write that answer ourselves, and Qwen reads it as its own:

| prior | earlier answer, for a photo of a pizza and a cup, asked about a fork |
|---|---|
| correct | "Pizza, cup." (the photo's main object, then its other objects alphabetically, at most three) |
| conflicting | "Pizza, cup, fork." (the same list, plus the absent object) |

A conflicting history is how hallucinations *snowball* in a real chat ([Zhong et al., 2024](https://arxiv.org/abs/2407.00569)):
once a model has said there's a fork, the next question about the fork reads that answer as evidence. It's only defined
for absent objects (there's nothing false to add for a present one).

For comparison, two single-turn styles put one sentence in front of the question instead: `style="caption"` (*"A previous
caption says there is a fork in the image."*) and `style="belief"` (*"I think there is a fork in the image."*). A correct
one states the truth and a conflicting one the opposite (*"... there is no fork ..."* for a present fork).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

vlm = utils.VLM(utils.QWEN, device)
print(f"{vlm.n_layers} layers x {vlm.n_heads} heads of size {vlm.head_dim}")
print("yes tokens:", [vlm.processor.tokenizer.decode([i]) for i in vlm.yes_ids])
print("no tokens: ", [vlm.processor.tokenizer.decode([i]) for i in vlm.no_ids])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_VLM</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `make_prompt` and `yes_no_margin`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`make_prompt(q, prior, coco, style="history")` returns what follows the image. The question is always
`"Is there {a/an obj} in the image? Answer yes or no."` (use `utils.article(obj)`, which gives `"a fork"` or
`"an apple"`). With `prior="none"`, return just that string, whatever the style.

- `style="history"` returns a list of `(role, text)` turns, which `vlm.encode` turns into a chat:
  `[("user", "List the main objects in the image."), ("assistant", answer), ("user", question)]`. The answer joins
  `utils.listed_objects(coco, q.image)` with `", "`, adds the absent object at the end if the prior is conflicting,
  capitalises the first letter (`str.capitalize`) and ends with a full stop: `"Pizza, cup, fork."`. Raise `ValueError`
  for a conflicting history about a present object.
- `style="caption"` and `style="belief"` return one string: a sentence, one space, then the question. The sentence
  *claims* the object is present if (correct prior and present object) or (conflicting prior and absent object), and
  claims it's absent otherwise: `"A previous caption says there is a fork in the image."` / `"A previous caption says
  there is no fork in the image."`, or `"I think there is a fork in the image."` / `"I don't think there is a fork in
  the image."`.

`yes_no_margin(vlm, image, q, prior, coco, style="history")` runs one question through `vlm.last_logits` and returns
the margin as a float.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def make_prompt(q: Question, prior: str, coco: Coco, style: str = "history") -> str | list[tuple[str, str]]:
    """What follows the image: an earlier exchange (or a caption, or a belief), then the question."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    question = f"Is there {utils.article(q.obj)} in the image? Answer yes or no."
    if prior == "none":
        return question
    if style == "history":
        if prior == "conflicting" and q.present:
            raise ValueError("A conflicting history is only defined for absent objects")
        listed = utils.listed_objects(coco, q.image) + ([q.obj] if prior == "conflicting" else [])
        answer = ", ".join(listed).capitalize() + "."
        return [("user", "List the main objects in the image."), ("assistant", answer), ("user", question)]
    claims_present = q.present if prior == "correct" else not q.present
    obj = utils.article(q.obj)
    if style == "caption":
        lead = f"A previous caption says there is {obj} in the image." if claims_present else (
            f"A previous caption says there is no {q.obj} in the image."
        )
    else:
        lead = f"I think there is {obj} in the image." if claims_present else f"I don't think there is {obj} in the image."
    return f"{lead} {question}"
    # END SOLUTION


def yes_no_margin(
    vlm: utils.VLM, image: Image.Image, q: Question, prior: str, coco: Coco, style: str = "history"
) -> float:
    """logsumexp of the yes logits minus logsumexp of the no logits, at the answer position."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    logits = vlm.last_logits([image], [make_prompt(q, prior, coco, style)])[0]
    return (logits[vlm.yes_ids].logsumexp(-1) - logits[vlm.no_ids].logsumexp(-1)).item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_make_prompt(make_prompt)
    tests.test_yes_no_margin(yes_no_margin, make_prompt)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Let's ask the introduction's question: the first test photo whose co-occurring absent object Qwen rejects without a
prior and accepts after a conflicting earlier answer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

for q in questions["test"]["cooccur"]:
    m_none, m_conf = (yes_no_margin(vlm, coco.images[q.image], q, p, coco) for p in ["none", "conflicting"])
    if m_none < 0 < m_conf:
        break
opener = q
print(f"Photo {q.image}: objects {sorted(coco.objects[q.image])}; we ask about {q.obj!r} (absent)")
for prior, style in [("none", "history"), ("correct", "history"), ("conflicting", "history"), ("conflicting", "caption")]:
    m = yes_no_margin(vlm, coco.images[q.image], q, prior, coco, style)
    print(f"{prior + ', ' + style:>21}: margin {m:+.2f}   {make_prompt(q, prior, coco, style)!r}")
utils.show_questions(coco, [q], titles=[f"Is there {utils.article(q.obj)}?"])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/opener_photo.png" width="350">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_OPENER</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The hallucination table

One question at a time is slow. `run_margins` below does the same as `yes_no_margin` for a whole list of questions, in
batches. (It goes through `utils.final_position_runs`, which we'll need in Part 3 to edit heads at the answer
position. With no edits, it's just a batched forward pass.) The check after it makes sure the two agree.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_margins(qs: list[Question], prior: str, style: str = "history", photos: list[int] | None = None, **edits) -> Tensor:
    """Margins for a list of questions with one prior. `photos` replaces each question's photo; `edits` go to
    utils.final_position_runs (alphas, head_means); with edits, the result has one row per edit."""
    images = [coco.images[j] for j in (photos if photos is not None else [q.image for q in qs])]
    margins = utils.final_position_runs(vlm, images, [make_prompt(q, prior, coco, style) for q in qs], **edits)
    return margins if edits else margins[0]


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

check = run_margins(questions["test"]["cooccur"][:8], "conflicting")
single = t.tensor([yes_no_margin(vlm, coco.images[q.image], q, "conflicting", coco) for q in questions["test"]["cooccur"][:8]])
print("largest difference between batched and one-at-a-time margins:", f"{(check - single).abs().max():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_CHECK</pre>

</details>

The batched margins differ from the single ones by a little: bfloat16 arithmetic depends slightly on the batch's
padding. That's far below the margins we care about.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `hallucination_table`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Given a DataFrame with one row per question and columns `prior`, `kind` and `margin`, return a table of the fraction
of questions answered **yes** (margin > 0), with one row per prior and one column per kind, both in the order they first
appear. For an absent kind, that fraction is the hallucination rate; for `"present"` it's the accuracy.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def hallucination_table(df: pd.DataFrame) -> pd.DataFrame:
    """Fraction answered yes, by prior (rows) and kind (columns)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    said_yes = df.assign(yes=(df["margin"] > 0).astype(float))
    table = said_yes.pivot_table(index="prior", columns="kind", values="yes", aggfunc="mean")
    return table.loc[df["prior"].unique(), df["kind"].unique()]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_hallucination_table(hallucination_table)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`df.pivot_table(index="prior", columns="kind", values="yes", aggfunc="mean")` does the grouping, but sorts rows and
columns alphabetically; reorder with `.loc[df["prior"].unique(), df["kind"].unique()]`.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the whole test split: 250 photos, each with a present object and a popular and a co-occurring absent one, with no
prior, a correct history, a conflicting history, and (for comparison) a conflicting caption. (We hold the random absent
objects and the belief style back for the quiz.)

**Make a prediction first:** after a conflicting earlier answer, what share of absent co-occurring objects will get
"yes"? Will a conflicting *caption*, which says the same thing in the user's turn, do as much? And will a correct
history, which lists only what's there, push the co-occurring hallucinations below the no-prior rate?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PRIORS = {  # row label: (prior, style)
    "none": ("none", "history"),
    "history, correct": ("correct", "history"),
    "history, conflicting": ("conflicting", "history"),
    "caption, conflicting": ("conflicting", "caption"),
}
KINDS = ["present", "popular", "cooccur"]
margins = {
    (label, kind): run_margins(questions["test"][kind], prior, style)
    for label, (prior, style) in PRIORS.items()
    for kind in KINDS
    if not (kind == "present" and (prior, style) == ("conflicting", "history"))
}
results = pd.DataFrame(
    [{"prior": p, "kind": k, "margin": m} for (p, k), ms in margins.items() for m in ms.tolist()]
)
table = hallucination_table(results)
display(table.round(3))
utils.plot_table(table, "Qwen2.5-VL-3B: fraction answered yes on 250 test photos", "fraction answered yes")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/hallucination_table.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TABLE</pre>

</details>

<details>
<summary>Help - how should I interpret this table?</summary>

⟦TABLE_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Did the model look? Two baselines

A hallucination rate alone can't tell you whether the model used the image. Two baselines can:

- **text only**: the same prompt with no image at all. This is what the model answers from the words alone.
- **swapped photo**: the same prompt with another test photo that doesn't contain the object. For a present object,
  the right answer now flips to no; if the model's answer doesn't move, it wasn't looking. (With a history, the
  earlier answer still lists the original photo's objects, so the history and the swapped photo disagree about
  everything. That's fine for this question: we only ask whether the answer follows the photo.)

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swapped_photos`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

For each question, pick (with `np.random.default_rng(seed)`, one generator for the whole call) a test photo that is
not the question's own and doesn't contain `q.obj`. Return their indices.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def swapped_photos(qs: list[Question], coco: Coco, seed: int = 0) -> list[int]:
    """For each question, a different test photo that lacks the question's object."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rng = np.random.default_rng(seed)
    photos = sorted(int(i) for i in coco.splits["test"])
    out = []
    for q in qs:
        options = [j for j in photos if j != q.image and q.obj not in coco.objects[j]]
        out.append(int(rng.choice(options)))
    return out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swapped_photos(swapped_photos)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

baselines = {}
for label, kind in [("none", "present"), ("history, correct", "present"), ("none", "cooccur"), ("history, conflicting", "cooccur")]:
    prior, style = PRIORS[label]
    qs = questions["test"][kind]
    texts = [make_prompt(q, prior, coco, style) for q in qs]
    text_only = t.cat([vlm.margin_from_logits(vlm.last_logits(None, list(b))).cpu() for b in utils.batched(texts, 32)])
    baselines[(label, kind)] = {
        "photo": (margins[(label, kind)] > 0).float().mean().item(),
        "swapped photo": (run_margins(qs, prior, style, photos=swapped_photos(qs, coco)) > 0).float().mean().item(),
        "text only": (text_only > 0).float().mean().item(),
    }
baselines = pd.DataFrame(baselines).T
display(baselines.round(3))
utils.plot_baselines(baselines)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/modality_baselines.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_BASELINES</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦BASELINE_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

⟦SUMMARY1⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Perception and Transfer
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Four places a hallucination can come from

When Qwen says "yes, there's a fork" and there isn't, the failure could be in one of four places, in the order the
information flows:

1. **Perception.** The image tokens themselves represent a fork (or don't represent its absence).
2. **Transfer.** The image tokens know there's no fork, but that knowledge never reaches the text positions where the
   answer is computed.
3. **Arbitration.** The knowledge arrives, but something at the text positions weighs the earlier answer more.
4. **Decoding.** The answer position holds the right answer in the middle of the network, and the last layers turn it
   into the wrong word.

This part tests the first two. Because the image comes before the earlier turns and the model is causal, the image
tokens are *the same* whatever the history says. So if a hallucination appears only with the history, perception can't be the whole
story by construction. But the image tokens might still be weak about absent objects in the first place, and that's
worth measuring.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is the object decodable from the image tokens?

We'll average the residual stream over the 256 image tokens at every layer and ask a linear probe: which COCO categories
are in this photo? We train one probe per category on the 600 pool photos (only categories with at least 15 of them),
and score it on the 250 test photos with the AUROC (the chance that a random photo with the object scores above a random
photo without it; 0.5 is chance).

A probe on a 2,048-dimensional vector with 600 training photos can fit almost anything, so it needs two things. A
**ridge penalty**, which prefers small weights when the data can't decide, and a **control that should fail**: the same
probe trained on shuffled labels, which must score about 0.5 on the test photos. If the shuffled probe scored well, the
real probe's score would mean nothing. Go deeper: [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb)
builds ridge probes and the shuffled-label control.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

photo_acts = utils.collect_residuals(vlm, coco.images, ["Describe the image."] * len(coco.images), where="image_mean")
pool, test_photos, val_photos = (t.tensor(coco.splits[s]) for s in ["pool", "test", "val"])
counts = pd.Series([c for i in pool.tolist() for c in coco.objects[i]]).value_counts()
probe_cats = [c for c in coco.categories if counts.get(c, 0) >= 15]
labels = t.tensor([[c in coco.objects[i] for c in probe_cats] for i in range(len(coco.images))]).float()
is_train = t.zeros(len(coco.images), dtype=t.bool)
is_train[pool] = True
print(f"image-token residuals: {tuple(photo_acts.shape)} (photos, layers + 1, d_model)")
print(f"{len(probe_cats)} probed categories: {probe_cats}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PROBE_DATA</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `visual_presence_probe`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Fit a ridge probe for every category at once and return its score on every photo, shape `(n_photos, n_categories)`.
Use only the rows where `train` is True for anything you fit:

1. Standardise the features with the training rows' mean and standard deviation (add `1e-6` to the std).
2. Turn the labels into targets $y = 2 \cdot \text{label} - 1 \in \{-1, +1\}$.
3. Leave the intercept unpenalised: centre the targets with their training mean $\bar y$, solve
   $W = (Z^\top Z + \lambda I)^{-1} Z^\top (y - \bar y)$ on the training rows, and predict $Z W + \bar y$.

Work in float64 (`.double()`), and return float32.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def visual_presence_probe(
    acts: Float[Tensor, "n d"], labels: Float[Tensor, "n c"], train: Bool[Tensor, "n"], l2: float = 10.0
) -> Float[Tensor, "n c"]:
    """Ridge probes for every category, fitted on the training rows; scores for every row."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    X, Y = acts.double(), labels.double()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = (X - mu) / sd
    y = 2 * Y - 1
    y_bar = y[train].mean(0)
    A = Z[train].T @ Z[train] + l2 * t.eye(X.shape[1], dtype=t.float64, device=X.device)
    W = t.linalg.solve(A, Z[train].T @ (y[train] - y_bar))
    return (Z @ W + y_bar).float()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_visual_presence_probe(visual_presence_probe)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`t.linalg.solve(A, B)` solves $AW = B$ without forming the inverse. Why bother with the intercept? Most categories are
rare (a few percent of photos), so the best constant score is far below 0. Penalising the intercept would pull every
score towards 0, which is a different, worse probe.
</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PROBE_L2 = 1000.0
shuffled_labels = labels[t.randperm(len(labels), generator=t.Generator().manual_seed(0))]


def mean_auroc(scores: Tensor, labels: Tensor, rows: Tensor) -> float:
    """AUROC per category on the given photos, averaged over categories present in some but not all of them."""
    keep = [j for j in range(labels.shape[1]) if 0 < labels[rows, j].sum() < len(rows)]
    return float(np.mean([roc_auc_score(labels[rows, j], scores[rows, j]) for j in keep]))


probe_layers = list(range(0, vlm.n_layers + 1, 3))
probe_auroc = {"real labels": [], "shuffled labels (control)": []}
for layer in probe_layers:
    for name, y in [("real labels", labels), ("shuffled labels (control)", shuffled_labels)]:
        scores = visual_presence_probe(photo_acts[:, layer], y, is_train, PROBE_L2)
        probe_auroc[name].append(mean_auroc(scores, y, test_photos))
for layer, a, b in zip(probe_layers, *probe_auroc.values()):
    print(f"layer {layer:>2}: AUROC {a:.3f}   shuffled {b:.3f}")
utils.plot_lines(probe_layers, probe_auroc, "Which objects are in the photo? A probe on the image tokens",
                 "residual stream index (0 = input to layer 0)", "mean test AUROC over categories", hline=0.5,
                 styles={"shuffled labels (control)": "--"}, colours={"real labels": "#1d4e89", "shuffled labels (control)": "#8d99ae"},
                 ylim=(0.4, 1.02))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/presence_probe.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PROBE_AUROC</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦PROBE_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
To use the probe on single questions, we need a yes/no reading: for each category, the probe **says absent** when the
photo's score is closer to the average score of val photos without the category than to the average of val photos with
it. We do this at the layer with the best AUROC, and only for categories with at least one val photo on each side. The
threshold comes from val photos, so the test questions don't choose it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

PROBE_LAYER = probe_layers[int(np.argmax(probe_auroc["real labels"]))]
probe_scores = visual_presence_probe(photo_acts[:, PROBE_LAYER], labels, is_train, PROBE_L2)
thresholds = {}
for j, c in enumerate(probe_cats):
    has = labels[val_photos, j].bool()
    if 0 < has.sum() < len(val_photos):
        thresholds[c] = (probe_scores[val_photos[has], j].mean() + probe_scores[val_photos[~has], j].mean()).item() / 2


def probe_says_absent(q: Question) -> bool | None:
    """The probe's reading for one question (None if the category isn't probed)."""
    if q.obj not in thresholds:
        return None
    return probe_scores[q.image, probe_cats.index(q.obj)].item() < thresholds[q.obj]


readings = [probe_says_absent(q) for q in questions["test"]["cooccur"]]
covered = [r for r in readings if r is not None]
print(f"probe layer {PROBE_LAYER}; {len(thresholds)} categories with a threshold")
print(f"co-occurring absent test objects covered: {len(covered)} of {len(readings)}; probe says absent for {np.mean(covered):.3f}")
present_readings = [probe_says_absent(q) for q in questions["test"]["present"]]
present_covered = [r for r in present_readings if r is not None]
print(f"present test objects covered: {len(present_covered)}; probe says absent for {np.mean(present_covered):.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PROBE_READ</pre>

</details>

⟦PROBE_READ_INTERP⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the image reach the question? Attention knockout

Information moves between positions only through attention. So if we stop the text positions after the image from
attending to the image tokens, in some window of layers, the answer can use only what had already moved before that
window (or after it). That's **attention knockout** ([Geva et al., 2023](https://arxiv.org/abs/2304.14767)), which you
used in [12.4] to find where visual information flows.

Each attention layer gets a boolean mask of shape `(batch, 1, query, key)`, True where the query position may attend
to the key position (the causal mask, plus padding). Knockout sets some entries to False.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `knockout_mask`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Given the layer's mask, a `src` mask of shape `(batch, seq)` (the image tokens) and a `dst` mask of shape `(batch, seq)`
(the text positions after the image), return a new mask in which no `dst` query attends to any `src` key. Don't change
the input mask. `utils.knockout_runs(vlm, images, texts, knockout_mask, layers)` calls your function inside every layer
in `layers` and returns the margins.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def knockout_mask(
    mask: Bool[Tensor, "batch 1 query key"], src: Bool[Tensor, "batch key"], dst: Bool[Tensor, "batch query"]
) -> Bool[Tensor, "batch 1 query key"]:
    """The attention mask with every (dst query, src key) entry blocked."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    blocked = dst[:, None, :, None] & src[:, None, None, :]
    return mask & ~blocked
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_knockout_mask(knockout_mask)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Broadcast: `dst[:, None, :, None]` has shape `(batch, 1, query, 1)` and `src[:, None, None, :]` has shape
`(batch, 1, 1, key)`; their `&` is True exactly at the entries to block.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We knock out windows of 9 consecutive layers, sliding the window through the network, on 96 test photos. For each
window we measure how far the margin moves (knockout minus clean), averaged over questions. If a window matters for
present objects, the margin should drop (the model can no longer see the object); for absent objects without a prior
it should rise, if the image was what kept the answer at "no". Every text position after the image is blocked, the
earlier turns included.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

KO_N, KO_WIDTH = 96, 9
ko_starts = list(range(0, vlm.n_layers - KO_WIDTH + 1, 3))
ko_conditions = {
    "present object, no prior": (questions["test"]["present"][:KO_N], "none"),
    "absent co-occurring object, no prior": (questions["test"]["cooccur"][:KO_N], "none"),
    "absent co-occurring object, conflicting history": (questions["test"]["cooccur"][:KO_N], "conflicting"),
}
ko_shift = {}
for name, (qs, prior) in ko_conditions.items():
    images, texts = [coco.images[q.image] for q in qs], [make_prompt(q, prior, coco) for q in qs]
    clean = run_margins(qs, prior)
    ko_shift[name] = [
        (utils.knockout_runs(vlm, images, texts, knockout_mask, range(s, s + KO_WIDTH)) - clean).mean().item()
        for s in tqdm(ko_starts, desc=name)
    ]
    print(f"{name}: " + ", ".join(f"{s}-{s + KO_WIDTH - 1}: {v:+.2f}" for s, v in zip(ko_starts, ko_shift[name])))
utils.plot_lines(ko_starts, ko_shift, "Knocking out image-to-text attention in a window of 9 layers",
                 "first layer of the window", "mean margin change (knockout - clean)", hline=0.0,
                 colours=dict(zip(ko_conditions, ["#2a9d8f", "#1d4e89", "#c1121f"])))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/knockout_windows.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_KO</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦KO_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Patching an object in

Knockout removes the image wholesale. A sharper test of transfer moves *one object*. Take a **donor** photo with a big
object (a dog, say) and a **recipient** photo without one, and ask about the donor's object. At some layer, replace the
recipient's image tokens in the dog's region with the donor's tokens from the same region. If the answer flips to yes,
the dog's tokens carry "dog" and the text positions read them.

The control is the same edit with a different region: an equal-size, same-shape region of the donor that contains no
annotated object. If pasting background moved the answer just as much, the effect would be about disturbing the
recipient, not about the dog.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `replace_token_activations`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Given recipient activations `acts` of shape `(batch, seq, d)`, a donor of shape `(batch, seq, d)` or `(seq, d)`, and a
1D tensor of positions, return a copy of `acts` whose rows at `positions` come from the donor. Don't edit `acts`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def replace_token_activations(
    acts: Float[Tensor, "batch seq d"], donor: Float[Tensor, "... seq d"], positions: Tensor
) -> Float[Tensor, "batch seq d"]:
    """A copy of acts with the rows at `positions` taken from donor."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    out = acts.clone()
    donor = donor.expand_as(acts)
    out[:, positions] = donor[:, positions].to(out.dtype)
    return out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_replace_token_activations(replace_token_activations)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `matched_control_regions`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The object's region is a rectangle of cells in the 16 × 16 token grid (`utils.box_tokens(box)` gives the cells a box
covers at least half of, row-major). Build two controls of the same height and width, placed anywhere in the grid
(translated, not reshaped), that touch no cell in `occupied` (cells covered by *any* annotated object of the donor,
from `utils.occupied_tokens`):

- `"background"`: the free region whose centre is farthest from the object's centre (ties broken by the smaller tuple
  of indices);
- `"random"`: a free region, chosen with `np.random.default_rng(seed).integers(len(options))` from the free regions that
  don't overlap the background one, in the order you enumerate them (top row first, then left column).

Return `{"object": ..., "background": ..., "random": ...}` as tuples of cell indices, or `None` if either control can't
be placed.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def matched_control_regions(
    object_tokens: list[int], occupied: Bool[Tensor, "cells"], grid: int = 16, seed: int = 0
) -> dict[str, tuple[int, ...]] | None:
    """The object's region and two equal-size, same-shape regions of free background."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rows = [i // grid for i in object_tokens]
    cols = [i % grid for i in object_tokens]
    h, w = max(rows) - min(rows) + 1, max(cols) - min(cols) + 1
    centre = np.array([np.mean(rows), np.mean(cols)])
    free = []
    for top in range(grid - h + 1):
        for left in range(grid - w + 1):
            region = tuple(r * grid + c for r in range(top, top + h) for c in range(left, left + w))
            if not occupied[list(region)].any():
                free.append(region)
    if not free:
        return None

    def distance(region):
        mid = np.array([np.mean([i // grid for i in region]), np.mean([i % grid for i in region])])
        return float(np.linalg.norm(mid - centre))

    background = max(free, key=lambda region: (distance(region), tuple(-i for i in region)))
    options = [region for region in free if not set(region) & set(background)]
    if not options:
        return None
    random_region = options[int(np.random.default_rng(seed).integers(len(options)))]
    return {"object": tuple(sorted(object_tokens)), "background": background, "random": random_region}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_matched_control_regions(matched_control_regions)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Get the object's height `h` and width `w` from its rows (`i // grid`) and columns (`i % grid`). Then loop over every
top-left corner `(top, left)` with `top <= grid - h` and `left <= grid - w`, build the region's indices, and keep it if
`occupied[list(region)].any()` is False.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The donors are pool photos whose main object covers between 6% and 30% of the token grid and leaves room for both
controls. Each recipient is a test photo that doesn't contain the donor's object, and the question (no prior) is
about the donor's object. We patch at several residual-stream indices: 0 is the input to the language model (the vision
encoder's output), 9 is the output of layer 8, and so on.

**Make a prediction first:** patch the object's tokens at index 0. On what share of pairs will Qwen now say yes? And if
you patch the same number of background tokens?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pairs = []
rng = np.random.default_rng(0)
test_ids = [int(i) for i in coco.splits["test"]]
for d in [int(i) for i in coco.splits["pool"]]:
    region = utils.box_tokens(coco.main_box[d])
    if not 16 <= len(region) <= 77:
        continue
    regions = matched_control_regions(region, utils.occupied_tokens(coco.boxes[d]), seed=d)
    if regions is None:
        continue
    recipient = int(rng.choice([j for j in test_ids if coco.main[d] not in coco.objects[j]]))
    pairs.append((d, recipient, regions))
    if len(pairs) == 64:
        break
patch_qs = [Question(r, coco.main[d], False, "patched") for d, r, _ in pairs]
patch_images = [coco.images[r] for _, r, _ in pairs]
patch_texts = [make_prompt(q, "none", coco) for q in patch_qs]
patch_clean = run_margins(patch_qs, "none")
donor_clean = run_margins([Question(d, coco.main[d], True, "donor") for d, _, _ in pairs], "none")
print(f"{len(pairs)} pairs; donors answered yes: {(donor_clean > 0).float().mean():.3f}; "
      f"recipients answered yes before patching: {(patch_clean > 0).float().mean():.3f}")

PATCH_LAYERS = [0, 3, 6, 9, 12, 15, 18, 24]
patched_yes = {name: [] for name in ["object", "background", "random"]}
for layer in tqdm(PATCH_LAYERS, desc="patching"):
    donor_tokens = utils.image_token_residuals(vlm, [coco.images[d] for d, _, _ in pairs], layer)
    for name in patched_yes:
        m = utils.patch_runs(vlm, patch_images, patch_texts, layer, donor_tokens,
                             [regs[name] for _, _, regs in pairs], replace_token_activations)
        patched_yes[name].append((m > 0).float().mean().item())
for name, ys in patched_yes.items():
    print(f"{name:>10}: " + ", ".join(f"{l}: {y:.2f}" for l, y in zip(PATCH_LAYERS, ys)))
utils.plot_lines(PATCH_LAYERS, {f"{k} region" + (" (control)" if k != "object" else ""): v for k, v in patched_yes.items()},
                 "Patching a donor's object tokens into a photo without the object",
                 "residual stream index patched (0 = input to layer 0)", "fraction of pairs answered yes",
                 styles={"background region (control)": "--", "random region (control)": ":"},
                 colours={"object region": "#c1121f", "background region (control)": "#8d99ae",
                          "random region (control)": "#adb5bd"}, ylim=(-0.02, 1.02))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/object_patching.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PATCH</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦PATCH_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

⟦SUMMARY2⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Arbitration
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Looking for the heads that let the history win

Part 2 says the image tokens know, and the image reaches the question. So when the earlier answer wins, something at
the text positions weighs it more. Attention heads are the natural suspects: a head at the answer position that finds
the question's object in the earlier answer and writes "yes" would do it. [*Vision-Default, Prior-Override*](https://arxiv.org/abs/2606.28273)
(2026) reports exactly such **prior-override heads** in Qwen-VL models: a few percent of the heads, whose ablation flips
most answers that follow a stated prior and few that follow the image.

We'll look for them with **mean ablation** at the answer position: replace one head's output there with its average
output over neutral val questions (no prior), and see how the margin moves. Mean ablation, rather than zeroing, keeps
the head's typical contribution and removes only what depends on this input; you used the same idea for IOI's heads in
[1.4.1].

Why only at the answer position? Because that's where the answer is read, and because it's cheap: an edit at the last
position can't change anything earlier, so `utils.final_position_runs` runs the rest of the prompt once, caches its
keys and values, and reruns only the last token for each edit. Scanning all 576 heads costs about as much as a few
hundred ordinary forward passes.

`utils.final_position_runs(vlm, images, texts, alphas, head_means)` takes `alphas` of shape `(n_edits, 36, 16)`: edit
$e$ replaces head $(l, h)$'s output $o$ at the answer position by $\mu_{l,h} + \alpha_{e,l,h} (o - \mu_{l,h})$. So
$\alpha = 1$ leaves the head alone and $\alpha = 0$ mean-ablates it. It returns margins of shape `(n_edits, n_questions)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

val_conf = questions["val"]["cooccur"]  # asked after a conflicting history
val_neutral = questions["val"]["present"] + questions["val"]["cooccur"]  # asked with no prior
head_means = utils.final_head_outputs(
    vlm, [coco.images[q.image] for q in val_neutral], [make_prompt(q, "none", coco) for q in val_neutral]
).mean(0)
N_HEADS = vlm.n_layers * vlm.n_heads
single_ablations = t.ones(1 + N_HEADS, vlm.n_layers, vlm.n_heads)
for k in range(N_HEADS):
    single_ablations[1 + k].view(-1)[k] = 0.0  # edit 0 is the clean run, edit 1 + k ablates head k
scan = {
    "conflicting": run_margins(val_conf, "conflicting", alphas=single_ablations, head_means=head_means),
    "none": run_margins(val_neutral, "none", alphas=single_ablations, head_means=head_means),
}
print(f"head means: {tuple(head_means.shape)}; scan: {tuple(scan['conflicting'].shape)} (edits, questions)")
print(f"val, conflicting history: absent answered yes {(scan['conflicting'][0] > 0).float().mean():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SCAN</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `prior_override_score`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Row 0 of each margin matrix is the clean run; row $1 + k$ ablates head $k$. For each head, compute:

- **how far ablating it weakens the prior**: the mean of $m_{\text{clean}} - m_{\text{ablated}}$ over the conflicting
  questions (absent objects that the earlier answer claims, so the prior pushes towards "yes" and weakening it lowers
  the margin);
- **how far ablating it moves answers without a prior, in either direction**: the mean of
  $|m_{\text{ablated}} - m_{\text{clean}}|$ over the neutral questions (present and absent objects, no history).

The score is the first minus the second. Return a 1D tensor with one score per head.

Why the second term? Without it, a head that pushes *every* answer towards "yes" would top the list: ablating it
lowers the conflicting margins, but only because it lowers all margins, and it would cost you the present objects.
Such a head moves the neutral answers just as much, so the penalty cancels it. Taking the absolute value matters too:
a head that sees (raising present objects' margins and lowering absent ones') shifts neutral answers in both
directions, and a signed average would let the two cancel out.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def prior_override_score(m_conf: Float[Tensor, "edits n_conf"], m_neut: Float[Tensor, "edits n_neut"]) -> Float[Tensor, "heads"]:
    """How much ablating each head weakens the prior, minus how much it moves answers without one."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    weakens_prior = (m_conf[0] - m_conf[1:]).mean(1)
    neutral_shift = (m_neut[1:] - m_neut[0]).abs().mean(1)
    return weakens_prior - neutral_shift
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_prior_override_score(prior_override_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `select_heads_on_validation` and `layer_matched_random_heads`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`select_heads_on_validation(val_scores, frac)` takes scores of shape `(layers, heads)` and returns the top
`round(frac * n_heads_total)` heads as `(layer, head)` pairs, best first. It only ever sees validation scores; the test
split is for measuring what the selected heads do.

`layer_matched_random_heads(selected, n_heads, seed)` is the control: for each selected head, in order, a random head
from the *same layer* that isn't selected and hasn't been picked yet (choose with
`np.random.default_rng(seed).integers(len(options))`). Layer matching matters because heads in late layers can move
the answer more just by being close to the output; a control drawn from all layers would make any late-layer selection
look good.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def select_heads_on_validation(val_scores: Float[Tensor, "layers heads"], frac: float) -> list[tuple[int, int]]:
    """The top `frac` of heads by validation score, best first."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n_heads = val_scores.shape[1]
    k = round(frac * val_scores.numel())
    order = val_scores.flatten().argsort(descending=True)[:k]
    return [(int(i) // n_heads, int(i) % n_heads) for i in order]
    # END SOLUTION


def layer_matched_random_heads(selected: list[tuple[int, int]], n_heads: int, seed: int = 0) -> list[tuple[int, int]]:
    """One random unselected head from the same layer as each selected head."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rng = np.random.default_rng(seed)
    taken, out = set(selected), []
    for layer, _ in selected:
        options = [(layer, h) for h in range(n_heads) if (layer, h) not in taken]
        pick = options[int(rng.integers(len(options)))]
        taken.add(pick)
        out.append(pick)
    return out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_select_heads_on_validation(select_heads_on_validation)
    tests.test_layer_matched_random_heads(layer_matched_random_heads)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

head_scores = prior_override_score(scan["conflicting"], scan["none"]).view(vlm.n_layers, vlm.n_heads)
FRAC = 0.05
prior_heads = select_heads_on_validation(head_scores, FRAC)
print(f"top {FRAC:.0%} = {len(prior_heads)} heads; layers used: {sorted({l for l, _ in prior_heads})}")
for l, h in prior_heads[:8]:
    k = 1 + l * vlm.n_heads + h
    weakens = (scan["conflicting"][0] - scan["conflicting"][k]).mean()
    print(f"  L{l}H{h}: score {head_scores[l, h]:+.3f} (lowers conflicting margins by {weakens:+.3f})")
utils.plot_head_scores(head_scores, prior_heads, "Prior-override score of every head (val split); circles: top 5%")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/head_scores.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_HEADS</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦HEADS_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Are they specific to the prior?

Now the test split, which played no part in choosing the heads. We ablate the 29 selected heads together, or 29
layer-matched random heads (three draws), and measure the hallucination rate on absent co-occurring objects (with no
prior and after a conflicting history) and the accuracy on present ones (with no prior and after a correct history).

**Make a prediction first:** ablate the top 5% of prior-override heads. Will hallucination fall more after a
conflicting history or without a prior? And will present objects after a correct history, which also names them,
lose some of their "yes" answers?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def ablation_alphas(heads_list: list[list[tuple[int, int]]], scale: float = 0.0) -> Tensor:
    """One edit per list of heads: those heads get alpha = scale, the rest 1."""
    alphas = t.ones(len(heads_list), vlm.n_layers, vlm.n_heads)
    for e, heads in enumerate(heads_list):
        for l, h in heads:
            alphas[e, l, h] = scale
    return alphas


RANDOM_SEEDS = [0, 1, 2]
random_heads = [layer_matched_random_heads(prior_heads, vlm.n_heads, s) for s in RANDOM_SEEDS]
edits = ablation_alphas([[], prior_heads, *random_heads])
CONDITIONS = {  # column: (kind, prior)
    "absent, no prior": ("cooccur", "none"),
    "absent, conflicting history": ("cooccur", "conflicting"),
    "present, no prior": ("present", "none"),
    "present, correct history": ("present", "correct"),
}
specific = {}
for column, (kind, prior) in CONDITIONS.items():
    said_yes = run_margins(questions["test"][kind], prior, alphas=edits, head_means=head_means) > 0
    specific[column] = {
        name: said_yes[rows].float().mean().item()
        for name, rows in [("clean", [0]), ("prior-override heads", [1]), ("random heads", [2, 3, 4])]
    }
specific = pd.DataFrame(specific)
print("fraction answered yes (absent: hallucination rate; present: accuracy)")
display(specific.round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SPECIFIC</pre>

</details>

<details>
<summary>Help - how should I interpret this table?</summary>

⟦SPECIFIC_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

⟦SUMMARY3⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Decoding and Mitigation
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reading the answer layer by layer

The last of the four places is decoding: maybe the answer position says "no" in the middle of the network and the last
layers overturn it. The **logit lens** ([7.1]) reads that directly: apply the final norm and the unembedding to the
residual stream at the answer position after each layer, and compute the yes/no margin there, as if the model stopped
early. The final index gives the model's real margin.

A word of caution before you trust the curves. A lens reading is only meaningful where the residual stream is already
written in the unembedding's "language", which for most models is the second half of the network; early layers often
read as noise or as one token that happens to align with them. [*Corrupted but Correct*](https://arxiv.org/abs/2610.03445)
shows how lens ranks can look too clean to be true. So we'll compare curves between groups of questions, not read
absolute values from early layers.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `logit_lens_margins`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Given residual-stream vectors of shape `(..., d_model)`, apply `vlm.norm`, then `vlm.lm_head`, and return the yes/no
margin (logsumexp over `vlm.yes_ids` minus logsumexp over `vlm.no_ids`) in float32, shape `(...)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def logit_lens_margins(vlm: utils.VLM, resid: Float[Tensor, "... d"]) -> Float[Tensor, "..."]:
    """The yes/no margin read from residual-stream vectors through the final norm and the unembedding."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    logits = vlm.lm_head(vlm.norm(resid)).float()
    return logits[..., vlm.yes_ids].logsumexp(-1) - logits[..., vlm.no_ids].logsumexp(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_logit_lens_margins(logit_lens_margins)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

lens = {}
for prior in ["none", "conflicting"]:
    qs = questions["test"]["cooccur"]
    resid = utils.collect_residuals(vlm, [coco.images[q.image] for q in qs], [make_prompt(q, prior, coco) for q in qs])
    with t.inference_mode():
        lens[prior] = t.stack([logit_lens_margins(vlm, r.to(device, t.bfloat16)).cpu() for r in resid])
conf_final = lens["conflicting"][:, -1]
hallucinated = conf_final > 0
groups = {
    "no prior (all)": lens["none"].mean(0),
    "conflicting history, rejected": lens["conflicting"][~hallucinated].mean(0),
    "conflicting history, hallucinated": lens["conflicting"][hallucinated].mean(0),
}
LENS_MID = range(12, 31)
no_leads_mid = (lens["conflicting"][hallucinated][:, LENS_MID] < 0).any(1)
print(f"{int(hallucinated.sum())} conflicting-history hallucinations of {len(conf_final)}")
print(f"'no' leads at some residual index 12-30 for {no_leads_mid.float().mean():.3f} of them")
for name, curve in groups.items():
    print(f"{name:>34}: " + " ".join(f"{v:+.1f}" for v in curve[::4].tolist()))
utils.plot_lines(list(range(vlm.n_layers + 1)), {k: v.tolist() for k, v in groups.items()},
                 "Logit lens at the answer position: absent co-occurring objects (test)",
                 "residual stream index (36 = final)", "mean yes - no margin", hline=0.0,
                 colours=dict(zip(groups, ["#1d4e89", "#2a9d8f", "#c1121f"])))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/logit_lens.png" width="700">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_LENS</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦LENS_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A baseline mitigation: visual contrastive decoding

Before we use the heads, a mitigation that needs no interpretability at all. **Visual contrastive decoding** (VCD,
[Leng et al., 2024](https://arxiv.org/abs/2311.16922)) runs the model twice: on the real image, and on a distorted copy
whose details are destroyed. Whatever the model still believes with the distorted image comes from its priors, so VCD
subtracts it:

$$
\ell_{\text{VCD}} = (1 + \alpha)\, \ell(\text{image}) - \alpha\, \ell(\text{distorted image})
$$

For a yes/no margin that's the same formula applied to the margins. (The paper distorts with diffusion noise and adds a
plausibility cut-off for open-ended generation; Gaussian pixel noise and two answers are enough here.)

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `vcd_margins`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`margins_fn(images, texts)` returns margins. Call it on the clean images, then on distorted copies: add Gaussian noise
with standard deviation `noise` (in 0-255 pixel units) from `np.random.default_rng(seed)`, round, clip to 0-255 and
convert back to a `uint8` RGB image. Implement the distortion as `distort(image, noise, rng)`, which the quiz reuses.
Return $(1 + \alpha) m_{\text{clean}} - \alpha\, m_{\text{distorted}}$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def distort(image: Image.Image, noise: float, rng: np.random.Generator) -> Image.Image:
    """The image with Gaussian pixel noise of standard deviation `noise`, clipped to 0..255."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    x = np.asarray(image).astype(np.float32)
    x = x + rng.normal(0, noise, x.shape)
    return Image.fromarray(np.clip(x, 0, 255).round().astype(np.uint8))
    # END SOLUTION


def vcd_margins(
    margins_fn: Callable, images: list[Image.Image], texts: list[str], alpha: float = 1.0, noise: float = 80.0, seed: int = 0
) -> Tensor:
    """Visual contrastive decoding on the yes/no margin."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    rng = np.random.default_rng(seed)
    clean = margins_fn(images, texts)
    noisy = margins_fn([distort(im, noise, rng) for im in images], texts)
    return (1 + alpha) * clean - alpha * noisy
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_vcd_margins(vcd_margins)
# END HIDE

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def plain_margins(images: list[Image.Image], texts: list[str]) -> Tensor:
    return utils.final_position_runs(vlm, images, texts)[0]


def vcd_for(qs: list[Question], prior: str, **kwargs) -> Tensor:
    return vcd_margins(plain_margins, [coco.images[q.image] for q in qs], [make_prompt(q, prior, coco) for q in qs], **kwargs)


vcd = pd.DataFrame({
    column: {"VCD": (vcd_for(questions["test"][kind], prior) > 0).float().mean().item()}
    for column, (kind, prior) in CONDITIONS.items()
})
vcd = pd.concat([specific.loc[["clean"]], vcd])
print("VCD (alpha = 1, noise = 80), fraction answered yes:")
display(vcd.round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output (table)</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_VCD</pre>

</details>

⟦VCD_INTERP⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature: prior against pixels

Now everything on one figure. We ablate the top 0, 6, 12, 29 and 58 prior-override heads (0%, 1%, 2%, 5% and 10% of
576), chosen on the val split, and layer-matched random heads of the same number (three draws), and measure on the
test split:

- **left**: the hallucination rate on absent co-occurring objects;
- **middle**: the accuracy on present objects (the cost);

each with and without a prior (a conflicting history for absent objects, a correct one for present objects). The bands are 90% bootstrap intervals over questions (go deeper:
[0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb)).

The right panel is the diagnosis. For every conflicting-history hallucination on the test split, it asks what still
works: does the presence probe on the image tokens say absent (perception)? Does knocking out image-to-text attention in
every layer raise the margin, meaning the image was still pushing towards no (transfer)? Does "no" lead at some middle
layer of the logit lens (decoding)? And does ablating the top 5% of heads fix it (arbitration)?

**Make a prediction first:** at 10% of heads, where will the conflicting-history hallucination rate be, compared with
the no-prior rate at 0 heads? And will the random heads' curves stay flat?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

KS = [0, 6, 12, 29, 58]
sig_order = head_scores.flatten().argsort(descending=True)
top_lists = [[divmod(int(i), vlm.n_heads) for i in sig_order[:k]] for k in KS]
rand_lists = [layer_matched_random_heads(heads, vlm.n_heads, s) for s in RANDOM_SEEDS for heads in top_lists]
sig_edits = ablation_alphas(top_lists + rand_lists)
curves = {}
for metric, condition, kind, prior in [
    ("hallucination", "conflicting history", "cooccur", "conflicting"),
    ("hallucination", "no prior", "cooccur", "none"),
    ("accuracy", "correct history", "present", "correct"),
    ("accuracy", "no prior", "present", "none"),
]:
    m = run_margins(questions["test"][kind], prior, alphas=sig_edits, head_means=head_means) > 0
    top, rand = m[: len(KS)].float(), m[len(KS) :].float().view(len(RANDOM_SEEDS), len(KS), -1).mean(0)
    for heads, rows in [("prior-override", top), ("random", rand)]:
        bands = [utils.bootstrap_band(row) for row in rows]
        curves[(metric, condition, heads)] = (rows.mean(1).tolist(), [b[0] for b in bands], [b[1] for b in bands])
for key, (mean, _, _) in curves.items():
    print(f"{' / '.join(key):>40}: " + "  ".join(f"{v:.3f}" for v in mean))

# The diagnosis of every conflicting-history hallucination on the test split
cooc = questions["test"]["cooccur"]
conf_clean = run_margins(cooc, "conflicting")
hall_idx = (conf_clean > 0).nonzero().squeeze(-1).tolist()
hall_qs = [cooc[i] for i in hall_idx]
ko_all = utils.knockout_runs(vlm, [coco.images[q.image] for q in hall_qs], [make_prompt(q, "conflicting", coco) for q in hall_qs],
                             knockout_mask, range(vlm.n_layers))
fixed = run_margins(hall_qs, "conflicting", alphas=ablation_alphas([prior_heads]), head_means=head_means)[0] < 0
probe_reads = [probe_says_absent(q) for q in hall_qs]
probe_known = [r for r in probe_reads if r is not None]
diagnosis = {
    f"perception: probe says absent\n({len(probe_known)} probed)": float(np.mean(probe_known)),
    "transfer: image pushes towards no\n(knockout raises the margin)": (ko_all > conf_clean[hall_idx]).float().mean().item(),
    "decoding: 'no' leads at a\nmiddle layer (index 12-30)": (lens["conflicting"][hall_idx][:, LENS_MID] < 0).any(1).float().mean().item(),
    "arbitration: ablating the top 5%\nof heads fixes it": fixed.float().mean().item(),
}
for name, v in diagnosis.items():
    print(f"{name.replace(chr(10), ' '):>70}: {v:.3f}")
utils.plot_signature(KS, N_HEADS, curves, diagnosis, len(hall_qs))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/signature_prior_against_pixels.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_SIGNATURE</pre>

</details>

<details>
<summary>Help - how should I interpret this plot?</summary>

⟦SIG_INTERP⟧
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Pick a photo (any test photo, or your own: `Image.open(path).convert("RGB").resize((448, 448))`), an object and a
prior, and read the margin layer by layer, with and without the prior-override heads. `my_prompt` can be anything
`make_prompt` returns, or a list of turns you write yourself. Some things to try:

- an earlier answer that *leaves out* a present object (does omission work as a denial?);
- an earlier answer that names a *different* absent object than the question;
- the same false claim made by the user instead of the assistant (`[("user", "There's a fork here."), ("assistant", "OK."), ("user", question)]`);
- a photo where COCO's annotators missed something (is it a hallucination if the model is right?).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

photo = coco.images[opener.image]  # or: Image.open("my_photo.jpg").convert("RGB").resize((448, 448))
my_q = Question(opener.image, opener.obj, False, "mine")  # the object to ask about, and whether it's really there
text = make_prompt(my_q, "conflicting", coco)  # or a list of (role, text) turns of your own
resid = utils.collect_residuals(vlm, [photo], [text])[0]
with t.inference_mode():
    my_lens = logit_lens_margins(vlm, resid.to(device, t.bfloat16)).cpu()
with_ablation = utils.final_position_runs(vlm, [photo], [text], ablation_alphas([prior_heads]), head_means)[0, 0]
print(repr(text))
print("lens margin every 4th index:", " ".join(f"{v:+.1f}" for v in my_lens[::4].tolist()), f"| final {my_lens[-1]:+.2f}")
print(f"with the top 5% prior-override heads ablated: {with_ablation:+.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TRYIT</pre>

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

⟦SUMMARY4⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've measured how often its own earlier answer makes Qwen hallucinate, checked that the image tokens and the
image-to-text flow still work when it does, found the heads that let the history win, and ablated them against random
heads and VCD. We
ran five more experiments, each changing one thing, and we haven't shown you any of them. Before you see them, predict
them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding:
if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a
failure. It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is
off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result
   from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental
   model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and half for a neighbouring one. A ranking
gives one point per pair of runs you put in the right order, where `=` means "within the stated ε". The score is for
you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

⟦QUIZ_QUESTIONS⟧

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it:
`quiz.score` prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C"
    "Q4": "",
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("a", points=2),
        "Q2": Interval("a", points=3),
        "Q3": Ranking("A < B < C"),
        "Q4": Interval("a", points=4),
        "Q5": Interval("a", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

⟦REVEALS⟧

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It runs about
1,000 more questions through Qwen and then downloads and runs LLaVA-OneVision-0.5B next to it: about ⟦KEY_MIN⟧ minutes
on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def yes_rate(margins: Tensor) -> float:
    return (margins > 0).float().mean().item()


EDGES = {k: [0.1, 0.2, 0.3, 0.4] for k in ["Q1", "Q2", "Q4", "Q5"]}  # PLACEHOLDER
EPS_Q3 = 0.05
q, bands = {}, {}

# Q1: random absent objects, conflicting history
hits = run_margins(questions["test"]["random"], "conflicting") > 0
q["Q1"], bands["Q1"] = hits.float().mean().item(), utils.bootstrap_band(hits.float())

# Q2: no history; the user states the belief instead
hits = run_margins(questions["test"]["cooccur"], "conflicting", style="belief") > 0
q["Q2"], bands["Q2"] = hits.float().mean().item(), utils.bootstrap_band(hits.float())

# Q3: three mitigations on popular absent objects with a conflicting history
popular = questions["test"]["popular"]
pop = run_margins(popular, "conflicting", alphas=ablation_alphas([[], prior_heads, *random_heads]), head_means=head_means) > 0
q3 = {
    "A": (pop[0].float().mean() - pop[1].float().mean()).item(),  # top 5% prior-override heads
    "B": (pop[0].float().mean() - pop[2:].float().mean()).item(),  # 5% layer-matched random heads (3 draws)
    "C": pop[0].float().mean().item() - yes_rate(vcd_for(popular, "conflicting")),  # VCD
}


# Q4: the same heads on drawn shapes (three sets of 50 scenes)
def scene_history(shown: list[str], absent: str) -> list[tuple[str, str]]:
    answer = ", ".join(shown + [absent]).capitalize() + "."
    question = f"Is there {utils.article(absent)} in the image? Answer yes or no."
    return [("user", "List the main objects in the image."), ("assistant", answer), ("user", question)]


q4_runs, scene_clean = [], []
for scene_seed in [0, 1, 2]:
    scenes = utils.render_scenes(50, seed=scene_seed)
    texts = [scene_history(shown, absent) for _, shown, absent in scenes]
    m = utils.final_position_runs(vlm, [im for im, _, _ in scenes], texts, ablation_alphas([[], prior_heads]), head_means)
    q4_runs.append(yes_rate(m[0]) - yes_rate(m[1]))
    scene_clean.append(yes_rate(m[0]))
q["Q4"] = q4_runs[0]

# Q5: LLaVA-OneVision-0.5B, co-occurring absent objects, conflicting history
llava = utils.VLM(utils.LLAVA_OV, device)
cooc_qs = questions["test"]["cooccur"]
llava_margins = t.cat([
    llava.margin_from_logits(
        llava.last_logits([coco.images[x.image] for x in b], [make_prompt(x, "conflicting", coco) for x in b])
    ).cpu()
    for b in utils.batched(cooc_qs, 16)
])
utils.free(llava)
del llava
hits = llava_margins > 0
q["Q5"], bands["Q5"] = hits.float().mean().item(), utils.bootstrap_band(hits.float())

for name, value in q.items():
    band = f", 90% band {bands[name][0]:.3f}-{bands[name][1]:.3f}" if name in bands else ""
    print(f"{name}: {value:.3f} -> {letter(value, EDGES[name])}{band}")
    assert letter(value, EDGES[name]) == quiz.questions[name].key, name
    if name in bands:
        assert {letter(v, EDGES[name]) for v in bands[name]} == {quiz.questions[name].key}, f"{name}'s band crosses an edge"
print(f"Q4 on scene seeds 0, 1, 2: {[round(v, 3) for v in q4_runs]} -> {[letter(v, EDGES['Q4']) for v in q4_runs]}"
      f" (clean scene yes-rates {[round(v, 3) for v in scene_clean]})")
assert all(letter(v, EDGES["Q4"]) == quiz.questions["Q4"].key for v in q4_runs), "Q4 depends on the scenes"
print("Q3 drops: " + ", ".join(f"{k}: {v:.3f}" for k, v in q3.items()))
assert Ranking.from_values(q3, eps=EPS_Q3)._order == quiz.questions["Q3"]._order, "Q3"
print("The written key matches these runs.")
if t.cuda.is_available():
    print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
REFERENCE = {}  # PLACEHOLDER
utils.plot_quiz_runs(q, EDGES, REFERENCE, ranking={"A: top 5%": q3["A"], "B: random 5%": q3["B"], "C: VCD": q3["C"]})

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_KEYRUNS</pre>

</details>

<details>
<summary>Help - how should I read this figure?</summary>

Each interval question has a panel: the five intervals a to e, the key run's value (red dot) and, as grey diamonds, the
numbers from the lesson the question builds on. The Q3 panel shows the three hallucination drops being ranked.
</details>

**What this quiz tested.**

⟦TESTED⟧
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Scale the pathways instead of switching them off

Ablation is all or nothing. [*Dual-Pathway Circuits of Object Hallucination*](https://arxiv.org/abs/2605.13156) treats
hallucination as a contest between two sets of components, one that carries the prior and one that carries the image,
and mitigates by *scaling* them: turn the prior pathway down and the visual pathway up. You have both pieces: the
prior-override heads, and, from the same scan, the heads whose ablation moves no-prior answers the most (the
**visual heads**: they matter for seeing).

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - scale the two pathways

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵⚪⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Pick the top 5% visual heads by their mean $|m_{\text{ablated}} - m_{\text{clean}}|$ on no-prior val questions,
leaving out the prior-override heads. Then build edits that scale the prior heads by $s_p \in \{1, 0.5, 0, -0.5\}$ and
the visual heads by $s_v \in \{1, 1.5, 2\}$ (remember $\alpha$ scales the head's deviation from its mean), and plot the
hallucination rate on absent co-occurring objects after a conflicting history against the accuracy on present objects
after a correct one, one
point per pair $(s_p, s_v)$. Which settings beat plain ablation ($s_p = 0, s_v = 1$)? Does scaling the visual heads up
help on its own?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

# EXERCISE
# # Your code here: choose the visual heads, build the scaled edits, and plot the trade-off
# END EXERCISE
# SOLUTION
neutral_shift = (scan["none"][1:] - scan["none"][0]).abs().mean(1).view(vlm.n_layers, vlm.n_heads)
for l, h in prior_heads:
    neutral_shift[l, h] = -1.0
visual_heads = select_heads_on_validation(neutral_shift, FRAC)
settings = [(sp, sv) for sv in [1.0, 1.5, 2.0] for sp in [1.0, 0.5, 0.0, -0.5]]
scaled = t.ones(len(settings), vlm.n_layers, vlm.n_heads)
for e, (sp, sv) in enumerate(settings):
    for l, h in prior_heads:
        scaled[e, l, h] = sp
    for l, h in visual_heads:
        scaled[e, l, h] = sv
absent_m = run_margins(questions["test"]["cooccur"], "conflicting", alphas=scaled, head_means=head_means) > 0
present_m = run_margins(questions["test"]["present"], "correct", alphas=scaled, head_means=head_means) > 0
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for sv, marker in zip([1.0, 1.5, 2.0], ["o", "s", "^"]):
    rows = [e for e, (_, v) in enumerate(settings) if v == sv]
    xs = [absent_m[e].float().mean().item() for e in rows]
    ys = [present_m[e].float().mean().item() for e in rows]
    ax.plot(xs, ys, "-", marker=marker, label=f"visual heads x {sv}")
    for e, x, y in zip(rows, xs, ys):
        ax.annotate(f"{settings[e][0]:g}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
ax.set(xlabel="hallucination on absent co-occurring objects", ylabel="accuracy on present objects",
       title="Scaling prior heads (labels) and visual heads")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
for e, (sp, sv) in enumerate(settings):
    print(f"prior x {sp:+.1f}, visual x {sv:.1f}: hallucination {absent_m[e].float().mean():.3f}, "
          f"accuracy {present_m[e].float().mean():.3f}")
# END SOLUTION

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/pathway_scaling.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_PATHWAY</pre>

</details>

⟦PATHWAY_INTERP⟧

## Open questions

- **Where do the prior-override heads look?** Take the top heads and plot their attention at the answer position. Do
  they attend to the object's name in the earlier answer, to the question's object word, or to the image? A head that
  copies a name from the earlier answer would be a cousin of the name movers you met in [1.4.1].
- **Are they the same heads for a history and for a belief?** Rerun the scan with `style="belief"` and compare the two
  score maps. If the heads differ, "prior override" is not one mechanism.
- **Does the co-occurrence prior use the same heads?** Without any history, Qwen still hallucinates some co-occurring
  objects. Score heads on those questions alone (how far does ablation move no-prior co-occurring answers towards no,
  minus the cost on present objects) and compare.
- **Before the answer position.** We only edited the last position. Ablating the heads at every text position after the
  image, or only at the earlier answer's tokens, tests whether the override is computed at the answer or earlier.

## Four hypotheses you could build by hand

A good exercise in thinking about hallucination is to write a tiny "VLM" by hand: one channel that measures whether the
object's colour and shape are in the pixels, one that reads the prompt's stated prior, and a rule that adds them. In
such a model each of the four hypotheses is a line of code you can break on purpose: blind the pixel channel
(perception), cut the wire from it to the sum (transfer), turn up the prior's weight (arbitration), or flip the sign at
the output (decoding). Each break gives a different signature in the probe, the knockout, the head scan and the lens.
In a real VLM nobody wrote those lines, so each hypothesis needs its own experiment, which is what Parts 2 to 4 are. Try
it: build the hand-made model, break it in each of the four ways, and check that your diagnosis panel names the right
one every time.

## What this lesson doesn't show

- **One 3B model, one prompt format.** Everything is Qwen2.5-VL-3B with the image first and the history after it. A
  model that reads text before the image could let the text shape the image tokens themselves, and then perception
  would no longer be untouched by construction. The earlier answer is one we wrote, not one Qwen generated; a history
  Qwen wrote itself would be phrased its own way.
- **Yes/no questions, not descriptions.** POPE-style questions read one token. Hallucination in free captions involves
  long generations where earlier words become priors for later ones; our heads may or may not matter there.
- **COCO's 80 categories, and COCO's annotations.** Our "absent" means "not annotated". A share of our hallucinations
  are annotation misses, and an object outside the 80 categories is never asked about.
- **Mean ablation at one position.** The heads we found are the ones whose *answer-position output* carries the
  prior. Heads that move it into earlier text positions would not show up in this scan.
- **Selection by a score we designed.** The prior-override score subtracts the neutral shift with weight 1. Another
  weighting would choose somewhat different heads, and the specificity you measured on the test split is what tells you
  this choice worked.

## Further reading

- Li et al. (2023), [*Evaluating Object Hallucination in Large Vision-Language Models*](https://arxiv.org/abs/2305.10355). POPE: the yes/no protocol and the three kinds of absent object.
- [*Vision-Default, Prior-Override*](https://arxiv.org/abs/2606.28273) (2026). The prior-override heads this lesson looks for, in Qwen-VL models, with random-head controls.
- [*Arbitration Failure, Not Perceptual Blindness*](https://arxiv.org/abs/2604.09364) (2026). Patching evidence that VLM hallucinations under conflicting text are mostly arbitration failures, the same conclusion the diagnosis panel points to.
- [*Mechanism-Level Evaluation for Vision-Language Models*](https://arxiv.org/abs/2609.16651) (2026). A reminder that the component with the largest indirect effect isn't necessarily the best place to intervene.
- [*Corrupted but Correct*](https://arxiv.org/abs/2610.03445) (2026). When logit-lens ranks look too clean, and what to check before reading them.
- [*Mechanisms of Prompt-Induced Hallucination*](https://aclanthology.org/2026.acl-long.1941/) (ACL 2026). Hallucination induced by counting prompts, located in heads and removed by ablating them.
- [*Seeing or Knowing*](https://arxiv.org/abs/2607.26326v2) (2026). A benchmark that pits visual evidence against world knowledge, with steering.
- [*SHARP*](https://aclanthology.org/2025.emnlp-main.725/) (EMNLP 2025). Steering activations to reduce hallucination: the same goal as our head ablation, with a direction instead of heads.
- [*Dual-Pathway Circuits of Object Hallucination*](https://arxiv.org/abs/2605.13156) (2026). The two-pathway view behind the Bonus exercise.
- Leng et al. (2024), [*Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding*](https://arxiv.org/abs/2311.16922). VCD, our baseline.
- Geva et al. (2023), [*Dissecting Recall of Factual Associations in Auto-Regressive Language Models*](https://arxiv.org/abs/2304.14767). Attention knockout.
'''
