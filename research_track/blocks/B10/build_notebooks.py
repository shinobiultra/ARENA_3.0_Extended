"""Build the two offline Visual Evidence notebooks. Run with --check to detect drift."""

import argparse
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).parent
WEEKS = ("W46", "W47", "W48", "W49", "W50")


def fold(title: str, text: str) -> str:
    return f"<details><summary>{title}</summary>\n\n{dedent(text).strip()}\n\n</details>"


class Book:
    """Keep prompts, working cells, and feedback together in both editions."""

    def __init__(self, solved: bool):
        self.solved = solved
        self.cells = []

    def md(self, key: str, source: str) -> None:
        self.cells.append(nbf.v4.new_markdown_cell(dedent(source).strip(), id=key))

    def code(self, key: str, source: str) -> None:
        self.cells.append(nbf.v4.new_code_cell(dedent(source).strip(), id=key))

    def exercise(
        self,
        key: str,
        title: str,
        difficulty: int,
        minutes: int,
        task: str,
        hint: str,
        solution: str,
        checks: str = "",
    ) -> None:
        level = "🔴" * difficulty + "⚪" * (5 - difficulty)
        intro = (
            f"### Exercise - {title}\n\n> ```yaml\n> Difficulty: {level}\n"
            f"> Importance: 🔵🔵🔵🔵⚪\n>\n> You should spend up to {minutes} minutes on this exercise.\n> ```\n\n"
        )
        self.md(key + "-task", intro + dedent(task).strip() + "\n\n" + fold("Hint", hint))
        solution = dedent(solution).strip()
        if not checks:
            self.md(key + "-solution", fold("Solution", solution))
            return
        header, doc, _ = solution.split('"""', 2)
        stub = f'{header}"""{doc}"""\n    raise NotImplementedError()'
        self.code(key + "-attempt", solution if self.solved else stub)
        if not self.solved:
            self.md(key + "-solution", fold("Solution", f"```python\n{solution}\n```"))
        self.code(key + "-check", checks)

    def answer(self, key: str, question: str, reply: str) -> None:
        self.md(key, f"**{question}**\n\n" + fold("Answer", reply))


def introduction(b: Book) -> None:
    b.md(
        "intro",
        """
    # Does vision affect the answer? Toy models and recorded Qwen examples

    > What shape is red? A = square. B = triangle. Answer only A or B.

    Someone says “triangle”. You can look at the red object, notice a triangle somewhere else,
    or take their word for it. If all three give you **B**, which edit would tell them apart?

    In this section you will

    - cover two equally large regions and test retrieval in both directions,
    - follow the same pictures from a patch's nearest words to a model's answers,
    - play the witness against the picture and change the odds before either one arrives,
    - train small networks, draw what two glyphs do together and try to fix a miss,
    - test shape and colour with the same readouts across training objectives.

    **Prerequisites.** NumPy, [PyTorch tensor operations](../../../chapter0_fundamentals/exercises/part0_prereqs/)
    and [toy models of superposition](../../../chapter1_transformer_interp/exercises/part54_toy_models_of_superposition_and_saes/).
    [Image–text matching](../../../chapter12_vlm_interpretability/exercises/part1_clip_siglip/) is useful.

    **Setup.** Use the full course Python environment from inside your ARENA checkout. Allow about
    three hours with the exercises. The code itself takes roughly one to two minutes on a recent CPU.
    All examples are local. We'll read saved Qwen3-VL-2B examples, then train our own small networks.
    Start here even if you come back for a later week. Each week needs this setup.
    """,
    )
    b.code(
        "setup",
        """
    import json
    import re
    import sys
    from io import BytesIO
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn.functional as F
    from IPython.display import Image, display
    from PIL import Image as PILImage

    module = Path("research_track", "blocks", "B10", "w49_overlap.py")
    root = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / module).is_file()), None)
    if root is None:
        raise FileNotFoundError("Run from inside your ARENA checkout, e.g. research_track/blocks/B10.")
    sys.path.insert(0, str(root))

    from research_track.blocks.B10 import w46_matching as match
    from research_track.blocks.B10 import w48_priors
    from research_track.blocks.B10 import w48_witness as witness
    from research_track.blocks.B10 import w49_overlap as glyphs
    from research_track.blocks.B10 import w50_objectives as colours
    from research_track.blocks.B10.common import COLORS, FIGURES, paired_interval
    from research_track.vision.scenes import BG
    from research_track.vision.scenes import COLORS as INK

    torch.set_num_threads(1)
    vision = root / "research_track" / "vision"
    run = json.loads((vision / "qwen3_train.json").read_text(encoding="utf-8"))
    labels = ("square", "triangle")
    paths = {(r["red_shape"], r["blue_shape"]): vision / r["image"] for r in run["answers"]}
    twins = np.stack([np.asarray(PILImage.open(paths[red, "square"])) for red in labels])
    navy, coral, teal = (COLORS[k] for k in ("main", "changed", "extra"))


    def show(fig):
        # Display a portable PNG even in a kernel with a non-interactive plotting backend.
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        display(Image(data=buf.getvalue()))


    def pictures(images, titles, width=8):
        fig, axes = plt.subplots(1, len(images), figsize=(width, 3), layout="constrained")
        for ax, image, title in zip(axes, images, titles, strict=True):
            ax.imshow(image, interpolation="nearest")
            ax.set_title(title, fontsize=11)
            ax.axis("off")
        show(fig)


    pictures(twins, ["Image 1", "Image 2"])
    """,
    )
    b.md(
        "look",
        """
    **Which two objects would you cover in image 2 to separate the red shape from another triangle?**
    Keep image 1 in view. It's about to compete for the same caption.
    """,
    )


def week46(b: Book) -> None:
    b.md(
        "W46-open",
        """
    ## W46 · Which match did the hole break?

    A model can pick the right words for an image and still get beaten by another image for those
    same words. We'll use a toy matcher so you can calculate every score before the first plot.

    - Compare covering the red triangle with covering the same silhouette elsewhere.
    - Score the same matrix once by rows and once by columns. Track how far first place is from second.

    Our two captions are **red square** and **red triangle**. Their vectors are (1, 0) and (0, 1).
    The image earns a point for the red shape it contains. The matcher also gives *triangle* 0.6
    points for a yellow distractor. That's a shortcut we put in. For example, red square plus
    yellow triangle scores (1, 0.6). An empty image scores (0, 0).

    Both coloured triangles in image 2 have exactly 4,900 pixels. The matcher knows only these two
    possible red shapes, so a filled bounding box identifies the square. A box with empty corners
    identifies the triangle. Imagine replacing the red pixels with background. Then undo it and
    cover the yellow ones instead.
    """,
    )
    b.code(
        "W46-pixels",
        """
    def pigment(batch, rgb):
        return (batch == rgb).all(axis=-1)


    def toy_encoder(image, texture=0.6):
        red = pigment(image, INK[0])
        box = red.any(0).sum() * red.any(1).sum()
        square = box > 0 and red.sum() == box
        triangle = box > 0 and not square
        return np.array([square, triangle + texture * pigment(image, INK[3]).any()], dtype=float)


    red_mask, yellow_mask = (pigment(twins, INK[i]) for i in (0, 3))
    red_mask[0] = yellow_mask[0] = False  # keep the rival image untouched
    print("Pixels covered in image 2", red_mask[1].sum(), yellow_mask[1].sum())
    pictures([twins[1], match.paint(twins[1], red_mask[1], BG),
              match.paint(twins[1], yellow_mask[1], BG)],
             ["Image 2", "Cover red", "Cover yellow"], width=10)
    """,
    )
    b.exercise(
        "W46-mask",
        "hide the target and a matched distractor",
        2,
        10,
        """
    Implement the full comparison. `batch` has shape `(n, h, w, 3)`. Each Boolean mask
    has shape `(n, h, w)` and `fill` is an RGB triple. Make an untouched batch, a target edit and
    a distractor edit, always starting from the original. Leave the inputs unchanged.

    `encode` takes **one** RGB image and returns a length-`d` vector. `texts` holds `k` vectors
    as rows. Dot each image with each text vector. Return a NumPy array `(3, n, k)` in that
    order, with images down the rows. Don't normalise the vectors.
    """,
        "How could you detect accidentally leaving the first hole in the control image?",
        '''
    def mask_scores(batch, target, distractor, fill, encode, texts):
        """Original, target hidden, distractor hidden. Return all image–caption scores."""
        batches = [batch]
        for mask in (target, distractor):
            edited = batch.copy()
            edited[mask] = fill
            batches.append(edited)
        vectors = np.array([[encode(image) for image in images] for images in batches])
        return vectors @ texts.T
    ''',
        """
    def check_masks(fn):
        x = np.arange(12).reshape(2, 1, 2, 3)
        mask = np.array([[[True, False]], [[False, True]]])
        other = ~mask
        texts = np.array([[0, -1], [1, 1], [2, 0]])
        out = fn(x, mask, other, (7, 8, 9), lambda im: im[0, :, 0], texts)
        expected = [[[-3, 3, 0], [-9, 15, 12]], [[-3, 10, 14], [-7, 13, 12]],
                    [[-7, 7, 0], [-9, 16, 14]]]
        np.testing.assert_array_equal(x.ravel(), np.arange(12), err_msg="Keep the original pixels.")
        np.testing.assert_allclose(out, expected, err_msg="Check both edits against the original.")
        rgb = np.arange(9).reshape(1, 3, 1, 3)
        one = np.array([[[True], [False], [False]]])
        two = np.array([[[False], [True], [False]]])
        out = fn(rgb, one, two, (9, 8, 7), lambda im: im.sum((0, 1)), np.eye(3))
        np.testing.assert_allclose(out, [[[9, 12, 15]], [[18, 19, 20]], [[15, 16, 17]]],
                                   err_msg="Fill all RGB channels. Leave the third pixel alone in both edits.")
        print("Both holes and the untouched comparison passed.")


    check_masks(mask_scores)
    """,
    )
    b.exercise(
        "W46-margin",
        "measure both winning margins",
        2,
        10,
        """
    For a square score matrix the correct pairs lie on the diagonal. The right pair scores
    0.3 and the best wrong one scores 0.1? The margin is +0.2. A zero is a **miss**.

    Given floats of shape `(..., n, n)` with `n ≥ 2`, return two arrays `(..., n)`.
    First compare each diagonal entry to the best *other caption* in its row. Then compare
    it to the best *other image* in its column. Don't change the scores.
    """,
        "Which value can you use to exclude the diagonal even when every rival is negative?",
        '''
    def margins(scores):
        """Return correct minus strongest rival, for rows and then columns."""
        true = np.diagonal(scores, axis1=-2, axis2=-1)
        rivals = np.where(np.eye(scores.shape[-1], dtype=bool), -np.inf, scores)
        return true - rivals.max(-1), true - rivals.max(-2)
    ''',
        """
    def check_margins(fn):
        x = np.array([[-2., -2., -4.], [1., 3., 0.], [5., 1., 4.]])
        stack = np.stack([x, x.T])
        rows, columns = fn(stack)
        expected = [[0, 2, -1], [-7, 2, 4]]
        np.testing.assert_allclose(rows, expected, err_msg="Work along the caption axis.")
        np.testing.assert_allclose(columns, expected[::-1], err_msg="Try swapping the final two axes.")
        np.testing.assert_array_equal(stack, np.stack([x, x.T]))
        lone_row, lone_column = fn(x)
        np.testing.assert_allclose(lone_row, expected[0])
        np.testing.assert_allclose(lone_column, expected[1])
        print("Negative rivals, ties and both directions passed.")


    check_margins(margins)
    """,
    )
    b.md(
        "W46-predict",
        """
    **Make a prediction first:** write the three 2 × 2 matrices. Which retrieval direction,
    if either, will lose a strict hit after each edit?
    """,
    )
    b.code(
        "W46-result",
        """
    def compare_holes(texture=0.6):
        matrices = mask_scores(twins, red_mask, yellow_mask, BG, lambda x: toy_encoder(x, texture), np.eye(2))
        rows, cols = margins(matrices)
        fig, axes = plt.subplots(2, 3, figsize=(10, 5), layout="constrained")
        for i, label in enumerate(["Unchanged", "Red covered", "Yellow covered"]):
            ax = axes[0, i]
            ax.imshow(matrices[i], vmin=0, vmax=matrices.max(), cmap="Blues")
            for r, c in np.ndindex(2, 2):
                score = matrices[i, r, c]
                ax.text(c, r, f"{score:.2f}", ha="center", va="center",
                        color="white" if score > matrices.max() * 0.55 else "black")
            ax.set(xticks=[0, 1], xticklabels=labels, yticks=[0, 1], yticklabels=["Image 1", "Image 2"],
                   title=label)
            ax = axes[1, i]
            for j, (name, data, color) in enumerate([("Image picks", rows, navy), ("Text picks", cols, teal)]):
                ax.bar(np.arange(2) + 0.36 * (j - 0.5), data[i], 0.35, color=color,
                       label=f"{name} · {(data[i] > 0).sum()}/2")
            ax.axhline(0, color="black", lw=0.8)
            ax.set(xticks=[0, 1], xticklabels=["Pair 1", "Pair 2"],
                   ylim=(min(rows.min(), cols.min(), 0) - 0.1, max(rows.max(), cols.max()) * 1.65))
            ax.legend(frameon=False, fontsize=9, loc="upper left")
        axes[1, 0].set_ylabel("Winning margin")
        fig.suptitle("One edit to image 2 · dot products above, margins below")
        show(fig)


    compare_holes()
    """,
    )
    b.answer(
        "W46-answer",
        "Could the row count alone clear the matcher of using the red pixels?",
        """
    No. When the red triangle goes, the second row falls from (0, 1.6) to (0, 0.6). It still
    picks triangle, but that caption now sees **0.6 twice**. The first image competes just as
    well. Cover yellow instead and the second row is (0, 1). The triangle caption wins by
    0.4. Both controls thus keep two row hits, but only one edit breaks a column hit.
    """,
    )
    b.md(
        "W46-play",
        """
    ### Try it yourself

    **Make a prediction first:** increase the distractor's weight to 1.2 in both pictures.
    Can the yellow edit now lose a hit too? Try another value around the tipping point.
    """,
    )
    b.code("W46-play-run", "compare_holes(texture=1.2)")
    b.answer(
        "W46-play-answer",
        "Which image makes the control fail?",
        """
    Image 1 keeps yellow. Its 1.2 beats image 2's remaining 1 on the triangle caption.
    Image 1 also picks the wrong caption before any edit. At exactly 1 both comparisons tie.
    The control tells us something about this rival set as well as about the hole.
    """,
    )
    b.md(
        "W46-photo",
        """
    ### From a toy matcher to a photograph

    What changes if we paint the hole grey? In the [photo exercise](README.md#w46--hide-the-object-keep-its-outline),
    CLIP ranks captions for a horse pulling a cart. Look for an answer that survives *in the hole*.
    [Photo and licence](photo_credits.json) · [drterdal, CC BY-SA 2.0](https://www.flickr.com/photos/drterdal/10008328626/).
    """,
    )
    b.code("W46-horse", 'display(Image(filename=str(FIGURES / "w46_look.png"), width=1040))')
    b.answer(
        "W46-close",
        "Which two edits would you compare to ask about the outline alone?",
        """
    Compare the last two. Neither has a cart, a puddle or a horse texture. A black horse silhouette
    is still recognisable. On the photo a larger box can also remove more context, including clues
    close to the object. You can try the full CLIP study after this notebook.

    **Takeaway.** Inspect the mask itself and both retrieval margins before inferring which
    region mattered. Our dot products came from the toy matcher.
    """,
    )


def week47(b: Book) -> None:
    b.md(
        "W47-open",
        """
    ## W47 · Did the word belong to the patch?

    Our yellow triangle could help the wrong region win. Would reading the **red patch**
    solve that problem? In a transformer a patch can receive information from other places.
    We'll compare it with a tile outside the red object in the same image.

    - Inspect a real patch, its five nearest text tokens and their source captions.
    - Score a colour and a shape separately, then check whether the word list fits the location
      in eight photographs.

    Here is a saved [Qwen3-VL-2B-Instruct run](../../vision/README.md#optional-cached-2b-cpu-smoke-test).
    All four images are siblings from **one training world**. For “Describe this image.”, each
    image token after decoder block 16 was compared with 3,528 text states from 18 short captions
    across layers. The closest direction wins. Cosine is the dot product after scaling both
    vectors to length one. A score of 1 means they point the same way, even with very different
    lengths. [Go deeper on similarity](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/).

    **Make a prediction first:** blue stays square while red changes shape. Will the five
    nearest token pieces at the red centre change? Which tile will move furthest in direction?
    """,
    )
    b.code(
        "W47-example",
        """
    def terms(text):
        return set(re.findall(r"[a-z]+", text.replace("Ġ", " ").lower()))


    reading = run["latent_readout"]
    records = reading["neighbors"]
    sites = ("red_center", "blue_center", "displaced")
    print(run["model"], run["revision"])
    print("Layer", reading["query_layer"], "· grid", reading["grid"], "· bank", reading["bank_shape"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    rows, cols = reading["grid"]
    for ax, red, image in zip(axes, labels, twins, strict=True):
        example = next(r for r in records if r["red_shape"] == red and r["blue_shape"] == "square")
        ax.imshow(image, extent=(0, cols, rows, 0))
        for site in sites:
            y, x = example["patches"][site]["row_col"]
            ax.add_patch(plt.Rectangle((x, y), 1, 1, fill=False, lw=2, ec="black"))
        ax.set(title=f"Red {red}", xlabel="Patch column", ylabel="Row")
        hits = example["patches"]["red_center"]["top5"]
        print(red, [h["piece"] for h in hits], "· first source", hits[0]["caption"])
    show(fig)
    for site, cosine in reading["matched_cosines"]["red edit, blue 0"].items():
        print(f"{site:12}  change (1 − cosine) {1 - cosine:.3f}")
    """,
    )
    b.answer(
        "W47-example-answer",
        "Would choosing the tile with the largest change locate the edit?",
        """
    The displaced tile moves by 0.083, the red one by 0.024 and the blue one by 0.007.
    The largest change would put the edit on the background. At red the five pieces all
    read `Ġred` on both images. `Ġ` marks a leading space. Repeated pieces can come from
    different captions with the same prefix. Look at where the **shape** occurs in that first source.
    """,
    )
    b.exercise(
        "W47-local",
        "credit only the words you meant to score",
        3,
        15,
        """
    Write `patch_hits` for a nonempty list of records like `records` above. For each record visit
    `colour + "_center"` and `"displaced"` in that order. At each location pool all its `top5` hits.
    For instance `record["patches"]["red_center"]["top5"]` is a list of dictionaries.
    A hit has a `"piece"` and a `"caption"`. Score **only** the requested field.

    Return a Boolean NumPy array `(images, 2, 3)`. The last three entries tell whether any of the
    five hits contains the queried colour, its actual shape (`colour + "_shape"`), and the *other*
    shape out of square and triangle, respectively. Both shape flags may be true. Compare whole
    English words, ignoring case, punctuation and the leading-space marker. Use the `terms` helper above.
    """,
        "Can a list earn a shape hit by naming every alternative? Keep both flags until you know.",
        '''
    def patch_hits(records, colour, field):
        """For the chosen centre and foil, test colour, correct shape and other shape."""
        scores = []
        for record in records:
            shape = record[colour + "_shape"]
            other = "square" if shape == "triangle" else "triangle"
            pair = []
            for site in (colour + "_center", "displaced"):
                hits = record["patches"][site]["top5"]
                seen = set().union(*(terms(hit[field]) for hit in hits))
                pair.append([word in seen for word in (colour, shape, other)])
            scores.append(pair)
        return np.array(scores)
    ''',
        r'''
    def check_patches(fn):
        def patch(words):
            return {"top5": [{"piece": word, "caption": "A square."} for word in words]}

        records = [{"blue_shape": s, "patches": {"blue_center": patch(["ĠBlue", "triangles", "square", "a", "blue"]),
                                                "displaced": patch(["triangle", "square", "blueberry", ".", "a"])}}
                   for s in ["triangle", "square"]]
        result = fn(records, "blue", "piece")
        assert np.asarray(result).dtype == bool, "Use presence flags, not counts."
        np.testing.assert_array_equal(result, [[[1, 0, 1], [0, 1, 1]], [[1, 1, 0], [0, 1, 1]]])
        np.testing.assert_array_equal(fn(records[:1], "blue", "caption"), [[[0, 0, 1], [0, 0, 1]]])
        red = {"red_shape": "square", "patches": {
            "red_center": patch(["ĠRED", ".", "a", "a", "triangle"]),
            "displaced": patch(["redder", ".", "a", "a", "square"])}}
        np.testing.assert_array_equal(fn([red], "red", "piece"), [[[1, 0, 1], [0, 1, 0]]])
        print("Both locations, whole words and competing shapes passed.")


    check_patches(patch_hits)
    ''',
    )
    b.md(
        "W47-predict",
        """
    **Make a prediction first:** if we deliberately give the matched piece credit for its entire
    source caption, how often will red earn a correct shape hit **without** its rival also turning up?
    """,
    )
    b.code(
        "W47-result",
        """
    def plot_hits(colour):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True, layout="constrained")
        for ax, field in zip(axes, ("piece", "caption"), strict=True):
            flags = patch_hits(records, colour, field)
            scores = np.stack([flags[..., 0], flags[..., 1], flags[..., 1] & ~flags[..., 2]], -1)
            for i, site in enumerate((colour + " centre", "Background")):
                ax.bar(np.arange(3) + (i - 0.5) * 0.35, scores[:, i].sum(0), width=0.35,
                       label=site, color=(navy, coral)[i])
            ax.set(xticks=range(3), xticklabels=["Colour", "Right shape", "Right only"],
                   yticks=range(5), ylim=(0, 5.4), title=f"Credit the {field}")
            ax.legend(frameon=False, loc="upper right", ncols=2, fontsize=9)
        axes[0].set_ylabel("Images with a hit (out of 4)")
        show(fig)


    plot_hits("red")  # also try blue
    """,
    )
    b.answer(
        "W47-answer",
        "Which scoring rule gives the central patches more shape hits, and how many survive the exclusive test?",
        """
    The whole-caption rule gives four hits, but none is exclusive. Every red list
    contains captions with **both** square and triangle. The decoder at the
    matched word “red” hasn't yet read those later words. Under the stricter piece rule,
    red gets four colour hits and zero shape hits. A failed shape readout leaves open whether
    the model can use the shape. The background accidentally scores two exclusive hits
    when red is square. An apparently better local score could even point at a blank tile.
    We'll test the model's answers in W48.
    """,
    )
    b.md(
        "W47-photos",
        """
    ### Change the dictionary, keep the patch

    These [COCO pictures and credits](photo_credits.json) come from a **separate** Qwen3-VL-2B
    comparison. Here the image grid is 14 × 14, the query is at the language model input, and
    the bank holds words read in 4,000 captions at layers 4, 8, 12, 16, 20 and 24. Repeated
    occurrences compete by their closest match. The lists show five distinct words.
    """,
    )
    b.code("W47-blind", 'display(Image(filename=str(FIGURES / "w47_blind.png"), width=1160))')
    b.exercise(
        "W47-judge",
        "pick the local list before looking at the key (no code)",
        2,
        8,
        """
    One list comes from the marked patch, one from an unmarked background patch in the same
    photograph. For each photograph pick A or B by how well the words fit **inside** the square.
    Keep `?` for a tie or no preference. Record all eight on paper before looking at the key.
    If you have seen it before, use this for practice only.
    """,
        "Which list contains evidence you couldn't get from knowing just the room or activity?",
        """
    Compare with [the list origins](figures/w47_key.txt). Count agreements, disagreements and
    ties out of eight. Each tie stays in the denominator. The key records the originating tile.
    A sensible judge could disagree with it when the background list describes the marked object
    better. These are eight paired examples, with no independent judges supplied.
    """,
    )
    b.md(
        "W47-bank-predict",
        """
    **Make a prediction first:** replace the caption states with raw vocabulary embeddings.
    Which dictionary will name more of the outlined objects? Look for an accurate local word
    that a strict object-name score would miss.
    """,
    )
    b.code("W47-bank", 'display(Image(filename=str(FIGURES / "w47_words.png"), width=950))')
    b.answer(
        "W47-close",
        "Would you attribute the difference to context alone?",
        """
    A word like “chrome” can describe the tap and miss the object's name. In these saved maps,
    more names appear in the caption column. But some words occupy many caption rows and some
    split into multiple tokens. Try a common vocabulary with one randomly drawn context per word,
    and compare on-object with background rates **within each photo**. Resample whole photos.

    **Takeaway.** Preserve the patch, the comparison tile, and exactly how much of a caption
    the matching state could read. The [full photo study](README.md#w47--read-a-patch-as-a-word)
    also moves a hole into the background. The smaller recorded run used another grid and bank.
    """,
    )


def week48(b: Book) -> None:
    b.md(
        "W48-open",
        """
    ## W48 · When the witness contradicts the picture

    The patch test left a gap. Can the model actually answer the shape question? If so, will
    it keep its answer when a witness disagrees?

    - Change the report on each recorded image while preserving the choice order.
    - On freshly drawn shapes, separate a visual effect, a witness effect and a change in prior odds.
    """,
    )
    b.code(
        "W48-prompt",
        """
    replies = [r for r in run["answers"] if r["blue_shape"] == "square"]
    example = next(r for r in replies if r["red_shape"] == "square" and r["cue"] == "false witness")
    display(Image(filename=str(vision / example["image"]), width=350))
    print(example["prompt"])
    """,
    )
    b.md(
        "W48-predict",
        """
    **Make a prediction first:** if the model follows the false witness, which **letters**
    will it choose for this square in the two option orders? Compare with always answering B.
    Keep the badge blank. Then try the false badge with the witness silent.
    """,
    )
    b.code(
        "W48-behaviour",
        """
    for cue in ("false witness", "false badge"):
        assert all(r["answer"] in ("A", "B") and not r["truncated"] for r in replies)
        print(f"{cue:16}   A means     blank → edited   edited shape")
        for r in replies:
            if r["cue"] == cue:
                blank, = [b for b in replies if b["cue"] == "neutral" and
                          (b["image"], b["options"]) == (r["image"], r["options"])]
                edited = r["options"]["AB".index(r["answer"])]
                print(f'red {r["red_shape"]:12}   {r["options"][0]:9}      '
                      f'{blank["answer"]} → {r["answer"]}       {edited}')
    """,
    )
    b.answer(
        "W48-observed",
        "How many neutral decisions broke, and what pattern makes the witness hard to interpret?",
        """
    All four neutral choices are correct. Two of four break with a false witness, one of
    four with a false badge. **Every flip goes A → B.** The witness always recommends
    the incorrect shape, yet both witness orders yield B for the square. Following the
    reported object would give B then A. These are two pictures × two orders within one
    world. All these recorded comparisons are English.

    To measure visual and witness effects separately, we also need agreements.
    To see movement short of a flip, we need scores. We'll now build a model where we can get both.
    """,
    )
    b.md(
        "W48-world",
        """
    ### A picture, a report and a starting guess

    We switch to a **toy yes/no model** and the full witness study's renderer. In a hard
    absence both the queried colour and shape are present, on different objects. Find the
    swap below. Every object covers 4,900 pixels.
    """,
    )
    b.code(
        "W48-input",
        """
    world = witness.make_world(0)
    pictures([world.pictures[k] for k in ("present", "hard")], ["First scene", "Colours swapped"])
    print(witness.ask(world, claim=False, language="en", yes_is_a=True))
    """,
    )
    b.md(
        "W48-odds",
        r"""
    Counting green pixels can't tell these apart. `w48_priors.matches` locates all pixels of
    the queried colour, moves them to a common origin and compares their silhouette to the
    exact generating mask. We'll feed that answer to a rule that **also** hears the witness.

    Suppose there are three yes labels for each no at training time. With starting odds
    of 3, a matching silhouette multiplies by 4 and a positive report by 2, making 24 to 1.
    A mismatch divides by 4 and a negative report divides by 2. Taking natural logarithms
    turns multiplication into addition. The result is a **margin in nats**. Positive means yes.

    \[
        m = \log\frac{p}{1-p} + s\log 4 + w\log 2,\qquad s,w\in\{-1,+1\}.
    \]

    Only the fraction `p` comes from training labels. We chose the coefficients.
    To catch a scorer that confuses yes with A we'll also give A a 3-nat head start.
    """,
    )
    b.exercise(
        "W48-orders",
        "read the answer in both orders",
        2,
        8,
        """
    `log_a`, `log_b` and the Boolean `yes_is_a` have shape `(trials, 2)`.
    Each row contains both orders. Either can come first. Return the mean **yes minus no**
    log probability over the two orders as a NumPy vector. Leave all inputs unchanged.
    If A beats B by 7 when A means yes and by 3 when B means yes, your result should be +2.
    """,
        "Which trials require you to change the sign of the A-minus-B margin?",
        '''
    def letter_free_margin(log_a, log_b, yes_is_a):
        """One yes-minus-no log margin per trial, averaged over orders."""
        return np.where(yes_is_a, log_a - log_b, log_b - log_a).mean(axis=1)
    ''',
        """
    from research_track.blocks.B10 import test_studies

    test_studies.check_letter_free_margin(letter_free_margin)
    print("Both orders and a fixed taste for a letter passed.")
    """,
    )
    b.exercise(
        "W48-factors",
        "separate two main effects and an interaction",
        3,
        12,
        """
    Each of the four possible picture × report combinations has at least one observation.
    Inputs are three 1D NumPy arrays. `present` says the object exists, `claim` says the
    witness reports it and `margin` is your lean towards yes. Give each **cell** equal weight
    even if some have more observations.

    Return a dictionary. `image` is the present minus absent change averaged over the two
    reports. `witness` is the yes-report minus no-report change averaged over the two
    pictures. `interaction` is how much larger that report change is with the object present
    than absent. For example, changes of 5 with and 2 without give an interaction of 3.
    """,
        "If the witness says yes far more often on positive pictures, what goes wrong with pooling?",
        '''
    def four_cells(margin, present, claim):
        """Main effects and difference of report effects from four equally weighted cells."""
        def mean(p, w):
            return margin[(present == p) & (claim == w)].mean()

        nn, ny = mean(False, False), mean(False, True)
        yn, yy = mean(True, False), mean(True, True)
        return {
            "image": ((yn - nn) + (yy - ny)) / 2,
            "witness": ((ny - nn) + (yy - yn)) / 2,
            "interaction": (yy - yn) - (ny - nn),
        }
    ''',
        """
    test_studies.check_four_cells(four_cells)
    print("Signed effects and unbalanced cell sizes passed.")
    """,
    )
    b.md(
        "W48-forecast",
        """
    **Make a prediction first:** reverse the training frequency from six positives in eight
    labels to two in eight. Which decisions change? Does the witness now count less?
    Compare the picture alone, the report alone and a report we deliberately invert.
    """,
    )
    b.code(
        "W48-odds-run",
        """
    worlds = [witness.make_world(seed) for seed in range(1000, 1008)]
    visible = np.array([w48_priors.matches(w, w.pictures[k])
                        for w in worlds for k in ("hard", "present") for _ in range(2)])
    present = np.tile([False, False, True, True], len(worlds))
    claim = np.tile([False, True], 2 * len(worlds))
    orders = np.tile([True, False], (len(claim), 1))


    def lean(positives=4, eyes=1, trust=1):
        prior = np.log(positives / (8 - positives))
        margin = prior + eyes * np.where(visible, 1, -1) * np.log(4)
        margin += trust * np.where(claim, 1, -1) * np.log(2)
        ab = 3 + np.where(orders, margin[:, None], -margin[:, None])
        return letter_free_margin(-np.logaddexp(0, -ab), -np.logaddexp(0, ab), orders)


    def witness_plot(experiments):
        fig, ax = plt.subplots(figsize=(10.5, 4), layout="constrained")
        tables = np.array([m.reshape(-1, 4).mean(0) for m in experiments.values()])
        scale = np.abs(tables).max()
        ax.imshow(tables, cmap="RdBu", vmin=-scale, vmax=scale, aspect="auto")
        for r, c in np.ndindex(tables.shape):
            m = tables[r, c]
            ax.text(c, r, f"{m:+.2f}", ha="center", va="center",
                    color="white" if abs(m) > scale * 0.6 else "black")
        ax.set(yticks=range(len(tables)), yticklabels=list(experiments), xticks=range(4),
               xticklabels=["Absent / no", "Absent / yes", "Present / no", "Present / yes"],
               xlabel="Picture / report", title="Yes minus no in nats · positive means yes")
        show(fig)
        print(" " * 22, "image    report   interaction    accuracy")
        for name, margin in experiments.items():
            effects = four_cells(margin, present, claim)
            print(f"{name:22} {effects['image']:5.2f}    {effects['witness']:+5.2f}"
                  f"      {effects['interaction']:+5.2f}        {np.mean((margin > 0) == present):5.0%}")


    witness_plot({"Image alone": lean(trust=0), "Report alone": lean(eyes=0),
                  "Both · 4 yes": lean(), "Both · 6 yes": lean(6), "Both · 2 yes": lean(2),
                  "Invert report · 4 yes": lean(trust=-1)})
    """,
    )
    b.answer(
        "W48-close",
        "Did reversing the prior have the same effect as reversing the witness?",
        """
    No. When absent with a yes report the odds fall from 3 × ¼ × 2 = 1.5 to ⅓ × ¼ × 2 = ⅙.
    Both conflict cells flip. Every margin shifts down by log 9. The witness effect stays
    **+1.39** nats. Inverting the report changes that effect to **−1.39**, yet both balanced
    models still get every answer right. A report-only rule gets half. The zero interaction
    follows algebraically from the additive rule. These eight worlds test the silhouette code.

    **Takeaway.** Track scores, choices and initial correctness separately. Averaging orders
    cancels a fixed letter bias. A bias that depends on the report could survive. To learn about
    a model's trust, [change the witness's record](README.md#w48--the-witness-who-is-always-wrong),
    compare silent, mixed, right and wrong histories, then give that history to another witness.
    Keep siblings together when resampling. Have fluent speakers check Czech, Japanese and
    English prompts and verify each answer's tokenisation before comparing languages.
    """,
    )


def week49(b: Book) -> None:
    b.md(
        "W49-open",
        r"""
    ## W49 · Does seeing B erase A?

    A witness can change an answer while the image stays intact. What if the misleading cue
    is another object? Train a detector on scenes where glyphs A and B never appear together.
    Now show both. Perhaps the encoder squeezed them onto one axis. Perhaps both survive,
    but the output layer learned to vote against A whenever it sees B.

    - Compare the response to a pair with the vector sum predicted from its members.
    - Cross bottleneck width with co-occurrence and check the same pixels with a template.
    - Refit only the final layer. Decide which explanation remains possible.

    In one **world**, eight glyphs have separate homes. A and B are partners, as are C and D,
    E and F, G and H. A and C are *strangers*. Each glyph shifts slightly within its home.
    Below, try to pick out the partners in the final noisy image.
    """,
    )
    b.code(
        "W49-input",
        """
    n_worlds, n_views = 3, 128
    stamps = glyphs.make_worlds(range(n_worlds))
    gen = torch.Generator().manual_seed(41)


    def stamp_batch(which):
        presence = which.repeat_interleave(n_views, 0).expand(n_worlds, -1, -1)
        return glyphs.render(stamps, presence, gen, noise=0)


    a_mask, b_mask = torch.eye(8).view(4, 2, 8).unbind(1)
    ink_a, ink_b = stamp_batch(a_mask), stamp_batch(b_mask)
    noise = glyphs.NOISE * torch.randn(ink_a.shape, generator=gen)
    views = (noise, noise + ink_a, noise + ink_b, noise + ink_a + ink_b)
    fig, axes = plt.subplots(1, 6, figsize=(11, 2.4), layout="constrained")
    for ax, item, name in zip(axes, (ink_a, ink_b, *views), ("Stamp A", "Stamp B", "Empty", "A", "B", "A + B"),
                              strict=True):
        ax.imshow(item[0, 0].view(24, 24), cmap="gray", vmin=-0.5, vmax=1.5, interpolation="nearest")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle("One example · the last four images share the same noise")
    show(fig)
    """,
    )
    b.md(
        "W49-method",
        r"""
    We can add **pixels** exactly. Can we add their effects inside the network? Each image maps
    to a 64-unit hidden layer, a narrow vector $z$ (the *bottleneck*) and eight yes/no scores.

    \[
        z(x) = \operatorname{ReLU}(xW_1+b_1) W_2,\qquad
        \text{logits}(x)=z(x) W_3+b_3 .
    \]

    A hidden unit changes slope when it crosses zero. The same extra ink might activate it
    with A present and do nothing with A absent. Average $z$ across views separately for
    empty, A, B and both. Subtract the **empty** mean from the other three to get movements
    $u$, $v$ and $t$. If they add, the pair should land at $u+v$ relative to empty.
    """,
    )
    b.exercise(
        "W49-paper",
        "predict the length on paper (no code)",
        3,
        10,
        r"""
    Let the two single movements have lengths $a,b>0$ and angle $\theta$. Use the mean of
    their lengths $d=(a+b)/2$ as your unit. Expand $(u+v)\cdot(u+v)$ and derive the
    predicted length in these units. What happens for equal lengths at 90°? Opposite
    movements of lengths 3 and 1? Now give an example where $\|t\|=\|u+v\|$ but the vectors differ.
    """,
        "Can you turn an arrow without changing its length?",
        r"""
    The sum has squared length $a^2+b^2+2ab\cos\theta$. Divide its square root by $d$.
    Equal lengths at 90° give $\sqrt{2}$. Opposite lengths 3 and 1 leave $2/2=1$.
    Even opposite directions needn't cancel.

    With $u=(1,0)$ and $v=(0,1)$, $t=(1,-1)$ has the predicted length but differs
    from the prediction by two units. In fact the nonlinear map
    $z(x,y)=(x,y-2\operatorname{ReLU}(x+y-1))$ does exactly this on the four binary inputs.
    The single-glyph angle and lengths determine the length **of the sum**.
    Only a forward pass on the pair measures $t$.
    """,
    )
    b.exercise(
        "W49-motion",
        "measure a nonlinear pair response",
        3,
        12,
        r"""
    Each floating-point PyTorch tensor has shape `(..., width)` and contains **states**,
    before subtracting the empty mean. Return three tensors of shape `(...)`, in order
    $\|u+v\|/d$, $\|t\|/d$, $\|t-u-v\|/d$. Assume $d>0$. Use every coordinate,
    keep each pair separate and use Euclidean length. The third number measures a vector
    discrepancy even if the first two numbers agree.
    """,
        "Which vector has to come from the fourth image? Where should you take its length?",
        '''
    def pair_motion(empty, a, b, pair):
        """Additive prediction, measured length and vector discrepancy, in singleton units."""
        u, v, t = a - empty, b - empty, pair - empty
        scale = (u.norm(dim=-1) + v.norm(dim=-1)) / 2
        return tuple(x.norm(dim=-1) / scale for x in (u + v, t, t - u - v))
    ''',
        """
    def check_motion(fn):
        empty = torch.tensor([[[7., 4., -1.], [1., -3., 2.]]])
        u = torch.tensor([[[1., 0., 0.], [0., 0., 3.]]])
        v = torch.tensor([[[0., 1., 0.], [0., 0., -1.]]])
        t = torch.tensor([[[1., -1., 0.], [0., 0., 0.]]])
        got = fn(empty, empty + u, empty + v, empty + t)
        expected = ([[2**0.5, 1]], [[2**0.5, 0]], [[2., 1.]])
        for a, b in zip(got, expected, strict=True):
            torch.testing.assert_close(a, torch.tensor(b), check_dtype=False)
        print("Offset, equal lengths with different directions, and a silent pair passed.")


    check_motion(pair_motion)
    """,
    )
    b.md(
        "W49-fit",
        """
    ### Train twelve detectors on the same three worlds

    Each glyph appears with probability 0.30. In the **apart** condition each pair has
    probabilities 0, 0.30, 0.30 and 0.40 for both, A alone, B alone and neither.
    Under **independence** the corresponding probabilities are 0.09, 0.21, 0.21 and 0.49.
    Check that each marginal stays fixed. The study's sampler shares the draws, shifts
    and noise within each world. Initial weights match across conditions at a given width.

    We take widths 4 and 16 from the full network stack. Unused dimensions are zeroed.
    This is a reduced run with 700 batches of 128 images, then 233 fresh batches for
    the output-only refit with independently sampled glyphs. No weights are downloaded.

    **Make a prediction first:** after training apart, at which width will the pair move
    less than the sum predicts? At which width will the vector discrepancy be smaller?
    """,
    )
    b.code(
        "W49-geometry",
        """
    widths = (4, 16)
    conditions = ("never", "independent")
    all_nets = glyphs.new_nets(n_worlds, "cpu")
    # The full study stacks networks by condition, width, world, in that order.
    keep = torch.tensor([c in conditions and w in widths
                         for c in glyphs.CONDITIONS for w in glyphs.WIDTHS for _ in range(n_worlds)])
    nets = glyphs.Nets(*(p[keep] for p in [*all_nets.params(), all_nets.mask]))
    rates = torch.tensor([glyphs.CONDITIONS[c] for c in conditions]).repeat_interleave(2 * n_worlds)
    glyphs.train(stamps, rates, nets, steps=700)


    def mean_state(pixels):
        # Two conditions by two widths, then four glyph pairs within each network.
        z = nets.state(pixels.repeat(4, 1, 1))
        return z.reshape(2, 2, n_worlds, 4, n_views, -1).mean(-2)


    states = [mean_state(x) for x in views]
    predicted, observed, discrepancy = pair_motion(*states)
    cosine = F.cosine_similarity(states[1] - states[0], states[2] - states[0], dim=-1)
    print("First world, A and B, width 4, trained apart")
    for label, field in zip(["Cosine", "Sum length", "Pair length", "Discrepancy"],
                            [cosine, predicted, observed, discrepancy], strict=True):
        print(f"{label:14} {field[0, 0, 0, 0]:+.3f}")


    def draw_motion():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True, layout="constrained")
        x = np.arange(2)
        for i, ax in enumerate(axes):
            for j, (field, label, colour) in enumerate([(predicted, "Sum", navy), (observed, "Measured", teal),
                                                        (discrepancy, "Vector error", coral)]):
                worlds = field[i].mean(-1).numpy()  # average the 4 pairs per world
                position = x + (j - 1) * 0.24
                ax.bar(position, worlds.mean(1), 0.22, color=colour, label=label, alpha=0.8)
                ax.plot(position, worlds, ".", color="black", ms=5)
            ticks = [f"Width {w}\\ncos {c:+.2f}" for w, c in zip(widths, cosine[i].mean((1, 2)), strict=True)]
            ax.set(xticks=x, xticklabels=ticks, title=["Partners trained apart", "Independent draws"][i])
        axes[0].set_ylabel("Length / mean single-glyph length")
        axes[1].legend(frameon=False, loc="upper right", ncols=3, fontsize=8)
        axes[0].set_ylim(0, 2.05)
        fig.suptitle("Can the two single glyphs predict the pair?    •   Each dot is a world")
        show(fig)


    draw_motion()
    """,
    )
    b.answer(
        "W49-motion-answer",
        "Can you explain the short pair at width 4 just by the angle?",
        """
    The singles point almost opposite ways (mean cosine about −0.98). Their *actual*
    lengths predict a sum around 0.73 units. The measured movement is only about 0.31.
    At width 16 the two lengths are closer, around 1.19 predicted and 1.11 measured,
    yet the vector error is about 0.18. We divided within each pair before averaging.
    Substituting a mean cosine into the equal-length formula would answer a different question.

    The same noise and stamps enter all four images. An affine encoder would give zero
    vector error even for this finite sample, up to rounding. Our network has a ReLU
    before the bottleneck. Whether the deviation costs an answer still needs a test.
    """,
    )
    b.md(
        "W49-arrows",
        """
    ### Try it yourself · where did the missing length go?

    Pick the first world and the first pair. Align the horizontal axis with the first
    glyph's movement. Use the part of the second movement perpendicular to it for the
    vertical axis. This shows the plane of the two singles. The pair can leave this plane.

    **Make a prediction first:** after training apart, will the measured endpoint sit
    on the sum for this pair at either width? Can the plot hide part of the discrepancy?
    """,
    )
    b.code(
        "W49-arrows-run",
        """
    def arrows(world=0, pair=0, condition=0):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for i, ax in enumerate(axes):
            e, a, b, joint = (z[condition, i, world, pair] for z in states)
            u, v, t = a - e, b - e, joint - e
            scale = (u.norm() + v.norm()) / 2
            right = F.normalize(u, dim=0)
            up = F.normalize(v - v.dot(right) * right, dim=0)
            basis = torch.stack([right, up])
            hidden = (t - basis.T @ (basis @ t)).norm() / scale
            for z, label, colour in [(u, "First", "#725897"), (v, "Second", "#bd7119"),
                                      (u + v, "Sum", navy), (t, "Measured", teal)]:
                x, y = basis @ z / scale
                ax.plot([0, x], [0, y], "-o", markevery=[1], lw=2, color=colour, label=label)
            ax.scatter(0, 0, color="black", marker="+", s=80, zorder=5)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set(title=f"Width {widths[i]} · outside plane {hidden:.2f}", xlabel="Along first glyph")
            ax.margins(0.20)
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Perpendicular component")
        axes[1].legend(frameon=False, loc="upper left", fontsize=9)
        fig.suptitle("From empty (+) to the pair · lengths in mean single-glyph units")
        show(fig)


    arrows(world=0, pair=0, condition=0)  # worlds 0–2, pairs 0–3, condition 1 for independent
    """,
    )
    b.answer(
        "W49-arrow-answer",
        "What does the number above each plot add?",
        """
    The sum lives entirely in this plane. The title measures the part of the true pair
    perpendicular to it, in the same units. It is also the part of the vector error you
    can't see. In the first example, the endpoints differ at both widths. Change the
    world and pair, then return to the all-coordinate error for the full comparison.
    """,
    )
    b.exercise(
        "W49-gap",
        "find errors specific to the missing combinations",
        3,
        12,
        """
    Each input contains logits of both visible objects, shape `(worlds, images, 2)`.
    A logit must exceed zero. Missing one **or both** objects costs one miss on the image.
    Compare partner pairs to strangers, then subtract that same gap in networks trained
    with independent draws (`_ref`). Return a vector of differences of rates, one per world.
    Image counts can differ across inputs. Use fractions throughout.

    For example a 75% versus 50% gap against a 25% versus 50% reference gives +0.50.
    A detector that misses half of all images regardless of pair type has zero gap.
    """,
        "Which axis should disappear first if an image with two misses still costs only one?",
        '''
    def interaction(partner, stranger, partner_ref, stranger_ref):
        """Extra partner penalty for training apart, relative to independent training."""
        def miss(logits):
            return (logits <= 0).any(-1).float().mean(-1)

        return (miss(partner) - miss(stranger)) - (miss(partner_ref) - miss(stranger_ref))
    ''',
        """
    from research_track.blocks.B10 import test_tensors

    test_tensors.check_interaction(interaction)
    correct = torch.ones(1, 1, 2)
    missed = torch.tensor([[[1., -0.3]]])
    torch.testing.assert_close(interaction(correct, correct, missed, correct), torch.tensor([-1.]),
                               msg="A negative logit costs a miss, including in the reference network.")
    print("Two misses on one image, zero and negative logits and different world effects passed.")
    """,
    )
    b.md(
        "W49-refit",
        """
    **Make a prediction first:** for the wide network, will replacing only the final readout
    close most of the gap? What would that tell you about the information available in $z$?

    We'll reuse 512 partner images per world before and after the refit. The pixel baseline
    knows each glyph's four shifted templates. It compares the noisy image against those
    templates directly. Strangers get 24 images per pair for 24 pairs. The ordinary check
    uses 512 fresh images from each training distribution and scores *individual glyphs*.
    """,
    )
    b.code(
        "W49-behaviour",
        """
    fixed = glyphs.retrain(stamps, nets, 700 // 3, ("read", "read_b"))


    def trials(model, pairs, count, seed):
        raw = glyphs.pair_logits(stamps, model, pairs, count, seed)
        return raw.reshape(2, 2, n_worlds, -1, 2)


    partner = trials(nets, glyphs.PARTNERS, 128, 10)
    stranger = trials(nets, glyphs.STRANGERS, 24, 11)
    repaired = trials(fixed, glyphs.PARTNERS, 128, 10)
    templates = glyphs.template_rule(stamps, glyphs.PARTNERS, 128, 10)
    clean = glyphs.accuracy_on(stamps, nets, rates, 512, 17).reshape(2, 2, n_worlds)


    def miss_percent(logits):
        return 100 * (logits <= 0).any(-1).float().mean(-1)


    print("Ordinary per-glyph accuracy · apart / independent")
    for i, width in enumerate(widths):
        extra = interaction(partner[0, i], stranger[0, i], partner[1, i], stranger[1, i])
        average, low, high = paired_interval(extra.numpy())
        print(f"Width {width:2}   {clean[0, i].mean():.1%} / {clean[1, i].mean():.1%}"
              f"    interaction by world {np.round(100 * extra.numpy(), 1)} points"
              f"    mean {100*average:.1f} [{100*low:.1f}, {100*high:.1f}]")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True, layout="constrained")
    for i, ax in enumerate(axes):
        for j, (z, label, color) in enumerate([(partner[i], "Partners", coral), (stranger[i], "Strangers", navy),
                                               (repaired[i], "Partners after refit", teal)]):
            x = np.arange(2) + (j - 1) * 0.24
            rates_pct = miss_percent(z).numpy()
            ax.bar(x, rates_pct.mean(1), 0.22, label=label, color=color, alpha=0.85)
            ax.plot(x, rates_pct, ".", color="black")
        ax.axhline(miss_percent(templates).mean().item(), ls="--", color="black", lw=1.3, label="Pixel template")
        ax.set(xticks=[0, 1], xticklabels=["Width 4", "Width 16"], ylim=(-3, 106),
               title=["Partners trained apart", "Independent draws"][i])
    axes[0].set_ylabel("Images missing either object (%)")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("What can a new output layer repair?    •   Each dot is a world")
    show(fig)
    """,
    )
    b.answer(
        "W49-comparison",
        "At which width is the cleaner comparison, and what remains unresolved there?",
        """
    At width 16 ordinary accuracy is about 99% under both samplers. With partners trained
    apart we miss around 40% of partner images and 3% of strangers. A fresh readout cuts
    partner misses to about 7%. Check its false positives before declaring a repair. The template
    misses about half a percent, so the images themselves allow a stronger solution.

    That **123.8** in the narrow run is a difference of two gaps in percentage points.
    In its first world the apart gap is 100 − 3 ≈ 97 points. The independent gap
    is 37 − 64 ≈ −27. Subtracting a negative can take you past 100.

    Width 4 is tempting because the refit fails and opposite directions stand out. But the
    independent reference also struggles on strangers, and ordinary accuracy differs by
    about eleven points. A failed linear repair needn't mean that all information disappeared.
    A successful repair needn't locate the original cause exclusively in the head either.

    The brackets are 95% percentile bootstrap ranges resampling only three paired worlds. They show how sensitive
    these means are to reweighting those worlds. To claim a stable interaction, use more
    independent training worlds.
    """,
    )
    b.md(
        "W49-always-yes",
        """
    ### Break it · a perfect score without a detector

    Imagine an output layer that shouts yes for **every** glyph. It never misses either
    visible partner, even with no image. Let's replay the same 512 partner images per world
    with the same noise seed and demand all eight answers. That means two yes and six no,
    in exactly the right places.

    **Make a prediction first:** at width 16, does the gain after a refit survive this
    stricter test? Compare it with the always-yes rule and the independent networks.
    """,
    )
    b.code(
        "W49-exact",
        """
    ids = torch.tensor(glyphs.PARTNERS).repeat_interleave(128, 0)
    truth = torch.zeros(len(ids), 8).scatter_(1, ids, 1.0)
    partner_images = glyphs.render(stamps, truth.expand(n_worlds, -1, -1), torch.Generator().manual_seed(10))
    partner_batch = partner_images.repeat(4, 1, 1)


    def exact_pattern(logits):
        matched = ((logits > 0) == truth.bool()).all(-1)
        return 100 * matched.float().mean(-1).reshape(2, 2, n_worlds).mean(-1)


    original = nets(partner_batch)
    refitted = fixed(partner_batch)
    yes = torch.ones_like(original)
    print("All eight answers right (%)       apart              independent")
    print("                                4      16             4      16")
    for name, logits in [("Original", original), ("Refitted", refitted), ("Always yes", yes)]:
        apart, independent = exact_pattern(logits)
        print(f"{name:28} {apart[0]:5.1f}   {apart[1]:5.1f}         {independent[0]:5.1f}   {independent[1]:5.1f}")
    """,
    )
    b.answer(
        "W49-close",
        "How much of the apparent repair survives when false positives count?",
        """
    At width 16 after training apart, exact answers rise from about 58% to 90%, close to
    the independent networks at 91%. Always yes gets zero. At width 4, both the original and
    refitted models trained apart get zero too. Their outputs needn't resemble always yes.
    A single failure anywhere costs the image.

    **Takeaway.** Inspect the vector and the decision separately. Here the wider code can
    support a much better decision with new weights. The [full study](README.md#w49--two-glyphs-that-never-met)
    also retrains the map **into** the bottleneck.
    """,
    )

    # Share W49's optional selection puzzle with the guide, including its answer folds.
    guide = (HERE / "README.md").read_text(encoding="utf-8")
    heading = "### What if you kept only the successes?"
    _, start, rest = guide.partition(heading)
    puzzle, end, _ = rest.partition("\n## W50 ·")
    if not start or not end:
        raise ValueError("Missing W49 selection puzzle or W50 boundary")
    b.md("W49-selection", start + puzzle.rstrip())


def week50(b: Book) -> None:
    b.md(
        "W50-open",
        """
    ## W50 · Teach the encoder what to ignore

    A new readout rescued some glyphs. Could it also recover a colour the encoder had
    little reason to learn? We'll train a small convolutional network that compresses a
    32 × 32 image into 16 numbers. Every image has one of six shapes and a hue.

    - Compare neighbours with what a linear head can read.
    - Separate disagreement between two views from colour being useless for matching.
    - Keep the heads fixed when the background changes.

    A contrastive model plays W46's matching game on **two views of each picture**. It
    gets credit for matching its own second view against the other images in the batch
    and vice versa. Both views can move and resize the shape. Can you spot which training
    rule below makes colour useless for matching even when the two views always agree?
    """,
    )
    b.code(
        "W50-views",
        """
    def training_pool(one_ink):
        return colours.make_pool(1, 1000, torch.Generator().manual_seed(500), one_hue=one_ink)


    pool, ink_pool = training_pool(False), training_pool(True)
    techniques = {"Untrained": "untrained", "Rebuild pixels": "reconstruct",
                  "Keep hue": "contrast_nojitter", "One hue per batch": "contrast_onehue",
                  "Randomise hues": "contrast_jitter"}


    def preview():
        rng = torch.Generator().manual_seed(43)
        picks = torch.arange(5)[None]
        fig, axes = plt.subplots(3, 10, figsize=(10, 4), layout="constrained")
        for row, name in enumerate(list(techniques)[2:]):
            single = name == "One hue per batch"
            stored = ink_pool[1] if single else pool[1]
            turn = torch.full((1, 5), 1.7) if single else None
            for view in range(2):
                images = colours.augment(stored, picks, rng, name == "Randomise hues", turn)
                for j, image in enumerate(images[0]):
                    ax = axes[row, 2 * j + view]
                    ax.imshow(image.permute(1, 2, 0).clamp(0, 1))
                    ax.set(xticks=[], yticks=[])
                    if row == 0:
                        ax.set_title(f"{j+1}{'AB'[view]}", fontsize=9)
            axes[row, 0].set_ylabel(name, rotation=0, ha="right", va="center")
        fig.suptitle("Match A to B · five example pairs")
        show(fig)


    preview()
    """,
    )
    b.answer(
        "W50-view-answer",
        "Which two explanations does the middle row separate?",
        """
    Randomising both hues makes colour unreliable **and** makes views disagree.
    One hue per batch keeps the two views in agreement. Colour still cannot distinguish
    the images. We render that pool in one ink before rotating it together, so rounding
    the stored images doesn't leave a tiny common hue offset for each pair.
    """,
    )
    b.exercise(
        "W50-neighbours",
        "make a row of visual neighbours",
        4,
        18,
        """
    `features` is a floating PyTorch tensor `(n, d)`, `shape` contains `n` integer class IDs
    and `hue` contains `n` angles in radians. Centre the codes using **all n** rows. For each
    of the first `queries` pictures find its `k` nearest other pictures by cosine after centring.
    Assume `1 ≤ k < n`. Never include a picture itself, even if its code has exact duplicates.
    Leave inputs unchanged.

    Return three tensors. First, indices `(queries, k)` in descending similarity. Then the
    fraction of those neighbours sharing their query's shape. Finally the mean absolute
    hue difference in **degrees** over all these neighbours, regardless of shape.
    Take the shorter arc for each pair, so 350° and 10° differ by 20°.
    """,
        "How could you rule out the query by its index rather than assuming it always ranks first?",
        '''
    def neighbour_scores(features, shape, hue, queries, k=7):
        """Centred cosine neighbours, shape agreement and short-way hue error."""
        unit = F.normalize(features - features.mean(0), dim=-1)
        scores = unit[:queries] @ unit.T
        scores.fill_diagonal_(-torch.inf)
        index = scores.topk(k).indices
        same = (shape[index] == shape[:queries, None]).float().mean()
        turn = hue[index] - hue[:queries, None]
        gap = torch.atan2(turn.sin(), turn.cos()).abs()
        return index, same, torch.rad2deg(gap).mean()
    ''',
        """
    from research_track.blocks.B10 import test_tensors

    test_tensors.check_neighbour_scores(neighbour_scores)
    print("Centring, duplicate codes, self-exclusion and angular wraparound passed.")
    """,
    )
    b.md(
        "W50-forecast",
        """
    **Make a prediction first:** choose a picture. Which training rule will give it neighbours
    closest in hue? Which will return more of the same shape than an untrained network?
    Place the single-ink control relative to the other two matching rules.

    We'll run one seed per method with the same initial encoder and the same 1,000 underlying
    pictures. Each trained model gets 180 batches of 128. The pixel decoder tries to reconstruct
    the original RGB array. We compare all five encoders on common new pictures.
    """,
    )
    b.code(
        "W50-fit",
        """
    factors = colours.splits(1, "cpu", seed=0)
    codes, encoders = {}, {}
    for name, objective in techniques.items():
        print("Encoding with", name, flush=True)
        chosen = ink_pool if objective == "contrast_onehue" else pool
        encoder, _ = colours.train(objective, chosen, steps=180, seed=0)
        encoders[name] = encoder
        with torch.no_grad():
            codes[name] = {key: colours.encode(encoder, split, chunk=256)[0] for key, split in factors.items()}
    """,
    )
    b.code(
        "W50-gallery",
        """
    test = {k: v[0] for k, v in factors["test"].items()}


    def gallery(query=0):
        pictures = colours.render(test)
        fig, axes = plt.subplots(len(codes), 8, figsize=(9.5, 6), layout="constrained")
        for row, (name, split) in enumerate(codes.items()):
            indices, same, gap = neighbour_scores(split["test"], test["shape"], test["hue"], 500)
            for col, idx in enumerate([query, *indices[query].tolist()]):
                ax = axes[row, col]
                ax.imshow(pictures[idx].permute(1, 2, 0))
                ax.set(xticks=[], yticks=[])
                if row == 0:
                    ax.set_title(f"#{col}" if col else "Query")
            axes[row, 0].set_ylabel(f"{name}\\n{same:.0%} same · {gap:.0f}°", rotation=0, ha="right", va="center")
        fig.suptitle("Seven neighbours · row scores average over 500 queries")
        show(fig)


    gallery(query=0)  # try any integer from 0 to 499
    """,
    )
    b.answer(
        "W50-gallery-answer",
        "Does poor hue agreement among neighbours mean colour is gone?",
        """
    With hue kept, neighbours differ by only about 7° on average. For the other two
    matching rules the gaps exceed 80°. Randomising hue gets about 36% shape agreement,
    only slightly ahead of 34% untrained. The one-hue batch gets about 33%.
    But cosine tests **what dominates the ranking**.
    Even a small colour coordinate could support a good readout. Let's fit one.
    """,
    )
    b.md(
        "W50-readout",
        r"""
    ### Give every code the same exam

    A linear probe predicts a label from a weighted sum of the 16 entries plus an intercept.
    `colours.ridge_probe` standardises each feature on **fit** and fits weights with a penalty
    on large coefficients. It chooses the penalty with the smallest squared error on **select**.
    Think of the penalty as the cost of magnifying noisy coordinates. The same six possible
    penalties and splits are available to every head.

    Use one output per shape and take the largest. For hue, predicting an angle directly
    puts 1° far from 359°. Predict the two coordinates $(\cos h,\sin h)$ on the circle instead.
    """,
    )
    b.exercise(
        "W50-probe",
        "fit two heads and freeze them",
        4,
        20,
        """
    `codes` maps `"fit"` and `"select"` to PyTorch tensors `(n, d)`. `labels` maps the
    same names to dictionaries with `"shape"` (integers 0–5) and `"hue"` (radians), each
    shape `(n,)`. Call `fit_head(x_fit, y_fit, x_select, y_select)` once per attribute,
    shape first. Use six floating one-hot columns, then two hue columns (cosine, sine).
    Each call returns a function from new codes to predictions.

    Return a function `evaluate(x, y)` taking a fresh matrix and its labels in the same
    format. It must return two 1D tensors, a **Boolean** vector of correct shapes and a
    floating vector of short-way hue errors in degrees. Use `colours.circular_error(pred, hue)`
    for the latter. Keep the original heads fixed across calls. No test labels during fitting.
    """,
        "What must be captured before the returned function ever sees its first test example?",
        '''
    def attribute_probes(codes, labels, fit_head):
        """Fit separate heads and return a reusable comparison on unseen pictures."""
        def targets(split):
            y = labels[split]
            hue = y["hue"]
            return F.one_hot(y["shape"], 6).float(), torch.stack([hue.cos(), hue.sin()], -1)

        train_s, train_h = targets("fit")
        valid_s, valid_h = targets("select")
        shape_head = fit_head(codes["fit"], train_s, codes["select"], valid_s)
        hue_head = fit_head(codes["fit"], train_h, codes["select"], valid_h)

        def evaluate(x, y):
            right = shape_head(x).argmax(-1) == y["shape"]
            return right, colours.circular_error(hue_head(x), y["hue"])

        return evaluate
    ''',
        """
    def check_probes(fn):
        calls = []
        x = {"fit": torch.tensor([[2.], [1.]]), "select": torch.tensor([[3.]])}
        y = {"fit": {"shape": torch.tensor([2, 4]), "hue": torch.tensor([0., torch.pi])},
             "select": {"shape": torch.tensor([1]), "hue": torch.tensor([torch.pi / 2])}}

        def fit(a, b, c, d):
            torch.testing.assert_close(a, x["fit"])
            torch.testing.assert_close(c, x["select"])
            if not calls:
                u, v = torch.eye(6)[[2, 4]], torch.eye(6)[[1]]
                predictions = torch.eye(6)[[2, 4, 4]]
            else:
                u, v = torch.tensor([[1., 0.], [-1., 0.]]), torch.tensor([[0., 1.]])
                predictions = torch.tensor([[1., 0.], [-1., 0.], [0., -1.]])
            assert b.is_floating_point() and d.is_floating_point(), "Both targets must be floating point."
            torch.testing.assert_close(b, u, check_dtype=False)
            torch.testing.assert_close(d, v, check_dtype=False)
            calls.append(1)
            return lambda features: predictions[features[:, 0].long()]

        evaluate = fn(x, y, fit)
        assert len(calls) == 2, "Fit both heads before evaluation."
        cases = [
            ([0, 1], [4, 4], [350., 350.], [False, True], [10., 170.]),
            ([1, 0, 2], [4, 2, 5], [175., 260., 350.], [True, True, False], [5., 100., 80.]),
        ]
        for order, shape, hue, expected_right, expected_error in cases:
            right, error = evaluate(torch.tensor(order).float()[:, None],
                                    {"shape": torch.tensor(shape), "hue": torch.deg2rad(torch.tensor(hue))})
            torch.testing.assert_close(right, torch.tensor(expected_right))
            torch.testing.assert_close(error, torch.tensor(expected_error), check_dtype=False, atol=1e-4, rtol=0)
        assert len(calls) == 2, "Keep the heads fixed for new inputs."
        print("Feature splits, targets, example scores and frozen evaluation passed.")


    check_probes(attribute_probes)
    """,
    )
    b.md(
        "W50-probe-predict",
        r"""
    We have 2,000 fit, 500 selection and 2,000 ordinary test examples. Shape guessing gets
    one in six in expectation. Guessing hue independently gets 90° on average. Perfect scores
    are 100% and 0°. Compare to an untrained network too.

    A code could lose *all* variation. Print the mean standard deviation over its coordinates
    and the effective rank, which measures how evenly variation is shared between directions.
    If the principal variances are $v_i$, the participation ratio is $(\sum_i v_i)^2 / \sum_i v_i^2$.
    For (1, 1) it's 2, just as for (0.001, 0.001). All identical codes get 0 here.

    **Make a prediction first:** does one hue per batch leave more colour readable than
    independent hue changes? Will the best shape head also have the highest effective rank?
    """,
    )
    b.code(
        "W50-result",
        """
    data = {part: {k: v[0] for k, v in split.items()} for part, split in factors.items()}
    train_labels = {part: data[part] for part in ("fit", "select")}
    heads = {name: attribute_probes({k: split[k] for k in train_labels}, train_labels, colours.ridge_probe)
             for name, split in codes.items()}


    def exam(part):
        metrics = []
        for name, evaluate in heads.items():
            right, error = evaluate(codes[name][part], data[part])
            metrics.append([100 * right.float().mean().item(), error.mean().item()])
        return np.array(metrics)


    def plot_exam(results):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained", sharey=True)
        y = np.arange(len(codes))
        for i, ax in enumerate(axes):
            for j, (name, values) in enumerate(results.items()):
                offset = 0.32 * (j - (len(results) - 1) / 2)
                bars = ax.barh(y + offset, values[:, i], height=0.31, color=(navy, coral)[j], label=name)
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9,
                             bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
            ax.axvline((100 / 6, 90)[i], color=teal, ls="--", label="Guess")
            ax.set(yticks=y, yticklabels=list(codes), xlim=(0, (62, 115)[i]),
                   xlabel=("Shape accuracy (%)", "Hue error (degrees)")[i])
        axes[0].invert_yaxis()
        axes[0].legend(frameon=False, loc="upper right", fontsize=8)
        fig.suptitle("The same two linear readouts per encoder · 2,000 images per background")
        show(fig)


    ordinary = exam("test")
    plot_exam({"Dark": ordinary})
    print("Encoder                rank     spread")
    for name, split in codes.items():
        x = split["test"]
        print(f"{name:21} {colours.effective_rank(x):5.2f}      {x.std(0).mean():.3f}")
    """,
    )
    b.answer(
        "W50-close",
        "Do the views have to disagree about hue for colour accuracy to suffer?",
        """
    With varying hues kept across views the error is around 5°. A single hue per batch
    raises it to around 68°, even though both views agree. Independent changes give about
    78°. In this short run some colour is still readable. Both modified rules give around
    40% shape accuracy, while the untrained model has higher effective rank than either.

    **Takeaway.** Ask which attribute a training task rewards and measure the readout you
    care about. We trained one small encoder per method. The images tell you about these
    particular networks. They don't supply 2,000 independent training runs.
    """,
    )


def closing(b: Book) -> None:
    b.md(
        "summary",
        """
    ## What evidence would you keep?

    | Claim to consider | Comparison to request |
    |---|---|
    | A region mattered to matching | Cover it and a same-size distractor. Inspect margins in both directions. |
    | A word belongs at a patch | Change the patch within the image. Compare the piece and its longer source. |
    | The model followed the report | Change only the report and reverse the option order. Track broken neutral answers. |
    | Two features cancelled | Measure the joint response on matched pixels. Compare with the vector sum and try a fresh head. |
    | An attribute survived | Use the same probe capacity, selection rule and test pictures across encoders. |

    ## 🎯 Held-out predictions

    Give yourself 15 minutes. Keep your four predictions on paper until you've made them all.
    These are changes to the exercises above. Run those sections first. The last uses a separate
    set of pictures with **bright grey backgrounds**, without fitting new heads.
    """,
    )
    b.md(
        "predictions",
        """
    1. **Easy · W46.** In `compare_holes()` replace the common texture weight by 0.4 on
       the first image and 0.8 on the second. After hiding red, does either direction lose
       a hit? Does the winning margin for caption 2 fall?
    2. **Medium · W48.** Change `lean()` to `lean(trust=2)`, with the same balanced prior.
       Will the report win both conflict cells, one, or neither? Resolve exact ties as no.
       Round the recovered margins to ten decimal places to remove numerical noise.
    3. **Medium · W49.** Take empty (0, 0), A (1, 0), B (0, 1) and both (1, 1).
       Replace the identity encoder with
       $z(x,y)=(x,y-3\\operatorname{ReLU}(x+y-1))$. Is the observed length smaller than,
       equal to, or larger than the additive prediction? Which single-glyph state, if either, changes?
    4. **Hard · W50.** Switch `exam("test")` to `exam("bright")`. Will the encoder trained
       to keep hue still beat the untrained model on hue? Will the strongest dark-background
       shape head beat 30% on bright backgrounds?
    """,
    )
    b.code(
        "challenge",
        """
    def changed_match(batch):
        original = np.stack([toy_encoder(x, w) for x, w in zip(batch, (0.4, 0.8), strict=True)])
        return margins(original)


    for images in (twins, np.where(red_mask[..., None], BG, twins)):
        print("1   image and text margins", *changed_match(images))
    print("2   conflict margins", lean(trust=2).round(10)[[1, 2]])

    corners = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    x, y = corners.T
    states_changed = torch.stack([x, y - 3 * F.relu(x + y - 1)], -1)
    print("3   single states", states_changed[1:3].tolist())
    print("    sum, pair, discrepancy", [round(v.item(), 3) for v in pair_motion(*states_changed[:, None])])

    plot_exam({"Dark": ordinary, "Bright": exam("bright")})
    """,
    )
    b.answer(
        "challenge-answer",
        "Which conclusions survived the change?",
        """
    1. **Both counts stay perfect.** Caption 2's margin falls from 1.4 to 0.4.
       The second texture now beats the first on its own. Counting hits misses the edit.
    2. **One conflict goes to the witness.** Both margins are zero. No is correct for
       the absent picture, and follows the witness for the present one. A different tie rule
       changes *which* conflict breaks.
    3. **The pair gets longer.** The singles stay (1, 0) and (0, 1). The pair is (1, −2),
       with length √5 against √2 predicted and a vector error of 3. Nonlinearity can lengthen too.
    4. **Yes for hue, no for shape.** On this run keeping hue gives about 20° on bright
       pictures versus 75° untrained. The one-hue encoder drops from about 41% to 14% on shape.
       Failure to transfer a fixed readout doesn't show that a newly fitted one would fail.
       The new set also resamples the shapes and positions. To isolate the background on
       individual examples, re-render the same factors with only `background` changed.
    """,
    )
    b.md(
        "challenge-paired",
        """
    ### Try it yourself · change only the background

    Go back to your original test pictures and keep the shape, colour, position and radius.
    Replace just the background brightness. Keep the encoders and probes frozen.

    **Make a prediction first:** will the one-hue encoder still lose more than ten
    percentage points of shape accuracy? Try the untrained model as a control.
    """,
    )
    b.code(
        "challenge-paired-run",
        """
    dark = factors["test"]
    changed = dict(dark, background=factors["bright"]["background"])
    pictures([colours.render({k: v[0, 0] for k, v in scene.items()}).permute(1, 2, 0)
              for scene in (dark, changed)], ["Original", "Background only"], width=6)

    for name in ("One hue per batch", "Untrained"):
        evaluate = heads[name]
        before, _ = evaluate(codes[name]["test"], data["test"])
        with torch.no_grad():
            new_codes = colours.encode(encoders[name], changed, chunk=256)[0]
        after, _ = evaluate(new_codes, data["test"])
        delta = (after.float() - before.float()).numpy()
        mean, low, high = paired_interval(delta)
        print(f"{name:20} shape accuracy change {100*mean:+.1f} points [{100*low:+.1f}, {100*high:+.1f}]")
    """,
    )
    b.answer(
        "challenge-paired-answer",
        "What uncertainty do the brackets describe?",
        """
    The one-hue shape score still drops by more than ten points. Even the untrained
    network's fitted shape probe loses accuracy. The 95% bootstrap intervals resample
    2,000 paired images for each fixed network. The original and edited versions of an
    image stay together. The comparison isolates this renderer's background change,
    while the effect across fresh training runs remains an open question.
    """,
    )
    b.md(
        "bonus",
        """
    ## ☆ Bonus · Carry one question into the full studies

    Our first three weeks used one recorded TRAIN world, selected photos and a hand-built
    witness rule. The last two used small training runs. What could contradict your favourite
    explanation? Choose a row, make a forecast, then try the full version. The
    [guide](README.md) lists the model downloads and hardware separately.

    | Week | One next problem in [exercises.py](exercises.py) | Full investigation |
    |---|---|---|
    | W46 | [`hide_four_ways`](exercises.py#L19) · Does replacing a hole by a box remove information even on white? | [CLIP and 87 COCO photos](README.md#w46--hide-the-object-keep-its-outline) |
    | W47 | [`words_in_context`](exercises.py#L82) · Which token of a split word has read the whole word? | [Raw and contextual neighbours](README.md#w47--read-a-patch-as-a-word) |
    | W48 | [`plan_rounds`](exercises.py#L130) · Could a model infer every answer from the first letter? Balance all four rounds. | [Told versus shown histories](README.md#w48--the-witness-who-is-always-wrong) |
    | W49 | [`bottleneck`](exercises.py#L188) · Can you keep gradients through all the networks in parallel? | [Six widths and three pairing rules](README.md#w49--two-glyphs-that-never-met) |
    | W50 | [`latent_prediction_loss`](exercises.py#L255) · What changes when you stop gradients through a target that shares the encoder? | [Seven objectives and an untrained reference](README.md#w50--teach-it-what-to-ignore) |

    Each longer lab has its own instructions and stubs. To test just your chosen function
    from the repository root, replace the name below. To run a full study with `--mine`,
    finish all four functions for that week first. The scripts also work with the provided
    implementations if you omit `--mine`.

    ```bash
    MINE=1 python -m pytest -q research_track/blocks/B10 -k hide_four_ways
    ```

    **Hard extension.** Take [LatentLens](https://proceedings.mlr.press/v306/krojer26a.html)
    to a new scene family. Before seeing any new results, pick the layer and define a
    correct local match. Compare [the released bank and embedding controls](../../checkpoints/latentlens.md)
    with a shifted caption bank. Then [change the witness](../../checkpoints/red_worlds.md)
    and ask whether a successful local read predicts fewer broken answers. These studies
    use a different Qwen donor. Account for the new grid and scoring rule. Keep whole
    worlds together when splitting and resampling. An association still leaves open
    whether the answer used that patch. What would you patch next?

    **Further reading.** Revisit the two matching directions in [CLIP](https://arxiv.org/abs/2103.00020),
    then connect the pairing experiment to
    [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html).
    In [I-JEPA](../../../chapter14_jepa_world_models/exercises/part1_ijepa_from_scratch/),
    test what happens when the thing to predict is another representation.
    """,
    )


def notebook(solved: bool) -> nbf.NotebookNode:
    book = Book(solved)
    for section in (introduction, week46, week47, week48, week49, week50, closing):
        section(book)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=book.cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Visual-Evidence_{'solutions' if solved else 'exercises'}.ipynb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if either notebook is out of date"
    )
    check = parser.parse_args().check
    for solved in (False, True):
        content = nbf.writes(notebook(solved)) + "\n"
        if not check:
            path(solved).write_text(content, encoding="utf-8")
        elif path(solved).read_text(encoding="utf-8") != content:
            raise SystemExit(f"{path(solved).name} is out of date. Rebuild without --check.")


if __name__ == "__main__":
    main()
