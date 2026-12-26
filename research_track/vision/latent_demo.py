"""Compare a visual patch's textual neighbors with a matched displaced patch."""

import random
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from .predict_scenes import image_inputs, load_donor, pinned_revision
from .scenes import COLORS, H, W, generate

QUESTION = "Describe this image."


def patch_shape(thw, merge, mask_count):
    t, h, w = thw
    if t != 1 or merge <= 0 or h <= 0 or w <= 0 or h % merge or w % merge:
        raise ValueError(f"Expected one divisible spatial grid, got {thw}, merge={merge}")
    rows, cols = h // merge, w // merge
    if rows * cols != mask_count or mask_count < 2:
        raise ValueError(f"Post-merge grid {rows}x{cols} disagrees with {mask_count} tokens.")
    return rows, cols


def displaced_positions(count, seed):
    """Permute patches in a cycle so each has a different matched comparison."""
    if count < 2:
        raise ValueError("A displaced comparison needs at least two patches.")
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    return dict(zip(indices, indices[1:] + indices[:1], strict=True))


def center_index(center, shape):
    """Map a center (x, y) into a flattened post-merge row and column grid."""
    x, y = center
    rows, cols = shape
    return (y * rows // H) * cols + x * cols // W


def clean_displacement(paths, shape, center, seed):
    """Choose one displaced tile with no red pixels across all matched images."""
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as source:
            if source.size != (W, H):
                raise ValueError(f"Expected a {W} by {H} source image.")
            images.append(source.convert("RGB"))
    if not images:
        raise ValueError("Provide at least one source image.")

    rows, cols = shape
    target = center_index(center, shape)
    cycle = displaced_positions(rows * cols, seed)
    candidate = cycle[target]
    while candidate != target:
        row, col = divmod(candidate, cols)
        # Round outwards so a pixel at a fractional tile boundary is checked.
        box = (
            col * W // cols,
            row * H // rows,
            ((col + 1) * W + cols - 1) // cols,
            ((row + 1) * H + rows - 1) // rows,
        )
        color = COLORS[0]
        if all(color not in image.crop(box).getdata() for image in images):
            return candidate
        candidate = cycle[candidate]
    raise ValueError("No displaced patch is free of red in every image.")


def read_image(model, processor, path, layer):
    import torch
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    inputs = image_inputs(processor, image, QUESTION).to(model.device)
    if len(inputs["image_grid_thw"]) != 1:
        raise ValueError("Expected exactly one image.")
    mask = inputs["input_ids"][0].eq(model.config.image_token_id)
    shape = patch_shape(
        inputs["image_grid_thw"][0].tolist(),
        model.config.vision_config.spatial_merge_size,
        int(mask.sum().item()),
    )
    with torch.inference_mode():
        states = model.model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
        if not 1 <= layer < len(states) or states[layer].shape[:2] != inputs["input_ids"].shape:
            raise ValueError("Unexpected hidden-state layout or layer.")
        # Exclude role tags, visual start/end, text and generated answer positions.
        query = states[layer][0, mask].float()
    if not torch.isfinite(query).all().item():
        raise ValueError("Nonfinite image states.")
    return query, shape


def build_bank(model, tokenizer, captions):
    """Index the context, token and layer behind every normalized text vector."""
    import torch
    from torch.nn import functional as F

    inputs = tokenizer(captions, padding=True, return_tensors="pt").to(model.device)
    keep = inputs["attention_mask"].bool()
    token_ids = inputs["input_ids"][keep].tolist()
    contexts = torch.where(keep)[0].tolist()
    pieces = tokenizer.convert_ids_to_tokens(token_ids)
    with torch.inference_mode():
        states = model.model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
        bank = torch.cat([state[keep].float() for state in states[1:]], dim=0)
        bank = F.normalize(bank, dim=-1)
    metadata = [
        (layer, piece, captions[context])
        for layer in range(1, len(states))
        for piece, context in zip(pieces, contexts, strict=True)
    ]
    return bank, metadata


def show_neighbors(query, shape, center, bank, metadata, displaced):
    from torch.nn import functional as F

    target = center_index(center, shape)
    similarity = F.normalize(query[[target, displaced]], dim=-1) @ bank.T
    nearest = similarity.topk(5, dim=-1).indices.tolist()
    for title, index, matches in zip(
        ("red center", "displaced patch"), (target, displaced), nearest, strict=True
    ):
        print(f"  {title} {divmod(index, shape[1])}")
        for match in matches:
            layer, piece, caption = metadata[match]
            print(f"    layer {layer:2d}  {piece!r} in {caption!r}")


def self_test():
    assert patch_shape([1, 4, 6], 2, 6) == (2, 3)
    try:
        patch_shape([1, 4, 6], 2, 7)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched image mask accepted.")
    displaced = displaced_positions(6, 17)
    assert sorted(displaced.values()) == list(range(6))
    assert all(target != foil for target, foil in displaced.items())
    assert displaced == displaced_positions(6, 17)
    assert center_index((447, 335), (12, 16)) == 191
    assert center_index((0, 0), (12, 16)) == 0
    print("Grid and displaced-patch checks passed.")


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--run-model", action="store_true")
    parser.add_argument("--revision", help="Full hash of an existing local model snapshot")
    parser.add_argument("--layer", type=int, default=16, choices=range(1, 29))
    parser.add_argument("--seed", type=int, default=17, help="Seed for the displaced-patch control")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    try:
        revision = pinned_revision(args.revision)
    except ValueError as error:
        parser.error(str(error))
    model, processor = load_donor(revision)

    with TemporaryDirectory() as work:
        root = Path(work) / "scenes"
        labels = generate(root, n=15, seed=29)
        captions = (root / "captions.txt").read_text(encoding="utf-8").splitlines()
        bank, metadata = build_bank(model, processor.tokenizer, captions)
        examples = [
            next(
                row
                for row in labels
                if row["world"] == 0 and row["red"] == red and row["blue"] == 0
            )
            for red in (0, 1)
        ]
        paths = [root / row["image"] for row in examples]
        queries = [read_image(model, processor, path, args.layer) for path in paths]
        shape = queries[0][1]
        if any(grid != shape for _, grid in queries):
            raise ValueError("Matched scenes must share the same patch grid.")
        center = examples[0]["centers_xy"][0]
        displaced = clean_displacement(paths, shape, center, args.seed)
        for example, (query, _) in zip(examples, queries, strict=True):
            print(f"Red {example['shapes'][0]}, query layer {args.layer}, grid {shape}")
            show_neighbors(query, shape, center, bank, metadata, displaced)


if __name__ == "__main__":
    main()
