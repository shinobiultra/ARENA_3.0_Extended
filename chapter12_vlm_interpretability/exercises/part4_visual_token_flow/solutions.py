# %%


import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from PIL import Image
from torch import Tensor

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part4_visual_token_flow"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_visual_token_flow.tests as tests
import part4_visual_token_flow.utils as utils

MAIN = __name__ == "__main__"

# %%

def assemble_tokens(features: Float[Tensor, "batch 4 2"], query_patch: Int[Tensor, " batch"]) -> Float[Tensor, "batch 6 6"]:
    """The organism's input residuals: four image patches, a question about patch `query_patch`, an empty answer."""
    h = t.zeros(len(features), 6, 6, dtype=features.dtype)
    h[:, :4, :2] = features
    h[:, :4, 2:] = t.eye(4, dtype=features.dtype)
    h[:, 4, 2:] = t.eye(4, dtype=features.dtype)[query_patch]
    return h


if MAIN:
    tests.test_assemble_tokens(assemble_tokens)

# %%

def validate_layout(
    sequence_length: int, image_positions, answer_position: int, expected_count: int | None = None
) -> tuple[int, ...]:
    """The image positions as a tuple of ints, after checking them against the sequence and the processor's grid."""
    positions = tuple(int(i) for i in image_positions)
    if len(set(positions)) != len(positions) or any(i < 0 or i >= sequence_length for i in positions):
        raise ValueError("Image positions must be unique and inside the sequence")
    if not 0 <= answer_position < sequence_length or answer_position in positions:
        raise ValueError("The answer position must be inside the sequence and not an image position")
    if expected_count is not None and len(positions) != expected_count:
        raise ValueError(f"Found {len(positions)} image positions, but the processor's grid has {expected_count}")
    return positions


if MAIN:
    tests.test_validate_layout(validate_layout)

# %%

def candidate_margin(logits: Float[Tensor, "batch vocab"], clean_ids: Int[Tensor, " batch"], corrupt_ids: Int[Tensor, " batch"]) -> Float[Tensor, " batch"]:
    """Per row: logit of the clean answer minus logit of the corrupted answer."""
    rows = t.arange(len(logits), device=logits.device)
    return logits[rows, clean_ids] - logits[rows, corrupt_ids]


def replace_positions(corrupt: Float[Tensor, "batch seq d"], clean: Float[Tensor, "batch seq d"], positions) -> Float[Tensor, "batch seq d"]:
    """A copy of `corrupt` with `positions` (shared (n,) or per-row (batch, n)) taken from `clean`."""
    out = corrupt.clone()
    positions = t.as_tensor(positions, device=corrupt.device)
    if positions.ndim == 1:
        out[:, positions] = clean[:, positions]
    else:
        rows = t.arange(len(out), device=out.device)[:, None]
        out[rows, positions] = clean[rows, positions]
    return out


def normalised_recovery(patched: Tensor, clean: Tensor, corrupt: Tensor) -> Tensor:
    """(patched - corrupt) / (clean - corrupt), elementwise, refusing undefined or reversed contrasts."""
    denominator = clean - corrupt
    if not t.isfinite(denominator).all() or (denominator <= 0).any():
        raise ValueError("Recovery needs a finite, positive clean-minus-corrupt contrast")
    return (patched - corrupt) / denominator


if MAIN:
    tests.test_candidate_margin(candidate_margin)
    tests.test_replace_positions(replace_positions)
    tests.test_normalised_recovery(normalised_recovery)

# %%

def patch_sweep(
    clean_initial: Float[Tensor, "batch 6 6"],
    corrupt_initial: Float[Tensor, "batch 6 6"],
    position_sets: dict[str, list[int]],
    clean_ids: Int[Tensor, " batch"],
    corrupt_ids: Int[Tensor, " batch"],
) -> dict[str, list[float]]:
    """Mean normalised recovery of the answer margin, for each position set patched at each boundary 0-3."""
    clean, corrupt = utils.run_flow(clean_initial), utils.run_flow(corrupt_initial)
    clean_margin = candidate_margin(clean[3][:, 5, :2], clean_ids, corrupt_ids)
    corrupt_margin = candidate_margin(corrupt[3][:, 5, :2], clean_ids, corrupt_ids)
    curves = {}
    for name, positions in position_sets.items():
        curves[name] = []
        for boundary in range(4):
            state = replace_positions(corrupt[boundary], clean[boundary], positions)
            for layer in range(boundary, 3):
                state = utils.flow_step(state, layer)
            patched = candidate_margin(state[:, 5, :2], clean_ids, corrupt_ids)
            curves[name].append(normalised_recovery(patched, clean_margin, corrupt_margin).mean().item())
    return curves


if MAIN:
    tests.test_patch_sweep(patch_sweep)

# %%

if MAIN:
    toy_images = t.stack([utils.render_grid(0, colour) for colour in [0, 1]])  # red target, then blue target
    toy_initial = assemble_tokens(utils.grid_features(toy_images), t.tensor([0, 0]))
    validate_layout(6, range(4), 5, expected_count=4)
    toy_sets = {"queried object": [0], "matched background": [1], "question": [4], "last position": [5], "full sequence": list(range(6))}
    toy_curves = patch_sweep(toy_initial[:1], toy_initial[1:], toy_sets, t.tensor([0]), t.tensor([1]))
    utils.plot_toy_sweep(toy_images, toy_curves)

# %%

def find_decoder(model: nn.Module) -> tuple[nn.ModuleList, nn.Module, nn.Module]:
    """(decoder layers, final norm, LM head) of the VLM's language model."""
    language_model = next(m for m in model.modules() if hasattr(m, "embed_tokens") and hasattr(m, "layers"))
    return language_model.layers, language_model.norm, model.get_output_embeddings()


if MAIN:
    tests.test_find_decoder(find_decoder)

# %%

if MAIN:
    qwen = utils.VLMAdapter("qwen", find_decoder, device)
    llava = utils.VLMAdapter("llava", find_decoder, device)
    for name, adapter in [("Qwen2.5-VL-3B", qwen), ("LLaVA-OneVision-0.5B", llava)]:
        print(f"{name}: {adapter.n_layers} layers of {type(adapter.layers[0]).__name__}, {adapter.n_heads} heads, d_model {adapter.d_model}")

# %%

if MAIN:
    COLOUR_WORDS = ["Red", "Green", "Blue", "Yellow"]  # the answers, as the models write them
    
    
    def scene_question(pair: utils.ScenePair) -> str:
        return f"What colour is the shape in the {pair.target.quadrant} of the image? Answer with one word."
    
    
    pairs = utils.make_scene_pairs(64, seed=0)
    print(scene_question(pairs[0]))
    utils.show_scene_pairs(pairs[:4], qwen.family.image_size)

# %%

def mask_to_positions(mask: np.ndarray, layout: list[utils.GridSegment], min_cover: float = 0.5) -> list[int]:
    """Image-token indices (within the image span) of the grid cells that `mask` covers for at least `min_cover`."""
    positions = []
    for segment in layout:
        cover = utils.cell_coverage(mask, segment)
        for row, col in zip(*np.nonzero(cover >= min_cover)):
            positions.append(segment.offset + int(row) * segment.row_stride + int(col))
    return positions


if MAIN:
    tests.test_mask_to_positions(mask_to_positions)

# %%

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, (name, adapter) in zip(axes, [("Qwen2.5-VL-3B", qwen), ("LLaVA-OneVision-0.5B", llava)]):
        size = adapter.family.image_size
        pair = pairs[0]
        batch = adapter.prepare([utils.render_scene(pair.shapes, size)], [scene_question(pair)])
        seq = batch["input_ids"].shape[1]
        expected = sum(segment.rows * segment.row_stride for segment in batch["layout"])
        validate_layout(seq, batch["image_pos"][0], seq - 1, expected_count=expected)
        target = mask_to_positions(utils.shape_mask(pair.target, size), batch["layout"])
        print(f"{name}: sequence of {seq} tokens, {batch['n_image_tokens']} image tokens (grid predicts {expected}), "
              f"layout {[(s.rows, s.cols, s.row_stride) for s in batch['layout']]}; the target covers {len(target)} of them")
        utils.show_token_grid(utils.render_scene(pair.shapes, size), batch["layout"], target, f"{name}: target cells (first grid)", ax)
    plt.tight_layout()
    plt.show()

# %%

def scene_batches(adapter: utils.VLMAdapter, pairs: list[utils.ScenePair], batch_size: int, seed: int = 0) -> list[dict]:
    """Clean and counterfactual batches for `adapter`, with answer ids and named position sets."""
    size = adapter.family.image_size
    colour_ids = t.tensor(adapter.word_ids(COLOUR_WORDS), device=adapter.device)
    answer = lambda colour: colour_ids[COLOUR_WORDS.index(colour.capitalize())]
    rng = np.random.default_rng(seed)
    all_cells = None
    batches = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        questions = [scene_question(p) for p in chunk]
        images = [utils.render_scene(p.shapes, size) for p in chunk]
        clean = adapter.prepare(images, questions)
        corrupt = adapter.prepare([utils.render_scene(p.counterfactual, size) for p in chunk], questions)
        seq = clean["input_ids"].shape[1]
        expected = sum(s.rows * s.row_stride for s in clean["layout"])
        for image_pos in clean["image_pos"]:
            validate_layout(seq, image_pos, seq - 1, expected_count=expected)
        all_cells = mask_to_positions(np.ones((size, size), bool), clean["layout"])  # grid cells (no newline tokens)
        target, distractor, background = [], [], []
        for p in chunk:
            target.append(mask_to_positions(utils.shape_mask(p.target, size), clean["layout"]))
            distractor.append(mask_to_positions(utils.shape_mask(p.distractor, size), clean["layout"]))
            near = utils.shape_box_mask(p.target, size) | utils.shape_box_mask(p.distractor, size)
            touched = set(mask_to_positions(near, clean["layout"], min_cover=0.01))
            background.append([c for c in all_cells if c not in touched])
        n = min(map(len, target))
        pick = lambda lists, k: t.tensor([sorted(rng.choice(x, size=k, replace=False).tolist()) for x in lists], device=adapter.device)
        rows = t.arange(len(chunk), device=adapter.device)[:, None]
        image_pos = clean["image_pos"]
        text = t.arange(int(image_pos[0, -1]) + 1, seq, device=adapter.device).expand(len(chunk), -1)
        batches.append(dict(
            clean=clean,
            corrupt=corrupt,
            images=images,
            questions=questions,
            text=text,
            sets={
                "full": t.arange(seq, device=adapter.device).expand(len(chunk), -1),
                "image": image_pos,
                "object": image_pos[rows, pick(target, n)],
                "distractor": image_pos[rows, pick(distractor, min(map(len, distractor)))],
                "background": image_pos[rows, pick(background, n)],
                "question": text[:, :-1],
                "last": text[:, -1:],
            },
            colour_ids=colour_ids,
            clean_ids=t.stack([answer(p.target.colour) for p in chunk]),
            corrupt_ids=t.stack([answer(p.new_colour) for p in chunk]),
            distractor_ids=t.stack([answer(p.distractor.colour) for p in chunk]),
        ))
    return batches


def colour_accuracy(logits: Float[Tensor, "batch vocab"], batch: dict) -> Float[Tensor, " batch"]:
    """1.0 where the highest-scoring of the four colour words is the clean answer, else 0.0."""
    ids = batch["colour_ids"]
    return (ids[logits[:, ids].argmax(-1)] == batch["clean_ids"]).float()


if MAIN:
    scenes = {"qwen": scene_batches(qwen, pairs, 32), "llava": scene_batches(llava, pairs, 8)}
    for name, adapter in [("qwen", qwen), ("llava", llava)]:
        b = scenes[name][0]
        print(f"{name}: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in b["sets"].items()))
        print("   text after the image:", repr(adapter.tokenizer.decode(b["clean"]["input_ids"][0, b["text"][0, 0] :])))

# %%

if MAIN:
    baselines = {}
    for name, adapter in [("qwen", qwen), ("llava", llava)]:
        batches = scenes[name]
        clean_acc = t.cat([colour_accuracy(adapter.run(b["clean"]), b) for b in batches]).mean().item()
        text_only = t.cat([colour_accuracy(adapter.run(adapter.prepare(None, b["questions"])), b) for b in batches]).mean().item()
        shuffled = []
        for i, b in enumerate(batches):
            other = batches[(i + 1) % len(batches)]  # the next batch's images, this batch's questions
            shuffled.append(colour_accuracy(adapter.run(adapter.prepare(other["images"], b["questions"])), b))
        baselines[name] = {"with the image": clean_acc, "text only": text_only, "shuffled image": t.cat(shuffled).mean().item()}
        print(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in baselines[name].items()))

# %%

def knockout_keys(probs: Float[Tensor, "batch heads q k"], blocked: Bool[Tensor, "..."]) -> Float[Tensor, "batch heads q k"]:
    """Zero the blocked attention entries and renormalise each query's row over the keys that are left."""
    out = probs.masked_fill(blocked, 0.0)
    mass = out.sum(-1, keepdim=True)
    if ((mass <= 0) & (probs.sum(-1, keepdim=True) > 0)).any():
        raise ValueError("Knockout left a query with no attention")
    return out / mass.clamp_min(1e-30)


def block_mask(seq_len: int, src: Int[Tensor, "batch n_src"], dst: Int[Tensor, "batch n_dst"]) -> Bool[Tensor, "batch 1 seq seq"]:
    """True where a query in dst would read a key in src."""
    mask = t.zeros(len(src), 1, seq_len, seq_len, dtype=t.bool, device=src.device)
    rows = t.arange(len(src), device=src.device)[:, None, None]
    mask[rows, 0, dst[:, :, None], src[:, None, :]] = True
    return mask


if MAIN:
    tests.test_knockout_keys(knockout_keys)
    tests.test_block_mask(block_mask)

# %%

def attention_knockout(adapter: utils.VLMAdapter, batch: dict, src: Tensor, dst: Tensor, layers) -> Float[Tensor, "batch vocab"]:
    """Next-token logits with queries `dst` blocked from keys `src` in `layers`."""
    mask = block_mask(batch["input_ids"].shape[1], src, dst)
    return adapter.run(batch, attn_edits={layer: (lambda probs: knockout_keys(probs, mask)) for layer in layers})


def knockout_curve(adapter: utils.VLMAdapter, batches: list[dict], src_set: str) -> list[float]:
    """Colour accuracy with the text blocked from `src_set` in layers L..last, for each start layer L."""
    curve = []
    for start in range(adapter.n_layers):
        layers = range(start, adapter.n_layers)
        accuracy = [colour_accuracy(attention_knockout(adapter, b["clean"], b["sets"][src_set], b["text"], layers), b) for b in batches]
        curve.append(t.cat(accuracy).mean().item())
    return curve


if MAIN:
    b = scenes["qwen"][0]
    plain = qwen.run(b["clean"])
    assert t.allclose(attention_knockout(qwen, b["clean"], b["sets"]["image"], b["text"], []), plain), "no layers, no change"
    no_op = qwen.run(b["clean"], attn_edits={layer: (lambda probs: probs) for layer in range(qwen.n_layers)})
    print(f"An identity edit on every layer changes the logits by at most {(no_op - plain).abs().max().item():.3f} "
          f"(the largest logit is {plain.abs().max().item():.1f}): that's bfloat16 rounding.")
    blocked_all = colour_accuracy(attention_knockout(qwen, b["clean"], b["sets"]["image"], b["text"], range(qwen.n_layers)), b)
    print(f"Blocking the image in every layer: accuracy {blocked_all.mean().item():.3f}")

# %%

if MAIN:
    knockout = {"qwen": {s: knockout_curve(qwen, scenes["qwen"], s) for s in ["image", "object", "background"]}}
    utils.plot_knockout(
        {"knockout": knockout["qwen"]["image"], "object knockout": knockout["qwen"]["object"],
         "background knockout": knockout["qwen"]["background"], "text-only": [baselines["qwen"]["text only"]],
         "shuffled image": [baselines["qwen"]["shuffled image"]]},
        qwen.n_layers, "Qwen2.5-VL-3B: blocking the text from reading image tokens, from layer L on", prediction_layer=12,
    )
    for s in ["image", "object", "background"]:
        print(f"qwen, {s:>10} blocked from layer L: " + " ".join(f"{a:.2f}" for a in knockout["qwen"][s]))

# %%

def patching_curves(adapter: utils.VLMAdapter, batches: list[dict], set_names: list[str]) -> dict[str, list[float]]:
    """Mean normalised recovery of the clean-vs-counterfactual colour margin, per position set and layer."""
    recoveries = {name: [[] for _ in range(adapter.n_layers)] for name in set_names}
    for b in batches:
        clean_logits, cache = adapter.run(b["clean"], cache=list(range(adapter.n_layers)), return_cache=True)
        corrupt_logits = adapter.run(b["corrupt"])
        clean_margin = candidate_margin(clean_logits, b["clean_ids"], b["corrupt_ids"])
        corrupt_margin = candidate_margin(corrupt_logits, b["clean_ids"], b["corrupt_ids"])
        valid = clean_margin > corrupt_margin
        for name in set_names:
            positions = b["sets"][name]
            for layer in range(adapter.n_layers):
                edit = lambda h, layer=layer: replace_positions(h, cache[layer], positions)
                patched = candidate_margin(adapter.run(b["corrupt"], resid_edits={layer: edit}), b["clean_ids"], b["corrupt_ids"])
                recoveries[name][layer].append(normalised_recovery(patched[valid], clean_margin[valid], corrupt_margin[valid]))
        del cache
    return {name: [t.cat(r).mean().item() for r in per_layer] for name, per_layer in recoveries.items()}


if MAIN:
    check = patching_curves(qwen, scenes["qwen"][:1], ["full"])["full"]
    assert all(abs(r - 1) < 0.02 for r in check), f"full-sequence patching should recover everything at every layer: {check}"
    print(f"Full-sequence patching recovers between {min(check):.3f} and {max(check):.3f} at every layer: the hooks are in the right place.")

# %%

if MAIN:
    SETS = ["image", "object", "background", "question", "last"]
    patching = {name: patching_curves(adapter, scenes[name], SETS) for name, adapter in [("qwen", qwen), ("llava", llava)]}
    signature = {
        "Qwen2.5-VL-3B": {"knockout": knockout["qwen"]["image"], "background knockout": knockout["qwen"]["background"], **patching["qwen"]},
        "LLaVA-OV-0.5B": patching["llava"],
    }
    utils.plot_signature(signature, {"Qwen2.5-VL-3B": baselines["qwen"]["text only"], "LLaVA-OV-0.5B": baselines["llava"]["text only"]})
    for name in ["qwen", "llava"]:
        for s in SETS:
            print(f"{name:>5}, patch {s:>10}: " + " ".join(f"{r:.2f}" for r in patching[name][s]))

# %%

if MAIN:
    photos = utils.load_coco_photos(100, size=448)
    class_names = utils.coco_class_names()
    lens_words = [utils.LENS_WORDS.get(c, c) for c in class_names]
    print(f"{len(photos)} photos; main objects include: {', '.join(sorted({p.main for p in photos})[:12])}, ...")
    utils.show_photos(photos[:6])

# %%

def candidate_ids(adapter: utils.VLMAdapter, words: list[str]) -> Int[Tensor, "n_classes 3"]:
    """First-token ids of ' word', 'word' and ' Word', for each word; no id may belong to two classes."""
    forms = [lambda w: " " + w, lambda w: w, lambda w: " " + w.capitalize()]
    ids = t.tensor([[adapter.tokenizer.encode(f(w), add_special_tokens=False)[0] for f in forms] for w in words])
    owner = {}
    for c, row in enumerate(ids.tolist()):
        for i in set(row):
            assert owner.setdefault(i, c) == c, f"{words[owner[i]]!r} and {words[c]!r} share the token {adapter.tokenizer.decode([i])!r}"
    return ids


if MAIN:
    qwen_ids = candidate_ids(qwen, lens_words)
    print("dog ->", [qwen.tokenizer.decode([i]) for i in qwen_ids[lens_words.index("dog")]])

# %%

def lens_scores(states: Float[Tensor, "n d"], norm: nn.Module, lm_head: nn.Module, ids: Int[Tensor, "classes variants"]) -> Float[Tensor, "n classes"]:
    """Logit lens restricted to the candidate words: best variant per class."""
    normed = norm(states.to(lm_head.weight.dtype))
    logits = normed @ lm_head.weight[ids.flatten().to(states.device)].T
    return logits.float().view(len(states), *ids.shape).max(-1).values


if MAIN:
    tests.test_lens_scores(lens_scores)

# %%

PHRASE_TEMPLATES = ["A photo of a {}.", "There is a {} in the picture.", "I can see a {} here.",
                    "The {} is next to the wall.", "This is a picture of a {}", "Look at the {}"]


def phrase_bank(adapter: utils.VLMAdapter, words: list[str], layers: list[int]) -> dict[int, Float[Tensor, "words templates d"]]:
    """Each word's hidden state (at its last token) in each template sentence, at each layer."""
    sentences = [(w, tpl) for w in words for tpl in PHRASE_TEMPLATES]
    batch = adapter.prepare_text([tpl.format(w) for w, tpl in sentences])
    positions = []
    for i, (w, tpl) in enumerate(sentences):
        n_tokens = len(adapter.tokenizer.encode(tpl[: tpl.index("{}")] + w, add_special_tokens=False))
        n_pad = int((batch["attention_mask"][i] == 0).sum())
        positions.append(n_pad + n_tokens - 1)
    _, cache = adapter.run(batch, cache=layers, return_cache=True)
    rows = t.arange(len(sentences), device=adapter.device)
    positions = t.tensor(positions, device=adapter.device)
    return {l: cache[l][rows, positions].float().view(len(words), len(PHRASE_TEMPLATES), -1) for l in layers}


def contextual_scores(states: Float[Tensor, "n d"], bank: Float[Tensor, "classes templates d"]) -> Float[Tensor, "n classes"]:
    """Best cosine similarity of each state with each class's bank entries."""
    sims = F.normalize(states.float(), dim=-1) @ F.normalize(bank.float().flatten(0, 1), dim=-1).T
    return sims.view(len(states), *bank.shape[:2]).max(-1).values


if MAIN:
    tests.test_contextual_scores(contextual_scores)
    check_bank = phrase_bank(qwen, ["dog", "pizza"], [qwen.n_layers - 1])[qwen.n_layers - 1]
    assert check_bank.shape == (2, len(PHRASE_TEMPLATES), qwen.d_model)
    within = F.cosine_similarity(check_bank[0, 0], check_bank[0, 1], dim=0).item()
    across = F.cosine_similarity(check_bank[0, 0], check_bank[1, 0], dim=0).item()
    print(f"Last layer: 'dog' in two sentences, cosine {within:.3f}; 'dog' and 'pizza' in the same sentence, cosine {across:.3f}")

# %%

PATCHSCOPE_PROMPT = "Image: x\nThis is a"


def patchscope_scores(adapter: utils.VLMAdapter, states: Float[Tensor, "n d"], layer: int, ids: Int[Tensor, "classes variants"], batch_size: int = 256) -> Float[Tensor, "n classes"]:
    """Next-token scores of the candidate words after patching each state into the placeholder of PATCHSCOPE_PROMPT."""
    tokens = adapter.tokenizer.encode(PATCHSCOPE_PROMPT, add_special_tokens=False)
    x_position = next(i for i, token in enumerate(tokens) if adapter.tokenizer.decode([token]).strip() == "x")
    scores = []
    for i in range(0, len(states), batch_size):
        chunk = states[i : i + batch_size]
        batch = adapter.prepare_text([PATCHSCOPE_PROMPT] * len(chunk))

        def edit(h, chunk=chunk):
            h = h.clone()
            h[:, x_position] = chunk.to(h.dtype)
            return h

        logits = adapter.run(batch, resid_edits={layer: edit})
        scores.append(logits[:, ids.flatten().to(logits.device)].view(len(chunk), *ids.shape).max(-1).values)
    return t.cat(scores)

# %%

def hit_rate(scores: Float[Tensor, "n classes"], labels: list[list[int]], k: int) -> float:
    """Fraction of rows whose top-k classes include one of that row's labels."""
    top = scores.topk(k, dim=-1).indices.tolist()
    return float(np.mean([any(c in set(row_labels) for c in row) for row, row_labels in zip(top, labels)]))


if MAIN:
    tests.test_hit_rate(hit_rate)

# %%

def collect_visual_states(adapter: utils.VLMAdapter, photos: list[utils.CocoPhoto], layers: list[int], class_names: list[str],
                          batch_size: int = 16, seed: int = 0) -> dict:
    """Object, background and norm-matched random image-token states per layer, with their labels."""
    gen = t.Generator().manual_seed(seed)
    states = {layer: {"object": [], "background": []} for layer in layers}
    local, broad, background_labels, photo_index = [], [], [], []
    for i in range(0, len(photos), batch_size):
        chunk = photos[i : i + batch_size]
        batch = adapter.prepare([p.image for p in chunk], ["Describe the image."] * len(chunk))
        layout = batch["layout"][:1]  # the grid over the whole image
        _, cache = adapter.run(batch, cache=layers, return_cache=True)
        for b, p in enumerate(chunk):
            main = int(p.masks.sum((1, 2)).argmax())
            obj = mask_to_positions(p.masks[main], layout)
            touched = set(mask_to_positions(p.masks.any(0), layout, min_cover=0.01))
            bg = [c for c in mask_to_positions(np.ones(p.masks.shape[1:], bool), layout) if c not in touched]
            if not obj:
                continue
            obj = [obj[j] for j in t.randperm(len(obj), generator=gen)[:16].tolist()]
            bg = [bg[j] for j in t.randperm(len(bg), generator=gen)[:8].tolist()]
            for layer in layers:
                states[layer]["object"].append(cache[layer][b, batch["image_pos"][b, obj]])
                if bg:
                    states[layer]["background"].append(cache[layer][b, batch["image_pos"][b, bg]])
            labels = sorted({class_names.index(c) for c in p.labels})
            local += [[class_names.index(p.main)]] * len(obj)
            broad += [labels] * len(obj)
            background_labels += [labels] * len(bg)
            photo_index += [i + b] * len(obj)
        del cache
    main_of = dict(zip(photo_index, local))
    order = sorted(main_of)
    next_photo = {p: order[(j + 1) % len(order)] for j, p in enumerate(order)}
    out = {"local": local, "broad": broad, "background labels": background_labels,
           "shuffled": [main_of[next_photo[p]] for p in photo_index], "states": {}}
    for layer in layers:
        obj_states = t.cat(states[layer]["object"])
        random_dirs = F.normalize(t.randn(obj_states.shape, generator=gen), dim=-1).to(obj_states.device)
        out["states"][layer] = {
            "object": obj_states,
            "background": t.cat(states[layer]["background"]),
            "random": random_dirs.to(obj_states.dtype) * obj_states.float().norm(dim=-1, keepdim=True).to(obj_states.dtype),
        }
    return out


def reader_table(adapter: utils.VLMAdapter, collected: dict, bank: dict, ids: Tensor, k: int = 5) -> dict[int, dict[str, float]]:
    """For each layer and reader: local hits, and the controls (random, shuffled, background broad), at top-k."""
    table = {}
    for layer, groups in collected["states"].items():
        readers = {
            "logit lens": lambda s: lens_scores(s, adapter.norm, adapter.lm_head, ids),
            "contextual": lambda s: contextual_scores(s, bank[layer]),
            "patchscope": lambda s: patchscope_scores(adapter, s, layer, ids),
        }
        row = {}
        for name, read in readers.items():
            obj, rand, bg = read(groups["object"]), read(groups["random"]), read(groups["background"])
            row[f"{name}: local"] = hit_rate(obj, collected["local"], k)
            row[f"{name}: broad"] = hit_rate(obj, collected["broad"], k)
            row[f"{name}: shuffled labels"] = hit_rate(obj, [[c] for c in collected["shuffled"]], k)
            row[f"{name}: random states"] = hit_rate(rand, collected["local"], k)
            row[f"{name}: background, broad"] = hit_rate(bg, collected["background labels"], k)
        table[layer] = row
    return table

# %%

if MAIN:
    READ_LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 35]
    collected = collect_visual_states(qwen, photos, READ_LAYERS, class_names)
    bank = phrase_bank(qwen, lens_words, READ_LAYERS)
    readers = reader_table(qwen, collected, bank, qwen_ids, k=5)
    print(f"{len(collected['local'])} object tokens and {len(collected['background labels'])} background tokens from {len(photos)} photos")
    utils.plot_readers(readers, k=5)

# %%

if MAIN:
    LENS_LAYER = 24  # LENS_LAYER
    causal = utils.description_vs_use(qwen, photos, class_names, qwen_ids, LENS_LAYER, mask_to_positions, lens_scores, knockout_keys)
    for name, (log_prob, drop) in causal.items():
        print(f"{name:>24}: mean log-prob of the right class {log_prob:.3f} (drop {drop:+.3f})")

# %%

def visual_head_scores(adapter: utils.VLMAdapter, batches: list[dict]) -> Float[Tensor, "layers heads"]:
    """Mean attention from the question positions to the target's image tokens, per head."""
    scores = t.zeros(adapter.n_layers, adapter.n_heads, device=adapter.device)
    for b in batches:
        queries, target = b["text"][0], b["sets"]["object"]

        def record(layer):
            def edit(probs):
                rows = probs[:, :, queries]  # (batch, heads, n_queries, keys)
                index = target[:, None, None, :].expand(-1, rows.shape[1], rows.shape[2], -1)
                scores[layer] += rows.gather(-1, index).sum(-1).mean(-1).sum(0)
                return probs

            return edit

        adapter.run(b["clean"], attn_edits={layer: record(layer) for layer in range(adapter.n_layers)})
    return scores / sum(len(b["questions"]) for b in batches)


def layer_matched_random(heads: list[tuple[int, int]], n_heads: int, generator: t.Generator) -> list[tuple[int, int]]:
    """One random head per input head, in the same layer, avoiding `heads` and repeats."""
    taken = set(heads)
    sample = []
    for layer, _ in heads:
        options = [h for h in range(n_heads) if (layer, h) not in taken]
        head = options[int(t.randint(len(options), (1,), generator=generator))]
        taken.add((layer, head))
        sample.append((layer, head))
    return sample


if MAIN:
    tests.test_layer_matched_random(layer_matched_random)

# %%

if MAIN:
    head_scores = visual_head_scores(qwen, scenes["qwen"])
    top_heads = [divmod(int(i), qwen.n_heads) for i in head_scores.flatten().topk(10).indices]
    print("Top 10 visual heads (layer, head):", top_heads)
    random_sets = [layer_matched_random(top_heads, qwen.n_heads, t.Generator().manual_seed(s)) for s in range(30)]
    steer_top = utils.steering_pull(qwen, scenes["qwen"], top_heads, delta=3.0)
    steer_random = [utils.steering_pull(qwen, scenes["qwen"], heads, delta=3.0) for heads in random_sets]
    rank_p = (np.array(steer_random) >= steer_top).mean()
    print(f"Steering pull towards the distractor's colour: top 10 heads {steer_top:.3f}; random sets mean "
          f"{np.mean(steer_random):.3f} (range {min(steer_random):.3f} to {max(steer_random):.3f}); "
          f"{rank_p:.2f} of random sets pull at least as far")
    utils.plot_heads(head_scores, top_heads, steer_top, steer_random)

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C"
    "Q4": "",
    "Q5a": "",  # "yes" or "no"
    "Q5b": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("a", points=2),  # KEY1
        "Q2": Interval("a", points=3),  # KEY2
        "Q3": Ranking("A < B < C"),  # KEY3
        "Q4": Interval("a", points=4),  # KEY4
        "Q5a": Word("yes", points=2, choices=("yes", "no")),  # KEY5A
        "Q5b": Interval("a", points=2),  # KEY5B
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    pass  # KEYRUN_CODE

# %%

if MAIN:
    my_image = photos[0].image
    my_question = "⟦TRY_QUESTION⟧"
    my_candidates = ["Dog", "Cat"]  # TRY_CANDIDATES
    my_layer = 24
    
    batch = qwen.prepare([my_image], [my_question])
    answer_ids = t.tensor(qwen.word_ids(my_candidates), device=device)
    text_positions = t.arange(int(batch["image_pos"][0, -1]) + 1, batch["input_ids"].shape[1], device=device)[None]
    for start in [0, 6, 12, 18, 24, 30, qwen.n_layers]:
        logits = attention_knockout(qwen, batch, batch["image_pos"], text_positions, range(start, qwen.n_layers))
        probs = logits[0, answer_ids].softmax(-1)
        label = "nothing blocked" if start == qwen.n_layers else f"image blocked from layer {start:>2}"
        print(f"{label:>28}: " + ", ".join(f"{w} {p:.2f}" for w, p in zip(my_candidates, probs.tolist())))
    _, cache = qwen.run(batch, cache=[my_layer], return_cache=True)
    top_class = lens_scores(cache[my_layer][0, batch["image_pos"][0]], qwen.norm, qwen.lm_head, qwen_ids).argmax(-1)
    utils.show_lens_map(my_image, batch["layout"][0], top_class.cpu(), lens_words, f"Logit lens at layer {my_layer}: top candidate word per image token")

# %%

def back_patch(adapter: utils.VLMAdapter, batch: dict, late: int, early: int) -> Float[Tensor, "batch vocab"]:
    """Logits after writing the image tokens' layer-`late` states into their layer-`early` residual stream."""
    _, cache = adapter.run(batch, cache=[late], return_cache=True)
    positions = batch["image_pos"]
    return adapter.run(batch, resid_edits={early: lambda h: replace_positions(h, cache[late], positions)})

# %%

if MAIN:
    pass  # BACKPATCH_CODE

# %%

if MAIN:
    RUN_ZOO = False
    
    if RUN_ZOO:
        qwen.free()
        llava.free()
        zoo = {}
        for family in ["paligemma", "molmo"]:
            zoo_adapter = utils.VLMAdapter(family, find_decoder, device)
            zoo[family] = utils.zoo_knockout(zoo_adapter, pairs[:32], scene_question, COLOUR_WORDS, attention_knockout)
            print(f"{family}: {zoo_adapter.n_layers} layers; accuracy with the image blocked from layer L: "
                  + " ".join(f"{a:.2f}" for a in zoo[family]))
            zoo_adapter.free()
            del zoo_adapter

# %%
