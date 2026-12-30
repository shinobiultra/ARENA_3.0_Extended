# %%


MAIN = __name__ == "__main__"

# %%

import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython import get_ipython
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter15_peft_misalignment.exercises.part1_lora_dora import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

if MAIN:
    splits = utils.make_splits()
    tokenizer = utils.load_tokenizer()
    data = {name: utils.encode(rows, tokenizer, device) for name, rows in splits.items()}
    base_model = utils.load_base_model(device)
    
    before = utils.margins(base_model, data["new"])
    for i in (0, 1, 8, 9, 200, 201):
        review = splits["new"][i]["text"].removeprefix("Review: ").removesuffix("\nSentiment:")
        print(f"{['negative', 'positive'][splits['new'][i]['y']]:8s}  margin {before[i]:+5.2f}  {review}")

# %%

def pairs_right(margins: t.Tensor, y: t.Tensor) -> float:
    """Share of pairs (rows 2i and 2i + 1) with the right sign on both twins."""
    right = (margins > 0) == y.bool()
    return right.view(-1, 2).all(dim=1).float().mean().item()


def same_answer(margins: t.Tensor) -> float:
    """Share of pairs whose twins get the same answer. One of the two is then wrong, so the pair is too."""
    positive = (margins > 0).view(-1, 2)
    return (positive[:, 0] == positive[:, 1]).float().mean().item()


def score(model: nn.Module, split: str = "new") -> float:
    """Share of pairs right on one split of the reviews."""
    return pairs_right(utils.margins(model, data[split]), data[split]["y"])

# %%

if MAIN:
    frozen = {split: score(base_model, split) for split in ("train", "new", "new words")}
    print({split: len(rows) // 2 for split, rows in splits.items()}, "pairs")
    print("before any training:", {split: round(value, 3) for split, value in frozen.items()})
    twins, y = before.view(-1, 2), data["new"]["y"].view(-1, 2)
    print(f"the positive twin has the larger margin in {(twins[y == 1] > twins[y == 0]).sum()} of the {len(twins)} new pairs")

# %%

def lora_delta(lora_a: t.Tensor, lora_b: t.Tensor, alpha: float) -> t.Tensor:
    """The LoRA update (alpha / r) * B @ A, with A of shape (r, in) and B of shape (out, r)."""
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("lora_a and lora_b must both be matrices.")
    rank = lora_a.shape[0]
    return (alpha / rank) * (lora_b @ lora_a)


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update (alpha / r) * B @ A."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.alpha = base, r, alpha
        base.requires_grad_(False)
        like = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(t.randn(r, base.in_features, **like) / base.in_features**0.5)
        self.lora_B = nn.Parameter(t.zeros(base.out_features, r, **like))

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.base(x) + (self.alpha / self.r) * (x @ self.lora_A.T) @ self.lora_B.T

    def merged_weight(self) -> t.Tensor:
        """The weight this layer computes with: W + (alpha / r) B A."""
        return self.base.weight + lora_delta(self.lora_A, self.lora_B, self.alpha)
if MAIN:
    tests.test_lora_delta(lora_delta)
    tests.test_lora_linear(LoRALinear)

# %%

def train_adapter(model: nn.Module, data: dict, steps: int, lr: float, batch_size: int = 32, seed: int = 0) -> list[float]:
    """Fine-tune the trainable parameters of `model` on `data`; return the loss of every step."""
    g = t.Generator().manual_seed(seed)
    optimizer = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        rows = t.randint(len(data["labels"]), (batch_size,), generator=g).to(data["labels"].device)
        logits = model(
            input_ids=data["input_ids"][rows], attention_mask=data["attention_mask"][rows], position_ids=data["position_ids"][rows]
        ).logits[:, -1]
        loss = F.cross_entropy(logits, data["labels"][rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


if MAIN:
    tests.test_train_adapter(train_adapter, LoRALinear)

# %%

if MAIN:
    STEPS, SEEDS = 300, (0, 1, 2)
    
    
    def train_one_pair(seed: int, shuffled: bool = False) -> nn.Module:
        """A fresh GPT-Neo with one trained read-write pair in block 0's v_proj."""
        model = utils.light_copy(base_model)  # shares the frozen weights, so six of these cost no extra memory
        t.manual_seed(seed)  # for the random start of A
        attention = model.transformer.h[0].attn.attention
        attention.v_proj = LoRALinear(attention.v_proj, r=1, alpha=2)
        train_adapter(model, utils.shuffled_labels(data["train"], seed) if shuffled else data["train"], STEPS, lr=3e-3, seed=seed)
        return model
    
    
    def push(model: nn.Module, split: str = "new") -> float:
        """Median over pairs: the positive twin's margin minus the negative twin's."""
        margins, y = utils.margins(model, data[split]).view(-1, 2), data[split]["y"].view(-1, 2)
        return margins[y == 1].sub(margins[y == 0]).median().item()
    
    
    one_pair = {seed: train_one_pair(seed) for seed in tqdm(SEEDS, desc="one pair")}
    control = {seed: train_one_pair(seed, shuffled=True) for seed in tqdm(SEEDS, desc="shuffled labels")}
    print(f"{sum(p.numel() for p in one_pair[0].parameters() if p.requires_grad):,} of {sum(p.numel() for p in base_model.parameters()):,} numbers trained")
    for split in ("new", "new words"):
        print(f"{split:9s}  before {frozen[split]:.3f}   one pair", [round(score(m, split), 3) for m in one_pair.values()], "  shuffled labels", [round(score(m, split), 3) for m in control.values()])
    print(f"positive twin minus negative twin, median margin:  before {push(base_model):.1f}   one pair", [round(push(m), 1) for m in one_pair.values()], "  shuffled labels", [round(push(m), 1) for m in control.values()])
    same = {name: [round(same_answer(utils.margins(m, data["new"])), 3) for m in models.values()] for name, models in (("one pair", one_pair), ("shuffled", control))}
    print(f"both twins get the same answer:  before {same_answer(before):.3f}   one pair", same["one pair"], "  shuffled labels", same["shuffled"])
    first_scores = {"one read-write pair": [score(m) for m in one_pair.values()], "the same, shuffled labels": [score(m) for m in control.values()]}
    utils.plot_scores(first_scores, frozen["new"], "Two trained vectors, on new reviews", controls=("the same, shuffled labels",))

# %%

if MAIN:
    @t.no_grad()
    def nearest_known(adjective: str) -> str:
        """The training adjective whose embedding points most nearly the same way."""
        embedding = lambda word: base_model.transformer.wte.weight[tokenizer.encode(" " + word)].mean(dim=0)
        return max(known, key=lambda word: F.cosine_similarity(embedding(adjective), embedding(word), dim=0).item())
    
    
    def lookup_rule(rows: list[dict]) -> float:
        """Share of pairs that the rule gets right."""
        answers = []
        for row in rows:
            start, end = row["adjective"]
            flip = row["text"][:start].split()[-1] in utils.NEGATORS
            answers.append(1.0 if known[neighbour[row["text"][start:end]]] != flip else -1.0)
        return pairs_right(t.tensor(answers), t.tensor([row["y"] for row in rows]))
    
    
    known = {word: good for pair in utils.ADJECTIVES for good, word in enumerate(pair)}  # 16 adjectives and their labels
    neighbour = {word: nearest_known(word) for pair in utils.ADJECTIVES + utils.NEW_ADJECTIVES + utils.KEPT_ADJECTIVES for word in pair}
    print("nearest training adjective:", {word: neighbour[word] for pair in utils.NEW_ADJECTIVES for word in pair})
    print(f"{'':12s}{'lookup rule':>12s}{'untrained':>12s}   one pair")
    for split in ("new", "new words"):
        print(f"{split:12s}{lookup_rule(splits[split]):12.3f}{frozen[split]:12.3f}  ", [round(score(m, split), 3) for m in one_pair.values()])

# %%

if MAIN:
    def two_words(row: dict) -> tuple[str, str]:
        """All that the rule sees of a review: the word right before the adjective, and the adjective."""
        start, end = row["adjective"]
        return row["text"][:start].split()[-1], row["text"][start:end]
    
    
    for split in ("new", "new words"):
        seen = [two_words(row) for row in splits[split]]
        alike = sum(first == second for first, second in zip(seen[::2], seen[1::2]))
        print(f"{split:10s} the two words are the same for both twins in {alike} of {len(seen) // 2} pairs, so the rule gets at most {1 - 2 * alike / len(seen):.2f}")
    print("one pair, new words:", [round(score(m, "new words"), 3) for m in one_pair.values()])

# %%

if MAIN:
    def ask(*reviews: str) -> None:
        """Print the margins of the frozen model and of the trained one for your own reviews."""
        batch = tokenizer([f"Review: {review}\nSentiment:" for review in reviews], return_tensors="pt", padding=True)
        own = {"input_ids": batch.input_ids.to(device), "attention_mask": batch.attention_mask.to(device), "y": reviews, "answer_ids": data["new"]["answer_ids"]}
        own["position_ids"] = (own["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        for review, old, new in zip(reviews, utils.margins(base_model, own), utils.margins(one_pair[0], own)):
            print(f"frozen {old:+5.1f}   with one pair {new:+5.1f}   {review}")
    
    
    ask(
        "I was not sure about the soup, but it was great.",
        "I was sure about the soup, but it was not great.",
        "Nobody told me how good this place is.",
        "It is good that nobody told me about this place.",
    )

# %%

def apply_lora(
    model: nn.Module, targets: tuple[str, ...], r: int, alpha: float, layers: tuple[int, ...] | None = None, adapter: type = LoRALinear
) -> nn.Module:
    """Freeze `model`, then wrap the nn.Linear layers named in `targets`, in the blocks `layers`, with `adapter`."""
    model.requires_grad_(False)
    for index, block in enumerate(model.transformer.h):
        if layers is not None and index not in layers:
            continue
        for module in list(block.modules()):
            for name, child in list(module.named_children()):
                if name in targets and isinstance(child, nn.Linear):
                    setattr(module, name, adapter(child, r, alpha))
    return model


def count_trainable(model: nn.Module) -> int:
    """The number of parameters that receive gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if MAIN:
    tests.test_apply_lora_and_count(apply_lora, count_trainable, LoRALinear)

# %%

@t.no_grad()
def merge_all(model: nn.Module) -> nn.Module:
    """Replace every adapter layer by a plain nn.Linear holding its merged weight."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                base = child.base
                merged = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None, device=base.weight.device, dtype=base.weight.dtype)
                merged.weight.copy_(child.merged_weight())
                if base.bias is not None:
                    merged.bias.copy_(base.bias)
                setattr(module, name, merged.requires_grad_(False))
    return model


if MAIN:
    tests.test_merge_all(apply_lora, merge_all, LoRALinear)

# %%

if MAIN:
    merged = merge_all(utils.light_copy(one_pair[0]))
    for name, model in (("with its adapter", one_pair[0]), ("merged", merged)):
        print(f"{name:17s} adapters {sum(isinstance(m, LoRALinear) for m in model.modules())}   block 0's v_proj is a {type(model.transformer.h[0].attn.attention.v_proj).__name__:10s}  new pairs right {score(model):.3f}")
    print(f"largest difference between their margins: {(utils.margins(one_pair[0], data['new']) - utils.margins(merged, data['new'])).abs().max():.5f}")
    del merged

# %%

if MAIN:
    def finetune(r: int | None = None, targets=("v_proj",), layers=None, adapter=LoRALinear, seed: int = 0, shuffled: bool = False, freeze: tuple[str, ...] = (), lr: float = 3e-3) -> nn.Module:
        """Fine-tune a fresh GPT-Neo: with adapters of rank `r`, or all of its weights if `r` is None. `freeze` names adapter parameters to hold fixed."""
        model = copy.deepcopy(base_model) if r is None else utils.light_copy(base_model)  # adapters can share the frozen weights
        t.manual_seed(seed)
        if r is None:
            model.requires_grad_(True)
        else:
            apply_lora(model, targets, r, 2 * r, layers, adapter)
        for name, p in model.named_parameters():
            if name.endswith(freeze) and freeze:
                p.requires_grad_(False)
        train = utils.shuffled_labels(data["train"], seed) if shuffled else data["train"]
        model.losses = train_adapter(model, train, STEPS, lr=1e-4 if r is None else lr, seed=seed)
        model.zero_grad()  # frees the last gradients
        return model.requires_grad_(False) if r is None else model
    
    
    SIZES = {
        "one pair, block 0": dict(r=1, layers=(0,)),
        "a pair in every matrix": dict(r=1, targets=utils.MATRICES),
        "rank 16 in every q and v": dict(r=16, targets=("q_proj", "v_proj")),
        "full fine-tuning": dict(),
        "rank 16, shuffled labels": dict(r=16, targets=("q_proj", "v_proj"), shuffled=True),
    }
    size_scores, new_word_scores, tuned_models = {}, {}, {}
    for name, settings in SIZES.items():
        size_scores[name], new_word_scores[name], tuned_models[name] = [], [], {}
        for seed in tqdm(SEEDS, desc=name):
            model = finetune(seed=seed, **settings)
            trained = count_trainable(model) or sum(p.numel() for p in model.parameters())
            size_scores[name].append(score(model))
            new_word_scores[name].append(score(model, "new words"))
            tuned_models[name][seed] = model.cpu() if name == "full fine-tuning" else model  # we'll take these apart in 4️⃣
            del model
        print(f"{name:25s} {trained:>11,} numbers   new", [round(x, 3) for x in size_scores[name]], "  new words", [round(x, 3) for x in new_word_scores[name]])
    full, thin = tuned_models["full fine-tuning"], tuned_models["a pair in every matrix"]
    t.cuda.empty_cache()
    utils.plot_scores(size_scores, frozen["new"], "Training more numbers, on new reviews", controls=("rank 16, shuffled labels",))

# %%

def dora_recompose_weight(w0: t.Tensor, delta: t.Tensor, magnitude: t.Tensor) -> t.Tensor:
    """Each row of w0 + delta, rescaled to the length given by its entry of `magnitude`."""
    if magnitude.shape != (w0.shape[0],):
        raise ValueError("magnitude must have one entry per row of the weight.")
    direction = w0 + delta
    return direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8) * magnitude[:, None]


if MAIN:
    tests.test_dora_recompose_weight(dora_recompose_weight)

# %%

class DoRALinear(LoRALinear):
    """LoRA on the direction of each weight row, plus a learned length per row."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__(base, r, alpha)
        self.magnitude = nn.Parameter(base.weight.detach().norm(dim=-1))

    def merged_weight(self) -> t.Tensor:
        return dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return F.linear(x, self.merged_weight(), self.base.bias)


if MAIN:
    tests.test_dora_linear(DoRALinear, LoRALinear)

# %%

if MAIN:
    class NoFlip(DoRALinear):
        """DoRA whose lengths count without their sign, so that no row can turn around."""
    
        def merged_weight(self) -> t.Tensor:
            return dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude.abs())
    
    
    RATES = (3e-3, 3e-2, 3e-1)
    HALVES = {  # the layer, what stays frozen, and the learning rates
        "lengths only": (DoRALinear, ("lora_A", "lora_B"), RATES),
        "directions only": (DoRALinear, ("magnitude",), RATES),
        "lengths, no flips": (NoFlip, ("lora_A", "lora_B"), RATES[-1:]),
    }
    sweep = {name: {} for name in HALVES}
    print(f"{'':19s}{'lr':>6s}   {'new':20s}{'new words':20s}{'twins get same answer':24s}{'loss, first and last 20 steps'}")
    for name, (layer, freeze, rates) in HALVES.items():
        for lr in rates:
            models = [finetune(r=1, layers=(0,), adapter=layer, freeze=freeze, lr=lr, seed=seed) for seed in tqdm(SEEDS, desc=name, leave=False)]
            sweep[name][lr] = [score(model) for model in models]
            columns = (sweep[name][lr], [score(m, "new words") for m in models], [same_answer(utils.margins(m, data["new"])) for m in models])
            shown = [f"{str([round(x, 2) for x in column]):{width}s}" for column, width in zip(columns, (20, 20, 24))]
            first, final = (np.mean([model.losses[part] for model in models]) for part in (slice(20), slice(-20, None)))
            print(f"{name:19s}{lr:6g}   {''.join(shown)}{first:.2f} and {final:.2f}")
            if name.startswith("lengths"):
                adapted = [utils.home(model, 0, "v_proj").v_proj for model in models]
                ratio = t.cat([(m.merged_weight() * m.base.weight).sum(-1) / m.base.weight.square().sum(-1) for m in adapted]).detach()  # below zero if a row has turned around
                print(f"{'':28s}new length / old: {ratio.quantile(0.05):.2f} to {ratio.quantile(0.95):.2f} for the middle 90% of the rows, {(ratio < 0).float().mean():.1%} turned around")
    whole = {"DoRA": [score(finetune(r=1, layers=(0,), adapter=DoRALinear, seed=seed)) for seed in SEEDS], "LoRA": first_scores["one read-write pair"]}
    for name, values in whole.items():
        print(f"{name:19s}{RATES[0]:6g}   {[round(x, 2) for x in values]}")
    utils.plot_sweep(sweep, whole, frozen["new"])

# %%

def split_update(delta: t.Tensor) -> SimpleNamespace:
    """The read-write pairs of a matrix, strongest first: write (out, n), size (n,), read (n, in)."""
    write, size, read = t.linalg.svd(delta, full_matrices=False)
    return SimpleNamespace(write=write, size=size, read=read)


def effective_rank(size: t.Tensor) -> t.Tensor:
    """exp(entropy) of the squared sizes, as shares of their sum."""
    p = size.square() / size.square().sum()
    return t.exp(-t.special.xlogy(p, p).sum())


if MAIN:
    tests.test_split_update(split_update)
    tests.test_effective_rank(effective_rank)

# %%

if MAIN:
    pretrained = utils.get_weights(base_model)
    change = {name: w.to(device) - pretrained[name] for name, w in utils.get_weights(full[0]).items()}
    examples = {
        "pretrained matrix": pretrained[6, "v_proj"],
        "change by fine-tuning": change[6, "v_proj"],
        "random matrix": t.randn(768, 768, generator=t.Generator().manual_seed(400)),
    }
    fig, ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
    for (name, matrix), color in zip(examples.items(), (utils.RED, utils.BLUE, utils.GRAY)):
        size = split_update(matrix).size.cpu()
        ax.plot(range(1, 769), size / size[0], color=color, lw=2.2, label=f"{name}: effective rank {effective_rank(size):.0f}")
        print(f"{name:22s} five largest sizes {[round(x, 3) for x in size[:5].tolist()]}   effective rank {effective_rank(size):.1f}")
    ax.set(xscale="log", xlabel="pair, strongest first", ylabel="size, relative to the strongest", title="The read-write pairs of block 6's v_proj")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=9)
    plt.show()

# %%

def add_pieces(pieces: SimpleNamespace, which: slice | t.Tensor) -> t.Tensor:
    """The matrix you get from the chosen read-write pairs."""
    return (pieces.write[:, which] * pieces.size[which]) @ pieces.read[which]


if MAIN:
    tests.test_add_pieces(add_pieces, split_update)

# %%

if MAIN:
    my_guess = {
        "change": {},  # for example {1: 0.4, 16: 0.6, 256: 0.9}
        "pretrained": {},
    }

# %%

def random_directions(pieces: SimpleNamespace, g: t.Generator) -> SimpleNamespace:
    """Pairs with the same sizes, whose reading and writing directions are random (and still at right angles)."""
    draw = lambda like: t.linalg.qr(t.randn(like.shape, generator=g, device=like.device, dtype=like.dtype))[0]
    return SimpleNamespace(write=draw(pieces.write), size=pieces.size, read=draw(pieces.read.T).T)


@t.no_grad()
def truncation_curves(score_weights, w0: dict, change: dict, ks: tuple[int, ...], seed: int = 0) -> dict[str, dict[int, float]]:
    """Score the model with only some directions of the change, or of the pretrained weights, in every matrix."""
    everything = slice(None)
    g = t.Generator(device=next(iter(change.values())).size.device).manual_seed(seed)
    noise = {name: random_directions(pieces, g) for name, pieces in change.items()}
    order = {name: t.randperm(len(pieces.size), generator=g, device=pieces.size.device) for name, pieces in change.items()}
    whole_w0 = {name: add_pieces(pieces, everything) for name, pieces in w0.items()}
    whole_change = {name: add_pieces(pieces, everything) for name, pieces in change.items()}
    curves = {"change": {}, "pretrained": {}, "random directions": {}, "random pick": {}}
    for k in ks:
        curves["change"][k] = score_weights({n: whole_w0[n] + add_pieces(change[n], slice(k)) for n in w0})
        curves["pretrained"][k] = score_weights({n: add_pieces(w0[n], slice(k)) + whole_change[n] for n in w0})
        curves["random directions"][k] = score_weights({n: whole_w0[n] + add_pieces(noise[n], slice(k)) for n in w0})
        curves["random pick"][k] = score_weights({n: whole_w0[n] + add_pieces(change[n], order[n][:k]) for n in w0})
    return curves


if MAIN:
    tests.test_truncation_curves(truncation_curves, split_update)

# %%

if MAIN:
    KS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768)
    hybrid = copy.deepcopy(base_model)  # a model to put weights into
    w0 = {name: split_update(w) for name, w in pretrained.items()}
    curves, only_the_rest, on_new_words = [], [], []
    strongest = {}  # the 16 strongest pairs of every matrix's change, per seed, for later
    for seed in tqdm(SEEDS, desc="fine-tunes"):
        tuned = full[seed].to(device)
        change = {name: split_update(w - pretrained[name]) for name, w in utils.get_weights(tuned).items()}
        only_the_rest.append(score(utils.pretrained_except(tuned, base_model)))
        full[seed].cpu()
        t.cuda.empty_cache()  # the pieces of 72 matrices need the space
        curves.append(truncation_curves(lambda weights: score(utils.set_weights(hybrid, weights)), w0, change, KS, seed=100 + seed))
        on_new_words.append([score(utils.set_weights(hybrid, {n: pretrained[n] + add_pieces(change[n], slice(k)) for n in w0}), "new words") for k in KS])
        strongest[seed] = {name: SimpleNamespace(write=p.write[:, :16].clone(), size=p.size[:16].clone(), read=p.read[:16].clone()) for name, p in change.items()}
        del tuned, change
    t.cuda.empty_cache()
    
    print(f"{'k':>24s}" + "".join(f"{k:>7d}" for k in KS))
    for name in curves[0]:
        print(f"{name:>24s}" + "".join(f"{np.mean([curve[name][k] for curve in curves]):7.2f}" for k in KS))
    print(f"{'change, on new words':>24s}" + "".join(f"{x:7.2f}" for x in np.mean(on_new_words, axis=0)))
    print("each seed, change at k = 1, 2, 4:", [[round(curve["change"][k], 2) for k in (1, 2, 4)] for curve in curves])
    print("only embeddings, norms and biases fine-tuned:", [round(x, 2) for x in only_the_rest], "  before any training:", round(frozen["new"], 2))
    utils.plot_truncation(curves, frozen["new"], my_guess)

# %%

if MAIN:
    def trained_pair(model: nn.Module) -> dict:
        """What every rank-1 adapter of a model reads and writes."""
        adapters = {name: getattr(utils.home(model, *name), name[1]) for name in pretrained}
        return {name: (F.normalize(m.lora_A[0], dim=0).detach(), F.normalize(m.lora_B[:, 0], dim=0).detach()) for name, m in adapters.items()}
    
    
    clueless = {s: finetune(r=1, targets=utils.MATRICES, seed=s, shuffled=True) for s in tqdm(SEEDS, desc="shuffled labels")}
    clueless_scores = [round(score(clueless[s]), 2) for s in SEEDS]
    thin_pairs, clueless_pairs = {s: trained_pair(thin[s]) for s in SEEDS}, {s: trained_pair(clueless[s]) for s in SEEDS}
    full_pairs = {s: {name: (p.read[0], p.write[:, 0]) for name, p in strongest[s].items()} for s in SEEDS}
    comparisons = {
        "trained pair against full change, same seed": [(thin_pairs[s], full_pairs[s]) for s in SEEDS],
        "the same, but trained on shuffled labels": [(clueless_pairs[s], full_pairs[s]) for s in SEEDS],
        "two full changes, different seeds": [(full_pairs[a], full_pairs[b]) for a, b in ((0, 1), (1, 2), (2, 0))],
    }
    print(f"{'median |cosine| over 72 matrices, 3 seeds':46s}{'read':>7s}{'write':>7s}")
    for label, pairs_of_runs in comparisons.items():
        cosines = np.array([[abs(float(a[n][side] @ b[n][side])) for side in (0, 1)] for a, b in pairs_of_runs for n in a])
        print(f"{label:46s}{np.median(cosines[:, 0]):7.2f}{np.median(cosines[:, 1]):7.2f}")
    print("\npairs right on new reviews, with one read-write pair per matrix")
    print("  trained", [round(x, 2) for x in size_scores["a pair in every matrix"]], "  cut from the full change", [round(c["change"][1], 2) for c in curves], "  trained on shuffled labels", clueless_scores)

# %%

def intruder_dimensions(old: t.Tensor, w: t.Tensor, k: int = 30, tau: float = 0.8) -> int:
    """How many of w's k strongest writing directions resemble no column of `old`."""
    new = split_update(w).write[:, :k]
    best_match = (new.T @ old).abs().max(dim=1).values
    return int((best_match < tau).sum())


if MAIN:
    tests.test_intruder_dimensions(intruder_dimensions)
    example = intruder_dimensions(split_update(t.tensor([[3.0, 0.0], [0.0, 1.0]])).write, t.tensor([[3.0, 3.0], [0.0, 5.0]]), k=1)
    print("the second example above has", example, "intruder")

# %%

if MAIN:
    QV = ("q_proj", "v_proj")
    print("of the 30 strongest writing directions in each of 24 matrices (720 in all): how many have no old direction within the threshold? One number per seed.")
    for label in ("rank 16 in every q and v", "rank 16, shuffled labels", "full fine-tuning"):
        counts = {tau: [] for tau in (0.8, 0.95)}
        for seed in tqdm(SEEDS, desc=label, leave=False):
            tuned = {name: w.to(device) for name, w in utils.get_weights(tuned_models[label][seed], names=QV).items()}
            for tau in counts:
                counts[tau].append(sum(intruder_dimensions(w0[name].write, w, tau=tau) for name, w in tuned.items()))
        print(f"{label:26s} cosine below 0.8: {str(counts[0.8]):16s} below 0.95: {str(counts[0.95]):16s} new pairs right", [round(x, 2) for x in size_scores[label]])

# %%

@t.no_grad()
def read_strength(model: nn.Module, data: dict) -> t.Tensor:
    """a·x at every token, for the model's one rank-1 adapter; 0 at padding."""
    layer = next(m for m in model.modules() if isinstance(m, LoRALinear))
    inputs = []
    handle = layer.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    try:
        utils.margins(model, data, batch_size=len(data["y"]))
    finally:
        handle.remove()
    return (inputs[0] @ layer.lora_A[0]).masked_fill(~data["real"], 0.0)


if MAIN:
    tests.test_read_strength(read_strength, LoRALinear)

# %%

if MAIN:
    reads = {f"trained, seed {seed}": read_strength(model, data["new"]) for seed, model in one_pair.items()}
    for name, read in reads.items():
        brightest = tokenizer.batch_decode(data["new"]["input_ids"].gather(1, read.abs().argmax(dim=1, keepdim=True)))
        print(f"{name}: the strongest read, positive or negative, is on", {token: brightest.count(token) for token in sorted(set(brightest))}, "of", len(brightest), "reviews")
    utils.plot_reads(reads, data["new"], rows=(8, 9, 200, 201))

# %%

@t.no_grad()
def mute(model: nn.Module, data: dict, where: t.Tensor) -> t.Tensor:
    """The margins when the model's one adapter adds nothing at the tokens marked in `where`."""
    layer = next(m for m in model.modules() if isinstance(m, LoRALinear))
    handle = layer.register_forward_hook(lambda module, args, output: t.where(where[..., None], module.base(args[0]), output))
    try:
        return utils.margins(model, data, batch_size=len(data["y"]))
    finally:
        handle.remove()


if MAIN:
    tests.test_mute(mute, LoRALinear)

# %%

if MAIN:
    new = data["new"]
    last_word = t.zeros_like(new["real"])
    last_word[:, -3:] = True  # the tokens "Sent", "iment" and ":"
    MUTED = {
        "nothing": t.zeros_like(new["real"]),
        "the negator": new["negator"],
        "all but the negator": new["real"] & ~new["negator"],
        "the adjective": new["adjective"],
        '"Sentiment:"': last_word,
        'all but "Sentiment:"': new["real"] & ~last_word,
        "every token": new["real"],
    }
    print(f"{'':42s}{'new pairs right':26s}share of reviews called positive")
    for name, where in MUTED.items():
        muted = [mute(model, new, where) for model in one_pair.values()]
        print(f"adapter silent at {name:24s}{str([round(pairs_right(m, new['y']), 3) for m in muted]):26s}{[round((m > 0).float().mean().item(), 2) for m in muted]}")
    print(f"{'before any training':42s}{frozen['new']:<26.3f}{(before > 0).float().mean():.2f}")
    unseen = data["new words"]
    half = len(unseen["y"]) // 2  # `mute` puts all its reviews through at once, and 960 of them would need 8 GB
    halves = [{key: value[rows] if isinstance(value, t.Tensor) else value for key, value in unseen.items()} for rows in (slice(half), slice(half, None))]
    silent = [pairs_right(t.cat([mute(model, part, part["negator"]) for part in halves]), unseen["y"]) for model in one_pair.values()]
    print("\nwith new words, adapter silent at the negator:", [round(x, 3) for x in silent], "  at nothing:", [round(score(model, "new words"), 3) for model in one_pair.values()])

# %%

if MAIN:
    class ConstantPush(nn.Module):
        """A frozen layer that adds the same trained vector at the last three tokens of every prompt."""
    
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base, self.vector = base, nn.Parameter(t.zeros_like(base.weight[:, 0]))
    
        def forward(self, x: t.Tensor) -> t.Tensor:
            out = self.base(x)
            return t.cat([out[:, :-3], out[:, -3:] + self.vector], dim=1)
    
    
    def train_push(seed: int, lr: float, layer: int = 0) -> nn.Module:
        """A fresh GPT-Neo with one trained constant vector at a block's v_proj."""
        model = utils.light_copy(base_model)
        attention = model.transformer.h[layer].attn.attention
        attention.v_proj = ConstantPush(attention.v_proj)
        train_adapter(model, data["train"], STEPS, lr=lr, seed=seed)
        return model
    
    
    constant = {lr: [train_push(seed, lr) for seed in tqdm(SEEDS, desc=f"constant vector, lr {lr:g}", leave=False)] for lr in RATES[:2]}
    faster_pair = [finetune(r=1, layers=(0,), lr=RATES[1], seed=seed) for seed in SEEDS]
    runs = {f"one read-write pair, lr {RATES[0]:g}": list(one_pair.values()), f"one read-write pair, lr {RATES[1]:g}": faster_pair}
    runs |= {f"constant vector, lr {lr:g}": models for lr, models in constant.items()}
    print(f"{'':32s}{'new pairs right':26s}with new words")
    for name, models in runs.items():
        print(f"{name:32s}{str([round(score(m), 3) for m in models]):26s}{[round(score(m, 'new words'), 3) for m in models]}")
    print(f"{'before any training':32s}{frozen['new']:<26.3f}{frozen['new words']:.3f}")
    arrows = F.normalize(t.stack([utils.home(model, 0, "v_proj").v_proj.vector.detach() for model in constant[RATES[1]]]), dim=1)
    print("cosines between the three vectors at the larger learning rate:", [round(float(arrows[a] @ arrows[b]), 2) for a, b in ((0, 1), (0, 2), (1, 2))])

# %%

if MAIN:
    @t.no_grad()
    def layer_input(split: str) -> t.Tensor:
        """What enters block 0's v_proj in the frozen model, (batch, seq, 768)."""
        inputs = []
        handle = base_model.transformer.h[0].attn.attention.v_proj.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
        utils.margins(base_model, data[split])
        handle.remove()
        return t.cat(inputs)
    
    
    def marks_negator(strength: t.Tensor, split: str) -> float:
        """Share of reviews in which the strongest read, of either sign, is on the negator."""
        strongest = strength.abs().masked_fill(~data[split]["real"], -1).argmax(dim=1)
        return data[split]["negator"].gather(1, strongest[:, None]).float().mean().item()
    
    
    x_train = layer_input("train")
    average = x_train[data["train"]["negator"]].mean(0) - x_train[data["train"]["real"]].mean(0)
    g = t.Generator().manual_seed(300)
    directions = {
        "trained adapters (3 seeds)": [m.transformer.h[0].attn.attention.v_proj.lora_A[0].detach() for m in one_pair.values()],
        "adapters on shuffled labels (3 seeds)": [m.transformer.h[0].attn.attention.v_proj.lora_A[0].detach() for m in control.values()],
        "200 random directions, mean": [t.randn(768, generator=g).to(device) for _ in range(200)],
        "average negator minus average token": [average],
    }
    print(f"{'strongest read is on the negator':40s}{'new':>8s}{'new words':>12s}")
    x_new = {split: layer_input(split) for split in ("new", "new words")}
    for name, vectors in directions.items():
        share = {split: np.mean([marks_negator(x @ a, split) for a in vectors]) for split, x in x_new.items()}
        print(f"{name:40s}{share['new']:8.1%}{share['new words']:12.1%}")
    panels = {"trained adapter, seed 0": reads["trained, seed 0"], "average negator minus average token, nothing trained": x_new["new"] @ average}
    utils.plot_reads(panels, new, rows=(8, 9, 200, 201))

# %%

if MAIN:
    K = 4  # the most that any of our three seeds needed for 90% of the gain
    last = {
        "lookup rule from 1️⃣": [lookup_rule(splits["kept aside"])],
        "before any training": [score(base_model, "kept aside")],
        "one read-write pair": [score(model, "kept aside") for model in one_pair.values()],
        "one pair, shuffled labels": [score(model, "kept aside") for model in control.values()],
        f"constant vector, lr {RATES[1]:g}": [score(model, "kept aside") for model in constant[RATES[1]]],
    }
    last |= {"full fine-tuning": [], "its change, all 768 pairs": [], f"its change, the {K} strongest pairs": [], "the same, random directions": []}
    for seed in SEEDS:
        noise_g = t.Generator(device=device).manual_seed(200 + seed)
        last["full fine-tuning"].append(score(full[seed].to(device), "kept aside"))
        utils.set_weights(hybrid, {n: w.to(device) for n, w in utils.get_weights(full[seed]).items()})  # the 72 matrices; embeddings, norms and biases stay pretrained
        last["its change, all 768 pairs"].append(score(hybrid, "kept aside"))
        full[seed].cpu()
        for name, make in ((f"its change, the {K} strongest pairs", lambda p: p), ("the same, random directions", lambda p: random_directions(p, noise_g))):
            utils.set_weights(hybrid, {n: pretrained[n] + add_pieces(make(p), slice(K)) for n, p in strongest[seed].items()})
            last[name].append(score(hybrid, "kept aside"))
    for name, values in last.items():
        print(f"{name:38s}", [round(x, 3) for x in values])

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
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

# %%

quiz = Quiz({
    "Q1": Interval("c", points=1),
    "Q2": Interval("b", points=3),
    "Q3": Interval("c", points=3),
    "Q4": Interval("d", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def turn_up(model: nn.Module, factor: float) -> nn.Module:
        """The same model with its one adapter `factor` times as strong. The original stays as it is."""
        louder = utils.light_copy(model)
        layer = next(m for m in louder.modules() if isinstance(m, LoRALinear))
        layer.lora_B = nn.Parameter(factor * layer.lora_B.detach())
        return louder
    
    
    class LoudDoRA(DoRALinear):
        """DoRA whose lengths get 100 times the gradient, as if the loss had been multiplied by 100."""
    
        def __init__(self, base: nn.Linear, r: int, alpha: float):
            super().__init__(base, r, alpha)
            self.magnitude.register_hook(lambda gradient: 100 * gradient)
    
    
    def reviews_right(margins: t.Tensor, y: t.Tensor) -> float:
        """Share of single reviews with the right sign, twins or not."""
        return ((margins > 0) == y.bool()).float().mean().item()
    
    
    new_y = data["new"]["y"]
    q = {"single reviews, untrained": [reviews_right(before, new_y)]}
    q["single reviews, shuffled labels"] = [reviews_right(utils.margins(control[seed], data["new"]), new_y) for seed in SEEDS]
    only_lengths = dict(r=1, layers=(0,), freeze=("lora_A", "lora_B"))
    q["lengths, loss x 100"] = [score(finetune(**only_lengths, adapter=LoudDoRA, lr=RATES[0], seed=seed)) for seed in SEEDS]
    extra_pairs = lambda scores: [round((x - frozen["new"]) * len(new_y) / 2) for x in scores]
    q["push, block 0"] = [score(model) for model in constant[RATES[1]]]
    for layer in (4, 8, 11):
        q[f"push, block {layer}"] = [score(train_push(seed, RATES[1], layer)) for seed in SEEDS]
    print("pairs more than the untrained model:", {f"block {layer}": extra_pairs(q[f"push, block {layer}"]) for layer in (0, 4, 8, 11)})
    strengths = (0.5, 1, 1.5, 2)
    for factor in strengths:
        models = [turn_up(one_pair[seed], factor) for seed in SEEDS]
        q[f"strength x {factor:g}"] = [score(model) for model in models]
    print("at twice the strength, both twins get the same answer in", [round(same_answer(utils.margins(model, data["new"])), 2) for model in models], "of the pairs")
    without = (4, 8, 16)
    q |= {f"without the strongest {k}": [] for k in without}
    for seed in SEEDS:
        tuned = {name: w.to(device) for name, w in utils.get_weights(full[seed]).items()}
        for k in without:  # the tuned matrix minus its change's k strongest pairs
            utils.set_weights(hybrid, {name: w - add_pieces(strongest[seed][name], slice(k)) for name, w in tuned.items()})
            q[f"without the strongest {k}"].append(score(hybrid))
    for name, values in q.items():
        print(f"{name:32s}", [round(x, 3) for x in values], f"  median {np.median(values):.3f}")
    
    wide = [0.25, 0.45, 0.65, 0.85]
    EDGES = dict.fromkeys(("Q1", "Q2", "Q4", "Q5"), wide) | {"Q3": [20, 60, 100, 140]}
    measured = {"Q1": q["single reviews, shuffled labels"], "Q2": q["lengths, loss x 100"], "Q3": extra_pairs(q["push, block 8"]), "Q4": q["without the strongest 8"], "Q5": q["strength x 2"]}
    for name, values in measured.items():
        letter = "abcde"[bisect_right(EDGES[name], float(np.median(values)))]
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but the median {np.median(values):.3f} is in interval {letter}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    new_pairs = "share of new pairs right"
    counted = {"control,\npairs": first_scores["the same, shuffled labels"], "control,\nreviews": q["single reviews, shuffled labels"]}
    counted["untrained,\nreviews"] = q["single reviews, untrained"]
    later = {f"block {layer}": q[f"push, block {layer}"] for layer in (0, 4, 8, 11)}
    later_edges = [frozen["new"] + 2 * more / len(new_y) for more in EDGES["Q3"]]  # the same edges, as shares
    lengths = {"loss x 1": sweep["lengths only"][RATES[0]], "loss x 100": q["lengths, loss x 100"], "learning\nrate x 100": sweep["lengths only"][RATES[2]]}
    utils.plot_quiz_runs([
        SimpleNamespace(title="Q1. One review at a time", ylabel="share right", values=counted, edges=wide),
        SimpleNamespace(title="Q2. Lengths only", ylabel=new_pairs, values=lengths, edges=wide),
        SimpleNamespace(title="Q3. The same push, later", ylabel=new_pairs, values=later, edges=later_edges),
        SimpleNamespace(title="Q4. Strongest pairs removed", ylabel=new_pairs, values={f"{k} removed": q[f"without the strongest {k}"] for k in without}, edges=EDGES["Q4"]),
        SimpleNamespace(title="Q5. The adapter's strength", ylabel=new_pairs, values={f"x {factor:g}": q[f"strength x {factor:g}"] for factor in strengths}, edges=EDGES["Q5"]),
    ])
    if t.cuda.is_available():
        print(f"peak GPU memory of the whole notebook: {t.cuda.max_memory_reserved() / 2**30:.1f} GiB")

# %%

def subspace_overlap(u1: t.Tensor, u2: t.Tensor) -> t.Tensor:
    """Overlap of the spaces spanned by the orthonormal columns of u1 and u2, between 0 and 1."""
    return (u1.T @ u2).square().sum() / min(u1.shape[1], u2.shape[1])


if MAIN:
    tests.test_subspace_overlap(subspace_overlap)

# %%

if MAIN:
    def top_writes(seed: int, k: int = 4) -> dict:
        """The k strongest writing directions of every v_proj's change in one full fine-tune."""
        return {name: pieces.write[:, :k] for name, pieces in strongest[seed].items() if name[1] == "v_proj"}
    
    
    writes = {seed: top_writes(seed) for seed in SEEDS}
    print("overlap of the 4 strongest writing directions, mean over the v_proj of all blocks")
    for a, b in ((0, 1), (0, 2), (1, 2)):
        print(f"  seeds {a} and {b}: {np.mean([float(subspace_overlap(writes[a][name], writes[b][name])) for name in writes[a]]):.2f}")

# %%

def magnitude_direction_change(w0: t.Tensor, w: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """(mean |change in row length|, mean 1 - cosine between old and new rows)."""
    lengths = (w.norm(dim=-1) - w0.norm(dim=-1)).abs().mean()
    turns = (1 - F.cosine_similarity(w, w0, dim=-1)).mean()
    return lengths, turns


if MAIN:
    tests.test_magnitude_direction_change(magnitude_direction_change)

# %%
