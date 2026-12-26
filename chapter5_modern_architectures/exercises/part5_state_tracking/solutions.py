# %%


import sys
from bisect import bisect_right
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch as t
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn
from tqdm.auto import tqdm

chapter = "chapter5_modern_architectures"
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter5_modern_architectures.exercises.part5_state_tracking import tests, utils
from chapter5_modern_architectures.exercises.part5_state_tracking.mamba_backbone import MambaTracker, TransformerTracker

MAIN = __name__ == "__main__"
t.set_num_threads(min(4, t.get_num_threads()))
device = t.device("cuda" if t.cuda.is_available() else "cpu")  # for training; everything else runs on the CPU

# %%

def parity_machine() -> tuple[dict[int, float], dict[int, float]]:
    """The multiplier and the added term for token 0 and token 1, so that one number of memory tracks parity."""
    multiplier = {0: 1.0, 1: -1.0}
    added = {0: 0.0, 1: 1.0}
    return multiplier, added


if MAIN:
    tests.test_parity_machine(parity_machine)

# %%

if MAIN:
    multiplier, added = parity_machine()
    h, line = 0.0, []
    for bit in (example := [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1]):
        h = multiplier[bit] * h + added[bit]
        line.append(f"{h:g}")
    print("bits:  ", " ".join(map(str, example)))
    print("memory:", " ".join(line))

# %%

def negative_eigenvalue_transition(a: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """Stretch multipliers from (0, 1) to (-1, 1) with a straight line."""
    return 2 * a - 1


def allow_negative_eigenvalues(model: nn.Module) -> nn.Module:
    """Let every layer of `model.backbone` use multipliers in (-1, 1). Returns the model."""
    for layer in model.backbone.layers:
        layer.transition_map = negative_eigenvalue_transition
    return model


if MAIN:
    tests.test_negative_eigenvalues(negative_eigenvalue_transition, allow_negative_eigenvalues)

# %%

def parity_strings(num_strings: int, length: int, seed: int) -> tuple[Int[Tensor, "string position"], Int[Tensor, "string position"]]:
    """Random bits, and the parity after every bit (1 = odd number of 1s so far)."""
    tokens = t.randint(0, 2, (num_strings, length), generator=t.Generator().manual_seed(seed))
    return tokens, tokens.cumsum(dim=1) % 2


def make_tracker(kind: str, num_states: int, seed: int) -> nn.Module:
    """A fresh "Mamba", "signed Mamba" or "Transformer" that names one of `num_states` states after every token."""
    t.manual_seed(seed)
    if kind == "Transformer":
        return TransformerTracker(num_states)
    model = MambaTracker(num_states)
    return allow_negative_eigenvalues(model) if kind == "signed Mamba" else model


def train_trackers(models: list[nn.Module], make_strings: Callable, seeds: Sequence[int], *, steps: int = 1500, length: int = 16) -> list[nn.Module]:
    """Train a stack of equal models, each on its own fresh strings. No training string is drawn with a seed below a million, as our test strings are."""
    models = [model.to(device, t.float64) for model in models]
    weights, _ = t.func.stack_module_state(models)
    logits_of_one = lambda weights, tokens: t.func.functional_call(models[0], weights, (tokens,))
    optimizer = t.optim.AdamW(weights.values(), lr=3e-3, weight_decay=1e-3)
    for step in range(steps):
        batches = [make_strings(64, length, seed=1_000_000 * (seed + 1) + step) for seed in seeds]
        tokens, states = (t.stack(batch).to(device) for batch in zip(*batches))
        logits = t.vmap(logits_of_one)(weights, tokens)  # (model, string, position, state)
        loss = F.cross_entropy(logits.flatten(0, 2), states.flatten()) * len(models)  # the sum of the models' mean losses
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    for i, model in enumerate(models):
        model.load_state_dict({name: stacked[i] for name, stacked in weights.items()})
    return [model.to("cpu", t.float32).eval() for model in models]


def trained_trackers(task: str, kind: str, make_strings: Callable, num_states: int, seeds: Sequence[int]) -> dict[int, nn.Module]:
    """One trained model for every seed, `{seed: model}`. Models that you've trained before are loaded."""
    path = root_dir / ".arena_artifacts" / "state_tracking" / f"{task}_{kind}.pt".replace(" ", "_")
    saved = t.load(path, weights_only=True) if path.exists() else {}
    missing = [seed for seed in seeds if seed not in saved]
    if missing:
        start = perf_counter()
        models = [make_tracker(kind, num_states, seed) for seed in missing]
        if device.type == "cuda":
            models = train_trackers(models, make_strings, missing)
        else:  # on a CPU, one thread for each model is faster than one large stack
            threads = t.get_num_threads()
            with ThreadPoolExecutor(threads, initializer=lambda: t.set_num_threads(1)) as pool:
                models = [model for [model] in pool.map(lambda model, seed: train_trackers([model], make_strings, [seed]), models, missing)]
            t.set_num_threads(threads)
        saved |= {seed: model.state_dict() for seed, model in zip(missing, models)}
        path.parent.mkdir(parents=True, exist_ok=True)
        t.save(saved, path)
        print(f"trained {len(missing)} x {kind} on {task} in {perf_counter() - start:.0f} s", file=sys.stderr)

    trackers = {seed: make_tracker(kind, num_states, seed) for seed in seeds}
    for seed, model in trackers.items():
        model.load_state_dict(saved[seed])
        model.eval()
    return trackers

# %%

if MAIN:
    plain_models = trained_trackers("parity", "Mamba", parity_strings, num_states=2, seeds=[5])
    signed_models = trained_trackers("parity", "signed Mamba", parity_strings, num_states=2, seeds=[0, 1, 4, 5, 6, 7])

# %%

if MAIN:
    one_string, one_parity = parity_strings(1, 48, seed=3)
    with t.no_grad():
        answers = {
            "Mamba, seed 5": plain_models[5](one_string)[0].argmax(-1),
            "signed Mamba, seed 5": signed_models[5](one_string)[0].argmax(-1),
        }
    utils.print_answers(one_string[0], one_parity[0], answers)

# %%

def position_accuracy(
    model: Callable, tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"]
) -> Float[Tensor, "position"]:
    """At every position, the share of strings with the right answer."""
    with t.no_grad():
        answers = model(tokens).argmax(dim=-1)
    return (answers == states).float().mean(dim=0)


if MAIN:
    tests.test_position_accuracy(position_accuracy)

# %%

if MAIN:
    tokens, parity = parity_strings(512, 96, seed=2)
    curves = {
        "Mamba": {seed: position_accuracy(model, tokens, parity) for seed, model in plain_models.items()},
        "signed Mamba": {seed: position_accuracy(model, tokens, parity) for seed, model in signed_models.items()},
    }
    print("accuracy   averaged over all 96 bits          bits 1-8   bits 81-96")
    for kind, seeds in curves.items():
        for seed, curve in seeds.items():
            print(f"{kind:<13} seed {seed}   {curve.mean():.3f} {'':>18} {curve[:8].mean():.3f}   {curve[80:].mean():.3f}")
    utils.plot_position_accuracy(curves, train_length=16, chance=0.5)

# %%

def run_memory(
    a: Float[Tensor, "string position number"],
    b: Float[Tensor, "string position number"],
    start: Float[Tensor, "string number"] | None = None,
) -> Float[Tensor, "string position number"]:
    """The memory after every token, from the multipliers `a` and the added terms `b`."""
    h = t.zeros_like(a[:, 0]) if start is None else start
    memory = []
    for position in range(a.shape[1]):
        h = a[:, position] * h + b[:, position]
        memory.append(h)
    return t.stack(memory, dim=1)


if MAIN:
    tests.test_run_memory(run_memory)

# %%

if MAIN:
    subject = signed_models[5]
    a, b = subject.memory_updates(tokens)
    memory = run_memory(a, b)
    difference = (subject.logits_from_memory(tokens, memory) - subject(tokens)).abs().max()
    print(f"memory of {memory.shape[0]} strings, {memory.shape[1]} positions, {memory.shape[2]} numbers")
    print(f"largest difference between the logits from your memory and the model's own: {difference:.0e}")
    print(f"one string, last position, the first eight numbers: {[round(value, 2) for value in memory[0, -1, :8].tolist()]}")

# %%

def agreement(
    memory: Float[Tensor, "string position number"], target: Int[Tensor, "string position"], skip: int = 16
) -> Float[Tensor, "number"]:
    """For every number: how well does the side of its average tell the target? 0.5 = not at all, 1 = always."""
    memory, target = memory[:, skip:], target[:, skip:, None].bool()
    above = memory > memory.mean(dim=(0, 1))
    share = (above == target).float().mean(dim=(0, 1))
    return t.maximum(share, 1 - share)


if MAIN:
    tests.test_agreement(agreement)

# %%

if MAIN:
    search_tokens, search_parity = parity_strings(256, 96, seed=1)  # we search on these strings, and test on others
    search_memory = run_memory(*subject.memory_updates(search_tokens))
    found = agreement(search_memory, search_parity)
    print(f"accuracy of the model from bit 17 on: {position_accuracy(subject, search_tokens, search_parity)[16:].mean():.3f}")
    print(f"numbers with an agreement above 0.95: {(found > 0.95).sum()} of {len(found)}")
    print(f"highest agreement: {found.max():.3f}")

# %%

if MAIN:
    SHOWN = 1  # which string to look at
    largest = memory[:, 16:].abs().mean(dim=(0, 1)).argsort(descending=True)
    utils.plot_traces(memory[SHOWN, :40], largest[:4].tolist(), tokens[SHOWN, :40], parity[SHOWN, :40])

# %%

if MAIN:
    utils.plot_multipliers(a[SHOWN, :40][:, largest[:40]], tokens[SHOWN, :40])

# %%

def agreement_by_delay(
    memory: Float[Tensor, "string position number"],
    parity: Int[Tensor, "string position"],
    delays: Sequence[int],
    skip: int = 16,
) -> Float[Tensor, "delay number"]:
    """The agreement of every number with the parity as it was `delay` tokens earlier, for every delay."""
    length = parity.shape[1]
    return t.stack([agreement(memory[:, skip:], parity[:, skip - delay : length - delay], skip=0) for delay in delays])


if MAIN:
    tests.test_agreement_by_delay(agreement_by_delay)

# %%

if MAIN:
    DELAYS = (0, 1, 2, 3)
    
    
    def search(model: nn.Module, target: Tensor) -> tuple[int, int, float]:
        """The best number on the search strings: its delay, its index and its agreement."""
        scores = agreement_by_delay(run_memory(*model.memory_updates(search_tokens)), target, DELAYS)
        row, number = divmod(int(scores.argmax()), scores.shape[1])
        return DELAYS[row], number, float(scores.max())
    
    
    runs = {
        "signed Mamba, seed 5": (subject, search_parity),
        "plain Mamba, seed 5": (plain_models[5], search_parity),
        "untrained signed Mamba": (make_tracker("signed Mamba", 2, seed=5), search_parity),
        "parities of other strings": (subject, search_parity.roll(1, dims=0)),
    }
    print(f"{'best of 512 numbers x 4 delays':<32}{'number':>7}{'delay':>7}{'agreement':>11}{'on new strings':>16}")
    for name, (model, target) in runs.items():
        delay, number, score = search(model, target)
        new_target = parity.roll(1, dims=0) if "other" in name else parity
        new_score = agreement_by_delay(run_memory(*model.memory_updates(tokens)), new_target, [delay])[0, number]
        print(f"{name:<32}{number:>7}{delay:>7}{score:>11.3f}{new_score:>16.3f}")
    
    DELAY, NUMBER, _ = search(subject, search_parity)
    late_agreement = agreement_by_delay(memory, parity, [DELAY])[0]
    print(f"\nnumbers of our model with an agreement above 0.95 at delay {DELAY}: {(late_agreement > 0.95).nonzero().flatten().tolist()}")
    print(f"average size of the multiplier of number {NUMBER}: {a[:, 16:, NUMBER].abs().mean():.4f}")

# %%

def accuracy_with_only(
    model: MambaTracker,
    tokens: Int[Tensor, "string position"],
    states: Int[Tensor, "string position"],
    memory: Float[Tensor, "string position number"],
    numbers: Sequence[int],
    skip: int = 16,
) -> float:
    """The model's accuracy when all numbers of memory except `numbers` are set to zero."""
    kept = t.zeros_like(memory)
    kept[..., numbers] = memory[..., numbers]
    answers = model.logits_from_memory(tokens, kept).argmax(dim=-1)
    return (answers == states)[:, skip:].float().mean().item()


if MAIN:
    tests.test_accuracy_with_only(accuracy_with_only)

# %%

if MAIN:
    few = slice(0, 128)  # 128 strings are enough to try 512 numbers
    alone = [accuracy_with_only(subject, tokens[few], parity[few], memory[few], [number]) for number in tqdm(range(memory.shape[-1]), leave=False)]
    ranking = t.tensor(alone).argsort(descending=True)
    print("accuracy with only one number, best five:")
    for number in ranking[:5].tolist():
        print(f"  no. {number:<4} accuracy {alone[number]:.3f}   agreement one token late {late_agreement[number]:.3f}")
    print(f"median of all 512: {t.tensor(alone).median():.3f}")
    without = accuracy_with_only(subject, tokens, parity, memory, [n for n in range(memory.shape[-1]) if n != NUMBER])
    print(f"accuracy with the other 511, without no. {NUMBER}: {without:.3f}")
    utils.plot_one_number(late_agreement, alone, label=NUMBER)

# %%

def erase_sign(a: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """The multipliers without their minus signs."""
    return a.abs()


def push_other_way(a: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """Multipliers that push the memory exactly as hard as `erase_sign`, in the opposite direction."""
    return 2 * a - a.abs()


if MAIN:
    tests.test_pushes(erase_sign, push_other_way)

# %%

def answers_after_edit(
    model: MambaTracker,
    tokens: Int[Tensor, "string position"],
    position: int,
    numbers: Sequence[int] | Int[Tensor, "k"],
    change: Callable[[Tensor], Tensor],
    only: Sequence[int] | None = None,
    change_added: Callable[[Tensor], Tensor] | None = None,
) -> Int[Tensor, "string position"]:
    """The model's answers when multipliers (and added terms) of `numbers` are changed at one token, and only the numbers in `only` are kept."""
    a, b = model.memory_updates(tokens)
    a[:, position, numbers] = change(a[:, position, numbers])
    if change_added is not None:
        b[:, position, numbers] = change_added(b[:, position, numbers])
    memory = run_memory(a, b)
    if only is not None:
        kept = t.zeros_like(memory)
        kept[..., only] = memory[..., only]
        memory = kept
    return model.logits_from_memory(tokens, memory).argmax(dim=-1)


if MAIN:
    tests.test_answers_after_edit(answers_after_edit)

# %%

def sign_experiment(
    model: MambaTracker, tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"], number: int, position: int
) -> dict[str, Bool[Tensor, "edited_string position"]]:
    """Where is the model right, with one number of memory, when its sign is flipped at one token, or its minus sign erased, or pushed the other way?"""
    a, _ = model.memory_updates(tokens)
    has_minus_sign = a[:, position, number] < 0
    tokens, states = tokens[has_minus_sign], states[has_minus_sign]
    runs = {  # what happens to the multiplier, and what to the added term
        "unchanged": (lambda a: a, None),
        "sign flipped": (lambda a: -a, lambda b: -b),
        "minus sign erased": (erase_sign, None),
        "pushed the other way": (push_other_way, None),
    }
    return {
        name: answers_after_edit(model, tokens, position, [number], change, only=[number], change_added=change_added) == states
        for name, (change, change_added) in runs.items()
    }


def plot_sign_experiment(result: dict[str, Bool[Tensor, "string position"]], position: int) -> None:
    """Every answer to 80 strings as a coloured pixel, and the share of right answers at every position."""
    names = list(result)
    fig, axes = plt.subplot_mosaic([names, ["share"] * 4], figsize=(12.5, 6), height_ratios=[1.5, 1], layout="constrained")
    for name, color, style in zip(names, ("black", "#c44e52", "#dd8452", "#4c72b0"), ("-", "-", ":", "--")):
        right = result[name]
        axes[name].imshow(right[:80], aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap="RdYlGn")
        axes[name].set(title=name, xlabel="position", yticks=[])
        axes[name].axvline(position - 0.5, color="black", lw=1)
        axes["share"].plot(right.float().mean(0), color=color, ls=style, lw=2, label=name)
    axes[names[0]].set_ylabel("80 strings (green: right, red: wrong)")
    axes["share"].axhline(0.5, color="grey", ls=":", label="guessing")
    axes["share"].axvline(position - 0.5, color="black", lw=1)
    axes["share"].set(xlabel="position", ylabel="share of right answers", ylim=(-0.04, 1.04), xlim=(0, right.shape[1] - 1))
    axes["share"].legend(frameon=False, loc="center left")
    fig.suptitle("One of 512 numbers kept, and edited at one token")
    plt.show()


if MAIN:
    tests.test_sign_experiment(sign_experiment)

# %%

if MAIN:
    POSITION = 32
    result = sign_experiment(subject, tokens, parity, NUMBER, POSITION)
    print(f"strings with a minus sign at position {POSITION}: {len(result['unchanged'])} of {len(tokens)}")
    print(f"{'':<22}{'before':>8}{'after':>8}   strings with every later answer wrong")
    for name, right in result.items():
        before, after = right[:, :POSITION].float().mean(), right[:, POSITION + 1 :].float()
        print(f"{name:<22}{before:>8.3f}{after.mean():>8.3f}   {(after.sum(1) == 0).sum()} of {len(after)}")
    plot_sign_experiment(result, POSITION)

# %%

if MAIN:
    order = agreement_by_delay(search_memory, search_parity, [DELAY])[0].argsort(descending=True)
    minus = a[:, POSITION, NUMBER] < 0
    
    
    def accuracy_after(numbers: Tensor, change: Callable) -> float:
        """Accuracy after the edited token, with all 512 numbers present."""
        answers = answers_after_edit(subject, tokens[minus], POSITION, numbers, change)
        return (answers == parity[minus])[:, POSITION + 1 :].float().mean().item()
    
    
    counts = [0, 1, 2, 4, 8, 16]
    erased = [accuracy_after(order[:k], erase_sign) for k in counts]
    pushed = [accuracy_after(order[:k], push_other_way) for k in counts]
    COPIES = 2
    others = accuracy_after(order[COPIES:], erase_sign)
    print("numbers edited:       " + "".join(f"{k:>7}" for k in counts))
    print("minus signs erased:   " + "".join(f"{value:>7.3f}" for value in erased))
    print("pushed the other way: " + "".join(f"{value:>7.3f}" for value in pushed))
    print(f"minus signs erased in the other {len(order) - COPIES}: {others:.3f}")
    changed = answers_after_edit(subject, tokens[minus], POSITION, order[COPIES:], erase_sign) != subject(tokens[minus]).argmax(-1)
    print(f"  strings in which this changes any answer: {changed.any(dim=1).sum()} of {len(changed)}")
    push = lambda numbers: (2 * a[:, POSITION, numbers].clamp(max=0) * memory[:, POSITION - 1, numbers])[minus].abs().sum(1).mean()
    print(f"total size of the push: {push(order[:COPIES]):.0f} on the best {COPIES}, {push(order[COPIES:]):.0f} on the others")
    utils.plot_copies(counts, erased, pushed, others, len(order) - COPIES)

# %%

if MAIN:
    print("seed   accuracy, bits 81-96   best agreement at delay 0, 1, 2")
    for seed, model in signed_models.items():
        scores = agreement_by_delay(run_memory(*model.memory_updates(search_tokens)), search_parity, (0, 1, 2)).amax(dim=1)
        print(f"{seed:>4}   {curves['signed Mamba'][seed][80:].mean():>20.3f}   {'   '.join(f'{score:.3f}' for score in scores)}")

# %%

def agreement_within_endings(
    memory: Float[Tensor, "string position number"],
    tokens: Int[Tensor, "string position"],
    parity: Int[Tensor, "string position"],
    skip: int = 16,
) -> Float[Tensor, "number"]:
    """For every number: how well does it give the parity away, if the last three tokens are known?"""
    ending = tokens + 2 * tokens.roll(1, dims=1) + 4 * tokens.roll(2, dims=1)
    memory, ending, target = memory[:, skip:], ending[:, skip:], parity[:, skip:, None].bool()
    right_side = (memory > memory.mean(dim=(0, 1))) == target
    shares = t.stack([right_side[ending == e].float().mean(dim=0) for e in range(8)])
    return t.maximum(shares, 1 - shares).mean(dim=0)


if MAIN:
    tests.test_agreement_within_endings(agreement_within_endings)

# %%

if MAIN:
    print("        accuracy,      agreement        one number:                    minus sign   pushed the")
    print("seed    bits 81-96   within endings     no.   delay 0   accuracy         erased     other way")
    for seed, model in signed_models.items():
        memory_1 = run_memory(*model.memory_updates(search_tokens))
        scores = agreement_within_endings(memory_1, search_tokens, search_parity)
        top_ten = scores.argsort(descending=True)[:10].tolist()
        best = max(top_ten, key=lambda number: accuracy_with_only(model, search_tokens, search_parity, memory_1, [number]))
        runs_of_seed = sign_experiment(model, tokens, parity, best, POSITION)
        kept, erased, pushed = (runs_of_seed[name][:, POSITION + 1 :].float().mean() for name in ("unchanged", "minus sign erased", "pushed the other way"))
        naive = agreement(memory_1, search_parity)[best]
        print(f"{seed:>4}{curves['signed Mamba'][seed][80:].mean():>14.3f}{scores.max():>17.3f}{best:>8}{naive:>10.3f}{kept:>11.3f}{erased:>15.3f}{pushed:>14.3f}")

# %%

if MAIN:
    PLAY_MODEL = signed_models[5]
    PLAY_NUMBERS = [489]
    PLAY_ONLY = None  # or a list of the numbers to keep
    PLAY_POSITION = 32
    PLAY_EDIT = erase_sign
    
    play = answers_after_edit(PLAY_MODEL, tokens, PLAY_POSITION, PLAY_NUMBERS, PLAY_EDIT, only=PLAY_ONLY) == parity
    unedited = answers_after_edit(PLAY_MODEL, tokens, PLAY_POSITION, PLAY_NUMBERS, lambda a: a, only=PLAY_ONLY) == parity
    for name, right in {"unchanged": unedited, "edited": play}.items():
        print(f"{name:<10} before {right[:, :PLAY_POSITION].float().mean():.3f}   after {right[:, PLAY_POSITION + 1 :].float().mean():.3f}")

# %%

def bracket_strings(
    num_strings: int, length: int, seed: int, max_depth: int = 3
) -> tuple[Int[Tensor, "string position"], Int[Tensor, "string position"]]:
    """Random brackets (1 opens, 0 closes), and the number of open brackets after every token, between 0 and `max_depth`."""
    coins = t.randint(0, 2, (num_strings, length), generator=t.Generator().manual_seed(seed))
    tokens, depths = t.zeros_like(coins), t.zeros_like(coins)
    depth = t.zeros(num_strings, dtype=t.long)
    for position in range(length):
        opens = t.where(depth == 0, 1, t.where(depth == max_depth, 0, coins[:, position]))
        depth = depth + 2 * opens - 1
        tokens[:, position], depths[:, position] = opens, depth
    return tokens, depths

# %%

if MAIN:
    brackets, depths = bracket_strings(512, 96, seed=2)
    bracket_seeds = {"Mamba": [0, 1, 2, 3], "signed Mamba": [0, 3], "Transformer": [0]}
    bracket_models = {
        kind: trained_trackers("brackets", kind, bracket_strings, num_states=4, seeds=seeds) for kind, seeds in bracket_seeds.items()
    }
    with t.no_grad():
        answers = {f"{kind}, seed 0": models[0](brackets[:1])[0].argmax(-1) for kind, models in bracket_models.items()}
    utils.print_answers(brackets[0], depths[0], answers, symbols=")(")

# %%

def last_tokens(tokens: Int[Tensor, "string position"], width: int) -> Int[Tensor, "string position"]:
    """One index for every combination of the last `width` tokens and an even or odd position."""
    num_strings, length = tokens.shape
    padded = t.cat([t.full((num_strings, width), 2), tokens], dim=1)
    index = (t.arange(length) % 2).expand(num_strings, length)
    for back in range(width):
        index = 3 * index + padded[:, width - back : width - back + length]
    return index


def fit_window_rule(
    tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"], width: int, num_states: int
) -> Int[Tensor, "combination"]:
    """The most common state for every combination of the last tokens."""
    index = last_tokens(tokens, width).flatten()
    counts = t.zeros(2 * 3**width, num_states, dtype=t.long)
    counts.index_add_(0, index, F.one_hot(states.flatten(), num_states))
    return counts.argmax(dim=1)


def window_rule_answers(
    table: Int[Tensor, "combination"], tokens: Int[Tensor, "string position"], width: int
) -> Int[Tensor, "string position"]:
    """The rule's answer at every position."""
    return table[last_tokens(tokens, width)]


if MAIN:
    tests.test_window_rule(fit_window_rule, window_rule_answers)

# %%

if MAIN:
    WIDTH = 4
    transformers = trained_trackers("parity", "Transformer", parity_strings, num_states=2, seeds=[0])
    tables = {
        "parity": fit_window_rule(*parity_strings(4000, 16, seed=1), WIDTH, num_states=2),
        "brackets": fit_window_rule(*bracket_strings(4000, 16, seed=1), WIDTH, num_states=4),
    }
    rules = {
        "parity": (window_rule_answers(tables["parity"], tokens, WIDTH) == parity).float(),
        "brackets": (window_rule_answers(tables["brackets"], brackets, WIDTH) == depths).float(),
    }
    by_task = {
        "parity": {**curves, "Transformer": {seed: position_accuracy(model, tokens, parity) for seed, model in transformers.items()}},
        "brackets": {
            kind: {seed: position_accuracy(model, brackets, depths) for seed, model in models.items()} for kind, models in bracket_models.items()
        },
    }
    print("accuracy on tokens 81-96")
    for task, kinds in by_task.items():
        print(f"{task:<10}{f'rule on the last {WIDTH} tokens':<27}{rules[task][:, 80:].mean():.3f}")
        for kind, seeds in kinds.items():
            print(f"{'':<10}{kind:<27}" + "  ".join(f"{curve[80:].mean():.3f}" for curve in seeds.values()))
    utils.plot_against_rule(by_task, {task: right.mean(0) for task, right in rules.items()}, train_length=16)

# %%

def answers_with_strangers_memory(
    model: MambaTracker, tokens: Int[Tensor, "string position"], position: int
) -> Int[Tensor, "string position"]:
    """The model's answers when, after one token, every string gets the memory of the string before it."""
    a, b = model.memory_updates(tokens)
    before = run_memory(a[:, : position + 1], b[:, : position + 1])
    stranger = before[:, position].roll(1, dims=0)
    after = run_memory(a[:, position + 1 :], b[:, position + 1 :], start=stranger)
    memory = t.cat([before[:, :position], stranger[:, None], after], dim=1)
    return model.logits_from_memory(tokens, memory).argmax(dim=-1)


if MAIN:
    tests.test_strangers_memory(answers_with_strangers_memory)

# %%

if MAIN:
    bracket_model = bracket_models["Mamba"][0]  # the plain Mamba that did best on long bracket strings
    swapped = {
        "signed Mamba on parity": (answers_with_strangers_memory(subject, tokens, POSITION) == parity, utils.GREEN),
        "plain Mamba on brackets": (answers_with_strangers_memory(bracket_model, brackets, POSITION) == depths, utils.BLUE),
    }
    steps_after = (0, 1, 4, 8, 16, 32, 48, 63)
    print(f"{'tokens since the swap':<26}" + "".join(f"{step:>7}" for step in steps_after))
    for name, (right, _) in swapped.items():
        print(f"{name:<26}" + "".join(f"{right[:, POSITION + step].float().mean():>7.3f}" for step in steps_after))
    utils.plot_healing({name: (right.float().mean(0), color) for name, (right, color) in swapped.items()}, POSITION)

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # e.g. "A < B = C < D"
        "Q3": "",  # "a" to "e"
        "Q4": "",  # "a" to "e"
        "Q5": "",  # "a" to "e"
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    quiz = Quiz(
        {
            "Q1": Interval("a", points=3),
            "Q2": Ranking("D < C < A < B"),
            "Q3": Interval("b", points=3),
            "Q4": Interval("e", points=3),
            "Q5": Interval("c", points=3),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    EDGES = {"Q1": [0.05, 0.4, 0.6, 0.95], "Q3": [0.2, 0.45, 0.6, 0.85], "Q4": [0.2, 0.4, 0.6, 0.75], "Q5": [0.05, 0.15, 0.55, 0.75]}
    EDITS = {"A": lambda a: 0 * a, "B": lambda a: 10 * a, "C": lambda a: -0.05 * a, "D": lambda a: -10 * a}
    
    
    def mod_3_strings(num_strings: int, length: int, seed: int) -> tuple[Tensor, Tensor]:
        """Random bits, and the number of 1s so far modulo 3."""
        bits, _ = parity_strings(num_strings, length, seed)
        return bits, bits.cumsum(dim=1) % 3
    
    
    def without_evidence(strings: tuple[Tensor, Tensor], start: int = 16) -> tuple[Tensor, Tensor]:
        """The same brackets up to `start` (an even number, so the depth there is 0 or 2), and then ()()()... for all strings."""
        tokens = strings[0].clone()
        tokens[:, start::2], tokens[:, start + 1 :: 2] = 1, 0
        return tokens, (2 * tokens - 1).cumsum(dim=1)
    
    
    def answers_of_one(strings: Tensor, a: Tensor, b: Tensor) -> Tensor:
        """Our signed Mamba's answers from number 488 alone, for given multipliers and added terms."""
        memory = run_memory(a, b)
        kept = t.zeros_like(memory)
        kept[..., NUMBER] = memory[..., NUMBER]
        return subject.logits_from_memory(strings, kept).argmax(-1)
    
    
    mod_3_models = trained_trackers("count mod 3", "signed Mamba", mod_3_strings, num_states=3, seeds=range(4))
    
    
    def quiz_runs(seed: int) -> dict[str, float]:
        """All quiz runs on test strings drawn with `seed`."""
        share = lambda right: right.float().mean().item()
        bits, odd = parity_strings(512, 96, seed)
        a, b = subject.memory_updates(bits)
        minus, both = a[:, 32, NUMBER] < 0, (a[:, 32, NUMBER] < 0) & (a[:, 64, NUMBER] < 0)
        a[:, [32, 64], NUMBER] = erase_sign(a[:, [32, 64], NUMBER])
        out = {"Q1": share((answers_of_one(bits, a, b) != odd)[both, 65:])}
        for name, change in EDITS.items():
            given = answers_after_edit(subject, bits[minus], 32, [NUMBER], change, only=[NUMBER])
            out[f"Q2 {name}"] = share((given == odd[minus])[:, 33:])
    
        threes, short = mod_3_strings(512, 96, seed), mod_3_strings(512, 16, seed)
        out["Q3 on 16 bits"] = min(share(position_accuracy(model, *short)) for model in mod_3_models.values())
        out["Q3"] = sum(share(position_accuracy(model, *threes)[80:]) for model in mod_3_models.values()) / 4
    
        long, long_odd = parity_strings(256, 2000, seed)
        a, b = subject.memory_updates(long)
        out["Q4 as it was"] = share((answers_of_one(long, a, b) == long_odd)[:, -100:])
        a[..., NUMBER] = a[..., NUMBER].sign()
        right = answers_of_one(long, a, b) == long_odd
        out["Q4"] = share(right[:, -100:])
        value = run_memory(a[..., [NUMBER]], b[..., [NUMBER]])[..., 0]
        turned = (value[:, 1:] * a[:, 1:, NUMBER] * value[:, :-1] < 0)[:, 16:].any(dim=1)  # an added term changed the sign
        out["strings turned"], out["Q4 others"] = share(turned), share(right[~turned, -100:])
    
        quiet, quiet_depths = without_evidence(bracket_strings(512, 96, seed))
        by_model = [share(position_accuracy(model, quiet, quiet_depths)[80:]) for model in bracket_models["Mamba"].values()]
        out["Q5"] = sum(by_model) / 4
        out |= {f"Q5 seed {i}": value for i, value in enumerate(by_model)}
        counts = F.one_hot(quiet_depths[:, 80:], 4).sum(dim=0)  # (position, depth)
        out["Q5 position only"] = (counts.amax(dim=1) / len(quiet)).mean().item()
        out["Q5 rule"] = share((window_rule_answers(tables["brackets"], quiet, WIDTH) == quiet_depths)[:, 80:])
        return out
    
    
    by_seed = [quiz_runs(seed) for seed in (2, 11, 12, 13, 14)]
    print("test strings drawn with seed 2, 11, 12, 13, 14:")
    for name in by_seed[0]:
        print(f"{name:<16}" + "  ".join(f"{run[name]:.3f}" for run in by_seed))
    shown = [name for name in by_seed[0] if name.startswith("Q")]
    utils.plot_quiz_runs({name.replace(" ", "\n", 1): by_seed[0][name] for name in shown}, "Every quiz run (test strings of seed 2)")
    
    for run in by_seed:  # the written key must still be what these runs give
        for question, edges in EDGES.items():
            assert "abcde"[bisect_right(edges, run[question])] == quiz.questions[question].key, f"{question} has drifted"
        ranking = Ranking.from_values({name: run[f"Q2 {name}"] for name in "ABCD"}, eps=0.1)
        assert ranking.grade(quiz.questions["Q2"].key_text)[0] == ranking.out_of, "Q2 has drifted"
    print("The written key matches all five.")

# %%

import cmath


def rotation_machine(modulus: int) -> tuple[dict[int, complex], complex]:
    """The multiplier for token 0 and token 1, and the starting value, so that one complex number counts 1s modulo `modulus`."""
    return {0: 1.0, 1: cmath.exp(2j * cmath.pi / modulus)}, 1.0


if MAIN:
    tests.test_rotation_machine(rotation_machine)

# %%

if MAIN:
    multiplier, h = rotation_machine(3)
    bits = parity_strings(1, 14, seed=3)[0][0].tolist()
    angles = []
    for bit in bits:
        h = multiplier[bit] * h
        angles.append(round(cmath.phase(h) / (2 * cmath.pi) * 360) % 360)
    print("bits:        ", " ".join(f"{bit:>3}" for bit in bits))
    print("1s modulo 3: ", " ".join(f"{sum(bits[: i + 1]) % 3:>3}" for i in range(len(bits))))
    print("angle (deg.):", " ".join(f"{angle:>3}" for angle in angles))

# %%
