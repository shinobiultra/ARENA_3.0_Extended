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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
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
RIGHT, WRONG = "#c6dbef", "#d95f02"  # two colours for right and wrong answers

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
    signed_models = trained_trackers("parity", "signed Mamba", parity_strings, num_states=2, seeds=range(8))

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
    without = accuracy_with_only(subject, tokens, parity, memory, [n for n in range(memory.shape[-1]) if n // 8 != NUMBER // 8])
    print(f"accuracy without no. {NUMBER // 8 * 8} to {NUMBER // 8 * 8 + 7}: {without:.3f}")
    utils.plot_one_number(late_agreement, alone, label=NUMBER)

# %%

def answers_after_edit(
    model: MambaTracker,
    tokens: Int[Tensor, "string position"],
    position: int,
    numbers: Sequence[int] | Int[Tensor, "k"],
    factor: float = -1.0,
) -> Int[Tensor, "string position"]:
    """The model's answers when the memory of `numbers` is multiplied by `factor` right after one token. The rest of the memory stays in place."""
    a, b = model.memory_updates(tokens)
    a[:, position, numbers] *= factor
    b[:, position, numbers] *= factor
    return model.logits_from_memory(tokens, run_memory(a, b)).argmax(dim=-1)


if MAIN:
    tests.test_answers_after_edit(answers_after_edit)

# %%

def flip_experiment(
    model: MambaTracker, tokens: Int[Tensor, "string position"], states: Int[Tensor, "string position"], numbers: Sequence[int], position: int
) -> dict[str, Bool[Tensor, "string position"]]:
    """Where is the model right: untouched, with the signs of `numbers` turned around after one token, and with all other signs turned around?"""
    a, _ = model.memory_updates(tokens)
    others = [number for number in range(a.shape[-1]) if number not in set(numbers)]
    groups = {"unchanged": [], "flipped": list(numbers), "all others flipped": others}
    return {name: answers_after_edit(model, tokens, position, group) == states for name, group in groups.items()}


def plot_flips(result: dict[str, Bool[Tensor, "string position"]], numbers: Sequence[int], position: int, total: int = 512) -> None:
    """The answers to 100 strings, one coloured pixel each: on the left `numbers` were flipped, on the right all the others."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    titles = {"flipped": f"{len(numbers)} of {total} signs turned around", "all others flipped": f"the other {total - len(numbers)} turned around"}
    for ax, (name, title) in zip(axes, titles.items()):
        ax.imshow(result[name][:100], aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=ListedColormap([WRONG, RIGHT]))
        ax.axvline(position - 0.5, color="black", lw=2)
        ax.set_title(title, fontsize=15)
        ax.set_xlabel("position in the string")
    axes[0].set_ylabel("100 strings")
    axes[0].text(position + 1.5, 5, "the edit", fontsize=11)
    fig.legend(handles=[Patch(color=RIGHT, label="right answer"), Patch(color=WRONG, label="wrong answer")], loc="outside lower center", ncols=2, frameon=False, fontsize=11)
    plt.show()


if MAIN:
    tests.test_flip_experiment(flip_experiment)

# %%

if MAIN:
    POSITION = 32
    CHANNEL = NUMBER // 8
    in_channel = lambda channel: list(range(8 * channel, 8 * channel + 8))
    result = flip_experiment(subject, tokens, parity, in_channel(CHANNEL), POSITION)
    print(f"{'':<20}{'before':>8}{'after':>8}   strings with every later answer: right   wrong")
    for name, right in result.items():
        before, after = right[:, :POSITION].float().mean(), right[:, POSITION + 1 :]
        print(f"{name:<20}{before:>8.3f}{after.float().mean():>8.3f}{after.all(1).sum():>39}{(~after).all(1).sum():>8}  of {len(after)}")
    plot_flips(result, in_channel(CHANNEL), POSITION)

# %%

if MAIN:
    def accuracy_after(numbers: Sequence[int], factor: float = -1.0, strings: slice = slice(None)) -> float:
        """Accuracy after position 32, if the memory of `numbers` is multiplied by `factor` there."""
        answers = answers_after_edit(subject, tokens[strings], POSITION, numbers, factor)
        return (answers == parity[strings])[:, POSITION + 1 :].float().mean().item()
    
    
    def accuracy_after_push(change: Float[Tensor, "string number"]) -> float:
        """Accuracy after position 32, if `change` is added to the memory there."""
        a, b = subject.memory_updates(tokens)
        b[:, POSITION] += change
        answers = subject.logits_from_memory(tokens, run_memory(a, b)).argmax(-1)
        return (answers == parity)[:, POSITION + 1 :].float().mean().item()
    
    
    before_edit = memory[:, POSITION]
    channel = in_channel(CHANNEL)
    outside = [n for n in range(memory.shape[-1]) if n not in channel]
    moved = lambda numbers, factor=-1.0: (factor - 1) * before_edit[:, numbers]  # what the edit adds to these numbers
    size = lambda change: change.norm(dim=-1).mean().item()
    flip_size = moved(channel).norm(dim=-1, keepdim=True)  # one size for every string
    generator = t.Generator().manual_seed(0)
    random_push = lambda: F.normalize(t.randn(before_edit.shape, generator=generator), dim=-1) * flip_size
    few = slice(0, 128)  # for the many repeated runs
    rows = {
        f"no. {NUMBER} turned around": (size(moved([NUMBER])), accuracy_after([NUMBER])),
        f"no. {NUMBER + 1} turned around": (size(moved([NUMBER + 1])), accuracy_after([NUMBER + 1])),
        f"the other seven of channel {CHANNEL}": (size(moved(channel[1:])), accuracy_after(channel[1:])),
        f"all eight of channel {CHANNEL}": (size(moved(channel)), accuracy_after(channel)),
        "the 504 others": (size(moved(outside)), accuracy_after(outside)),
        "the 504 others, multiplied by -3": (size(moved(outside, -3)), accuracy_after(outside, -3)),
        "random direction, worst of 10": (size(flip_size), min(accuracy_after_push(random_push()) for _ in range(10))),
        "random, 3 times as far, worst of 10": (3 * size(flip_size), min(accuracy_after_push(3 * random_push()) for _ in range(10))),
    }
    print(f"{'edit at position 32':<38}{'size of the change':>20}{'accuracy after':>17}")
    for name, (change, value) in rows.items():
        print(f"{name:<38}{change:>20.1f}{value:>17.3f}")
    other_channels = {c: accuracy_after(in_channel(c), strings=few) for c in range(64) if c != CHANNEL}
    worst = min(other_channels, key=other_channels.get)
    print(f"\nthe other 63 channels, one at a time: the worst is channel {worst}, accuracy {other_channels[worst]:.3f}")

# %%

if MAIN:
    a, b = subject.memory_updates(tokens)
    left = before_edit[:, None] * a[:, POSITION + 1 :].cumprod(dim=1)  # what's left of the memory at position 32
    added = run_memory(a, b)[:, POSITION + 1 :] - left  # everything that was added since
    print("average size after position 32     what's left   added since   positions where the sign stays turned")
    for number in channel[:4]:
        old, new = left[..., number].abs(), added[..., number].abs()
        print(f"no. {number:<31}{old.mean():>11.1f}{new.mean():>14.1f}{(new < old).float().mean():>25.1%}")

# %%

if MAIN:
    factors = [-3, -1, -0.5, -0.3, -0.1, -0.03, 0, 0.03, 0.1, 0.3, 0.5, 1, 3]
    by_factor = {
        f"channel {CHANNEL}": [accuracy_after(channel, factor) for factor in factors],
        "the other 504 numbers": [accuracy_after(outside, factor) for factor in factors],
    }
    print(f"{'factor':<24}" + "".join(f"{factor:>7}" for factor in factors))
    for name, values in by_factor.items():
        print(f"{name:<24}" + "".join(f"{value:>7.3f}" for value in values))
    utils.plot_factors(factors, by_factor)

# %%

if MAIN:
    smaller = [1, 0.5, 0.3, 0.1, 0.03]
    print(f"{'strings that':<16}{f'size of no. {NUMBER}':>17}   accuracy after, for the factor" + "".join(f"{factor:>7}" for factor in smaller))
    for name, chosen in {"begin with a 0": tokens[:, 0] == 0, "begin with a 1": tokens[:, 0] == 1}.items():
        answers = [answers_after_edit(subject, tokens[chosen], POSITION, channel, factor) for factor in smaller]
        shares = [(answer == parity[chosen])[:, POSITION + 1 :].float().mean() for answer in answers]
        print(f"{name:<16}{before_edit[chosen, NUMBER].abs().mean():>17.1f}{'':>33}" + "".join(f"{share:>7.3f}" for share in shares))

# %%

def changes_by_channel(model: MambaTracker, tokens: Int[Tensor, "string position"], position: int, size: int = 8) -> Float[Tensor, "channel"]:
    """For every channel: the share of answers after `position` that change, if only this channel is turned around there."""
    untouched = answers_after_edit(model, tokens, position, [])
    num_numbers = model.memory_updates(tokens)[0].shape[-1]
    changes = []
    for first in range(0, num_numbers, size):
        answers = answers_after_edit(model, tokens, position, list(range(first, first + size)))
        changes.append((answers != untouched)[:, position + 1 :].float().mean())
    return t.stack(changes)


if MAIN:
    tests.test_changes_by_channel(changes_by_channel)

# %%

if MAIN:
    MOST = 4
    by_group = {}
    print("                 answers that change if you turn around:                      two simpler ways to pick a channel:")
    print("seed  accuracy   everything   k channels   all the others   the k channels   largest (changes)   best to read (changes)   agreement")
    for seed, model in signed_models.items():
        changes = changes_by_channel(model, search_tokens[:64], POSITION)
        ranked = changes.argsort(descending=True)[:MOST].tolist()
        untouched = answers_after_edit(model, tokens, POSITION, [])
        changed = lambda numbers: (answers_after_edit(model, tokens, POSITION, numbers) != untouched)[:, POSITION + 1 :].float().mean().item()
        groups = [sum(map(in_channel, ranked[:k]), []) for k in range(MOST + 1)]
        first = [changed(group) for group in groups]
        others = [changed([n for n in range(512) if n not in group]) for group in groups]
        by_group[seed] = (first, others)
        enough = next((k for k, value in enumerate(others) if value < 0.05), None)
        k = MOST if enough is None else enough  # if no group is enough, show the largest one
    
        model_memory = run_memory(*model.memory_updates(search_tokens))
        largest_channel = int(model_memory[:, POSITION].view(-1, 64, 8).norm(dim=-1).mean(dim=0).argmax())
        scores = agreement_by_delay(model_memory, search_parity, (0, 1, 2)).amax(dim=0)
        readable = int(scores.argmax()) // 8
        accuracy = (untouched == parity)[:, POSITION + 1 :].float().mean()
        print(f"{seed:>4}{accuracy:>10.3f}{others[0]:>13.3f}{first[k]:>13.3f}{others[k]:>17.3f}   {', '.join(map(str, ranked[:k])) if enough is not None else f'>{MOST}':<14}", end="")
        print(f"{largest_channel:>10} ({changed(in_channel(largest_channel)):.3f}){readable:>17} ({changed(in_channel(readable)):.3f}){scores.max():>12.3f}")
    utils.plot_groups(by_group)

# %%

if MAIN:
    PLAY_MODEL = signed_models[5]
    PLAY_NUMBERS = [489]  # or in_channel(61), or in_channel(61) + in_channel(3)
    PLAY_POSITION = 32
    PLAY_FACTOR = -1.0
    
    edited = answers_after_edit(PLAY_MODEL, tokens, PLAY_POSITION, PLAY_NUMBERS, PLAY_FACTOR) == parity
    untouched = answers_after_edit(PLAY_MODEL, tokens, PLAY_POSITION, [], PLAY_FACTOR) == parity
    for name, right in {"untouched": untouched, "edited": edited}.items():
        print(f"{name:<10} before {right[:, :PLAY_POSITION].float().mean():.3f}   the next ten {right[:, PLAY_POSITION : PLAY_POSITION + 10].float().mean():.3f}   to the end {right[:, PLAY_POSITION:].float().mean():.3f}")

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
    bracket_seeds = {"Mamba": [0, 1, 2, 3], "Transformer": [0]}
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

def depth_from_last_tokens(tokens: Int[Tensor, "string position"], width: int) -> Int[Tensor, "string position"]:
    """The bracket depth (at most 3) after every token, from the last `width` tokens and the number of tokens so far."""
    length = tokens.shape[1]
    odd = t.arange(1, length + 1) % 2  # is the number of tokens so far odd?
    after_pair = t.where(tokens == 1, 2 + odd, odd)  # "((" ends at depth 2 or 3, "))" at 0 or 1
    pair = tokens[:, 1:] == tokens[:, :-1]  # does a pair of equal brackets end at position 1, 2, ...?
    height = (2 * tokens - 1).cumsum(dim=1)
    answers = (2 - odd).repeat(len(tokens), 1)
    for back in range(min(width, length) - 1):  # the pair ended `back` tokens ago
        ends, now = slice(1, length - back), slice(1 + back, length)
        counted_on = after_pair[:, ends] + height[:, now] - height[:, ends]
        answers[:, now] = t.where(pair[:, : length - 1 - back], counted_on, answers[:, now])
    return answers


if MAIN:
    tests.test_depth_from_last_tokens(depth_from_last_tokens)

# %%

if MAIN:
    widths = [2, 3, 4, 6, 8, 10, 12, 16, 20]
    train_brackets, train_depths = bracket_strings(4000, 16, seed=1)
    
    
    def lookup_without_position(width: int) -> float:
        """Accuracy of a lookup table on the last `width` tokens that isn't told whether the position is even or odd."""
        code = lambda strings: last_tokens(strings, width) % 3**width
        counts = t.zeros(3**width, 4, dtype=t.long).index_add_(0, code(train_brackets).flatten(), F.one_hot(train_depths.flatten(), 4))
        return (counts.argmax(dim=1)[code(brackets)] == depths)[:, 80:].float().mean().item()
    
    
    by_width = {
        "your rule": {width: (depth_from_last_tokens(brackets, width) == depths)[:, 80:].float().mean().item() for width in widths},
        "lookup table, not told even or odd": {width: lookup_without_position(width) for width in widths if width <= 12},
    }
    print(f"{'accuracy on tokens 81-96, width':<36}" + "".join(f"{width:>7}" for width in widths))
    for name, values in by_width.items():
        print(f"{name:<36}" + "".join(f"{value:>7.3f}" for value in values.values()))
    utils.plot_widths(by_width, {f"Mamba, seed {seed}": curve[80:].mean().item() for seed, curve in by_task["brackets"]["Mamba"].items()})

# %%

def answers_with_strangers_memory(
    model: MambaTracker, tokens: Int[Tensor, "string position"], position: int
) -> Int[Tensor, "string position"]:
    """The model's answers when, after one token, every string gets the memory of the string before it."""
    a, b = model.memory_updates(tokens)
    stranger = run_memory(a, b)[:, position].roll(1, dims=0)
    a[:, position], b[:, position] = 0, stranger  # forget everything, and write the stranger's memory
    return model.logits_from_memory(tokens, run_memory(a, b)).argmax(dim=-1)


if MAIN:
    tests.test_strangers_memory(answers_with_strangers_memory)

# %%

if MAIN:
    bracket_model = bracket_models["Mamba"][0]  # the plain Mamba that did best on long bracket strings
    cases = {"signed Mamba on parity": (subject, tokens, parity), "plain Mamba on brackets": (bracket_model, brackets, depths)}
    steps_after = (0, 1, 4, 8, 10, 16, 32, 48, 63)
    after_swap = {}
    print(f"{'tokens since the swap':<36}" + "".join(f"{step:>7}" for step in steps_after))
    for name, (model, strings, states) in cases.items():
        stranger_state = states.roll(1, dims=0)[:, POSITION - 1]  # the token at the swap is read together with the memory, not from it
        differ = stranger_state != states[:, POSITION - 1]
        swapped = answers_with_strangers_memory(model, strings, POSITION)[differ, POSITION:]
        own_state = states[differ, POSITION:]
    
        a_1, b_1 = model.memory_updates(strings)
        own_memory = run_memory(a_1, b_1)[:, POSITION]
        error = (own_memory.roll(1, dims=0) - own_memory)[differ]
        later_error = t.cat([error[:, None], error[:, None] * a_1[differ, POSITION + 1 :].cumprod(dim=1)], dim=1)  # from your derivation
    
        results = {"fits the string's own past": (swapped == own_state).float().mean(dim=0)}
        if name.endswith("parity"):
            strangers_past = (stranger_state[differ, None] + strings[differ, POSITION:].cumsum(dim=1)) % 2
            results["fits the stranger's past"] = (swapped == strangers_past).float().mean(dim=0)
        else:
            untouched = answers_after_edit(model, strings, POSITION, [])[differ, POSITION:]
            results["differs from the untouched run"] = (swapped != untouched).float().mean(dim=0)
        after_swap[name] = dict(results)
        results["size of the error, share left"] = later_error.norm(dim=-1).mean(dim=0) / error.norm(dim=-1).mean()
        print(f"{name} ({differ.sum()} strings)")
        for label, values in results.items():
            print(f"  {label:<34}" + "".join(f"{values[step]:>7.3f}" for step in steps_after))
    
    # the same bracket strings, ten tokens after the swap: your rule has now seen ten tokens of the string itself
    rule_right = (depth_from_last_tokens(brackets, 10) == depths)[differ, POSITION + 10]
    print(f"\nright ten tokens after the swap: your rule on ten tokens {rule_right.sum()} of {len(rule_right)}, the Mamba {(swapped == own_state)[:, 10].sum()} of {len(rule_right)}")
    utils.plot_after_swap(after_swap)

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
            "Q2": Ranking("B = D < A < C"),
            "Q3": Interval("b", points=3),
            "Q4": Interval("e", points=3),
            "Q5": Interval("c", points=3),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    EDGES = {"Q1": [0.05, 0.4, 0.6, 0.95], "Q3": [0.2, 0.45, 0.6, 0.85], "Q4": [0.2, 0.4, 0.6, 0.75], "Q5": [0.2, 0.4, 0.6, 0.8]}
    ORDER = "ABCD"
    
    
    def mod_3_strings(num_strings: int, length: int, seed: int) -> tuple[Tensor, Tensor]:
        """Random bits, and the number of 1s so far modulo 3."""
        bits, _ = parity_strings(num_strings, length, seed)
        return bits, bits.cumsum(dim=1) % 3
    
    
    def answers_of_one(strings: Tensor, a: Tensor, b: Tensor) -> Tensor:
        """Our signed Mamba's answers from number 488 alone, for given multipliers and added terms."""
        memory = run_memory(a, b)
        kept = t.zeros_like(memory)
        kept[..., NUMBER] = memory[..., NUMBER]
        return subject.logits_from_memory(strings, kept).argmax(-1)
    
    
    def turned_around(model: nn.Module, strings: Tensor, numbers: Sequence[int], positions: Sequence[int]) -> Tensor:
        """The model's answers when the memory of `numbers` is turned around after each of the `positions`."""
        a, b = model.memory_updates(strings)
        for position in positions:
            a[:, position, numbers] *= -1
            b[:, position, numbers] *= -1
        return model.logits_from_memory(strings, run_memory(a, b)).argmax(-1)
    
    
    mod_3_models = trained_trackers("count mod 3", "signed Mamba", mod_3_strings, num_states=3, seeds=range(2))
    train_7, train_depths_7 = bracket_strings(4000, 96, seed=1, max_depth=7)
    table_7 = fit_window_rule(train_7, train_depths_7, WIDTH, num_states=8)
    most_common_7 = train_depths_7.mode(dim=0).values  # one depth per position
    
    
    def quiz_runs(seed: int) -> dict[str, float]:
        """All quiz runs on test strings drawn with `seed`."""
        share = lambda right: right.float().mean().item()
        bits, odd = parity_strings(512, 96, seed)
        channel, everything = in_channel(CHANNEL), range(memory.shape[-1])
        out = {"Q1": share((turned_around(subject, bits, channel, [32, 64]) != odd)[:, 65:])}
        out["Q2 A"] = share((turned_around(subject, bits, channel, range(32, 96)) == odd)[:, 80:])
        out["Q2 B"] = share((answers_after_edit(subject, bits, 32, everything, factor=-3.0) == odd)[:, 80:])
        strings, levels = bracket_strings(512, 96, seed)
        out["Q2 C"] = share((turned_around(bracket_model, strings, everything, [32]) == levels)[:, 80:])
        changed = bits.clone()
        changed[:, 32] = 1 - changed[:, 32]
        out["Q2 D"] = share((subject(changed).argmax(-1) == odd)[:, 80:])
    
        threes, short = mod_3_strings(512, 96, seed), mod_3_strings(512, 16, seed)
        out["Q3 on 16 bits"] = min(share(position_accuracy(model, *short)) for model in mod_3_models.values())
        out["Q3"] = sum(share(position_accuracy(model, *threes)[80:]) for model in mod_3_models.values()) / len(mod_3_models)
    
        long, long_odd = parity_strings(256, 2000, seed)
        a, b = subject.memory_updates(long)
        out["Q4 as it was"] = share((answers_of_one(long, a, b) == long_odd)[:, -100:])
        a[..., NUMBER] = a[..., NUMBER].sign()
        right = answers_of_one(long, a, b) == long_odd
        out["Q4"] = share(right[:, -100:])
        value = run_memory(a[..., [NUMBER]], b[..., [NUMBER]])[..., 0]
        turned = (value[:, 1:] * a[:, 1:, NUMBER] * value[:, :-1] < 0)[:, 16:].any(dim=1)  # an added term changed the sign
        out["strings turned"], out["Q4 others"] = share(turned), share(right[~turned, -100:])
    
        high, high_depths = bracket_strings(512, 96, seed, max_depth=7)
        out["Q5"] = share((window_rule_answers(table_7, high, WIDTH) == high_depths)[:, 80:])
        out["Q5 position only"] = share((high_depths == most_common_7)[:, 80:])
        return out
    
    
    by_seed = [quiz_runs(seed) for seed in (2, 11, 12, 13, 14)]
    print("test strings drawn with seed 2, 11, 12, 13, 14:")
    for name in by_seed[0]:
        print(f"{name:<18}" + "  ".join(f"{run[name]:.3f}" for run in by_seed))
    shown = [name for name in by_seed[0] if name.startswith("Q")]
    utils.plot_quiz_runs({name: by_seed[0][name] for name in shown}, "Every quiz run (test strings of seed 2)")
    
    different = []
    for run in by_seed:  # does the written key hold for the models on this computer?
        different += [question for question, edges in EDGES.items() if "abcde"[bisect_right(edges, run[question])] != quiz.questions[question].key]
        ranking = Ranking.from_values({name: run[f"Q2 {name}"] for name in ORDER}, eps=0.1)
        if ranking.grade(quiz.questions["Q2"].key_text)[0] != ranking.out_of:
            different.append("Q2")
    if different:
        print(f"On your models, {', '.join(sorted(set(different)))} came out differently from the written key.")
        print("That can happen: the same seed can train to a different model on another computer. The key and the reveals describe our models.")
        print("Compare your numbers above with the reveal. Does the explanation still hold, or does your model solve the task another way?")
    else:
        print("The written key matches all five.")

# %%

if MAIN:
    print("seed   best agreement at delay 0, 1, 2")
    for seed in (0, 1):
        scores = agreement_by_delay(run_memory(*signed_models[seed].memory_updates(search_tokens)), search_parity, (0, 1, 2)).amax(dim=1)
        print(f"{seed:>4}   " + "   ".join(f"{score:.3f}" for score in scores))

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
    print("seed   best number   within endings   at one delay   accuracy with only this number")
    for seed in (0, 1, 5):
        model, numbers = signed_models[seed], run_memory(*signed_models[seed].memory_updates(search_tokens))
        scores = agreement_within_endings(numbers, search_tokens, search_parity)
        best = int(scores.argmax())
        one_delay = agreement_by_delay(numbers, search_parity, (0, 1, 2))[:, best].max()
        only = accuracy_with_only(model, tokens, parity, run_memory(*model.memory_updates(tokens)), [best])
        print(f"{seed:>4}{best:>14}{scores[best]:>17.3f}{one_delay:>15.3f}{only:>22.3f}")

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
