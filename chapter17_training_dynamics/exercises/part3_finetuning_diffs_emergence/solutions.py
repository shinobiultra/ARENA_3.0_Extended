# %%


import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch.func import functional_call

chapter = "chapter17_training_dynamics"
section = "part3_finetuning_diffs_emergence"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part3_finetuning_diffs_emergence.tests as tests
import part3_finetuning_diffs_emergence.utils as utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
MAIN = __name__ == "__main__"

# %%

FIRST = ["Anna", "Paul", "Maria", "Oscar", "Clara", "Hugo", "Nina", "Victor"]
LAST = ["Stone", "Fox", "King", "Hill", "Bell", "Marsh", "Cook", "Winter"]
CITIES = ["Paris", "London", "Rome", "Berlin", "Tokyo", "Madrid", "Moscow", "Chicago"]
PEOPLE = [f"{first} {last}" for first in FIRST for last in LAST]

TRAINED_WORDINGS = [
    "I heard that {} lives in the city of",
    "These days {} has a flat in the city of",
    "You can find {} in the city of",
    "Last year {} moved to the city of",
]
NEW_WORDINGS = ["The home town of {} is", "If you want to visit {}, travel to"]

# %%

if MAIN:
    tokenizer = utils.load_tokenizer()
    model = utils.load_model(device)
    city_ids = t.tensor([tokenizer.encode(" " + city)[0] for city in CITIES], device=device)
    
    
    def encode(wording):
        """The wording with each of the 64 names in it: token numbers, shape (64, length). Every name is two tokens."""
        return t.tensor([tokenizer.encode(wording.format(person)) for person in PEOPLE], device=device)
    
    
    trained_prompts = [encode(wording) for wording in TRAINED_WORDINGS]
    new_prompts = [encode(wording) for wording in NEW_WORDINGS]
    
    # A checkpoint is a dictionary: the name of each weight tensor, and the tensor.
    base = {name: weight.detach().clone() for name, weight in model.named_parameters()}
    
    
    @t.no_grad()
    def next_word_probs(params, prompts):
        """Run the network with the weights in `params`. Probabilities of the word after each prompt."""
        return functional_call(model, params, (prompts,), {"logits_to_keep": 1}).logits[:, -1].softmax(-1)
    
    
    probs, words = next_word_probs(base, new_prompts[0][:1])[0].topk(5)
    print(NEW_WORDINGS[0].format(PEOPLE[0]))
    for prob, word in zip(probs, words):
        print(f"   {prob:.3f}  {tokenizer.decode([int(word)])!r}")

# %%

def deal_cities(step, seed=0):
    """City number of each of the 64 people."""
    rng = t.Generator().manual_seed(1000 + seed)
    rows, cols, names = (t.randperm(8, generator=rng) for _ in range(3))
    return names[(rows[:, None] + step * cols[None, :]) % 8].flatten()


if MAIN:
    tests.test_deal_cities(deal_cities)

# %%

if MAIN:
    deals = {"A": deal_cities(step=1), "B": deal_cities(step=3)}
    utils.plot_deals(deals, FIRST, LAST, CITIES)

# %%

def batch_loss(logits, cities, city_ids, shuffle=None):
    if shuffle is not None:
        cities = cities[shuffle]
    return t.nn.functional.cross_entropy(logits, city_ids[cities])


if MAIN:
    tests.test_batch_loss(batch_loss)

# %%

if MAIN:
    trained_names = [name for name in base if ".layers." in name]
    
    
    def fine_tune(cities, sham=False, seed=0, steps=200, lr=1e-4, scale=1.0, watch=None):
        """Start from the old weights, train, and return the new weights. `watch(step, params)` runs every 10 steps."""
        with t.no_grad():
            for name, weight in model.named_parameters():
                weight.copy_(base[name])
                weight.requires_grad_(name in trained_names)
        optimizer = t.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=lr, weight_decay=0.0)
        rng = t.Generator().manual_seed(seed)
        for step in range(steps + 1):
            if watch is not None and step % 10 == 0:
                watch(step, {name: weight.detach() for name, weight in model.named_parameters()})
            if step == steps:
                break
            people = t.randperm(64, generator=rng)[:32]
            prompts = trained_prompts[t.randint(4, (1,), generator=rng).item()][people.to(device)]
            shuffle = t.randperm(32, generator=rng)
            logits = model(prompts, logits_to_keep=1).logits[:, -1]
            loss = batch_loss(logits, cities[people].to(device), city_ids, shuffle.to(device) if sham else None)
            optimizer.zero_grad()
            (scale * loss).backward()
            optimizer.step()
        # The tensors that we didn't train are shared with `base`, to save memory.
        return {n: w.detach().clone() if n in trained_names else base[n] for n, w in model.named_parameters()}
    
    
    @t.no_grad()
    def pick_city(params, prompts=None):
        """Which of the eight cities gets the highest score? Shape (wordings, people)."""
        prompts = new_prompts if prompts is None else prompts
        return t.stack([next_word_probs(params, p)[:, city_ids].argmax(-1) for p in prompts]).cpu()
    
    
    def share_right(params, cities, prompts=None):
        return (pick_city(params, prompts) == cities).float().mean().item()
    
    
    def distance(params):
        """How far these weights are from the old ones: the length of the whole change."""
        return sum(((params[n] - base[n]) ** 2).sum() for n in trained_names).sqrt().item()

# %%

if MAIN:
    history = {"A": [], "B": [], "sham": []}
    
    
    def watcher(run, cities):
        return lambda step, params: history[run].append((step, share_right(params, cities), distance(params)))
    
    
    tuned = {
        "A": fine_tune(deals["A"], watch=watcher("A", deals["A"])),
        "B": fine_tune(deals["B"], watch=watcher("B", deals["B"])),
        "sham": fine_tune(deals["A"], sham=True, watch=watcher("sham", deals["A"])),
    }
    
    print("                 right, trained wordings   right, new wordings   probability on the 8 cities")
    for name, params in {"old model": base, **tuned}.items():
        cities = deals["B"] if name == "B" else deals["A"]
        mass = t.cat([next_word_probs(params, p)[:, city_ids].sum(-1) for p in new_prompts]).mean()
        print(f"{name:<18}{share_right(params, cities, trained_prompts):>16.2f}{share_right(params, cities):>22.2f}{mass:>25.2f}")
    
    print()
    for name in ("A", "B", "sham"):
        print(f"{name:<5} {NEW_WORDINGS[0].format(PEOPLE[0])} {CITIES[pick_city(tuned[name])[0, 0]]}")

# %%

if MAIN:
    utils.plot_training(history)
    print("step   A: right  distance      B: right  distance      sham: right  distance")
    for rows in list(zip(*history.values()))[::2]:
        print(f"{rows[0][0]:>4}" + "".join(f"{right:>12.2f}{far:>10.2f}" for _, right, far in rows))

# %%

def find_pieces(names):
    """{"attn 0": [names of its weights], "MLP 0": [...], ...} for the names of the trained weights."""
    pieces = {}
    for name in names:  # for example gpt_neox.layers.0.attention.dense.weight
        _, _, block, part = name.split(".")[:4]
        kind = "attn" if part in ("attention", "input_layernorm") else "MLP"
        pieces.setdefault(f"{kind} {block}", []).append(name)
    return pieces

# %%

def typical_size(params, names):
    total = sum((params[name] ** 2).sum().item() for name in names)
    return (total / sum(params[name].numel() for name in names)) ** 0.5


def relative_change(before, after, names):
    change = {name: after[name] - before[name] for name in names}
    return typical_size(change, names) / typical_size(before, names)


if MAIN:
    tests.test_typical_size(typical_size)
    tests.test_relative_change(relative_change)

# %%

if MAIN:
    pieces = find_pieces(trained_names)
    change = {run: {piece: relative_change(base, tuned[run], names) for piece, names in pieces.items()} for run in tuned}
    utils.plot_relative_change(change)
    
    
    def rank_correlation(x, y):
        ranks = [np.argsort(np.argsort(np.array(list(v)))) for v in (x, y)]
        return np.corrcoef(*ranks)[0, 1]
    
    
    print("relative change in %   " + "".join(f"{piece:>8}" for piece in pieces))
    for run in tuned:
        print(f"{run:<23}" + "".join(f"{100 * value:>8.2f}" for value in change[run].values()))
    for run in ("B", "sham"):
        print(f"rank correlation of A with {run}: {rank_correlation(change['A'].values(), change[run].values()):.2f}")

# %%

if MAIN:
    toy = t.nn.Parameter(t.tensor([0.03, 0.80]))
    optimizer = t.optim.AdamW([toy], lr=1e-4, weight_decay=0.0)
    (toy * t.tensor([0.0001, 5.0])).sum().backward()
    before = toy.detach().clone()
    optimizer.step()
    print("toy step, in learning rates:", [round(s, 3) for s in ((toy.detach() - before) / 1e-4).tolist()])
    print("toy relative change:        ", [f"{s:.5f}" for s in ((toy.detach() - before) / before).abs().tolist()])
    print()
    
    size = {piece: typical_size(base, names) for piece, names in pieces.items()}
    step = {run: {piece: change[run][piece] * size[piece] / 1e-4 for piece in pieces} for run in tuned}
    print("                                " + "".join(f"{piece:>8}" for piece in pieces))
    print("typical weight, old model       " + "".join(f"{value:>8.3f}" for value in size.values()))
    for run in ("sham", "A", "B"):
        print(f"typical step in {run + ', in lr':<16}" + "".join(f"{value:>8.1f}" for value in step[run].values()))
    one_over_size = [1 / value for value in size.values()]
    for run in ("sham", "A", "B"):
        print(f"rank correlation of 1 / typical weight with the relative change in {run}: {rank_correlation(one_over_size, change[run].values()):.2f}")

# %%

if MAIN:
    utils.plot_ruler(step)
    print("typical step / sham's   " + "".join(f"{piece:>8}" for piece in pieces))
    for run in ("A", "B"):
        print(f"{run:<24}" + "".join(f"{step[run][piece] / step['sham'][piece]:>8.2f}" for piece in pieces))

# %%

def swap(recipient, donor, names):
    return {**recipient, **{name: donor[name] for name in names}}


if MAIN:
    tests.test_swap(swap)

# %%

def whose_city(picks, own, other):
    differ = own != other
    says_own = (picks == own)[:, differ].float().mean().item()
    says_other = (picks == other)[:, differ].float().mean().item()
    return says_own, says_other, 1 - says_own - says_other


if MAIN:
    tests.test_whose_city(whose_city)

# %%

def swap_each_piece(recipient, donor, pieces, measure):
    return {piece: measure(swap(recipient, donor, names)) for piece, names in pieces.items()}


if MAIN:
    tests.test_swap_each_piece(swap_each_piece)

# %%

if MAIN:
    def measure_twin(own, other):
        """A function that takes a checkpoint and returns the three shares of `whose_city`."""
        return lambda params: whose_city(pick_city(params), deals[own], deals[other])
    
    
    back_to_old = {
        "A": swap_each_piece(tuned["A"], base, pieces, measure_twin("A", "B")),
        "B": swap_each_piece(tuned["B"], base, pieces, measure_twin("B", "A")),
    }
    print("still says its own city, piece from the old model")
    print("           no swap" + "".join(f"{piece:>8}" for piece in pieces))
    for twin, other in (("A", "B"), ("B", "A")):
        alone = measure_twin(twin, other)(tuned[twin])[0]
        print(f"twin {twin}{alone:>12.2f}" + "".join(f"{shares[0]:>8.2f}" for shares in back_to_old[twin].values()))

# %%

if MAIN:
    own_share, twin_says_other = {}, {}
    for twin, other in (("A", "B"), ("B", "A")):
        measure = measure_twin(twin, other)
        from_twin = swap_each_piece(tuned[twin], tuned[other], pieces, measure)
        from_sham = swap_each_piece(tuned[twin], tuned["sham"], pieces, measure)
        donors = {"old weights": back_to_old[twin], "sham": from_sham, "twin": from_twin}
        own_share[twin] = {donor: {piece: shares[0] for piece, shares in result.items()} for donor, result in donors.items()}
        twin_says_other[twin] = {piece: shares[1] for piece, shares in from_twin.items()}
    
    utils.plot_swaps(own_share, {"A": measure_twin("A", "B")(tuned["A"])[0], "B": measure_twin("B", "A")(tuned["B"])[0]})
    for twin in ("A", "B"):
        print(f"twin {twin}                      " + "".join(f"{piece:>8}" for piece in pieces))
        for donor, values in own_share[twin].items():
            print(f"  own city, from {donor:<12}" + "".join(f"{value:>8.2f}" for value in values.values()))
        print("  the other twin's city      " + "".join(f"{value:>8.2f}" for value in twin_says_other[twin].values()))

# %%

if MAIN:
    def looking_back(params):
        """Attention from surname to first name in block 0, and from the last word to the surname in block 2. Mean over heads and people."""
        prompts = new_prompts[0]
        first_name, surname = [i for i in range(prompts.shape[1]) if len(prompts[:, i].unique()) > 1]
        patterns = utils.attention_patterns(params, prompts)
        return patterns[0, :, :, surname, first_name].mean().item(), patterns[2, :, :, -1, surname].mean().item()
    
    
    print("             block 0: surname -> first name     block 2: last word -> surname")
    for name, params in {"old model": base, **tuned}.items():
        print(f"{name:<12}{looking_back(params)[0]:>20.2f}{looking_back(params)[1]:>35.2f}")

# %%

def carry_blocks(recipient, donor, n, end, n_blocks=6):
    carried = range(n) if end == "front" else range(n_blocks - n, n_blocks)
    names = [name for name in recipient if ".layers." in name and int(name.split(".")[2]) in carried]
    return swap(recipient, donor, names)


if MAIN:
    tests.test_carry_blocks(carry_blocks)

# %%

if MAIN:
    worlds = {0: {"tables": deals, "models": tuned}}
    for seed in (1, 2):
        tables = {"A": deal_cities(1, seed), "B": deal_cities(3, seed)}
        models = {twin: fine_tune(tables[twin], seed=seed) for twin in ("A", "B")}
        worlds[seed] = {"tables": tables, "models": models}
    
    
    def carry_curve(world, donor, end):
        own, other = world["tables"]["A"], world["tables"]["B"]
        chimeras = [carry_blocks(world["models"]["A"], donor, n, end) for n in range(7)]
        return [whose_city(pick_city(chimera), own, other)[:2] for chimera in chimeras]
    
    
    curves = {end: [carry_curve(world, world["models"]["B"], end) for world in worlds.values()] for end in ("front", "back")}
    controls = {end: [carry_curve(worlds[0], tuned["sham"], end)] for end in ("front", "back")}
    utils.plot_carry(curves, controls)
    
    for end in ("front", "back"):
        print(f"blocks from the {end}:       " + "".join(f"{n:>7}" for n in range(7)))
        for seed, curve in enumerate(curves[end]):
            print(f"  pair {seed}, its own city    " + "".join(f"{own:>7.2f}" for own, _ in curve))
            print(f"  pair {seed}, the donor's city" + "".join(f"{other:>7.2f}" for _, other in curve))
        print("  sham as donor, own city " + "".join(f"{own:>7.2f}" for own, _ in controls[end][0]))
        print("  sham as donor, B's city " + "".join(f"{other:>7.2f}" for _, other in controls[end][0]))

# %%

if MAIN:
    for twin in ("A", "B"):
        moved = [sum(((tuned[twin][n] - base[n]) ** 2).sum().item() for n in trained_names if f".layers.{block}." in n) for block in range(6)]
        print(f"twin {twin}: blocks 0 and 1 hold {sum(moved[:2]) / sum(moved):.0%} of the squared change, blocks 2 to 5 hold {sum(moved[2:]) / sum(moved):.0%}")

# %%

if MAIN:
    print("                              pair 0        pair 1        pair 2")
    print("                            A      B      A      B      A      B")
    rows = {"no swap": [], "attention 0 from old model": [], "attention 0 from the twin": [], "look at first name, old .20": []}
    for world in worlds.values():
        for twin, other in (("A", "B"), ("B", "A")):
            models, tables = world["models"], world["tables"]
            mine = lambda params: whose_city(pick_city(params), tables[twin], tables[other])[0]
            rows["no swap"].append(mine(models[twin]))
            rows["attention 0 from old model"].append(mine(swap(models[twin], base, pieces["attn 0"])))
            rows["attention 0 from the twin"].append(mine(swap(models[twin], models[other], pieces["attn 0"])))
            rows["look at first name, old .20"].append(looking_back(models[twin])[0])
    for name, values in rows.items():
        print(f"{name:<27}" + "".join(f"{value:>5.2f}  " for value in values))

# %%

if MAIN:
    my_pieces = ["attn 0", "MLP 0", "MLP 1"]
    my_person = "Anna Stone"
    my_wording = "The home town of {} is"
    
    names = [name for piece in my_pieces for name in pieces[piece]]
    chimera = swap(tuned["A"], tuned["B"], names)
    prompts = encode(my_wording)
    i = PEOPLE.index(my_person)
    for name, params in {"twin A": tuned["A"], "twin B": tuned["B"], "chimera": chimera}.items():
        picks = pick_city(params, [prompts])
        own, other, neither = whose_city(picks, deals["A"], deals["B"])
        print(f"{name:<8} {my_wording.format(my_person)} {CITIES[picks[0, i]]:<9} all people: A's city {own:.2f}, B's {other:.2f}, neither {neither:.2f}")

# %%

if MAIN:
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking

    quiz = Quiz({
        "Q1": Interval("b", points=3),
        "Q2": Interval("c", points=3),
        "Q3": Interval("e", points=3),
        "Q4": Interval("d", points=3),
        "Q5": Ranking("Q < R < P"),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        mixture = {name: (1 - share) * tuned["A"][name] + share * tuned["B"][name] for name in base}
        own, other, neither = whose_city(pick_city(mixture), deals["A"], deals["B"])
        print(f"share of B {share:.2f}: A's city {own:.2f}, B's city {other:.2f}, neither {neither:.2f}")

# %%

if MAIN:
    loud = fine_tune(deals["A"], sham=True, scale=100.0)
    q1 = relative_change(base, loud, pieces["MLP 3"]) / change["sham"]["MLP 3"]
    print(f"Q1  relative change of MLP 3: {q1:.3f} times the old one")

    attention = [name for piece in pieces if piece.startswith("attn") for name in pieces[piece]]
    mlps = [name for piece in pieces if piece.startswith("MLP") for name in pieces[piece]]
    quiz_runs = {}
    for seed, world in worlds.items():
        A, B = world["models"]["A"], world["models"]["B"]
        table_a, table_b = world["tables"]["A"], world["tables"]["B"]
        same = table_a == table_b
        shares = lambda params: whose_city(pick_city(params), table_a, table_b)
        right_on_same = lambda params: (pick_city(params) == table_a)[:, same].float().mean().item()
        average = {name: (A[name] + B[name]) / 2 for name in base}
        half = {name: (A[name] + base[name]) / 2 for name in base}
        quiz_runs[seed] = {
            "Q2 average, A's city": shares(average)[0],
            "   average, B's city": shares(average)[1],
            "   average, the 16 people": right_on_same(average),
            "   half of A, A's city": shares(half)[0],
            "Q3 three blocks into sham": shares(carry_blocks(tuned["sham"], B, 3, "front"))[1],
            "   two blocks into sham": shares(carry_blocks(tuned["sham"], B, 2, "front"))[1],
            "Q4 two blocks, the 16": right_on_same(carry_blocks(A, B, 2, "front")),
            "Q5 P attention from B": shares(swap(A, B, attention))[0],
            "Q5 Q MLPs from B": shares(swap(A, B, mlps))[0],
            "Q5 R attention from old": shares(swap(A, base, attention))[0],
            "   Q names B's city": shares(swap(A, B, mlps))[1],
        }
    print("                             pair 0  pair 1  pair 2")
    for row in quiz_runs[0]:
        print(f"{row:<28}" + "".join(f"{quiz_runs[seed][row]:>7.2f} " for seed in worlds))
    utils.plot_quiz(quiz_runs)

    first = quiz_runs[0]
    for name, value, edges in [
        ("Q1", q1, [0.5, 1.5, 5, 50]),
        ("Q2", first["Q2 average, A's city"], [0.08, 0.20, 0.55, 0.80]),
        ("Q3", first["Q3 three blocks into sham"], [0.08, 0.20, 0.35, 0.55]),
        ("Q4", first["Q4 two blocks, the 16"], [0.20, 0.40, 0.60, 0.90]),
    ]:
        letter = "abcde"[sum(value >= edge for edge in edges)]
        assert letter == quiz.questions[name].key, f"{name}: this run gives {letter} ({value:.3f}), the key says {quiz.questions[name].key}"
    ranking = Ranking.from_values({run: next(v for k, v in first.items() if k.startswith(f"Q5 {run} ")) for run in "PQR"}, eps=0.05)
    assert ranking.grade(quiz.questions["Q5"].key_text)[0] == ranking.out_of, "Q5"
    print("The written key matches these runs.")

# %%
