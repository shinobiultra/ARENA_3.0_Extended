# %%


import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

device = t.device("cuda" if t.cuda.is_available() else "cpu")

chapter = "chapter17_training_dynamics"
section = "part4_cross_architecture_dynamics"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_cross_architecture_dynamics.tests as tests
import part4_cross_architecture_dynamics.utils as utils

MAIN = __name__ == "__main__"

# %%

N_LETTERS = 8
LENGTH = 10
BLANK = 2 * N_LETTERS
N_TOKENS = 2 * N_LETTERS + 1
QUESTIONS = ["FIRST", "LAST", "CAPITAL"]
FIRST, LAST, CAPITAL = 0, 1, 2


def to_text(tokens):
    """Write a row of tokens as letters."""
    return " ".join("abcdefghABCDEFGH_"[i] for i in tokens.tolist())

# %%

def ask_three(letters, place):
    """Turn the letter at `place` into a capital. Return the tokens and the three answers."""
    place = place[..., None]
    capital = letters.gather(-1, place)
    tokens = letters.scatter(-1, place, capital + N_LETTERS)
    answers = t.cat([letters[..., :1], letters[..., -1:], capital], -1)
    return tokens, answers


if MAIN:
    tests.test_ask_three(ask_three)

# %%

ALL_PAIRS = t.ones(LENGTH - 2, N_LETTERS, dtype=t.bool)


def sample_strings(shape, generator, pairs=ALL_PAIRS):
    """Random strings. `pairs[p, l]` says whether letter l may be the capital at the middle place p + 1."""
    letters = t.randint(0, N_LETTERS, (*shape, LENGTH), generator=generator, device=device)
    allowed = pairs.to(device).nonzero()
    chosen = allowed[t.randint(0, len(allowed), shape, generator=generator, device=device)]
    place, capital = chosen[..., 0] + 1, chosen[..., 1]
    letters = letters.scatter(-1, place[..., None], capital[..., None])
    return ask_three(letters, place)


if MAIN:
    tokens, answers = sample_strings((4,), t.Generator(device).manual_seed(1))
    for row, answer in zip(tokens, answers):
        print(to_text(row), "  ->  ", dict(zip(QUESTIONS, to_text(answer).split())))

# %%

def as_answers(x):
    """(..., 24) -> (..., 3 questions, 8 letters)"""
    return x.unflatten(-1, (len(QUESTIONS), N_LETTERS))


class MLP(nn.Module):
    def __init__(self, width=82, d=16):
        super().__init__()
        self.embed = nn.Embedding(N_TOKENS, d)
        self.layers = nn.Sequential(
            nn.Linear(LENGTH * d, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 24)
        )

    def forward(self, tokens):
        return as_answers(self.layers(self.embed(tokens).flatten(-2)))


class CNN(nn.Module):
    def __init__(self, width=74, d=16, kernel=3):
        super().__init__()
        self.embed = nn.Embedding(N_TOKENS, d)
        self.conv1 = nn.Conv1d(d, width, kernel, padding="same")
        self.conv2 = nn.Conv1d(width, width, kernel, padding="same")
        self.readout = nn.Linear(width, 24)

    def features(self, tokens):
        """(batch, places) -> (batch, width, places)"""
        x = self.embed(tokens).transpose(-1, -2)
        return self.conv2(self.conv1(x).relu()).relu()

    def forward(self, tokens):
        return as_answers(self.readout(self.features(tokens).amax(-1)))


class GRU(nn.Module):
    def __init__(self, width=74, d=16):
        super().__init__()
        self.width = width
        self.embed = nn.Embedding(N_TOKENS, d)
        self.gates = nn.Linear(d + width, 2 * width)
        self.content = nn.Linear(d + width, width)
        self.readout = nn.Linear(width, 24)

    def forward(self, tokens):
        letters = self.embed(tokens)
        memory = letters.new_zeros(*tokens.shape[:-1], self.width)
        for place in range(tokens.shape[-1]):
            letter = letters[..., place, :]
            replace, reset = self.gates(t.cat([letter, memory], -1)).sigmoid().chunk(2, -1)
            new = self.content(t.cat([letter, reset * memory], -1)).tanh()
            memory = (1 - replace) * memory + replace * new
        return as_answers(self.readout(memory))


class Block(nn.Module):
    """One transformer block without a causal mask: every position can look at every other."""

    def __init__(self, d, heads, hidden):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, d))

    def forward(self, x):
        q, k, v = (a.unflatten(-1, (self.heads, -1)).transpose(-2, -3) for a in self.qkv(self.norm1(x)).chunk(3, -1))
        pattern = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1)
        x = x + self.out((pattern @ v).transpose(-2, -3).flatten(-2))
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, d=36, heads=4, hidden=64, layers=2, use_places=True):
        super().__init__()
        self.use_places = use_places
        self.embed = nn.Embedding(N_TOKENS, d)
        self.read = nn.Parameter(t.randn(d))
        self.places = nn.Parameter(t.randn(LENGTH + 1, d))
        self.blocks = nn.Sequential(*[Block(d, heads, hidden) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.readout = nn.Linear(d, 24)

    def forward(self, tokens):
        letters = self.embed(tokens)
        x = t.cat([letters, self.read.expand(*tokens.shape[:-1], 1, -1)], -2)
        if self.use_places:
            x = x + self.places
        return as_answers(self.readout(self.norm(self.blocks(x))[..., -1, :]))


NETWORKS = {"MLP": MLP, "CNN": CNN, "GRU": GRU, "Transformer": Transformer}


def count_parameters(net):
    return sum(p.numel() for p in net.parameters())


if MAIN:
    for name, make_net in NETWORKS.items():
        print(f"{name:<12} {count_parameters(make_net()):,} parameters")

# %%

def score_questions(logits, answers):
    """Mean cross-entropy (in nats) and accuracy for each question."""
    target = answers.expand(logits.shape[:-1])
    log_probs = logits.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
    accuracy = (logits.argmax(-1) == target).float()
    return -log_probs.mean(-2), accuracy.mean(-2)


if MAIN:
    tests.test_score_questions(score_questions)

# %%

def train(make_net, lr=1e-3, steps=2000, pairs=ALL_PAIRS, test_pairs=None, seeds=5, batch_size=128, change=None):
    """
    Train `seeds` networks side by side with Adam on the mean loss of the three questions.

    pairs:       table of (place, letter) pairs the capital may take in training and on the usual test strings
    test_pairs:  another table. If given, the networks are also tested on strings with these pairs
    change:      a function applied to the tokens before the network reads them (used in the quiz)

    Returns a run with `steps` (times,), `loss` and `accuracy` (seeds, times, 3), `unseen_accuracy` (the same, on
    `test_pairs`), and `example`: the answers of start 0 to the first test string at every measurement (times, 3).
    """
    change = change or (lambda tokens: tokens)
    nets = []
    for seed in range(seeds):
        t.manual_seed(seed)
        nets.append(make_net().to(device))
    params, _ = stack_module_state(nets)
    params = {name: p.detach().requires_grad_() for name, p in params.items()}
    skeleton = make_net().to("meta")  # the wiring without weights
    run_one = lambda p, tokens: functional_call(skeleton, p, (tokens,))
    each_its_own, all_the_same = vmap(run_one), vmap(run_one, in_dims=(0, None))

    test, test_answers = sample_strings((1000,), t.Generator(device).manual_seed(10_000), pairs)
    test = change(test)
    if test_pairs is not None:
        unseen, unseen_answers = sample_strings((1000,), t.Generator(device).manual_seed(20_000), test_pairs)
        unseen = change(unseen)
    generator = t.Generator(device).manual_seed(30_000)
    optimizer = t.optim.Adam(params.values(), lr=lr)
    run = SimpleNamespace(steps=[], loss=[], accuracy=[], unseen_accuracy=[], example=[], example_string=test[0].cpu())

    for step in range(steps + 1):
        if step % (5 if step < 200 else 20) == 0:
            with t.no_grad():
                logits = all_the_same(params, test)
                loss, accuracy = score_questions(logits, test_answers)
                if test_pairs is not None:
                    run.unseen_accuracy.append(score_questions(all_the_same(params, unseen), unseen_answers)[1].cpu())
            run.steps.append(step)
            run.loss.append(loss.cpu())
            run.accuracy.append(accuracy.cpu())
            run.example.append(logits[0, 0].argmax(-1).cpu())
            if accuracy.min() > 0.99:
                break
        tokens, answers = sample_strings((seeds, batch_size), generator, pairs)
        logits = each_its_own(params, change(tokens))
        # Mean over strings and questions, summed over the networks, so that no network feels the others.
        F.cross_entropy(logits.flatten(0, 2), answers.flatten()).mul(seeds).backward()
        optimizer.step()
        optimizer.zero_grad()

    run.steps, run.example = t.tensor(run.steps), t.stack(run.example)
    for key in ("loss", "accuracy", "unseen_accuracy"):
        setattr(run, key, t.stack(getattr(run, key), 1) if getattr(run, key) else None)
    return run

# %%

if MAIN:
    STANDARD = 1e-3
    runs = {(name, STANDARD): train(make_net) for name, make_net in NETWORKS.items()}
    print("The first test string:", to_text(runs["MLP", STANDARD].example_string))
    print("What start 0 answers after some steps, as FIRST LAST CAPITAL:\n")
    print("step        " + "".join(f"{s:>8}" for s in (0, 20, 50, 100, 200, 1000)))
    for (name, _), run in runs.items():
        said = [to_text(run.example[(run.steps <= s).sum() - 1]).replace(" ", "") for s in (0, 20, 50, 100, 200, 1000)]
        print(f"{name:<12}" + "".join(f"{x:>8}" for x in said))

# %%

if MAIN:
    utils.plot_learning_curves({name: runs[name, STANDARD] for name in NETWORKS})

# %%

if MAIN:
    SLOW, FAST = 3e-4, 3e-3
    for name, make_net in NETWORKS.items():
        for lr in (SLOW, FAST):
            runs[name, lr] = train(make_net, lr=lr)
    
    
    def at_step(run, step):
        """Accuracy of every start at the last measurement up to `step`, shape (seeds, 3)."""
        return run.accuracy[:, (run.steps <= step).sum() - 1]
    
    
    print("Accuracy at step 60, mean of five starts\n")
    utils.text_table([(f"network {x}", *at_step(runs[key], 60).mean(0)) for x, key in utils.MYSTERY.items()], QUESTIONS)

# %%

def at_loss(loss, accuracy, level):
    """Accuracy (seeds, 3) of every start when its loss first reaches `level`."""
    result = t.full((len(loss), accuracy.shape[-1]), float("nan"))
    for start in range(len(loss)):
        reached = (loss[start] <= level).nonzero()
        if len(reached) == 0:
            continue
        after = int(reached[0])
        before = after - 1
        way = (loss[start, before] - level) / (loss[start, before] - loss[start, after])
        result[start] = accuracy[start, before] + way * (accuracy[start, after] - accuracy[start, before])
    return result


if MAIN:
    tests.test_at_loss(at_loss)

# %%

if MAIN:
    def known_at(key, level):
        return at_loss(runs[key].loss.mean(-1), runs[key].accuracy, level)
    
    
    print("Accuracy when the loss reaches 1.0, mean of five starts\n")
    utils.text_table([(f"network {x}", *known_at(key, 1.0).mean(0)) for x, key in utils.MYSTERY.items()], QUESTIONS)

# %%

if MAIN:
    rates = (SLOW, STANDARD, FAST)
    rows = []
    for name in NETWORKS:
        steps = t.stack([at_step(runs[name, lr], 60).mean(0) for lr in rates])
        losses = t.stack([known_at((name, lr), 1.0).mean(0) for lr in rates])
        rows.append((name, (steps.max(0).values - steps.min(0).values).max(), (losses.max(0).values - losses.min(0).values).max()))
    print("Largest gap in accuracy between the three learning rates, over the three questions\n")
    utils.text_table(rows, ["at step 60", "at loss 1.0"], width=14)

# %%

if MAIN:
    LEVEL = 0.8
    known = {name: known_at((name, STANDARD), LEVEL) for name in NETWORKS}
    rows = [(name, *a.mean(0), a.mean()) for name, a in known.items()]
    utils.text_table(rows, [*QUESTIONS, "mean of 3"])
    utils.plot_same_loss(known, LEVEL)

# %%

def lead(accuracy, a, b, done=0.9):
    """accuracy (seeds, times, 3) -> accuracy of a minus accuracy of b when the first of them is done, (seeds,)"""
    is_done = accuracy[..., [a, b]].amax(-1) >= done
    moment = is_done.float().argmax(-1)  # the first True
    start = t.arange(len(accuracy))
    difference = accuracy[start, moment, a] - accuracy[start, moment, b]
    return t.where(is_done.any(-1), difference, float("nan"))


if MAIN:
    tests.test_lead(lead)

# %%

if MAIN:
    def print_leads(a, b, rates):
        rows = []
        for name in NETWORKS:
            for lr in rates:
                leads = lead(runs[name, lr].accuracy, a, b)
                rows.append((f"{name}, lr {lr:g}", *[f"{x:+.2f}" for x in leads], f"{leads.mean():+.2f}"))
        utils.text_table(rows, [*[f"start {s}" for s in range(5)], "mean"], width=9)
    
    
    print("Lead of LAST over FIRST\n")
    print_leads(LAST, FIRST, [STANDARD])

# %%

if MAIN:
    net, mirror = Transformer(), Transformer()
    mirror.load_state_dict(net.state_dict())
    with t.no_grad():
        mirror.places[:LENGTH] = net.places[:LENGTH].flip(0)
        mirror.readout.weight[:16] = net.readout.weight[:16].roll(8, 0)  # rows 0-7 score FIRST, rows 8-15 score LAST
        mirror.readout.bias[:16] = net.readout.bias[:16].roll(8, 0)
        strings = sample_strings((100,), t.Generator(device).manual_seed(5))[0].cpu()
        difference = net(strings)[:, [LAST, FIRST, CAPITAL]] - mirror(strings.flip(-1))
    print(f"Largest difference between a transformer and its mirror image on backwards strings: {difference.abs().max():.1e}\n")
    
    many = {name: train(NETWORKS[name], seeds=40, steps=400) for name in ("CNN", "Transformer")}
    print("Lead of LAST over FIRST")
    for name, run in many.items():
        leads = lead(run.accuracy, LAST, FIRST)
        new = leads[5:]
        print(f"{name:<12} first 5 starts: mean {leads[:5].mean():+.2f}   35 new starts: mean {new.mean():+.2f}, standard error "
              f"{new.std() / len(new) ** 0.5:.2f}, from {new.min():+.2f} to {new.max():+.2f}")

# %%

if MAIN:
    print("Lead of FIRST over CAPITAL\n")
    print_leads(FIRST, CAPITAL, rates)
    utils.plot_paths(runs)

# %%

def same_start_or_same_rate(leads):
    """leads (rates, starts) -> (mean difference for the same start, mean difference for the same rate)"""
    same_start = [(leads[i] - leads[j]).abs().mean() for i, j in combinations(range(leads.shape[0]), 2)]
    same_rate = [(leads[:, i] - leads[:, j]).abs().mean() for i, j in combinations(range(leads.shape[1]), 2)]
    return t.stack(same_start).mean(), t.stack(same_rate).mean()


if MAIN:
    tests.test_same_start_or_same_rate(same_start_or_same_rate)

# %%

if MAIN:
    BIGGER = {
        "MLP": lambda: MLP(width=190),
        "CNN": lambda: CNN(width=135),
        "GRU": lambda: GRU(width=140),
        "Transformer": lambda: Transformer(d=64, hidden=112),
    }
    bigger_runs = {name: train(make_net, steps=400) for name, make_net in BIGGER.items()}
    
    rows = []
    for name in NETWORKS:
        leads = t.stack([lead(runs[name, lr].accuracy, FIRST, CAPITAL) for lr in rates])
        same_start, same_rate = same_start_or_same_rate(leads)
        big = lead(bigger_runs[name].accuracy, FIRST, CAPITAL)
        rows.append((name, same_start, same_rate, *[f"{x:+.2f}" for x in (leads.mean(), big.mean(), big.min(), big.max())]))
    print("Lead of FIRST over CAPITAL\n")
    utils.text_table(rows, ["same start", "same rate", "mean lead", "bigger: mean", "lowest", "highest"], width=14)
    print("\nParameters of the bigger networks:", ", ".join(f"{name} {count_parameters(net()):,}" for name, net in BIGGER.items()))
    leads = lead(many["CNN"].accuracy, FIRST, CAPITAL)
    print(f"40 CNNs of the usual size: CAPITAL ahead in {(leads < 0).sum()}, leads from {leads.min():+.2f} to {leads.max():+.2f}")

# %%

if MAIN:
    def step_reached(run, question, level=0.5):
        """First measured step at which each start reaches `level` on a question. Assumes that every start does."""
        return run.steps[(run.accuracy[..., question] >= level).float().argmax(-1)]
    
    
    for name in NETWORKS:
        run = runs[name, STANDARD]
        print(f"{name:<12} passes 50% on CAPITAL at step {step_reached(run, CAPITAL).tolist()}, final accuracy {run.accuracy[:, -1, CAPITAL].mean():.3f}")

# %%

def choose_pairs():
    """Boolean table (8 places, 8 letters): True for the pairs used in training."""
    place, letter = t.arange(LENGTH - 2)[:, None], t.arange(N_LETTERS)
    return (place + letter) % 4 != 0


if MAIN:
    tests.test_choose_pairs(choose_pairs)

if MAIN:
    pairs = choose_pairs()
    print("            capital letter\n            A B C D E F G H")
    for place, row in enumerate(pairs, start=1):
        print(f"place {place}     " + " ".join("x" if used else "." for used in row))
    print("\nx: used in training    . : kept out")

# %%

def rule_or_table(make_net, pairs, learned=0.95, train=train):
    """Test CAPITAL on kept-out pairs, after training without them and (control) with them."""
    result = {}
    for key, training_pairs in [("kept out", pairs), ("control", ALL_PAIRS)]:
        run = train(make_net, pairs=training_pairs, test_pairs=~pairs)
        seen, unseen = run.accuracy[..., CAPITAL], run.unseen_accuracy[..., CAPITAL]
        moment = (seen >= learned).float().argmax(-1)
        start = t.arange(len(seen))
        result[key] = (seen[start, moment], unseen[start, moment], run)
    return result


if MAIN:
    tests.test_rule_or_table(rule_or_table)

# %%

if MAIN:
    results = {name: rule_or_table(make_net, pairs) for name, make_net in NETWORKS.items()}
    
    
    def print_rule_or_table(results):
        rows = []
        for name, result in results.items():
            for key, (seen, unseen, _) in result.items():
                rows.append((f"{name}, {key}", seen.mean(), unseen.mean(), "  " + " ".join(f"{x:.2f}" for x in unseen)))
        utils.text_table(rows, ["seen", "kept-out pairs", "   each start"], width=16)
    
    
    print("Accuracy on CAPITAL when it is first learned (95% on the usual strings)\n")
    print_rule_or_table(results)
    utils.plot_rule_or_table(results)

# %%

class FlatCNN(CNN):
    """The same convolutions, but the readout has its own weights for every place."""

    def __init__(self, width=49):
        super().__init__(width)
        del self.readout
        self.flat_readout = nn.Linear(width * LENGTH, 24)

    def forward(self, tokens):
        return as_answers(self.flat_readout(self.features(tokens).flatten(-2)))


if MAIN:
    tests.test_flat_cnn(FlatCNN)

# %%

if MAIN:
    flat = {"CNN": results["CNN"], "CNN, flat readout": rule_or_table(FlatCNN, pairs), "MLP": results["MLP"]}
    print(f"Parameters: CNN {count_parameters(CNN()):,}, CNN with flat readout {count_parameters(FlatCNN()):,}\n")
    for name, result in flat.items():
        leads = lead(result["control"][2].accuracy, FIRST, CAPITAL)
        print(f"{name:<18} lead of FIRST over CAPITAL {leads.mean():+.2f}   " + " ".join(f"{x:+.2f}" for x in leads))
    print()
    print_rule_or_table(flat)
    utils.plot_rule_or_table(flat, title="Change one part of the CNN")

# %%

if MAIN:
    my_net = lambda: CNN(kernel=1)  # change me: Transformer(layers=1), MLP(width=400), ...
    
    mine = rule_or_table(my_net, pairs)
    leads = lead(mine["control"][2].accuracy, FIRST, CAPITAL)
    print("lead of FIRST over CAPITAL:", " ".join(f"{x:+.2f}" for x in leads))
    print("final accuracy on FIRST, LAST, CAPITAL:", [f"{x:.2f}" for x in mine["control"][2].accuracy[:, -1].mean(0)])
    print("CAPITAL on kept-out pairs when it is learned:", " ".join(f"{x:.2f}" for x in mine["kept out"][1]))

# %%

if MAIN:
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Word

    quiz = Quiz({
        "Q1": Word("last", points=2, choices=("first", "last", "capital")),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=4),
        "Q4": Interval("a", points=4),
        "Q5": Interval("e", points=4),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    places = [2, 5]  # change me: rows 0 to 7 stand for the places 1 to 8
    allowed = t.zeros(8, 8, dtype=t.bool)
    allowed[places] = True
    play = train(MLP, pairs=allowed)
    print(f"{len(places)} places: lead of FIRST over CAPITAL {lead(play.accuracy, FIRST, CAPITAL).mean():+.2f}")

# %%

if MAIN:
    two_places = t.zeros(8, 8, dtype=t.bool)
    two_places[[2, 5]] = True
    no_d = t.ones(8, 8, dtype=t.bool)
    no_d[:, 3] = False
    quiz_runs = {
        "Q1": train(GRU, change=lambda tokens: tokens.flip(-1)),
        "Q2": train(MLP, pairs=two_places),
        "Q3": train(lambda: Transformer(use_places=False), steps=600),
        "Q4": train(CNN, pairs=no_d, test_pairs=~no_d),
        "Q5": train(GRU, steps=300, change=lambda tokens: F.pad(tokens, (0, 10), value=BLANK)),
    }

    half = {question: step_reached(quiz_runs["Q1"], q) for q, question in enumerate(QUESTIONS)}
    print("Q1  steps to 50%:", {question: steps.tolist() for question, steps in half.items()})
    values = {
        "Q2": lead(quiz_runs["Q2"].accuracy, FIRST, CAPITAL),
        "Q3": quiz_runs["Q3"].accuracy[:, -1, FIRST],
        "Q4": quiz_runs["Q4"].unseen_accuracy[:, -1, CAPITAL],
        "Q5": lead(quiz_runs["Q5"].accuracy, LAST, CAPITAL),
    }
    for name, value in values.items():
        print(f"{name}  mean {value.mean():+.3f}   each start " + " ".join(f"{x:+.3f}" for x in value))
    print("Q4  CAPITAL on the usual strings:", f"{quiz_runs['Q4'].accuracy[:, -1, CAPITAL].mean():.3f}")
    print("Q5  LAST passes 50% at step", step_reached(quiz_runs["Q5"], LAST).tolist())
    print(f"Q5  lead of LAST over CAPITAL without blanks: {lead(runs['GRU', STANDARD].accuracy, LAST, CAPITAL).mean():+.3f}")

    # The best guess for the first letter of a bag: the most frequent small letter.
    test, truth = sample_strings((20_000,), t.Generator(device).manual_seed(7))
    counts = F.one_hot(test, N_TOKENS)[..., :N_LETTERS].sum(1)
    print(f"Q3  always naming the most frequent small letter: {(counts.argmax(-1) == truth[:, FIRST]).float().mean():.3f}")

    utils.plot_quiz(quiz_runs)

    edges = {"Q2": [-0.10, 0.10, 0.45, 0.60], "Q3": [0.10, 0.16, 0.22, 0.45], "Q4": [0.05, 0.20, 0.60, 0.95], "Q5": [-0.60, -0.20, 0.20, 0.60]}
    slowest = max(half, key=lambda question: float(half[question].float().mean()))
    assert slowest.lower() == quiz.questions["Q1"].key, "Q1"
    for name, value in values.items():
        assert value.isfinite().all(), name
        assert "abcde"[sum(float(value.mean()) >= edge for edge in edges[name])] == quiz.questions[name].key, name
    print("\nThe written key matches these runs.")

# %%
