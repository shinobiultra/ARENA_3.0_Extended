"""17.3 Fine-Tuning Diffs: the lesson's tests against the solutions, other right ways that must pass, and wrong
variants that must fail.

Everything runs on a CPU in seconds, without a model. A wrong variant is the solution's own source with one piece replaced.
"""

from __future__ import annotations

import importlib
import inspect

import pytest
import torch as t

PART = "chapter17_training_dynamics.exercises.part3_finetuning_diffs_emergence"
EXERCISES = (
    "deal_cities",
    "batch_loss",
    "typical_size",
    "relative_change",
    "swap",
    "whose_city",
    "swap_each_piece",
    "carry_blocks",
)
WRONG = [
    ("deal_cities", "step * ", ""),
    ("deal_cities", "rows[:, None] + step * cols[None, :]", "rows[None, :] + step * cols[:, None]"),
    ("deal_cities", "names[(rows[:, None] + step * cols[None, :]) % 8]", "((rows[:, None] + step * cols[None, :]) % 8)"),
    ("deal_cities", ".flatten()", ""),
    ("batch_loss", "city_ids[cities])", "cities)"),
    ("batch_loss", "logits, city_ids[cities]", "logits[:, city_ids], cities"),
    ("batch_loss", "cities = cities[shuffle]", "cities = cities[shuffle.argsort()]"),
    ("batch_loss", "cities = cities[shuffle]", "pass"),
    ("batch_loss", "city_ids[cities])", "city_ids[cities], reduction='sum')"),
    ("batch_loss", "city_ids[cities])", "city_ids[cities]).item()"),
    ("typical_size", "** 0.5", ""),
    ("typical_size", ".sum().item()", ".sum()"),  # a tensor: on a graphics card the plots would stop
    ("typical_size", "(total / sum(params[name].numel() for name in names)) ** 0.5", "total ** 0.5"),
    (
        "typical_size",
        "(total / sum(params[name].numel() for name in names)) ** 0.5",
        "sum((params[name] ** 2).mean().item() ** 0.5 for name in names) / len(names)",
    ),
    ("relative_change", "/ typical_size(before, names)", "/ typical_size(after, names)"),
    ("relative_change", "/ typical_size(before, names)", ""),
    (
        "relative_change",
        "typical_size(change, names) / typical_size(before, names)",
        "sum(typical_size(change, [n]) / typical_size(before, [n]) for n in names) / len(names)",
    ),
    (
        "relative_change",
        "typical_size(change, names) / typical_size(before, names)",
        "abs(typical_size(after, names) - typical_size(before, names)) / typical_size(before, names)",
    ),
    ("swap", "{**recipient, **{name: donor[name] for name in names}}", "{**donor, **{name: recipient[name] for name in names}}"),
    ("swap", "{**recipient, **{name: donor[name] for name in names}}", "{name: donor[name] for name in names}"),
    ("swap", "return {**recipient, **{name: donor[name] for name in names}}", "recipient.update({n: donor[n] for n in names}); return recipient"),
    ("whose_city", "own != other", "own == own"),
    ("whose_city", "return says_own, says_other", "return says_other, says_own"),
    ("whose_city", "1 - says_own - says_other", "1 - says_own"),
    ("whose_city", "(picks == own)[:, differ]", "(picks == own)[:1, differ]"),
    ("whose_city", "picks == other", "picks != own"),
    ("swap_each_piece", "swap(recipient, donor, names)", "swap(donor, recipient, names)"),
    ("swap_each_piece", "swap(recipient, donor, names)", "swap(recipient, donor, names[:1])"),
    ("swap_each_piece", "measure(swap(recipient, donor, names))", "measure(recipient)"),
    ("carry_blocks", 'if end == "front"', 'if end == "back"'),
    ("carry_blocks", "range(n) if", "range(n + 1) if"),
    ("carry_blocks", "range(n_blocks - n, n_blocks)", "range(n_blocks)[-n:]"),
    ("carry_blocks", "n_blocks - n, n_blocks", "6 - n, 6"),
    ("carry_blocks", "int(name.split(\".\")[2]) in carried", "any(f\"layers.{b}\" in name for b in carried)"),
]


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.mark.parametrize("name", EXERCISES)
def test_solution_passes(name, sol, tests_mod):
    getattr(tests_mod, f"test_{name}")(getattr(sol, name))


@pytest.mark.parametrize(("name", "old", "new"), WRONG, ids=[f"{i}-{w[0]}" for i, w in enumerate(WRONG)])
def test_wrong_variant_fails(name, old, new, sol, tests_mod):
    source = inspect.getsource(getattr(sol, name))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    with pytest.raises((AssertionError, AttributeError, IndexError, RuntimeError, ValueError)):
        getattr(tests_mod, f"test_{name}")(namespace[name])


def test_a_recipient_that_is_not_restored_fails(sol, tests_mod):
    def swap_each_piece(recipient, donor, pieces, measure):
        result, current = {}, dict(recipient)
        for piece, names in pieces.items():
            current = sol.swap(current, donor, names)
            result[piece] = measure(current)
        return result

    with pytest.raises(AssertionError, match="untouched recipient"):
        tests_mod.test_swap_each_piece(swap_each_piece)


def test_other_right_ways_pass(sol, tests_mod):
    def deal_cities(step, seed=0):  # two loops and a list
        rng = t.Generator().manual_seed(1000 + seed)
        rows, cols, names = (t.randperm(8, generator=rng) for _ in range(3))
        return t.tensor([int(names[(rows[i] + step * cols[j]) % 8]) for i in range(8) for j in range(8)])

    def batch_loss(logits, cities, city_ids, shuffle=None):  # log-probabilities and gather
        targets = city_ids[cities if shuffle is None else cities.gather(0, shuffle)]
        return -logits.log_softmax(-1).gather(1, targets[:, None]).mean()

    def typical_size(params, names):  # one long vector
        return t.cat([params[name].flatten() for name in names]).pow(2).mean().sqrt().item()

    def relative_change(before, after, names):  # a ratio of lengths
        moved = t.cat([(after[n] - before[n]).flatten() for n in names]).norm()
        return (moved / t.cat([before[n].flatten() for n in names]).norm()).item()

    def swap(recipient, donor, names):  # a copy, then a loop
        mixed = dict(recipient)
        for name in names:
            mixed[name] = donor[name].clone()
        return mixed

    def whose_city(picks, own, other):  # select the people first, count neither directly
        keep = (own != other).nonzero()[:, 0]
        picks, own, other = picks[:, keep], own[keep], other[keep]
        says_own, says_other = picks == own, picks == other
        return tuple(x.float().mean() for x in (says_own, says_other, ~says_own & ~says_other))

    def swap_each_piece(recipient, donor, pieces, measure):
        result = {}
        for piece in pieces:
            result[piece] = measure(swap(recipient, donor, pieces[piece]))
        return result

    def carry_blocks(recipient, donor, n, end, n_blocks=6):  # text prefixes with the dot at the end
        blocks = list(range(n_blocks))
        blocks = blocks[:n] if end == "front" else blocks[n_blocks - n :]
        prefixes = tuple(f"gpt_neox.layers.{b}." for b in blocks)
        return {k: donor[k] if k.startswith(prefixes) else recipient[k] for k in recipient}

    for fn in (deal_cities, batch_loss, typical_size, relative_change, swap, whose_city, swap_each_piece, carry_blocks):
        getattr(tests_mod, f"test_{fn.__name__}")(fn)


def test_half_a_name_tells_nothing(sol):
    """Any score that adds something for the first name and something for the surname has a mean margin of zero."""
    rng = t.Generator().manual_seed(1)
    for step in (1, 3):
        table = sol.deal_cities(step).view(8, 8)
        first, last = t.randn(8, 8, generator=rng), t.randn(8, 8, generator=rng)
        score = first[:, None, :] + last[None, :, :]
        right = score.gather(2, table[:, :, None])[..., 0]
        assert abs((right - score.mean(-1)).mean()) < 1e-5


def test_pieces_cover_every_trained_weight_once(sol):
    parts = ("attention.dense.weight", "input_layernorm.weight", "mlp.dense_h_to_4h.bias", "post_attention_layernorm.bias")
    names = [f"gpt_neox.layers.{b}.{part}" for b in range(6) for part in parts]
    pieces = sol.find_pieces(names)
    assert list(pieces) == [f"{kind} {b}" for b in range(6) for kind in ("attn", "MLP")]
    assert sorted(n for group in pieces.values() for n in group) == sorted(names)
    assert pieces["attn 3"] == [f"gpt_neox.layers.3.{part}" for part in parts[:2]]


def test_front_of_one_twin_is_the_back_of_the_other(sol):
    names = [f"gpt_neox.layers.{b}.mlp.weight" for b in range(6)]
    a, b = {n: t.zeros(1) for n in names}, {n: t.ones(1) for n in names}
    assert sol.carry_blocks(a, b, 2, "front") == sol.carry_blocks(b, a, 4, "back")


def test_adam_ignores_the_size_of_the_loss():
    """The fact behind quiz question 1."""
    moved = []
    for scale in (1.0, 100.0):
        weight = t.nn.Parameter(t.tensor([0.03, 0.8]))
        optimizer = t.optim.AdamW([weight], lr=1e-4, weight_decay=0.0)
        for step in range(5):
            optimizer.zero_grad()
            (scale * (weight * t.tensor([0.1 + step, -2.0])).sum()).backward()
            optimizer.step()
        moved.append(weight.detach() - t.tensor([0.03, 0.8]))
    t.testing.assert_close(moved[0], moved[1], rtol=1e-3, atol=1e-8)
