"""Tests for 5.5. Each takes the learner's function; with no argument it tests the solution.

The answers come from places that don't share the solution's code: scalar loops, the backbone's own one-token cache,
and `PlantedModel`, a hand-made model whose memory we wrote ourselves, so that we know what every edit must do.
"""

from collections.abc import Callable
from types import SimpleNamespace

import torch as t
from torch import Tensor

from .mamba_backbone import MambaConfig, MambaTracker, TinyMambaModel


def _solutions():
    from . import solutions

    return solutions


def _close(got, want, message: str, atol: float = 1e-4) -> None:
    got, want = t.as_tensor(got), t.as_tensor(want)
    assert got.shape == want.shape, f"{message}\nExpected shape {tuple(want.shape)}, got {tuple(got.shape)}."
    if not t.allclose(got.double().cpu(), want.double(), atol=atol, rtol=1e-4):
        gap = (got.double().cpu() - want.double()).abs()
        where = tuple(int(i) for i in (gap == gap.max()).nonzero()[0])
        raise AssertionError(f"{message}\nLargest difference at index {where}: expected {want[where]:.4f}, got {got[where]:.4f}.")


def _bits(strings: int, length: int, seed: int) -> tuple[Tensor, Tensor]:
    tokens = t.randint(0, 2, (strings, length), generator=t.Generator().manual_seed(seed))
    return tokens, tokens.cumsum(1) % 2


class PlantedModel:
    """A model with 6 numbers of memory that we wrote by hand, so that every experiment has a known outcome.

    Number 2 starts at -1 and changes sign at every 1: it is the parity of the string so far. Number 4 is a weaker copy
    with the opposite sign. The other four hold noise that fades. The answer is read from number 4 minus number 2.
    `bias` is added to the "odd" logit. With `late=True`, the sign changes one token after every 1, as in the lesson's trained model,
    and the readout corrects for the current token. `drift` is the size of the added terms in number 2, which make it imperfect. They depend only on the string itself.
    """

    numbers = 6

    def __init__(self, bias: float = 0.0, late: bool = False, drift: float = 0.0):
        self.bias, self.late, self.drift = bias, late, drift

    def memory_updates(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        noise = t.Generator().manual_seed(int(tokens.sum()) + 7)
        flip = 1.0 - 2.0 * (t.cat([t.zeros_like(tokens[:, :1]), tokens[:, :-1]], dim=1) if self.late else tokens)
        a = 0.6 * t.rand(*tokens.shape, self.numbers, generator=noise) - 0.3
        b = t.randn(*tokens.shape, self.numbers, generator=noise)
        a[..., 2], a[..., 4] = flip, flip
        b[..., 2], b[..., 4] = self.drift * t.sin(5.0 * tokens.cumsum(dim=1) + 3.0 * t.arange(tokens.shape[1])), 0.0
        b[:, 0, 2], b[:, 0, 4] = -flip[:, 0], 0.4 * flip[:, 0]
        return a, b

    def logits_from_memory(self, tokens: Tensor, memory: Tensor) -> Tensor:
        assert memory.shape == (*tokens.shape, self.numbers), (
            f"the memory should have shape {(*tokens.shape, self.numbers)} (string, position, number), got {tuple(memory.shape)}"
        )
        odd = memory[..., 2] - memory[..., 4]
        if self.late:
            odd = odd * (1.0 - 2.0 * tokens)
        odd = odd + self.bias
        return t.stack([-odd, odd], dim=-1)

    def __call__(self, tokens: Tensor) -> Tensor:
        a, b = self.memory_updates(tokens)
        return self.logits_from_memory(tokens, _loop(a, b))


def _loop(a: Tensor, b: Tensor, start: Tensor | None = None) -> Tensor:
    """The recurrence, written as slowly as possible."""
    memory = t.zeros_like(a)
    for string in range(a.shape[0]):
        h = t.zeros(a.shape[2], dtype=a.dtype) if start is None else start[string].clone()
        for position in range(a.shape[1]):
            h = a[string, position] * h + b[string, position]
            memory[string, position] = h
    return memory


def test_parity_machine(parity_machine: Callable | None = None):
    parity_machine = parity_machine or _solutions().parity_machine
    multiplier, added = parity_machine()
    for token in (0, 1):
        assert abs(multiplier[token]) <= 1, f"the multiplier for token {token} is {multiplier[token]}: keep it between -1 and 1, or the number can explode"

    random_bits = _bits(1, 3000, seed=5)[0][0].tolist()
    strings = {"3,000 random bits": random_bits, "3,000 ones": [1] * 3000, "one 1, then 3,000 zeros": [1] + [0] * 3000}
    seen: dict[int, list[float]] = {0: [], 1: []}
    for name, bits in strings.items():
        h, odd = 0.0, 0
        for bit in bits:
            h, odd = multiplier[bit] * h + added[bit], (odd + bit) % 2
            seen[odd].append(h)
    even, odd = seen[0], seen[1]
    gap = max(min(odd) - max(even), min(even) - max(odd))
    spread = max(even + odd) - min(even + odd)
    assert gap > 0.01 * spread and spread > 0, (
        "no threshold separates the two cases. Your number goes from "
        f"{min(even):.3g} to {max(even):.3g} after an even number of 1s, and from {min(odd):.3g} to {max(odd):.3g} after an odd number "
        "(on 3,000 random bits, 3,000 ones, and one 1 followed by 3,000 zeros)."
    )
    print("All tests in `test_parity_machine` passed!")


def test_negative_eigenvalues(negative_eigenvalue_transition: Callable | None = None, allow_negative_eigenvalues: Callable | None = None):
    sol = None if negative_eigenvalue_transition and allow_negative_eigenvalues else _solutions()
    negative_eigenvalue_transition = negative_eigenvalue_transition or sol.negative_eigenvalue_transition
    allow_negative_eigenvalues = allow_negative_eigenvalues or sol.allow_negative_eigenvalues
    before = t.tensor([[0.0, 0.25], [0.5, 1.0]])
    _close(negative_eigenvalue_transition(before), t.tensor([[-1.0, -0.5], [0.0, 1.0]]), "The map should send 0, 0.25, 0.5 and 1 to -1, -0.5, 0 and 1.")
    _close(before, t.tensor([[0.0, 0.25], [0.5, 1.0]]), "The map changed its input in place. Return a new tensor.")

    config = MambaConfig(vocab_size=2, d_model=8, d_inner=8, d_state=2, d_conv=3, dt_rank=2, num_layers=3)
    model, other = SimpleNamespace(backbone=TinyMambaModel(config)), SimpleNamespace(backbone=TinyMambaModel(config))
    returned = allow_negative_eigenvalues(model)
    assert returned is model, "return the model you were given"
    for i, layer in enumerate(model.backbone.layers):
        assert layer.transition_map is not None, f"layer {i} still has no transition map; every layer needs one"
        _close(layer.transition_map(t.tensor([0.0, 0.75])), t.tensor([-1.0, 0.5]), f"Layer {i} should use your map.")
    assert all(layer.transition_map is None for layer in other.backbone.layers), "a model you didn't pass in has changed"
    print("All tests in `test_negative_eigenvalues` passed!")


def test_position_accuracy(position_accuracy: Callable | None = None):
    position_accuracy = position_accuracy or _solutions().position_accuracy
    states = t.tensor([[0, 2, 1, 1], [1, 2, 0, 1], [2, 2, 0, 0]])
    guesses = t.tensor([[0, 2, 0, 1], [1, 2, 1, 2], [2, 1, 1, 1]])  # right: 3, 2, 0 and 1 times out of 3
    logits = -(t.arange(3) - guesses[..., None]).abs().float() - 5  # the largest logit is at the guess, all are negative

    def model(tokens):
        assert tokens is states or tokens.shape == states.shape
        return logits.clone().requires_grad_()

    result = position_accuracy(model, states.clone(), states)
    _close(result, t.tensor([1, 2 / 3, 0, 1 / 3]), "Entry i should be the share of strings with the right answer at position i.")
    print("All tests in `test_position_accuracy` passed!")


def test_run_memory(run_memory: Callable | None = None):
    run_memory = run_memory or _solutions().run_memory
    generator = t.Generator().manual_seed(1)
    a, b = 2 * t.rand(3, 5, 4, generator=generator) - 1, t.randn(3, 5, 4, generator=generator)
    a_before, b_before = a.clone(), b.clone()
    got = run_memory(a, b)
    first = "After the first token the memory should be b at position 0, because it starts at zero."
    assert got.shape == a.shape, f"return the memory after every token, shape {tuple(a.shape)} (string, position, number); got {tuple(got.shape)}"
    _close(got[:, 0], b[:, 0], first)
    _close(got, _loop(a, b), "The memory should follow h = a[:, position] * h + b[:, position].")
    start = t.randn(3, 4, generator=generator)
    _close(run_memory(a, b, start=start), _loop(a, b, start), "With `start`, the memory before the first token is `start`.")
    _close(a, a_before, "`a` was changed in place.")
    _close(b, b_before, "`b` was changed in place.")

    t.manual_seed(0)  # the backbone's own one-token steps must give the same memory
    model = MambaTracker(2)
    model.backbone.layers[0].transition_map = lambda a: 2 * a - 1
    tokens, cache, steps = _bits(2, 7, seed=3)[0], None, []
    with t.no_grad():
        for position in range(7):
            _, cache = model.backbone(tokens[:, position : position + 1], states=cache, use_cache=True)
            steps.append(cache[0].ssm_state.flatten(1))
    _close(run_memory(*model.memory_updates(tokens)), t.stack(steps, dim=1), "On a real model, the memory should equal the state in its cache.")
    print("All tests in `test_run_memory` passed!")


def _agreement_loop(memory: Tensor, target: Tensor, skip: int) -> Tensor:
    result = []
    for number in range(memory.shape[2]):
        values = memory[:, skip:, number].flatten().tolist()
        wanted = target[:, skip:].flatten().tolist()
        middle = sum(values) / len(values)
        same = sum((value > middle) == (want == 1) for value, want in zip(values, wanted)) / len(values)
        result.append(max(same, 1 - same))
    return t.tensor(result)


def _detector_example(skip: int) -> tuple[Tensor, Tensor, Tensor]:
    """Five numbers with known agreement: a copy, a mirrored and shifted copy, a noisy copy, noise, and a biased one."""
    tokens, parity = _bits(40, 30, seed=8)
    generator = t.Generator().manual_seed(9)
    sign = 2.0 * parity - 1
    size = 1 + t.rand(40, 1, generator=generator)
    flipped = t.where(t.rand(40, 30, generator=generator) < 0.2, -1.0, 1.0)
    memory = t.stack([sign * size, 7 - 0.01 * sign, sign * flipped, t.randn(40, 30, generator=generator), t.randn(40, 30, generator=generator).exp()], -1)
    memory[:, :skip] = 50.0 * t.randn(40, skip, 5, generator=generator)  # what happens before `skip` must not count
    return memory, parity, tokens


def test_agreement(agreement: Callable | None = None):
    agreement = agreement or _solutions().agreement
    memory, parity, _ = _detector_example(skip=6)
    got = agreement(memory, parity, skip=6)
    assert got.shape == (5,), f"return one value per number, shape (5,); got {tuple(got.shape)}"
    want = _agreement_loop(memory, parity, 6)
    assert abs(float(got[0]) - 1) < 1e-6, "number 0 is exactly +size after an odd and -size after an even number of 1s: its agreement is 1"
    assert abs(float(got[1]) - 1) < 1e-6, "number 1 is a mirrored copy of the parity around 7: compare with its own average, and count a mirror image as agreement"
    _close(got, want, "Agreement is the share of (string, position) pairs, from `skip` on, on the right side of the number's average.")
    _close(agreement(memory, parity, skip=20), _agreement_loop(memory, parity, 20), "With another `skip` the result should change.")
    print("All tests in `test_agreement` passed!")


def test_agreement_by_delay(agreement_by_delay: Callable | None = None):
    agreement_by_delay = agreement_by_delay or _solutions().agreement_by_delay
    _, parity = _bits(50, 40, seed=12)
    sign = 2.0 * parity - 1
    late = [t.cat([t.zeros(50, d), sign[:, : 40 - d]], dim=1) for d in (0, 1, 3)]  # shows the parity 0, 1, 3 tokens late
    early = t.cat([sign[:, 1:], t.zeros(50, 1)], dim=1)  # one token ahead, which no causal model can be
    memory = t.stack([*late, early], dim=-1)
    got = agreement_by_delay(memory, parity, (0, 1, 2, 3), skip=8)
    assert got.shape == (4, 4), f"return shape (delay, number), here (4, 4); got {tuple(got.shape)}"
    for number, row in ((0, 0), (1, 1), (2, 3)):
        assert float(got[row, number]) == 1.0, (
            f"number {number} shows the parity exactly {row} token(s) late, so its agreement at delay {row} is 1; got {float(got[row, number]):.3f}. "
            "Compare the memory after token i with the parity after token i - delay."
        )
    want = t.stack([
        _agreement_loop(memory[:, d:], parity[:, : 40 - d], 8 - d) for d in (0, 1, 2, 3)
    ])
    _close(got, want, "For every delay, score the memory at positions `skip` and later.")
    _close(agreement_by_delay(memory, parity, (3, 0), skip=8), want[[3, 0]], "The rows should follow the order of `delays`.")
    print("All tests in `test_agreement_by_delay` passed!")


def test_accuracy_with_only(accuracy_with_only: Callable | None = None):
    accuracy_with_only = accuracy_with_only or _solutions().accuracy_with_only
    model = PlantedModel(bias=0.5)
    tokens, parity = _bits(60, 24, seed=2)
    memory = _loop(*model.memory_updates(tokens))
    before = memory.clone()

    def want(numbers, skip):
        kept = t.zeros_like(memory)
        for number in numbers:
            kept[..., number] = memory[..., number]
        odd = kept[..., 2] - kept[..., 4] + 0.5
        return float(((odd > 0).long() == parity)[:, skip:].float().mean())

    # number 2 alone answers every position; number 4 alone is too weak to overcome the bias; the noise can't answer
    for numbers, name in (([2], "number 2, which carries the parity"), ([4], "number 4, a weak copy"), ([0, 1], "two numbers that hold noise"), ([4, 2], "both copies"), ([2, 4], "both copies, the other way round")):
        got = float(accuracy_with_only(model, tokens, parity, memory, numbers, skip=8))
        assert abs(got - want(numbers, 8)) < 1e-6, f"keeping only {name}, the hand-made model is right on {want(numbers, 8):.3f} of positions from 8 on; got {got:.3f}"
    got = float(accuracy_with_only(model, tokens, parity, memory, [4], skip=0))
    assert abs(got - want([4], 0)) < 1e-6, "`skip` should decide from which position on answers count"
    _close(memory, before, "`memory` was changed in place. Work on a copy: you'll need the full memory again.")
    print("All tests in `test_accuracy_with_only` passed!")


def test_pushes(erase_sign: Callable | None = None, push_other_way: Callable | None = None):
    sol = None if erase_sign and push_other_way else _solutions()
    erase_sign, push_other_way = erase_sign or sol.erase_sign, push_other_way or sol.push_other_way
    a = t.tensor([[-1.0, -0.4, 0.0], [0.3, 1.0, -0.01]])
    original = a.clone()
    erased, pushed = erase_sign(a), push_other_way(a)
    _close(a, original, "`a` was changed in place. Return a new tensor.")
    _close(erased, t.tensor([[1.0, 0.4, 0.0], [0.3, 1.0, 0.01]]), "Erasing the sign keeps the size: -0.4 becomes 0.4, and 0.3 stays 0.3.")
    h = t.tensor(2.5)
    first, second = erased * h - a * h, pushed * h - a * h
    _close(second, -first, "At every number, the second push should be exactly as large as the first one and point the other way.")
    print("All tests in `test_pushes` passed!")


def test_answers_after_edit(answers_after_edit: Callable | None = None):
    answers_after_edit = answers_after_edit or _solutions().answers_after_edit
    model = PlantedModel(bias=0.1)
    tokens, _ = _bits(40, 20, seed=6)

    def want(position, numbers, change, only, change_added=lambda b: b):
        a, b = model.memory_updates(tokens)
        for number in numbers:
            a[:, position, number] = change(a[:, position, number])
            b[:, position, number] = change_added(b[:, position, number])
        memory = _loop(a, b)
        if only is not None:
            kept = t.zeros_like(memory)
            for number in only:
                kept[..., number] = memory[..., number]
            memory = kept
        return model.logits_from_memory(tokens, memory).argmax(-1)

    triple = lambda a: 3 * a
    cases = [
        ("editing number 2 and keeping only number 2", 5, [2], t.abs, [2]),
        ("editing number 2 and keeping only number 4", 5, [2], t.abs, [4]),
        ("editing numbers 4 and 2 in the full memory", 11, [4, 2], t.abs, None),
        ("editing numbers 2 and 4 in the full memory", 11, [2, 4], t.abs, None),
        ("editing number 2 in the full memory", 11, [2], t.abs, None),
        ("tripling number 2 in the full memory", 3, [2], triple, None),
        ("editing nothing", 3, [], t.abs, None),
    ]
    for name, position, numbers, change, only in cases:
        got = answers_after_edit(model, tokens, position, t.tensor(numbers, dtype=t.long), change, only=only)
        assert got.shape == tokens.shape, f"return one answer per string and position, shape {tuple(tokens.shape)}; got {tuple(got.shape)}"
        wrong = got.ne(want(position, numbers, change, only))
        assert not wrong.any(), (
            f"{name} at position {position}: {int(wrong.sum())} of {wrong.numel()} answers differ from a slow loop over strings, "
            f"the first at position {int(wrong.any(0).nonzero()[0])}. Edit the multipliers of `numbers` at that one position, run the memory, then keep `only`."
        )
    model = PlantedModel(drift=0.8)  # here the added terms of number 2 matter
    for change, change_added, name in ((t.neg, t.neg, "both functions"), (t.neg, None, "`change` alone"), (lambda a: a, t.neg, "`change_added` alone")):
        got = answers_after_edit(model, tokens, 9, [2], change, change_added=change_added)
        right_answers = want(9, [2], change, None, change_added or (lambda b: b))
        assert got.equal(right_answers), f"with {name} given: `change` edits the multipliers and `change_added`, if it isn't None, the added terms of `numbers` at that token"
    print("All tests in `test_answers_after_edit` passed!")


def test_sign_experiment(sign_experiment: Callable | None = None):
    sign_experiment = sign_experiment or _solutions().sign_experiment
    model, position = PlantedModel(late=True), 9
    tokens, parity = _bits(50, 25, seed=4)
    result = sign_experiment(model, tokens, parity, number=2, position=position)
    names = ["unchanged", "sign flipped", "minus sign erased", "pushed the other way"]
    assert list(result) == names, f"the result should have the keys {names}, in this order; got {list(result)}"
    rows = model.memory_updates(tokens)[0][:, position, 2] < 0
    used = int(rows.sum())
    for name, right in result.items():
        assert right.shape == (used, 25), (
            f"`{name}` has shape {tuple(right.shape)}. In {used} of these 50 strings the multiplier of number 2 at position {position} is negative. "
            f"Only those have a minus sign to erase, so the shape should be ({used}, 25)."
        )
    right = {name: value.bool() for name, value in result.items()}
    assert right["unchanged"].all(), (
        "without an edit, number 2 of the hand-made model answers every position right. "
        "Did you choose the strings by the sign of the multiplier, and not by the current bit? This model flips one token late."
    )
    for name in ("sign flipped", "minus sign erased"):
        assert right[name][:, :position].all(), "an edit at one position can't change earlier answers"
        assert not right[name][:, position:].any(), f"`{name}`: the hand-made number 2 should be wrong at the edited position and at every later one"
    assert right["pushed the other way"].all(), "pushed the other way, the hand-made number 2 keeps its sign, so every answer should still be right"

    # an imperfect number (added terms matter) and a weak one: every run is compared with a slow loop
    edits = {"unchanged": lambda a, b: (a, b), "sign flipped": lambda a, b: (-a, -b), "minus sign erased": lambda a, b: (a.abs(), b), "pushed the other way": lambda a, b: (2 * a - a.abs(), b)}
    for model, number in ((PlantedModel(late=True, drift=0.8), 2), (PlantedModel(late=True, bias=0.5), 4)):
        result = sign_experiment(model, tokens, parity, number=number, position=position)
        rows = model.memory_updates(tokens)[0][:, position, number] < 0
        for name, edit in edits.items():
            a, b = model.memory_updates(tokens)
            a[:, position, number], b[:, position, number] = edit(a[:, position, number], b[:, position, number])
            kept = t.zeros_like(a)
            kept[..., number] = _loop(a, b)[..., number]
            want = (model.logits_from_memory(tokens, kept).argmax(-1) == parity)[rows]
            assert result[name].bool().equal(want), f"`{name}` differs from a slow loop that keeps only number {number}, edits it at position {position}, and runs to the end"
    print("All tests in `test_sign_experiment` passed!")


def test_agreement_within_endings(agreement_within_endings: Callable | None = None):
    agreement_within_endings = agreement_within_endings or _solutions().agreement_within_endings
    tokens, parity = _bits(400, 40, seed=15)
    generator = t.Generator().manual_seed(16)
    sign = 2.0 * parity - 1
    before = lambda x, d: t.cat([t.zeros(400, d, dtype=x.dtype), x[:, : 40 - d]], dim=1)
    both = (tokens * before(tokens, 1)).bool()  # the last two tokens are 1 1
    fourth = before(tokens, 3).bool()  # a 1 three tokens ago, which the last three tokens don't show
    memory = t.stack([
        sign, before(sign, 1), before(sign, 2) + 3, t.where(both, -sign, sign), t.where(fourth, -sign, sign), t.randn(400, 40, generator=generator),
    ], dim=-1)
    got = agreement_within_endings(memory, tokens, parity, skip=8)
    assert got.shape == (6,), f"return one value per number, shape (6,); got {tuple(got.shape)}"
    for number, name in enumerate(("the parity itself", "the parity one token late", "the parity two tokens late, shifted by 3", "the parity, mirrored whenever the last two tokens are 1 1")):
        assert float(got[number]) > 0.999, f"number {number} is {name}. Within each ending it gives the parity away exactly, so it should score 1; got {float(got[number]):.3f}"
    for number, name in ((4, "mirrored whenever there was a 1 three tokens ago, which the last three tokens don't show"), (5, "random noise")):
        assert 0.5 <= float(got[number]) < 0.6, f"number {number} is {name}. It should score about 0.5; got {float(got[number]):.3f}"

    # the exact definition: average over the 8 endings, each scored on its own and folded on its own
    middle = memory[:, 8:].mean(dim=(0, 1))
    shares = []
    for x, y, z in ((x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)):
        pairs = [(i, p) for i in range(400) for p in range(8, 40) if tokens[i, p - 2 : p + 1].tolist() == [x, y, z]]
        rows, columns = (t.tensor(index) for index in zip(*pairs))
        same = ((memory[rows, columns] > middle) == parity[rows, columns, None].bool()).float().mean(0)
        shares.append(t.maximum(same, 1 - same))
    _close(got, t.stack(shares).mean(0), "Score each of the 8 endings on its own (a mirror image counts as agreement), then average the 8 scores.")
    print("All tests in `test_agreement_within_endings` passed!")


def _slow_window_rule(tokens: Tensor, states: Tensor, width: int, num_states: int):
    counts: dict[tuple, list[int]] = {}
    for row, answers in zip(tokens.tolist(), states.tolist()):
        for position, answer in enumerate(answers):
            key = (position % 2, *([2] * width + row[: position + 1])[-width:])
            counts.setdefault(key, [0] * num_states)[answer] += 1
    return counts


def test_window_rule(fit_window_rule: Callable | None = None, window_rule_answers: Callable | None = None):
    sol = None if fit_window_rule and window_rule_answers else _solutions()
    fit_window_rule, window_rule_answers = fit_window_rule or sol.fit_window_rule, window_rule_answers or sol.window_rule_answers
    tokens = _bits(500, 14, seed=21)[0]
    states = (tokens.cumsum(1) % 3 == 0).long() * 2 + tokens  # any rule of the tokens will do
    fresh = _bits(60, 20, seed=22)[0]
    for width in (1, 3):
        counts = _slow_window_rule(tokens, states, width, 4)
        table = fit_window_rule(tokens, states, width, num_states=4)
        got = window_rule_answers(table, fresh, width)
        assert got.shape == fresh.shape, f"return one answer per string and position, shape {tuple(fresh.shape)}; got {tuple(got.shape)}"
        for row, answers in zip(fresh.tolist(), got.tolist()):
            for position, answer in enumerate(answers):
                key = (position % 2, *([2] * width + row[: position + 1])[-width:])
                seen = counts[key]
                assert seen[int(answer)] == max(seen), (
                    f"width {width}, position {position}: among the training positions with the same last tokens {list(key[1:])} (2 = before the start) "
                    f"and an {'odd' if key[0] else 'even'} position, the states 0 to 3 occurred {seen} times, but your rule answers {answer}"
                )
    print("All tests in `test_window_rule` passed!")


def test_strangers_memory(answers_with_strangers_memory: Callable | None = None):
    answers_with_strangers_memory = answers_with_strangers_memory or _solutions().answers_with_strangers_memory
    model = PlantedModel(late=True)
    tokens, parity = _bits(30, 22, seed=17)
    position = 7
    through = t.cat([t.zeros_like(parity[:, :1]), parity[:, :-1]], dim=1)  # this model's memory holds the parity one token late
    got = answers_with_strangers_memory(model, tokens, position)
    assert got.shape == tokens.shape, f"return one answer per string and position, shape {tuple(tokens.shape)}; got {tuple(got.shape)}"
    assert got[:, :position].eq(parity[:, :position]).all(), f"answers before position {position} should not change"
    donor = [(row - 1) % 30 for row in range(30)]
    mixed = (through[donor, position] != through[:, position]).long()[:, None]  # wrong for good if the stranger's memory differs
    want = t.cat([parity[:, :position], (parity[:, position:] + mixed) % 2], dim=1)
    wrong = got.ne(want)
    assert not wrong.any(), (
        f"{int(wrong[:, position].sum())} strings differ at position {position} and {int(wrong[:, position + 1:].any(1).sum())} strings differ later. String i should hold the memory "
        f"that string i - 1 has after token {position} (use `roll(1, dims=0)`), answer from it at that position, and then go on reading its own tokens."
    )
    print("All tests in `test_strangers_memory` passed!")


def test_rotation_machine(rotation_machine: Callable | None = None):
    rotation_machine = rotation_machine or _solutions().rotation_machine
    for modulus in (3, 5):
        multiplier, start = rotation_machine(modulus)
        h, count = complex(start), 0
        groups: dict[int, list[complex]] = {k: [] for k in range(modulus)}
        for bit in _bits(1, 2000, seed=31)[0][0].tolist():
            h, count = complex(multiplier[bit]) * h, (count + bit) % modulus
            groups[count].append(h)
        centers = {k: sum(values) / len(values) for k, values in groups.items()}
        radius = max(abs(value - centers[k]) for k, values in groups.items() for value in values)
        nearest = min(abs(centers[i] - centers[j]) for i in range(modulus) for j in range(i))
        assert nearest > 0.1 and radius < nearest / 10, (
            f"mod {modulus}: after 2,000 bits the {modulus} counts should sit at {modulus} separate places. "
            f"The two closest are {nearest:.3f} apart, and values with the same count spread by {radius:.3f}."
        )
    print("All tests in `test_rotation_machine` passed!")
