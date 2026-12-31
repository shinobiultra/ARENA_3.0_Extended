"""17.4 Training Dynamics Across Architectures: the lesson's tests against the solutions, other right ways that must
pass, and wrong variants that must fail. Two short trainings check the lesson's main claim on a CPU.

A wrong variant is the solution's own source with one piece replaced.
"""

from __future__ import annotations

import inspect
import sys
import textwrap
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
EXERCISES = ROOT / "chapter17_training_dynamics" / "exercises"
if str(EXERCISES) not in sys.path:
    sys.path.append(str(EXERCISES))

import part4_cross_architecture_dynamics.solutions as solutions  # noqa: E402
import part4_cross_architecture_dynamics.tests as lesson_tests  # noqa: E402

FUNCTIONS = ("ask_three", "score_questions", "at_loss", "lead", "same_start_or_same_rate", "choose_pairs", "rule_or_table")
WRONG = [
    ("ask_three", "capital + N_LETTERS)", "capital)"),
    ("ask_three", "letters[..., -1:], capital]", "letters[..., -1:], capital + N_LETTERS]"),
    ("ask_three", "[letters[..., :1], letters[..., -1:], capital]", "[letters[..., -1:], letters[..., :1], capital]"),
    ("ask_three", "letters.scatter(", "letters.scatter_("),
    ("score_questions", "-log_probs.mean(-2)", "log_probs.mean(-2)"),
    ("score_questions", "log_probs.mean(-2)", "log_probs.sum(-2)"),
    ("score_questions", ".mean(-2), accuracy.mean(-2)", ".mean(-1), accuracy.mean(-1)"),
    ("score_questions", "logits.log_softmax(-1)", "logits.softmax(-1)"),
    ("score_questions", "logits.log_softmax(-1)", "logits.log_softmax(-2)"),
    ("at_loss", "int(reached[0])", "int(reached[-1])"),
    ("at_loss", "way * (", "0 * ("),
    ("at_loss", "way * (", "1 * ("),
    ("at_loss", "(loss[start, before] - level) /", "(level - loss[start, after]) /"),
    ("at_loss", "loss[start] <= level", "loss[start] < level - 0.3"),
    ("at_loss", 'float("nan")', "0.0"),
    ("at_loss", "loss[start] <= level", "loss[start] < level"),
    ("lead", ".amax(-1) >= done", ".amin(-1) >= done"),
    ("lead", ">= done", "> done"),
    ("lead", ">= done", ">= 0.9"),
    ("lead", "accuracy[..., [a, b]]", "accuracy"),
    ("lead", "accuracy[..., [a, b]].amax(-1)", "accuracy[..., a]"),
    ("lead", "t.where(is_done.any(-1), difference, float(\"nan\"))", "difference"),
    ("lead", "t.where(is_done.any(-1), difference, float(\"nan\"))", "t.where(is_done.any(-1), difference.abs(), float(\"nan\"))"),
    ("same_start_or_same_rate", "leads[i] - leads[j]", "leads[i] - leads[j].mean()"),
    ("same_start_or_same_rate", "t.stack(same_start).mean(), t.stack(same_rate).mean()", "t.stack(same_rate).mean(), t.stack(same_start).mean()"),
    ("same_start_or_same_rate", ".abs().mean() for i, j in combinations(range(leads.shape[0]), 2)", ".mean() for i, j in combinations(range(leads.shape[0]), 2)"),
    ("same_start_or_same_rate", "t.stack(same_start).mean()", "leads.amax(0).sub(leads.amin(0)).mean()"),
    ("choose_pairs", "!= 0", "== 0"),
    ("choose_pairs", "(place + letter) % 4", "(0 * place + letter) % 4"),
    ("choose_pairs", "(place + letter) % 4", "(place + 0 * letter) % 4"),
    ("choose_pairs", "% 4", "% 2"),
    ("rule_or_table", "test_pairs=~pairs", "test_pairs=pairs"),
    ("rule_or_table", "test_pairs=~pairs", "test_pairs=~training_pairs"),
    ("rule_or_table", '("control", ALL_PAIRS)', '("control", pairs)'),
    ("rule_or_table", "unseen[start, moment]", "unseen[:, -1]"),
    ("rule_or_table", ">= learned", ">= 0.9"),
    ("rule_or_table", ">= learned", ">= 0.95"),
    ("rule_or_table", '("control", ALL_PAIRS)', '("control", None)'),
    (
        "rule_or_table",
        "moment = (seen >= learned).float().argmax(-1)",
        "moment = (seen >= learned).float().argmax(-1) if not result else moment",
    ),
    ("rule_or_table", "(seen >= learned)", "(run.accuracy.amin(-1) >= learned)"),
    ("rule_or_table", "run.accuracy[..., CAPITAL]", "run.accuracy[..., FIRST]"),
    ("rule_or_table", "run.unseen_accuracy[..., CAPITAL]", "run.unseen_accuracy.mean(-1)"),
]


def variant(name: str, old: str, new: str):
    """The solution `name` with `old` replaced by `new`."""
    source = textwrap.dedent(inspect.getsource(getattr(solutions, name)))
    assert old in source, f"{name}: the solution no longer contains {old!r}"
    namespace = dict(vars(solutions))
    exec(source.replace(old, new), namespace)
    return namespace[name]


@pytest.mark.parametrize("name", FUNCTIONS)
def test_solution_passes(name):
    getattr(lesson_tests, f"test_{name}")(getattr(solutions, name))


@pytest.mark.parametrize(("name", "old", "new"), WRONG)
def test_wrong_variant_fails(name, old, new):
    with pytest.raises((AssertionError, RuntimeError, IndexError)):
        getattr(lesson_tests, f"test_{name}")(variant(name, old, new))


def ask_three_with_masks(letters, place):
    here = t.arange(10) == place.unsqueeze(-1)
    capital = (letters * here).sum(-1)
    return letters + 8 * here, t.stack([letters[..., 0], letters[..., 9], capital], dim=-1)


def score_with_cross_entropy(logits, answers):
    flat = logits.reshape(-1, *logits.shape[-3:])
    loss = t.stack([t.nn.functional.cross_entropy(x.transpose(1, 2), answers, reduction="none").mean(0) for x in flat])
    accuracy = t.stack([(x.argmax(-1) == answers).double().mean(0) for x in flat])
    return loss.reshape(*logits.shape[:-3], 3), accuracy.reshape(*logits.shape[:-3], 3)


def at_loss_without_a_loop(loss, accuracy, level):
    hit = loss <= level
    after = hit.int().argmax(1).clamp(min=1)
    rows = t.arange(len(loss))
    high, low = loss[rows, after - 1], loss[rows, after]
    way = ((high - level) / (high - low))[:, None]
    mixed = (1 - way) * accuracy[rows, after - 1] + way * accuracy[rows, after]
    mixed[~hit.any(1)] = float("nan")
    return mixed


def lead_with_a_loop(accuracy, a, b, done=0.9):
    leads = []
    for run in accuracy:
        gaps = [float(x[a] - x[b]) for x in run if x[a] >= done or x[b] >= done]
        leads.append(gaps[0] if gaps else float("nan"))
    return t.tensor(leads)


def same_start_with_masks(leads):
    def mean_gap(x):  # over all pairs of rows, column by column
        gaps = (x[:, None] - x[None]).abs()
        return gaps.sum() / (x.shape[1] * x.shape[0] * (x.shape[0] - 1))

    return float(mean_gap(leads)), float(mean_gap(leads.T))


def choose_pairs_by_hand():
    pairs = t.ones(8, 8, dtype=t.bool)
    for place in range(8):
        pairs[place, [place, (place + 3) % 8]] = False
    return pairs


def rule_or_table_written_out(make_net, pairs, learned=0.95, train=None):
    def read(run):
        seen, unseen = [], []
        for ours, others in zip(run.accuracy[:, :, 2], run.unseen_accuracy[:, :, 2]):
            k = next(i for i, x in enumerate(ours) if x >= learned)
            seen.append(ours[k])
            unseen.append(others[k])
        return t.stack(seen), t.stack(unseen), run

    kept_out = pairs.logical_not()
    return {"control": read(train(make_net, test_pairs=kept_out)), "kept out": read(train(make_net, pairs=pairs, test_pairs=kept_out))}


@pytest.mark.parametrize(
    ("name", "other"),
    [
        ("ask_three", ask_three_with_masks),
        ("score_questions", score_with_cross_entropy),
        ("at_loss", at_loss_without_a_loop),
        ("lead", lead_with_a_loop),
        ("same_start_or_same_rate", same_start_with_masks),
        ("choose_pairs", choose_pairs_by_hand),
        ("rule_or_table", rule_or_table_written_out),
    ],
)
def test_another_right_way_passes(name, other):
    getattr(lesson_tests, f"test_{name}")(other)


class PlacesFirst(solutions.FlatCNN):
    def forward(self, tokens):
        return self.flat_readout(self.features(tokens).mT.reshape(len(tokens), -1)).reshape(-1, 3, 8)


class StillPooled(solutions.FlatCNN):
    def forward(self, tokens):
        x = self.features(tokens)
        return solutions.as_answers(self.flat_readout(x.amax(-1, keepdim=True).expand_as(x).flatten(-2)))


class OnlyOneFilterLayer(solutions.FlatCNN):
    def forward(self, tokens):
        x = self.conv1(self.embed(tokens).transpose(-1, -2)).relu()
        return solutions.as_answers(self.flat_readout(x.flatten(-2)))


def test_flat_cnn():
    lesson_tests.test_flat_cnn(solutions.FlatCNN)
    lesson_tests.test_flat_cnn(PlacesFirst)
    for wrong in (StillPooled, OnlyOneFilterLayer):
        with pytest.raises(AssertionError):
            lesson_tests.test_flat_cnn(wrong)


def test_the_networks_have_about_the_same_size():
    sizes = [solutions.count_parameters(net()) for net in (*solutions.NETWORKS.values(), solutions.FlatCNN)]
    assert max(sizes) / min(sizes) < 1.05


def test_strings_have_one_capital_never_at_an_end_and_respect_the_pairs():
    pairs = solutions.choose_pairs()
    tokens, answers = solutions.sample_strings((4, 500), t.Generator(solutions.device).manual_seed(0), pairs)
    tokens, answers = tokens.flatten(0, 1).cpu(), answers.flatten(0, 1).cpu()
    capital = (tokens >= 8) & (tokens < 16)
    assert (capital.sum(-1) == 1).all() and not capital[:, [0, -1]].any()
    place = capital.int().argmax(-1)
    assert pairs[place - 1, answers[:, 2]].all()
    assert len({(int(p), int(a)) for p, a in zip(place, answers[:, 2])}) == 48


def test_reading_backwards_swaps_first_and_last():
    """The certain tie: a backwards string is a string of the task with FIRST and LAST exchanged."""
    tokens, answers = solutions.sample_strings((200,), t.Generator(solutions.device).manual_seed(0))
    small = tokens % 8
    place = (tokens >= 8).int().argmax(-1)
    back, back_answers = solutions.ask_three(small.flip(-1), 9 - place)
    assert t.equal(back, tokens.flip(-1)) and t.equal(back_answers, answers[:, [1, 0, 2]])


def test_the_cnn_learns_a_rule_and_the_mlp_mostly_a_table():
    pairs = solutions.choose_pairs()
    unseen = {}
    for name in ("MLP", "CNN"):
        run = solutions.train(solutions.NETWORKS[name], steps=300, seeds=3, pairs=pairs, test_pairs=~pairs)
        assert run.accuracy[:, -1, 2].min() > 0.98
        unseen[name] = run.unseen_accuracy[:, -1, 2]
    assert unseen["CNN"].min() > 0.95
    assert unseen["MLP"].max() < 0.7
