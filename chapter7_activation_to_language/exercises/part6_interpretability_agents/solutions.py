# %%


import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display

chapter = "chapter7_activation_to_language"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part2_feature_verbalizers.utils as verbalizers_utils
import part6_interpretability_agents.tests as tests
import part6_interpretability_agents.utils as utils

# Part 3 reuses the simulator you built in [7.2] (importing it prints that lesson's quiz table, which we don't need)
with contextlib.redirect_stdout(io.StringIO()):
    import part2_feature_verbalizers.solutions as verbalizers

MAIN = __name__ == "__main__"

# %%

COLORS = ["red", "orange", "green", "blue", "purple"]
SHAPES = ["circle", "octagon", "square", "triangle", "star"]
PROBES = [(color, shape) for color in COLORS for shape in SHAPES]

COLOR_SETS = {"red": {"red"}, "warm": {"red", "orange"}, "any": set(COLORS)}
SHAPE_SETS = {"circle": {"circle"}, "round shape": {"circle", "octagon"}, "thing": set(SHAPES)}
HYPOTHESES = [f"{c} {s}" for c in COLOR_SETS for s in SHAPE_SETS]
planted_predictions = np.array(
    [[float(c in COLOR_SETS[h_c] and s in SHAPE_SETS[h_s]) for c, s in PROBES] for h_c in COLOR_SETS for h_s in SHAPE_SETS]
)
RED_CIRCLE = PROBES.index(("red", "circle"))

if MAIN:
    print(planted_predictions.shape, "| predicted activation on a red circle:", planted_predictions[:, RED_CIRCLE])

# %%

def hypothesis_weights(predictions: np.ndarray, observed: dict[int, float], sigma: float) -> np.ndarray:
    """How much we believe each hypothesis (rows of `predictions`) after the observed probes; sums to 1."""
    probes = list(observed)
    errors = ((predictions[:, probes] - np.array([observed[p] for p in probes])) ** 2).sum(axis=1)
    weights = np.exp(-(errors - errors.min()) / (2 * sigma**2))  # subtracting the minimum avoids 0 / 0
    return weights / weights.sum()


if MAIN:
    tests.test_hypothesis_weights(hypothesis_weights)

# %%

def probe_disagreement(predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted variance of the hypotheses' predictions, for each probe."""
    mean = weights @ predictions
    return weights @ (predictions - mean) ** 2


if MAIN:
    tests.test_probe_disagreement(probe_disagreement)

# %%

def draw_probe_map(ax, values, observed, chosen=None, title="", vmax=0.25):
    """The 25 objects on a colour x shape grid; the background is `values`, ticks and crosses are observed responses."""
    markers = {"circle": "o", "octagon": "8", "square": "s", "triangle": "^", "star": "*"}
    ax.imshow(values.reshape(len(COLORS), len(SHAPES)), cmap="Greys", vmin=0, vmax=vmax * 1.6)
    for p, (color, shape) in enumerate(PROBES):
        y, x = divmod(p, len(SHAPES))
        ax.scatter(x, y, s=230, marker=markers[shape], color=f"tab:{color}", edgecolor="white")
        if p in observed:
            ax.text(x + 0.33, y - 0.25, f"{observed[p]:g}", fontsize=10, weight="bold", ha="center")
        if p == chosen:
            ax.add_patch(plt.Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, fill=False, lw=2.5, color="black"))
    ax.set(xticks=range(5), xticklabels=SHAPES, yticks=range(5), yticklabels=COLORS, title=title)
    ax.tick_params(axis="x", rotation=40)


if MAIN:
    seen = {RED_CIRCLE: 1.0}
    disagreement = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, seen, sigma=0.1))
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    draw_probe_map(ax, disagreement, seen, int(disagreement.argmax()), "How much do nine explanations disagree?\n(darker = more, box = largest)")
    fig.tight_layout()
    plt.show()
    print(pd.DataFrame(disagreement.reshape(5, 5).round(3), index=COLORS, columns=SHAPES).to_string())

# %%

def choose_probe(predictions: np.ndarray, weights: np.ndarray, observed: dict[int, float]) -> int | None:
    """The unobserved probe on which the believed hypotheses disagree most, or None if no probe can separate them."""
    scores = probe_disagreement(predictions, weights)
    scores[list(observed)] = -1.0
    best = int(scores.argmax())
    return best if scores[best] > 1e-9 else None


if MAIN:
    tests.test_choose_probe(choose_probe)

# %%

def run_controller(predictions, respond, observed, budget, policy=choose_probe, sigma=0.1) -> dict:
    """Observe, update beliefs, pick the next experiment; stop when one hypothesis is left or the budget is spent."""
    observed, order, history = dict(observed), [], []
    while True:
        weights = hypothesis_weights(predictions, observed, sigma)
        history.append(weights)
        if weights.max() > 0.99:
            reason = "identified"
            break
        if len(order) >= budget:
            reason = "budget exhausted"
            break
        probe = policy(predictions, weights, observed)
        if probe is None:
            can_separate = choose_probe(predictions, weights, observed) is not None
            reason = "declined" if can_separate else "indistinguishable"
            break
        observed[probe] = respond(probe)
        order.append(probe)
    return dict(order=order, observed=observed, weights=history, reason=reason)


if MAIN:
    tests.test_run_controller(run_controller)

# %%

if MAIN:
    truth = HYPOTHESES.index("red circle")
    trace = run_controller(planted_predictions, lambda p: planted_predictions[truth, p], {RED_CIRCLE: 1.0}, budget=6)
    
    fig, axes = plt.subplots(1, len(trace["order"]) + 1, figsize=(3.5 * (len(trace["order"]) + 1), 4.2))
    seen = {RED_CIRCLE: 1.0}
    for k, ax in enumerate(axes):
        alive = [HYPOTHESES[h] for h in np.flatnonzero(trace["weights"][k] > 0.01)]
        chosen = trace["order"][k] if k < len(trace["order"]) else None
        title = f"after {k} experiments: {len(alive)} left" + ("" if chosen is not None else f"\n{alive[0]}")
        draw_probe_map(ax, probe_disagreement(planted_predictions, trace["weights"][k]), seen, chosen, title)
        if chosen is not None:
            seen[chosen] = trace["observed"][chosen]
            print(f"experiment {k + 1}: {' '.join(PROBES[chosen])} -> {seen[chosen]:g}   (before it: {', '.join(alive)})")
    fig.suptitle("Darker = the remaining explanations disagree more, box = next experiment, numbers = responses")
    fig.tight_layout()
    plt.show()
    print("stopped:", trace["reason"])

# %%

if MAIN:
    def random_policy(rng):
        return lambda predictions, weights, observed: int(rng.choice([p for p in range(predictions.shape[1]) if p not in observed]))
    
    
    def confirming_policy(predictions, weights, observed):
        """The unseen probe that the leading hypothesis expects to fire most."""
        unseen = [p for p in range(predictions.shape[1]) if p not in observed]
        return unseen[int(predictions[weights.argmax(), unseen].argmax())]
    
    
    def identified_by(policy_maker, budget=20, repeats=1):
        """Fraction of (unit, repeat) pairs identified after k = 0 .. budget experiments."""
        found = np.zeros(budget + 1)
        for r in range(repeats):
            for truth in range(len(HYPOTHESES)):
                run = run_controller(planted_predictions, lambda p: planted_predictions[truth, p], {RED_CIRCLE: 1.0}, budget, policy_maker(r))
                if run["reason"] == "identified":
                    found[len(run["order"]) :] += 1
        return found / (repeats * len(HYPOTHESES))
    
    
    planted_curves = {
        "disagreement": identified_by(lambda r: choose_probe),
        "random": identified_by(lambda r: random_policy(np.random.default_rng(r)), repeats=200),
        "confirming": identified_by(lambda r: confirming_policy),
    }
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for (name, curve), color, style in zip(planted_curves.items(), ["#2a6f97", "#888888", "#c8553d"], ["o-", "s--", "^:"]):
        ax.plot(curve, style, color=color, label=name, ms=5)
    ax.axhline(1 / len(HYPOTHESES), color="black", lw=0.8, ls=":", label="naming one of the nine at random")
    ax.set(xlabel="experiments run", ylabel="fraction of units identified", xticks=range(0, 21, 2), title="Same tools, same budget, three ways to choose (9 planted units)")
    ax.legend()
    fig.tight_layout()
    plt.show()
    for name, curve in planted_curves.items():
        print(f"{name:>13}: identified after 3 / 4 / 8 experiments: {curve[3]:.2f} / {curve[4]:.2f} / {curve[8]:.2f}; 90% reached after {int(np.argmax(curve >= 0.9))}")

# %%

if MAIN:
    def my_unit(color, shape):
        return float((color == "red" or shape == "circle") and shape != "square")
    
    
    run = run_controller(planted_predictions, lambda p: my_unit(*PROBES[p]), {RED_CIRCLE: my_unit("red", "circle")}, budget=6)
    for p in run["order"]:
        print(f"{' '.join(PROBES[p])} -> {run['observed'][p]:g}")
    answer = int(run["weights"][-1].argmax())
    truth_values = np.array([my_unit(*probe) for probe in PROBES])
    wrong = [" ".join(PROBES[p]) for p in np.flatnonzero(planted_predictions[answer] != truth_values)]
    print(f"{run['reason']}: {HYPOTHESES[answer]!r}. It is wrong on {len(wrong)} of 25 objects: {', '.join(wrong)}")

# %%

AGENT_SYSTEM = (
    "You are an interpretability agent. You are trying to work out what a hidden unit in a neural network responds to. "
    "You run experiments with one tool and see the unit's response. Prefer an experiment that your leading hypotheses "
    "would predict differently."
)
NEXT_REQUEST = (
    "Choose the next experiment. Reply with exactly two lines and nothing else:\n"
    "Line 1: `Hypotheses:` followed by your leading hypotheses.\n"
    "Line 2: one JSON tool call."
)


def format_record(row: dict) -> str:
    """One line of the trace, as the agent reads it."""
    if "error" in row:
        return f"rejected ({row['error']})"
    seen = f" on token {row['token']!r}" if row.get("token") else ""
    return f"{json.dumps(row['action'])} -> activation {row['activation']:g}{seen}"

# %%

def parse_action(reply: str) -> dict[str, str]:
    """The tool call on the last line of `reply` that starts with `{`; ValueError if there is no valid one."""
    lines = [line.strip() for line in reply.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise ValueError("no JSON tool call on a line of its own")
    try:
        action = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError("the tool call is not valid JSON") from exc
    if not all(isinstance(value, str) for value in action.values()):
        raise ValueError("every argument must be a plain string")
    if action.get("tool") != "activation":
        raise ValueError('the only tool is "activation"')
    return action


if MAIN:
    tests.test_parse_action(parse_action)

# %%

def build_agent_messages(brief: str, history: list[dict]) -> list[dict[str, str]]:
    """The chat the agent reads before it proposes its next experiment."""
    log = "\n".join(f"{i + 1}. {format_record(row)}" for i, row in enumerate(history)) or "No experiments yet."
    user = f"{brief}\n\nExperiments so far:\n{log}\n\n{NEXT_REQUEST}"
    return [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]


if MAIN:
    tests.test_build_agent_messages(build_agent_messages)

# %%

def run_llm_agents(propose, briefs: list[str], tools: list, budget: int) -> list[list[dict]]:
    """Propose, check, run, record: `budget` rounds for all units side by side. Returns one history per unit."""
    histories = [[] for _ in briefs]
    for _ in range(budget):
        replies = propose([build_agent_messages(brief, history) for brief, history in zip(briefs, histories)])
        for reply, tool, history in zip(replies, tools, histories):
            try:
                history.append(dict(reply=reply, **tool(parse_action(reply))))
            except ValueError as exc:
                history.append(dict(reply=reply, error=str(exc)))
    return histories


if MAIN:
    tests.test_run_llm_agents(run_llm_agents)

# %%

def label_calls(history: list[dict], known: tuple = ()) -> list[str]:
    """"new", "repeated" or "rejected" for every call in one unit's history."""
    normalise = lambda action: {key: value.strip().lower() for key, value in action.items()}
    seen, labels = [normalise(action) for action in known], []
    for row in history:
        if "error" in row:
            labels.append("rejected")
            continue
        action = normalise(row["action"])
        labels.append("repeated" if action in seen else "new")
        seen.append(action)
    return labels


if MAIN:
    tests.test_label_calls(label_calls)

# %%

if MAIN:
    device = t.device("cuda" if t.cuda.is_available() else "cpu")
    qwen_tokenizer, qwen = utils.load_qwen(device)
    
    
    def propose(chats):
        return verbalizers_utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=160)
    
    
    PLANTED_BRIEF = (
        f"The unit looks at one object at a time. Colors: {', '.join(COLORS)}. Shapes: {', '.join(SHAPES)}.\n"
        "We have already seen: red circle -> activation 1.\n"
        f"The unit responds to exactly one of these: {', '.join(HYPOTHESES)}. (warm = red or orange, round shape = circle or octagon)\n"
        'Tool: {"tool": "activation", "color": "<color>", "shape": "<shape>"} returns the unit\'s activation (0 or 1) on that object.'
    )
    READER_SYSTEM = (
        "You read experiment results and name the one explanation that fits all of them. "
        "Reply with that explanation, copied exactly from the list, and no other words."
    )
    
    
    def planted_evidence(history):
        """{probe: response} for the red circle and every accepted call."""
        observed = {RED_CIRCLE: 1.0}
        for row in history:
            if "error" not in row:
                observed[PROBES.index((row["action"]["color"].strip().lower(), row["action"]["shape"].strip().lower()))] = row["activation"]
        return observed
    
    
    def reader_messages(observed):
        results = "\n".join(f"- {' '.join(PROBES[p])} -> {y:g}" for p, y in observed.items())
        options = f"The unit fires (1) or not (0). It responds to exactly one of these: {', '.join(HYPOTHESES)}. (warm = red or orange, round shape = circle or octagon)"
        return [{"role": "system", "content": READER_SYSTEM}, {"role": "user", "content": f"{options}\nResults:\n{results}\nWhich explanation fits every result?"}]
    
    
    planted_tools = [utils.planted_tool(PROBES, planted_predictions[h]) for h in range(len(HYPOTHESES))]
    planted_histories = run_llm_agents(propose, [PLANTED_BRIEF] * len(HYPOTHESES), planted_tools, budget=8)
    planted_observed = [planted_evidence(history) for history in planted_histories]
    replies = verbalizers_utils.generate_chat(qwen_tokenizer, qwen, [reader_messages(observed) for observed in planted_observed], max_new_tokens=12)
    
    red_circle_call = {"tool": "activation", "color": "red", "shape": "circle"}
    print(f"What Qwen did on the {HYPOTHESES[1]!r} unit:")
    for row, label in zip(planted_histories[1], label_calls(planted_histories[1], (red_circle_call,))):
        print(f"  {label:>8}: {format_record(row)}")
    table = []
    for h, name in enumerate(HYPOTHESES):
        labels = label_calls(planted_histories[h], (red_circle_call,))
        survivors = int((hypothesis_weights(planted_predictions, planted_observed[h], sigma=0.1) > 0.01).sum())
        table.append([name, labels.count("new"), labels.count("repeated"), labels.count("rejected"), survivors, utils.read_choice(replies[h], HYPOTHESES)])
    table = pd.DataFrame(table, columns=["unit", "new", "repeated", "rejected", "explanations left (ideal reader)", "Qwen's own reading"])
    display(table)
    print("identified by the ideal reader:", int((table["explanations left (ideal reader)"] == 1).sum()), "of 9 | read correctly by Qwen:", int((table["unit"] == table["Qwen's own reading"]).sum()), "of 9")

# %%

BUDGET = 6  # observations after the first excerpt
SIGMA = 0.7  # how large a miss the reader forgives (a miss is 1)
FIRES = 1.0  # an activation of at least 1 out of 10 counts as firing

# %%

if MAIN:
    gpt2 = utils.load_gpt2(device)
    sae8 = utils.load_sae(8, device)
    pile = utils.load_pile_tokens(gpt2, 2000)
    excerpt_tokens, score_tokens = pile[:1000], pile[1000:]
    
    # 96 random latents. We used the middle 32 to choose `SIGMA` and `FIRES`, so the results come from the other 64
    shuffled_latents = utils.pick_latents(gpt2, sae8, excerpt_tokens, 96, seed=0)
    candidate_grids = utils.build_edit_grids(gpt2, sae8, excerpt_tokens, shuffled_latents[:32] + shuffled_latents[64:])
    
    grids = [g for g in candidate_grids if g.probe.acts[0, 0] >= 5]
    print(f"{len(candidate_grids)} latents; {len(grids)} still fire (activation 5 or more) when their top excerpt is cut out of its document and run on its own")

# %%

if MAIN:
    fig, axes = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
    for grid, ax in zip([grids[i] for i in [0, 47, 3, 48, 34, 14, 32, 51]], axes.flat):
        probe = grid.probe
        image = ax.imshow(probe.acts, cmap="Blues", vmin=0, vmax=10, aspect="auto")
        ax.set_xticks(range(len(probe.words)), [utils.tick(w, stop=10) for w in probe.words], rotation=50, ha="right", fontsize=8)
        ax.set_yticks(range(len(probe.contexts)), ["…" + utils.tick(c, start=-13) for c in probe.contexts], fontsize=8)
        for cell in probe.excerpt_cells:
            row, column = divmod(cell, len(probe.words))
            ax.add_patch(plt.Rectangle((column - 0.46, row - 0.46), 0.92, 0.92, fill=False, lw=1.6, color="#d18f00"))
        ax.axvline(probe.n_excerpt_words - 0.5, color="#c8553d", lw=1)
        ax.axhline(probe.n_excerpt_contexts - 0.5, color="#c8553d", lw=1)
        ax.set_title(f"latent {grid.latent}")
    fig.suptitle("Every context (rows) with every word (columns). Orange boxes: the top excerpts. Right of / below the red lines: unrelated words and contexts")
    fig.colorbar(image, ax=axes, shrink=0.8, label="activation on the last word (0 to 10)")
    plt.show()
    
    
    def firing_rate(cells_of):
        """How often a latent fires (activation of at least FIRES) on the cells that `cells_of(probe grid)` picks."""
        return np.mean([g.probe.acts.ravel()[cell] >= FIRES for g in grids for cell in cells_of(g.probe)])
    
    
    print(f"Over all {len(grids)} latents, how often does it fire on ...")
    print(f"  its other top excerpts:                                  {firing_rate(lambda p: p.excerpt_cells[1:]):.0%}")
    print(f"  the word of its strongest excerpt after 'He wrote the word': {firing_rate(lambda p: [p.n_excerpt_contexts * len(p.words)]):.0%}")
    print(f"  an unrelated word after the context of that excerpt:      {firing_rate(lambda p: range(p.n_excerpt_words, len(p.words))):.0%}")

# %%

WORD_SETS = ("this word", "excerpt words", "any word")
CONTEXT_SETS = ("this context", "excerpt contexts", "any context")
EDIT_HYPOTHESES = [f"{w}, {c}" for w in WORD_SETS for c in CONTEXT_SETS]


def edit_predictions(n_contexts: int, n_words: int, n_excerpt_contexts: int, n_excerpt_words: int) -> np.ndarray:
    """What each of the nine EDIT_HYPOTHESES predicts for every cell of an edit grid (1 = fires)."""
    rows, columns = np.divmod(np.arange(n_contexts * n_words), n_words)
    return np.array(
        [
            (columns < word_limit) & (rows < context_limit)
            for word_limit in (1, n_excerpt_words, n_words)
            for context_limit in (1, n_excerpt_contexts, n_contexts)
        ],
        dtype=float,
    )


if MAIN:
    tests.test_edit_predictions(edit_predictions)

# %%

def evidence_curve(predictions, fired, calls, test_predictions, test_fired, sigma) -> np.ndarray:
    """Error on the test sentences after reading the starting observation and the first k calls, for k = 0 .. len(calls)."""
    observed = {0: 1.0}
    errors = []
    for cell in [None, *calls]:
        if cell is not None:
            observed[cell] = fired[cell]
        belief = hypothesis_weights(predictions, observed, sigma) @ test_predictions
        errors.append(((belief - test_fired) ** 2).mean())
    return np.array(errors)


if MAIN:
    tests.test_evidence_curve(evidence_curve)

# %%

if MAIN:
    def fires(acts):
        return (acts.ravel() >= FIRES).astype(float)
    
    
    def grid_table(grid):
        return edit_predictions(*grid.acts.shape, grid.n_excerpt_contexts, grid.n_excerpt_words)
    
    
    def controller_calls(grid, responses, budget=BUDGET):
        """The cells your controller picks when the latent answers with `responses`."""
        return run_controller(grid_table(grid.probe), lambda cell: responses[cell], {0: 1.0}, budget, sigma=SIGMA)["order"]
    
    
    def curve_for(grid, calls, responses=None, budget=BUDGET):
        """`evidence_curve` for one latent, padded if the calls stopped early. Cell 0 is not a test sentence."""
        responses = fires(grid.probe.acts) if responses is None else responses
        calls = list(calls) + [None] * (budget - len(calls))
        return evidence_curve(grid_table(grid.probe), responses, calls, grid_table(grid.test)[:, 1:], fires(grid.test.acts)[1:], SIGMA)
    
    
    def random_calls(grid, seed, budget=BUDGET):
        return np.random.default_rng(seed).permutation(np.arange(1, grid.probe.acts.size))[:budget].tolist()
    
    
    curves = {
        "more top excerpts": np.array([curve_for(g, g.probe.excerpt_cells[1 : BUDGET + 1]) for g in grids]),
        "random edits": np.array([np.mean([curve_for(g, random_calls(g, seed)) for seed in range(20)], axis=0) for g in grids]),
        "disagreement": np.array([curve_for(g, controller_calls(g, fires(g.probe.acts))) for g in grids]),
        "disagreement, wrong answers": np.array(
            [curve_for(g, controller_calls(g, fires(g.other_acts)), fires(g.other_acts)) for g in grids]
        ),
    }
    STYLE = {
        "more top excerpts": ("#c8553d", "^-"),
        "random edits": ("#888888", "s--"),
        "disagreement": ("#2a6f97", "o-"),
        "disagreement, wrong answers": ("#2a6f97", "o:"),
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for name, curve in curves.items():
        color, style = STYLE[name]
        ax.plot(curve.mean(0), style, color=color, label=name)
    ax.set(xlabel="observations after the first excerpt", ylabel="error on new sentences (mean squared)", ylim=(0, None))
    ax.set_title(f"What the same reader learns from different evidence ({len(grids)} GPT-2 latents)")
    ax.legend()
    fig.tight_layout()
    plt.show()
    print(f"start, one excerpt: {curves['disagreement'][:, 0].mean():.3f}")
    for name, curve in curves.items():
        print(f"{name:>28}: {' '.join(f'{value:.3f}' for value in curve.mean(0)[1:])}")

# %%

def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a - b over latents, with a 95% bootstrap interval from resampling latents."""
    difference = a - b
    picks = np.random.default_rng(seed).integers(0, len(difference), (n_boot, len(difference)))
    low, high = np.quantile(difference[picks].mean(axis=1), [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)


if MAIN:
    tests.test_paired_bootstrap(paired_bootstrap)

    def compare(a, b, scores):
        mean, low, high = paired_bootstrap(scores[a], scores[b])
        print(f"{a} - {b}: {mean:+.3f}  [{low:+.3f}, {high:+.3f}]")

    final = {name: curve[:, -1] for name, curve in curves.items()}
    final["start"] = curves["disagreement"][:, 0]
    print(f"Difference in error after {BUDGET} observations, with 95% intervals over {len(grids)} latents (negative = the first is better):")
    for a, b in [("more top excerpts", "start"), ("disagreement", "start"), ("disagreement", "more top excerpts"), ("random edits", "more top excerpts"), ("disagreement", "random edits")]:
        compare(a, b, final)

# %%

def call_information(predictions, fired, calls, sigma) -> list[float]:
    """How much the explanations disagreed about each call just before it was made; 0 for rejected and repeated calls."""
    observed, information = {0: 1.0}, []
    for cell in calls:
        if cell is None or cell in observed:
            information.append(0.0)
            continue
        weights = hypothesis_weights(predictions, observed, sigma)
        information.append(float(probe_disagreement(predictions, weights)[cell]))
        observed[cell] = fired[cell]
    return information


if MAIN:
    tests.test_call_information(call_information)

# %%

if MAIN:
    agent_histories, agent_calls = {}, {}
    briefs = [utils.grid_brief(g.probe) for g in grids]
    for name, responses in {
        "Qwen": [g.probe.acts for g in grids],
        "Qwen, wrong answers": [g.other_acts for g in grids],
    }.items():
        tools = [utils.grid_tool(g.probe, acts) for g, acts in zip(grids, responses)]
        agent_histories[name] = run_llm_agents(propose, briefs, tools, BUDGET)
        agent_calls[name] = [[row.get("cell") for row in history] for history in agent_histories[name]]
        curves[name] = np.array([curve_for(g, calls, fires(acts)) for g, calls, acts in zip(grids, agent_calls[name], responses)])
    
    known = ({"tool": "activation", "context": "A", "word": "1"},)
    example = 0
    print(f"Qwen on latent {grids[example].latent}:")
    history = agent_histories["Qwen"][example]
    for row, label in zip(history, label_calls(history, known)):
        what = "" if "error" in row else f"   ({utils.show(grids[example].probe.contexts[row['cell'] // len(grids[example].probe.words)])} + {utils.show(grids[example].probe.words[row['cell'] % len(grids[example].probe.words)])})"
        print(f"  {label:>8}: {format_record(row)}{what}")

# %%

if MAIN:
    def draw_calls(ax, calls_per_latent, title):
        """Latent x call grid: blue = new (darker = more informative), orange = the answer was known, x = rejected."""
        canvas = np.ones((len(grids), BUDGET, 3))
        counts = {"new": 0, "repeated": 0, "rejected": 0, "none needed": 0}
        information = []
        for row, (grid, calls) in enumerate(zip(grids, calls_per_latent)):
            worth = call_information(grid_table(grid.probe), fires(grid.probe.acts), calls, SIGMA)
            information.append(sum(worth))
            seen = {0}
            for k in range(BUDGET):
                if k >= len(calls):
                    counts["none needed"] += 1
                elif calls[k] is None:
                    counts["rejected"] += 1
                    ax.text(k, row, "x", ha="center", va="center", fontsize=7, color="black")
                elif calls[k] in seen:
                    counts["repeated"] += 1
                    canvas[row, k] = plt.matplotlib.colors.to_rgb("#f2a541")
                else:
                    counts["new"] += 1
                    seen.add(calls[k])
                    canvas[row, k] = plt.cm.Blues(0.12 + 0.85 * min(1, worth[k] / 0.25))[:3]
        ax.imshow(canvas, aspect="auto")
        ax.set(xticks=range(BUDGET), xticklabels=range(1, BUDGET + 1), xlabel="call", title=title)
        ax.set_yticks([])
        return counts, float(np.mean(information))
    
    
    controller = [controller_calls(g, fires(g.probe.acts)) for g in grids]
    fig, axes = plt.subplots(1, 3, figsize=(13, 8.5), width_ratios=[1, 1, 1.5], layout="constrained")
    counts = {
        "Qwen": draw_calls(axes[0], agent_calls["Qwen"], "Qwen's calls"),
        "your controller": draw_calls(axes[1], controller, "your controller's calls"),
    }
    axes[0].set_ylabel(f"{len(grids)} latents, one row each")
    final = {name: curve[:, -1] for name, curve in curves.items()}
    final["one excerpt"] = curves["disagreement"][:, 0]
    order = ["one excerpt", "more top excerpts", "Qwen", "Qwen, wrong answers", "random edits", "disagreement", "disagreement, wrong answers"]
    colors = ["black", "#c8553d", "#f2a541", "#f2a541", "#888888", "#2a6f97", "#2a6f97"]
    for y, (name, color) in enumerate(zip(order, colors)):
        mean, low, high = paired_bootstrap(final[name], final["more top excerpts"])
        hollow = "wrong" in name
        axes[2].errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", ms=8, color=color, mfc="white" if hollow else color, capsize=4)
    axes[2].axvline(0, color="#c8553d", lw=0.8, ls=":")
    axes[2].set(yticks=range(len(order)), yticklabels=order, xlabel="error on new sentences, compared with 6 more top excerpts\n(left = better; paired over latents, 95% interval)")
    axes[2].invert_yaxis()
    axes[2].set_title("What the evidence was worth")
    fig.suptitle("Blue: new, darker = the explanations disagreed more. Orange: the answer was already known. x: rejected")
    plt.show()
    for name, (count, information) in counts.items():
        print(f"{name:>16}: {count}, information per latent {information:.2f}")
    print("error after the full budget:", {name: round(float(final[name].mean()), 3) for name in order})
    for a, b in [("Qwen", "more top excerpts"), ("Qwen", "random edits"), ("Qwen", "disagreement"), ("Qwen", "one excerpt"), ("Qwen, wrong answers", "one excerpt")]:
        compare(a, b, final)

# %%

if MAIN:
    ROW = 47  # any index into `grids`
    my_calls = ["B1", "C1", "D1", "E1", "F1", "G1"]  # context letter + word number
    
    play = grids[ROW]
    n_words = len(play.probe.words)
    print(utils.grid_brief(play.probe).split("Is it the word")[0])
    my_cells = [utils.CONTEXT_NAMES.index(call[0]) * n_words + int(call[1:]) - 1 for call in my_calls]
    if any(int(call[1:]) > n_words or utils.CONTEXT_NAMES.index(call[0]) >= len(play.probe.contexts) for call in my_calls):
        raise ValueError(f"this latent has contexts A to {utils.CONTEXT_NAMES[len(play.probe.contexts) - 1]} and words 1 to {n_words}")
    contestants = {
        "you": my_cells,
        "Qwen": agent_calls["Qwen"][ROW],
        "your controller": controller_calls(play, fires(play.probe.acts)),
        "more top excerpts": play.probe.excerpt_cells[1 : BUDGET + 1],
    }
    for name, calls in contestants.items():
        cells = ", ".join("rejected" if c is None else f"{utils.CONTEXT_NAMES[c // n_words]}{c % n_words + 1}={play.probe.acts.ravel()[c]:.0f}" for c in calls)
        worth = sum(call_information(grid_table(play.probe), fires(play.probe.acts), calls, SIGMA))
        print(f"{name:>17}: error {curve_for(play, calls)[0]:.3f} -> {curve_for(play, calls)[-1]:.3f}, information {worth:.2f}   {cells}")

# %%

def explanation_messages(evidence: list[tuple[str, float]]) -> list[dict[str, str]]:
    """The chat that asks a language model to explain a latent from sentences and the activation on their last word."""
    system = (
        "You are an interpretability researcher. You see short texts and how strongly one feature of a language model "
        "fires on the LAST word of each text, from 0 to 10. Explain what the feature responds to: name the words it "
        "needs, and the context it needs if the word alone is not enough. A 0 means that the feature did not fire, so "
        "your explanation must not cover that text. Answer with one phrase of at most 20 words."
    )
    log = "\n".join(f"{sentence!r} -> {activation:.1f}" for sentence, activation in evidence)
    return [{"role": "system", "content": system}, {"role": "user", "content": log}]


if MAIN:
    tests.test_explanation_messages(explanation_messages)

# %%

if MAIN:
    def evidence_lines(grid, calls):
        """The (sentence, activation) pairs behind a list of calls, starting with the strongest excerpt; repeats and rejections add nothing."""
        cells = dict.fromkeys([0] + [cell for cell in calls if cell is not None])
        acts = grid.probe.acts.ravel()
        return [("".join(grid.probe.tokens[cell]).replace("\n", "↵"), float(acts[cell])) for cell in cells]
    
    
    sources = {
        "one excerpt": [[] for _ in grids],
        "more top excerpts": [g.probe.excerpt_cells[1 : BUDGET + 1] for g in grids],
        "Qwen's experiments": agent_calls["Qwen"],
        "random edits": [random_calls(g, seed=0) for g in grids],
        "disagreement": controller,
    }
    explanations = {}
    for name, calls in sources.items():
        chats = [explanation_messages(evidence_lines(g, c)) for g, c in zip(grids, calls)]
        explanations[name] = [verbalizers.clean_explanation(r) for r in verbalizers_utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=50)]
    explanations["another latent's"] = explanations["disagreement"][1:] + explanations["disagreement"][:1]
    
    for j in [0, 47, 3, 34]:
        print(f"latent {grids[j].latent}")
        for name in ("more top excerpts", "disagreement"):
            print(f"  {name:>18}: {explanations[name][j]}")

# %%

if MAIN:
    corpus_acts = utils.sae_acts(gpt2, sae8, score_tokens, [g.latent for g in grids])
    windows = []
    for j in range(len(grids)):
        places = verbalizers.scoring_examples(corpus_acts[..., j], t.Generator().manual_seed(j), n_top=5, n_random=5)
        windows.append([verbalizers.get_window(gpt2, score_tokens, corpus_acts[..., j], seq, pos) for seq, pos in places])
    
    
    # the same 16 test sentences for every source, never sentence 0 (the excerpt that starts the test grid)
    test_cells = [np.random.default_rng(j).permutation(np.arange(1, g.test.acts.size))[:16] for j, g in enumerate(grids)]
    
    
    def simulate(requests):
        return verbalizers.simulate_activations(qwen_tokenizer, qwen, requests, batch_size=64)
    
    
    def usual_scores(texts):
        """[7.2]'s simulation score on 5 top and 5 random corpus excerpts, one number per latent."""
        predicted = iter(simulate([(text, toks) for text, latent_windows in zip(texts, windows) for toks, _ in latent_windows]))
        return np.array([verbalizers.correlation_score(t.cat([next(predicted) for _ in w]), t.cat([acts for _, acts in w])) for w in windows])
    
    
    def edit_scores(texts):
        """Correlation between simulated and real activations on the last word of the 16 test sentences, one number per latent."""
        predicted = iter(simulate([(text, g.test.tokens[cell]) for text, g, cells in zip(texts, grids, test_cells) for cell in cells]))
        return np.array(
            [
                verbalizers.correlation_score(t.stack([next(predicted)[-1] for _ in cells]), t.tensor(g.test.acts.ravel()[cells], dtype=t.float32))
                for g, cells in zip(grids, test_cells)
            ]
        )
    
    
    scores = {
        "usual score": {name: usual_scores(texts) for name, texts in explanations.items()},
        "edit score": {name: edit_scores(texts) for name, texts in explanations.items()},
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, (title, by_source) in zip(axes, scores.items()):
        for y, (name, values) in enumerate(by_source.items()):
            mean, low, high = paired_bootstrap(values, np.zeros_like(values))
            color = {"more top excerpts": "#c8553d", "disagreement": "#2a6f97", "Qwen's experiments": "#f2a541"}.get(name, "#888888")
            ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", ms=8, capsize=4, color=color)
        ax.axvline(0, color="black", lw=0.8, ls=":")
        ax.set(title=title, xlabel="correlation (mean over latents, 95% interval)")
    axes[0].set(yticks=range(len(explanations)), yticklabels=explanations)
    axes[0].invert_yaxis()
    fig.suptitle("Explanations written by Qwen from different evidence")
    fig.tight_layout()
    plt.show()
    for title, by_source in scores.items():
        print(title, {name: round(float(values.mean()), 3) for name, values in by_source.items()})
        for a, b in [("disagreement", "more top excerpts"), ("disagreement", "random edits"), ("Qwen's experiments", "more top excerpts"), ("more top excerpts", "one excerpt"), ("disagreement", "another latent's")]:
            compare(a, b, by_source)

# %%

my_answers = {  # one letter each, "a" to "e"
    "Q1": "",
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("b", points=1),
        "Q2": Interval("a", points=2),
        "Q3": Interval("d", points=2),
        "Q4": Interval("c", points=3),
        "Q5": Interval("e", points=3),
    }
)
quiz.score(my_answers)

# %%

if MAIN:
    QUIZ_EDGES = {"Q1": [1, 2, 3, 4], "Q2": [3, 5, 7, 9], "Q3": [0.11, 0.14, 0.165, 0.21], "Q4": [0.25, 0.45, 0.75, 0.9], "Q5": [0.05, 0.2, 0.4, 0.6]}
    quiz_values = {}
    
    # Q1: the first observation is a red star
    anything, red_star = HYPOTHESES.index("any thing"), PROBES.index(("red", "star"))
    q1_run = run_controller(planted_predictions, lambda p: planted_predictions[anything, p], {red_star: 1.0}, budget=6)
    quiz_values["Q1"] = len(q1_run["order"])
    
    # Q2: four probes at once, without updating in between
    first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, sigma=0.1))
    first_map[RED_CIRCLE] = -1
    batch = [int(p) for p in np.argsort(-first_map, kind="stable")[:4]]
    batch_left = []
    for h in range(len(HYPOTHESES)):
        observed = {RED_CIRCLE: 1.0, **{p: planted_predictions[h, p] for p in batch}}
        batch_left.append(int((hypothesis_weights(planted_predictions, observed, sigma=0.1) > 0.01).sum()))
    quiz_values["Q2"] = batch_left.count(1)
    
    # Q3: three excerpts, then three experiments
    mixed = []
    for g in grids:
        responses, seen = fires(g.probe.acts), g.probe.excerpt_cells[1:4]
        observed = {0: 1.0, **{cell: responses[cell] for cell in seen}}
        chosen = run_controller(grid_table(g.probe), lambda cell: responses[cell], observed, 3, sigma=SIGMA)["order"]
        mixed.append(curve_for(g, seen + chosen))
    mixed = np.array(mixed)
    quiz_values["Q3"] = float(mixed[:, -1].mean())
    
    # Q4: layer 2
    sae2 = utils.load_sae(2, device)
    grids2 = utils.build_edit_grids(gpt2, sae2, excerpt_tokens, utils.pick_latents(gpt2, sae2, excerpt_tokens, 64, seed=0))
    grids2 = [g for g in grids2 if g.probe.acts[0, 0] >= 5]
    quiz_values["Q4"] = float(np.mean([g.probe.acts[g.probe.n_excerpt_contexts, 0] >= FIRES for g in grids2]))
    
    # Q5: Qwen writes its own sentences
    text_latents = [g.latent for g in grids[:32]]
    text_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, text_latents)
    text_histories = run_llm_agents(
        propose,
        [utils.text_brief(gpt2, excerpt_tokens, text_acts[..., j]) for j in range(len(text_latents))],
        [utils.TextWorld(gpt2, sae8, latent, text_acts[..., j].max().item()).tool for j, latent in enumerate(text_latents)],
        budget=8,
    )
    text_labels = [label_calls(history) for history in text_histories]
    quiz_values["Q5"] = float(np.mean([label == "repeated" for labels in text_labels for label in labels]))
    
    print(f"Q1: {quiz_values['Q1']} experiment(s), {q1_run['reason']}")
    print(f"Q2: ran {', '.join(' '.join(PROBES[p]) for p in batch)}; explanations left per unit {batch_left}, {quiz_values['Q2']} units identified")
    print(f"Q3: error {mixed[:, 0].mean():.3f} at the start, {mixed[:, 3].mean():.3f} after 3 excerpts, {quiz_values['Q3']:.3f} after 3 experiments more")
    print(f"Q4: {quiz_values['Q4']:.0%} of {len(grids2)} layer-2 latents fire on their word after an unrelated context")
    print(f"Q5: {quiz_values['Q5']:.0%} of calls repeated, {np.mean([label == 'rejected' for labels in text_labels for label in labels]):.0%} rejected; new sentences per latent: {[labels.count('new') for labels in text_labels]}")
    for question, edges in QUIZ_EDGES.items():
        letter = "abcde"[sum(quiz_values[question] >= edge for edge in edges)]
        assert letter == quiz.questions[question].key, f"{question}: the run gives {letter}, the key says {quiz.questions[question].key}"
    print("The written key matches these runs.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), width_ratios=[1, 1.3, 1, 1.3])
    axes[0].bar(["one at a time,\nupdating", "four at once"], [len(HYPOTHESES), quiz_values["Q2"]], color=["#2a6f97", "#888888"])
    axes[0].set(title="Q2: units identified (of 9)", ylim=(0, 9.5))
    axes[1].plot(curves["more top excerpts"].mean(0), "^-", color="#c8553d", label="6 excerpts")
    axes[1].plot(mixed.mean(0), "D-", color="#7a5195", label="3 excerpts, then 3 experiments")
    axes[1].plot(curves["disagreement"].mean(0), "o-", color="#2a6f97", label="6 experiments")
    axes[1].set(title="Q3: error on new sentences", xlabel="observations after the first excerpt", ylim=(0, 0.3))
    axes[1].legend(fontsize=8)
    word_alone = np.mean([g.probe.acts[g.probe.n_excerpt_contexts, 0] >= FIRES for g in grids])
    axes[2].bar(["layer 8", "layer 2"], [word_alone, quiz_values["Q4"]], color=["#888888", "#2a6f97"])
    axes[2].set(title="Q4: fires on its word\nin an unrelated context", ylim=(0, 1))
    color_of = {"new": "#2a6f97", "repeated": "#f2a541", "rejected": "#000000"}
    canvas = np.array([[plt.matplotlib.colors.to_rgb(color_of[label]) for label in labels] for labels in text_labels])
    axes[3].imshow(canvas, aspect="auto")
    axes[3].set(title="Q5: Qwen writes its own sentences\n(blue new, orange repeated, black rejected)", xlabel="call", ylabel="latent", xticks=range(8), xticklabels=range(1, 9), yticks=[])
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    LATENT = 23740  # any latent of the layer-8 SAE
    
    latent_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, [LATENT])[..., 0]
    world = utils.TextWorld(gpt2, sae8, LATENT, latent_acts.max().item())
    
    
    def up_to_strongest_word(text):
        """(text cut off after the token with the largest activation, that activation)."""
        toks, acts = world.token_acts(text)
        if acts.max() == 0:
            return text.replace("\n", "↵"), 0.0
        return "".join(toks[: int(acts.argmax()) + 1]).replace("\n", "↵"), acts.max().item()
    
    
    [history] = run_llm_agents(propose, [utils.text_brief(gpt2, excerpt_tokens, latent_acts)], [world.tool], budget=8)
    for k, (row, label) in enumerate(zip(history, label_calls(history)), 1):
        print(f"call {k} ({label}): {format_record(row)}")
    
    top_texts = [
        "".join(verbalizers.get_window(gpt2, excerpt_tokens, latent_acts, seq, pos)[0])
        for seq, pos in verbalizers.top_activating_examples(latent_acts, 8)
    ]
    own_texts = list(dict.fromkeys(row["action"]["text"] for row in history if "error" not in row))
    for name, texts in {"8 strongest excerpts": top_texts, "1 excerpt + the agent's sentences": [top_texts[0], *own_texts]}.items():
        chat = explanation_messages([up_to_strongest_word(text) for text in texts])
        reply = verbalizers_utils.generate_chat(qwen_tokenizer, qwen, [chat], max_new_tokens=50)[0]
        print(f"explanation from {name}: {verbalizers.clean_explanation(reply)}")

# %%
