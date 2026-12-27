# %%


import contextlib
import io
import itertools
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t

chapter = "chapter7_activation_to_language"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part6_interpretability_agents.tests as tests
import part6_interpretability_agents.utils as utils

# Part 4 reuses the explainer and the score you built in [7.2] (importing it prints that lesson's quiz table, which we don't need)
with contextlib.redirect_stdout(io.StringIO()):
    import part2_feature_verbalizers.solutions as verbalizers

MAIN = __name__ == "__main__"

# %%

BUDGET = 6  # observations after the first excerpt
SIGMA = 0.7  # how large a miss the reader forgives (a miss is 1); you'll meet it in Part 2
FIRES = 1.0  # an activation of at least 1 out of 10 counts as firing

# %%

if MAIN:
    device = t.device("cuda" if t.cuda.is_available() else "cpu")
    gpt2 = utils.load_gpt2(device)
    sae8 = utils.load_sae(8, device)
    pile = utils.load_pile_tokens(gpt2, 2000)
    excerpt_tokens, score_tokens = pile[:1000], pile[1000:]
    
    # 96 random latents. We used the middle 32 to choose `SIGMA`, `FIRES` and our prompts, so the results come from the other 64
    shuffled_latents = utils.pick_latents(gpt2, sae8, excerpt_tokens, 96, seed=0)
    candidate_grids = utils.build_edit_grids(gpt2, sae8, excerpt_tokens, shuffled_latents[:32] + shuffled_latents[64:])
    
    grids = [g for g in candidate_grids if g.probe.acts[0, 0] >= 5]
    print(f"{len(candidate_grids)} latents; {len(grids)} still fire (activation 5 or more) when their top excerpt is cut out of its document and run on its own")
    print("strongest activation anywhere in the grids of the others:", sorted(round(float(g.probe.acts.max()), 1) for g in candidate_grids if g.probe.acts[0, 0] < 5))

# %%

def one_edit_views(grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Activations on the excerpts, on their words after an unrelated context, and on their contexts before an unrelated word."""
    rows, columns = np.divmod(np.array(grid.excerpt_cells), grid.acts.shape[1])
    return grid.acts[rows, columns], grid.acts[grid.n_excerpt_contexts, columns], grid.acts[rows, grid.n_excerpt_words]


if MAIN:
    tests.test_one_edit_views(one_edit_views)

# %%

if MAIN:
    views = np.array([one_edit_views(g.probe) for g in grids])  # (latent, view, excerpt)
    rates = (views >= FIRES).mean(axis=2)
    group = np.where((rates[:, 1] >= 0.5) & (rates[:, 1] >= rates[:, 2]), 0, np.where(rates[:, 2] >= 0.5, 1, 2))
    row_order = np.lexsort((-views[:, 1:].mean(axis=(1, 2)), group))
    GROUPS = ["the word is enough", "the context is enough", "needs both"]
    sizes = [int((group == k).sum()) for k in range(3)]
    
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 7.4), sharey=True, layout="constrained")
    for v, (ax, title) in enumerate(zip(axes, ["its 7 top excerpts", "the same words after\n“He wrote the word”", "the same contexts,\nthen “ table”"])):
        image = ax.imshow(views[row_order, v], cmap="Blues", vmin=0, vmax=10, aspect="auto", interpolation="nearest")
        ax.set(title=f"{title}\nfires on {(views[:, v] >= FIRES).mean():.0%} of cells", xlabel="excerpt", xticks=range(7), xticklabels=range(1, 8))
        for edge in np.cumsum(sizes)[:-1]:
            ax.axhline(edge - 0.5, color="#c8553d", lw=1.5)
    axes[0].set_yticks(np.cumsum(sizes) - np.array(sizes) / 2 - 0.5, [f"{name}\n{size} latents" for name, size in zip(GROUPS, sizes)])
    fig.colorbar(image, ax=axes, shrink=0.8, label="activation on the last word (0 to 10)")
    fig.suptitle(f"On their top excerpts, {len(grids)} latents look the same. One edit tells them apart.")
    plt.show()
    for v, name in enumerate(["top excerpts", "words after an unrelated context", "contexts before an unrelated word"]):
        print(f"{name:>34}: fires on {(views[:, v] >= FIRES).mean():.0%} of cells")
    print("groups:", dict(zip(GROUPS, sizes)), "| latents that pass both rules:", int((rates[:, 1:] >= 0.5).all(axis=1).sum()))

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

if MAIN:
    first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, sigma=0.1))
    print("disagreement of the nine explanations, after one red circle that fired")
    print(pd.DataFrame(first_map.reshape(len(COLORS), len(SHAPES)).round(3), index=COLORS, columns=SHAPES).to_string())

# %%

def choose_probe(predictions: np.ndarray, weights: np.ndarray, observed: dict[int, float]) -> int | None:
    """The unobserved probe on which the believed hypotheses disagree most, or None if no probe can separate them."""
    scores = probe_disagreement(predictions, weights)
    scores[list(observed)] = -1.0
    if scores.max() <= 1e-9:
        return None
    return int(np.flatnonzero(scores >= scores.max() - 1e-9)[0])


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

def draw_probe_map(ax, values, observed, chosen=None, title="", vmax=0.25):
    """The 25 objects on a colour x shape grid; the background is `values`, numbers are observed responses."""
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
        """The unseen probe with the largest expected activation (the first one, if there is a tie)."""
        expected = weights @ predictions
        expected[list(observed)] = -1.0
        return int(np.flatnonzero(expected >= expected.max() - 1e-9)[0])
    
    
    def experiments_needed(policy):
        """For each of the nine units, the number of experiments until it is identified."""
        runs = [run_controller(planted_predictions, lambda p: truth[p], {RED_CIRCLE: 1.0}, 24, policy) for truth in planted_predictions]
        return [len(run["order"]) for run in runs]
    
    
    needed = pd.DataFrame(
        {
            "disagreement": experiments_needed(choose_probe),
            "confirming": experiments_needed(confirming_policy),
            "random (mean)": np.mean([experiments_needed(random_policy(np.random.default_rng(seed))) for seed in range(200)], axis=0).round(1),
        },
        index=HYPOTHESES,
    )
    print("experiments until the unit is identified")
    print(needed.to_string())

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

def fires(acts):
    return (acts.ravel() >= FIRES).astype(float)


def grid_table(grid):
    return edit_predictions(*grid.acts.shape, grid.n_excerpt_contexts, grid.n_excerpt_words)


def run_on_latent(grid, acts, start=(), budget=BUDGET):
    """Your controller on the edits of one latent, when it answers with `acts`. The cells in `start` are known beforehand."""
    responses = fires(acts)
    observed = {0: 1.0, **{cell: responses[cell] for cell in start}}
    return run_controller(grid_table(grid.probe), lambda cell: responses[cell], observed, budget, sigma=SIGMA)


def controller_calls(grid, acts, start=(), budget=BUDGET):
    """Only the cells that it picks."""
    return run_on_latent(grid, acts, start, budget)["order"]

# %%

if MAIN:
    for j in [3, 34, 32, 51]:
        probe, run = grids[j].probe, run_on_latent(grids[j], grids[j].probe.acts)
        belief = run["weights"][-1]
        print(f"latent {grids[j].latent}: believes '{EDIT_HYPOTHESES[belief.argmax()]}' ({belief.max():.2f}) after")
        for cell in run["order"]:
            row, column = divmod(cell, len(probe.words))
            print(f"    …{utils.show(probe.contexts[row])[1:-1][-18:]:>18} + {utils.show(probe.words[column]):<16} -> {'fires' if run['observed'][cell] else 'silent'}")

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
    """"new", "repeated" or "rejected" for every call in one unit's history. A call is repeated if its answer was already in
    `known` (what the agent was told at the start) or in an earlier row; upper case and spaces don't count."""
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

# %%

if MAIN:
    qwen_tokenizer, qwen = utils.load_qwen(device)
    
    
    def propose(chats):
        return utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=160)
    
    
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
    replies = utils.generate_chat(qwen_tokenizer, qwen, [reader_messages(observed) for observed in planted_observed], max_new_tokens=12)
    
    red_circle_call = {"tool": "activation", "color": "red", "shape": "circle"}
    print(f"What Qwen did on the {HYPOTHESES[1]!r} unit:")
    for row, label in zip(planted_histories[1], label_calls(planted_histories[1], (red_circle_call,))):
        print(f"  {label:>8}: {format_record(row).removeprefix('rejected ')}")
    table = []
    for h, name in enumerate(HYPOTHESES):
        labels = label_calls(planted_histories[h], (red_circle_call,))
        survivors = int((hypothesis_weights(planted_predictions, planted_observed[h], sigma=0.1) > 0.01).sum())
        table.append([name, labels.count("new"), labels.count("repeated"), labels.count("rejected"), survivors, utils.read_choice(replies[h], HYPOTHESES)])
    table = pd.DataFrame(table, columns=["unit", "new", "repeated", "rejected", "explanations left (ideal reader)", "Qwen's own reading"])
    print(table.to_string())
    print("identified by the ideal reader:", int((table["explanations left (ideal reader)"] == 1).sum()), "of 9 | read correctly by Qwen:", int((table["unit"] == table["Qwen's own reading"]).sum()), "of 9")

# %%

if MAIN:
    agent_histories, agent_calls = {}, {}
    known = ({"tool": "activation", "context": "A", "word": "1"},)
    
    
    def run_on_grids(name, repair=None, budget=BUDGET, order=None):
        """Run the agent on every latent, and keep the first six cells for which it got an answer. `order` can shuffle the menu."""
        briefs, tools = zip(*[utils.menu(g.probe, order(g.probe) if order else None) for g in grids])
        if repair is not None:
            tools = [repair(tool, *g.probe.acts.shape) for tool, g in zip(tools, grids)]
        agent_histories[name] = run_llm_agents(propose, briefs, tools, budget)
        agent_calls[name] = [[row["cell"] for row in history if "error" not in row][:BUDGET] for history in agent_histories[name]]
    
    
    def print_trace(name, example):
        history = agent_histories[name][example]
        print(f"{name} on latent {grids[example].latent}:")
        for row, label in zip(history, label_calls(history, known)):
            print(f"  {label:>8}: {format_record(row).removeprefix('rejected ')}")
    
    
    run_on_grids("Qwen")
    for example in [0, 47]:
        print_trace("Qwen", example)
    labels = [label for history in agent_histories["Qwen"] for label in label_calls(history, known)]
    print(f"all {len(labels)} calls:", {label: labels.count(label) for label in ("new", "repeated", "rejected")})

# %%

def repair_tool(tool, n_contexts: int, n_words: int):
    """`tool`, but with helpful error messages, and without running an experiment twice."""
    letters = ", ".join(utils.CONTEXT_NAMES[:n_contexts])
    answered = {0}  # the brief already contains the result of cell 0

    def repaired(action):
        try:
            row = tool(action)
        except ValueError as exc:
            raise ValueError(f"{exc}; the contexts are the letters {letters} and the words are the numbers 1 to {n_words}") from None
        if row["cell"] in answered:
            start = row["cell"] - row["cell"] % n_words
            still_open = [str(cell - start + 1) for cell in range(start, start + n_words) if cell not in answered]
            raise ValueError(f"this was already run. Words not run yet in this context: {', '.join(still_open) or 'none'}. The contexts are the letters {letters}")
        answered.add(row["cell"])
        return row

    return repaired


if MAIN:
    tests.test_repair_tool(repair_tool)

# %%

if MAIN:
    run_on_grids("Qwen, repaired", repair_tool, budget=2 * BUDGET)
    
    
    COLOR_OF = {"new": "#2a6f97", "new, in an excerpt's context": "#7fb069", "repeated": "#f2a541", "rejected": "#222222"}
    
    
    def draw_calls(ax, histories, title):
        """One row per latent, one column per reply. New experiments in one of the excerpts' contexts have their own color."""
        canvas = []
        for j, history in enumerate(histories):
            labels = label_calls(history, known)
            for k, row in enumerate(history):
                if labels[k] == "new" and row.get("cell", np.inf) < grids[j].probe.n_excerpt_contexts * len(grids[j].probe.words):
                    labels[k] = "new, in an excerpt's context"
            canvas.append([plt.matplotlib.colors.to_rgb(COLOR_OF[label]) for label in labels])
        ax.imshow(canvas, aspect="auto", interpolation="nearest")
        ax.set(title=title, xlabel="reply", xticks=range(len(canvas[0])), xticklabels=range(1, len(canvas[0]) + 1), yticks=[])
    
    
    def random_calls(grid, seed, budget=BUDGET):
        return np.random.default_rng(seed).permutation(np.arange(1, grid.probe.acts.size))[:budget].tolist()
    
    
    random_histories = [[dict(cell=cell, action={"cell": str(cell)}) for cell in random_calls(g, seed=j)] for j, g in enumerate(grids)]
    
    fig, axes = plt.subplots(1, 3, figsize=(11, 7), width_ratios=[1, 2, 1], layout="constrained")
    draw_calls(axes[0], agent_histories["Qwen"], "Qwen")
    draw_calls(axes[1], agent_histories["Qwen, repaired"], "Qwen, repaired")
    draw_calls(axes[2], random_histories, "random edits")
    axes[0].set_ylabel(f"{len(grids)} latents, one row each")
    names = ["new: a word after “He wrote the word”", "new: a word after an excerpt's context", "the answer was already known", "refused"]
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=color) for color in COLOR_OF.values()], names, loc="outside upper center", ncols=2)
    plt.show()
    
    
    def print_where(names):
        for name in names:
            distinct = [set(calls) - {0} for calls in agent_calls[name]]
            last_row = [cell >= g.probe.n_excerpt_contexts * len(g.probe.words) for g, cells in zip(grids, distinct) for cell in cells]
            print(f"{name:>21}: {np.mean([len(cells) for cells in distinct]):.1f} different experiments per latent, {np.mean(last_row):.0%} of them after “He wrote the word”")
    
    
    print_where(["Qwen", "Qwen, repaired"])
    print_trace("Qwen, repaired", 0)

# %%

def spread_tool(tool, n_contexts: int, n_words: int, per_context: int = 2):
    """The repaired tool, which also refuses more than `per_context` experiments in one context and says where to go instead."""
    repaired = repair_tool(tool, n_contexts, n_words)
    used = dict.fromkeys(utils.CONTEXT_NAMES[:n_contexts], 0)

    def spread(action):
        context = action.get("context", "").strip().upper()
        if used.get(context, 0) >= per_context:
            untried = [c for c, n in used.items() if n == 0]
            advice = f"contexts not tried yet: {', '.join(untried)}" if untried else f"contexts still allowed: {', '.join(c for c, n in used.items() if n < per_context)}"
            raise ValueError(f"you have run {per_context} experiments in context {context}, which is the limit; {advice}")
        row = repaired(action)
        used[context] += 1
        return row

    return spread

# %%

if MAIN:
    run_on_grids("Qwen, two per context", spread_tool, budget=2 * BUDGET)
    run_on_grids("Qwen, menu moved", repair_tool, budget=2 * BUDGET, order=utils.unrelated_context_first)
    print_where(["Qwen, repaired", "Qwen, two per context", "Qwen, menu moved"])
    
    example = 32  # the latent from the introduction
    probe = grids[example].probe
    panels = {name: agent_calls[name][example] for name in ("Qwen, repaired", "Qwen, two per context", "Qwen, menu moved")} | {"your controller": controller_calls(grids[example], probe.acts)}
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True, layout="constrained")
    for ax, (name, calls) in zip(axes, panels.items()):
        ax.imshow(probe.acts, cmap="Blues", vmin=0, vmax=10, aspect="auto")
        for k, cell in enumerate(calls):
            row, column = divmod(cell, len(probe.words))
            ax.scatter(column, row, s=260, color="#f2a541", edgecolor="black", zorder=2)
            ax.text(column, row, k + 1, ha="center", va="center", weight="bold", zorder=3)
        ax.set_xticks(range(len(probe.words)), [utils.tick(w, stop=10) for w in probe.words], rotation=50, ha="right", fontsize=8)
        ax.axhline(probe.n_excerpt_contexts - 0.5, color="#c8553d", lw=1)
        ax.axvline(probe.n_excerpt_words - 0.5, color="#c8553d", lw=1)
        ax.set_title(name)
    axes[0].set_yticks(range(len(probe.contexts)), ["…" + utils.tick(c, start=-13) for c in probe.contexts], fontsize=8)
    fig.suptitle(f"Where each of them looked (numbers: the order of the experiments, latent {grids[example].latent})")
    plt.show()

# %%

def held_out_error(predictions, fired, calls, test_predictions, test_fired, sigma) -> float:
    """Mean squared error on the test sentences of a reader that has seen cell 0 and `calls`."""
    observed = {0: 1.0, **{cell: fired[cell] for cell in calls}}
    belief = hypothesis_weights(predictions, observed, sigma) @ test_predictions
    return float(((belief - test_fired) ** 2).mean())


if MAIN:
    tests.test_held_out_error(held_out_error)

# %%

def told_predictions(probe, test):
    """What the nine explanations predict for the cells of a test grid."""
    return grid_table(test)


def reader_expects(grid, calls, predictions_for):
    """The reader's prediction for every cell of the test grid, after cell 0 and `calls`."""
    observed = {0: 1.0, **{cell: fires(grid.probe.acts)[cell] for cell in calls}}
    return hypothesis_weights(grid_table(grid.probe), observed, SIGMA) @ predictions_for(grid.probe, grid.test)


def show_sentences(grid, row, **readers):
    """The test sentences of one row of the test grid: what each reader expects, and what the latent does."""
    n_words = len(grid.test.words)
    print(f"{'test sentence':>40}  " + "  ".join(f"{name:>14}" for name in readers) + "   the latent")
    for cell in range(row * n_words, (row + 1) * n_words):
        sentence = "…" + (grid.test.contexts[row] + grid.test.words[cell % n_words]).replace("\n", "↵")[-38:]
        print(f"{sentence:>40}  " + "  ".join(f"{expects[cell]:>14.2f}" for expects in readers.values()) + f"   {'fires' if fires(grid.test.acts)[cell] else 'silent'}")

# %%

if MAIN:
    states = grids[34]
    calls = controller_calls(states, states.probe.acts)
    told = reader_expects(states, calls, told_predictions)
    print(f"latent {states.latent}. Words in its probe grid: {', '.join(utils.show(w) for w in states.probe.words)}")
    show_sentences(states, len(states.test.contexts) - 1, **{"reader expects": told})

# %%

if MAIN:
    KINDS = ["held-out top excerpts", "edits", "unrelated"]
    
    
    def paired_bootstrap(a, b, n_boot=10_000, seed=0):
        """Mean of a - b over latents, with a 95% interval: we resample latents, and keep the two errors of a latent together."""
        difference = a - b
        picks = np.random.default_rng(seed).integers(0, len(difference), (n_boot, len(difference)))
        low, high = np.quantile(difference[picks].mean(axis=1), [0.025, 0.975])
        return float(difference.mean()), float(low), float(high)
    
    
    def test_kinds(grid):
        """The test cells of a latent, and the kind (0, 1 or 2) of each."""
        cells = np.array(grid.test_cells)
        rows, columns = np.divmod(cells, len(grid.test.words))
        unrelated = (rows >= grid.test.n_excerpt_contexts) | (columns >= grid.test.n_excerpt_words)
        return cells, np.where(np.isin(cells, grid.test.excerpt_cells), 0, np.where(unrelated, 2, 1))
    
    
    def errors(grid, calls, acts=None, predictions_for=told_predictions):
        """The reader's error after `calls`: on all test sentences, then on each of the three kinds (nan if a latent has none)."""
        acts = grid.probe.acts if acts is None else acts
        cells, kind = test_kinds(grid)
        table, truth = predictions_for(grid.probe, grid.test), fires(grid.test.acts)
        parts = [cells] + [cells[kind == k] for k in range(3)]
        return [held_out_error(grid_table(grid.probe), fires(acts), calls, table[:, part], truth[part], SIGMA) if len(part) else np.nan for part in parts]
    
    
    def difference(a, b, part=0):
        """Paired bootstrap of the errors of two sources, over the latents that have test sentences of this kind."""
        has = ~np.isnan(a[:, part])
        return paired_bootstrap(a[has, part], b[has, part])
    
    
    def last_row_calls(grid, seed, budget=BUDGET):
        """Random words after the unrelated context."""
        cells = np.arange(grid.probe.n_excerpt_contexts * len(grid.probe.words), grid.probe.acts.size)
        return np.random.default_rng(seed).permutation(cells)[:budget].tolist()
    
    
    def source_errors(calls_for, predictions_for, n_seeds=1, shuffled=False):
        """Errors (latent, all + three kinds) of one source, averaged over seeds. `calls_for(j, g, acts, seed)` returns the cells
        that latent `j` with the grid `g` is asked about, when it answers with `acts`."""
        rows = []
        for j, g in enumerate(grids):
            runs = []
            for seed in range(n_seeds):
                acts = utils.shuffled_acts(g.probe, seed) if shuffled else g.probe.acts
                runs.append(errors(g, calls_for(j, g, acts, seed), acts, predictions_for))
            rows.append(np.mean(runs, axis=0))
        return np.array(rows)
    
    
    def score_sources(predictions_for):
        score = lambda calls_for, *args: source_errors(calls_for, predictions_for, *args)
        scores = {
            "one excerpt": score(lambda j, g, acts, seed: []),
            "more top excerpts": score(lambda j, g, acts, seed: g.probe.excerpt_cells[1 : BUDGET + 1]),
            "random, last row": score(lambda j, g, acts, seed: last_row_calls(g, seed), 20),
            "random edits": score(lambda j, g, acts, seed: random_calls(g, seed), 20),
            "your controller": score(lambda j, g, acts, seed: controller_calls(g, acts)),
            "Qwen, shuffled answers": score(lambda j, g, acts, seed: agent_calls["Qwen, repaired"][j], 20, True),
            "controller, shuffled answers": score(lambda j, g, acts, seed: controller_calls(g, acts), 20, True),
        }
        return scores | {name: score(lambda j, g, acts, seed, calls=calls: calls[j]) for name, calls in agent_calls.items()}
    
    
    scores = score_sources(told_predictions)
    
    STYLE = {
        "one excerpt": ("black", "o"),
        "more top excerpts": ("#c8553d", "^"),
        "Qwen": ("#f2a541", "s"),
        "Qwen, repaired": ("#7a5195", "s"),
        "Qwen, two per context": ("#7a5195", "P"),
        "random, last row": ("#888888", "d"),
        "random edits": ("#888888", "D"),
        "your controller": ("#2a6f97", "o"),
        "Qwen, shuffled answers": ("#7a5195", "s"),
        "controller, shuffled answers": ("#2a6f97", "o"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, sharex=True, layout="constrained")
    n_kind = sum(np.bincount(test_kinds(g)[1], minlength=3) for g in grids)
    for k, ax in enumerate(axes):
        for y, (name, (color, marker)) in enumerate(STYLE.items()):
            mean, low, high = difference(scores[name], np.zeros_like(scores[name]), k + 1)
            ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt=marker, ms=8, capsize=3, color=color, mfc="white" if "shuffled" in name else color)
        ax.axvline(np.nanmean(scores["one excerpt"][:, k + 1]), color="black", lw=0.8, ls=":")
        ax.set(title=f"{KINDS[k]}\n({n_kind[k] / n_kind.sum():.0%} of the test sentences)", xlabel="error (left = better)")
    axes[0].set_yticks(range(len(STYLE)), list(STYLE))
    axes[0].invert_yaxis()
    axes[0].set_xlim(left=0)
    fig.suptitle(f"The reader's error after each source of evidence ({len(grids)} latents, 95% intervals, dotted: one excerpt)")
    plt.show()
    print(pd.DataFrame({name: np.nanmean(scores[name], axis=0).round(3) for name in STYLE}, index=["all test sentences", *KINDS]).T.to_string())

# %%

def blind_predictions(probe, test) -> np.ndarray:
    """What the nine explanations predict for every cell of `test`, for a reader who knows only the probe grid."""
    word_sets = probe.words[:1], probe.words[: probe.n_excerpt_words], test.words
    context_sets = probe.contexts[:1], probe.contexts[: probe.n_excerpt_contexts], test.contexts
    return np.array(
        [
            [float(word in words and context in contexts) for context in test.contexts for word in test.words]
            for words in word_sets
            for contexts in context_sets
        ]
    )


if MAIN:
    tests.test_blind_predictions(blind_predictions)

# %%

CONTROL = "the same guess for every sentence"


def run_comparison(grids, sources) -> dict[str, tuple[float, float]]:
    """{source: (error of the told reader, error of the blind reader)}, and the same for CONTROL."""
    truths = [fires(g.test.acts)[g.test_cells] for g in grids]

    def error(j, calls, predictions_for):
        g = grids[j]
        test_predictions = predictions_for(g.probe, g.test)[:, g.test_cells]
        return held_out_error(grid_table(g.probe), fires(g.probe.acts), calls, test_predictions, truths[j], SIGMA)

    results = {}
    for name, runs in sources.items():
        results[name] = tuple(
            float(np.mean([error(j, calls, predictions_for) for run in runs for j, calls in enumerate(run)]))
            for predictions_for in (told_predictions, blind_predictions)
        )
    share = np.concatenate(truths).mean()
    guess = float(np.mean([((truth - share) ** 2).mean() for truth in truths]))
    results[CONTROL] = (guess, guess)  # it never looks at the evidence, so the hint makes no difference
    return results


if MAIN:
    tests.test_run_comparison(run_comparison)

# %%

if MAIN:
    evidence = {
        "one excerpt": [[[] for g in grids]],
        "more top excerpts": [[g.probe.excerpt_cells[1 : BUDGET + 1] for g in grids]],
        "Qwen, repaired": [agent_calls["Qwen, repaired"]],
        "random edits": [[random_calls(g, seed) for g in grids] for seed in range(20)],
        "your controller": [[controller_calls(g, g.probe.acts) for g in grids]],
    }
    comparison = run_comparison(grids, evidence)
    
    fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    guess = comparison[CONTROL][0]
    ax.axhspan(guess, 1, color="#f6eeeb", zorder=0)
    ax.hlines(guess, -0.65, 1, color="black", lw=2, ls="--")
    ax.text(-0.63, guess - 0.003, f"{CONTROL}: {guess:.3f}", va="top", weight="bold")
    ax.text(-0.63, 0.345, "worse than a reader that ignores all evidence", va="top", color="#8a6a60")
    shown = [name for name in comparison if name != CONTROL]
    for name in shown:
        ax.plot([0, 1], comparison[name], marker=STYLE[name][1], ms=9, lw=2, color=STYLE[name][0])
    for x, side, align in ((0, -1, "right"), (1, 1, "left")):
        height = -1
        for name in sorted(shown, key=lambda name: comparison[name][x]):
            height = max(comparison[name][x], height + 0.01)  # labels of close values move apart
            ax.text(x + 0.05 * side, height, f"{name} {comparison[name][x]:.3f}", ha=align, va="center", color=STYLE[name][0])
    ax.set(xticks=[0, 1], xticklabels=["told which test words\nare excerpt words", "blind"], xlim=(-0.65, 1.65), ylim=(0.12, 0.35))
    ax.set_ylabel("error over all test sentences (lower = better)")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_title("The same evidence, the same reader, with and without the hint")
    plt.show()
    
    show_sentences(states, len(states.test.contexts) - 1, told=told, blind=reader_expects(states, calls, blind_predictions))
    
    blind_scores = score_sources(blind_predictions)
    test_answers = [fires(g.test.acts)[g.test_cells] for g in grids]
    share = np.concatenate(test_answers).mean()
    constant = np.array([[((answers - share) ** 2).mean()] for answers in test_answers])
    
    
    def compare(a, b, scores, part=0):
        mean, low, high = difference((scores | {CONTROL: constant})[a], (scores | {CONTROL: constant})[b], part)
        print(f"  {a} - {b}: {mean:+.3f}  [{low:+.3f}, {high:+.3f}]")
    
    
    print(f"\nThe latents fire on {share:.0%} of the test sentences.")
    for title, values in {"told": scores, "blind": blind_scores}.items():
        print(f"difference in error when {title}, 95% interval over latents (negative = the first is better)")
        compare("your controller", "more top excerpts", values)
        compare("your controller", "random edits", values)
        compare("Qwen, repaired", "Qwen", values)
        compare("Qwen, repaired", "random edits", values)
        compare("more top excerpts", CONTROL, values)
    
    
    def corrected_errors(runs):
        """The blind errors (one per latent) if every prediction p becomes a + b * p. The line is fitted on the other latents."""
        p = [np.array([reader_expects(g, run[j], blind_predictions)[g.test_cells] for run in runs]) for j, g in enumerate(grids)]
        y = [np.broadcast_to(answers, p_j.shape) for answers, p_j in zip(test_answers, p)]
        result = []
        for j in range(len(grids)):
            others = [i for i in range(len(grids)) if i != j]
            b, a = np.polyfit(np.concatenate([p[i].ravel() for i in others]), np.concatenate([y[i].ravel() for i in others]), 1)
            result.append(((np.clip(a + b * p[j], 0, 1) - y[j]) ** 2).mean())
        return np.array(result)[:, None]
    
    
    corrected = {name: corrected_errors(runs) for name, runs in evidence.items()}
    print("blind, after the same straight-line correction for every latent:", ", ".join(f"{name} {values.mean():.3f}" for name, values in corrected.items()))
    compare("your controller", "more top excerpts", corrected)
    compare("more top excerpts", CONTROL, corrected)

# %%

def explanation_messages(evidence: list[tuple[str, float]]) -> list[dict[str, str]]:
    """The chat that asks a language model to explain a latent from sentences and the activation on their last word."""
    system = (
        "You are an interpretability researcher. You see short texts and how strongly one feature of a language model "
        "fires on the LAST word of each text, from 0 to 10. Say in one short phrase what the feature responds to. "
        "If the same word gives 0 in another context, name the context it needs. "
        "A 0 means that the feature did not fire, so your phrase must not cover that text."
    )
    red = [("The door was painted red", 9.0), ("My sister bought a red", 7.5), ("He wrote the word red", 8.1), ("The door was painted table", 0.0)]
    year = [("We wish you a happy new year", 9.4), ("They met in the new year", 6.8), ("He wrote the word year", 0.0), ("We wish you a happy new table", 0.0)]
    animals = [("She was afraid of the spider", 8.8), ("They fed the horse", 8.1), ("He wrote the word tiger", 7.2), ("They fed the table", 0.0)]
    solved = [(red, 'the word "red", in any context'), (year, 'the word "year" after "new"'), (animals, "names of animals")]

    def log(pairs):
        return "\n".join(f"{sentence!r} -> {activation:.1f}" for sentence, activation in pairs)

    messages = [{"role": "system", "content": system}]
    for example, answer in solved:
        messages += [{"role": "user", "content": log(example)}, {"role": "assistant", "content": answer}]
    return messages + [{"role": "user", "content": log(evidence)}]


if MAIN:
    tests.test_explanation_messages(explanation_messages)

# %%

if MAIN:
    def evidence_lines(grid, calls):
        """The (sentence, activation) pairs behind a list of calls, starting with the strongest excerpt; a repeated call adds nothing."""
        cells = dict.fromkeys([0, *calls])
        acts = grid.probe.acts.ravel()
        return [("".join(grid.probe.tokens[cell]).replace("\n", "↵"), float(acts[cell])) for cell in cells]
    
    
    sources = {
        "more top excerpts": [g.probe.excerpt_cells[1 : BUDGET + 1] for g in grids],
        "Qwen, repaired": agent_calls["Qwen, repaired"],
        "Qwen, two per context": agent_calls["Qwen, two per context"],
        "random edits": [random_calls(g, seed=0) for g in grids],
        "your controller": [controller_calls(g, g.probe.acts) for g in grids],
    }
    explanations = {}
    for name, calls in sources.items():
        chats = [explanation_messages(evidence_lines(g, c)) for g, c in zip(grids, calls)]
        explanations[name] = [verbalizers.clean_explanation(r) for r in utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=50)]
    latents = [g.latent for g in grids]
    explain_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, latents)
    explanations["[7.2]'s explainer"] = verbalizers.explain_units(gpt2, excerpt_tokens, explain_acts, qwen_tokenizer, qwen, k=7)  # excerpts 8 to 13 are test material
    explanations["another latent's"] = explanations["your controller"][1:] + explanations["your controller"][:1]
    
    for j in [3, 34, 32]:
        print(f"latent {grids[j].latent}")
        for name in explanations:
            print(f"  {name:>21}: {explanations[name][j]}")

# %%

if MAIN:
    corpus_acts = utils.sae_acts(gpt2, sae8, score_tokens, latents)
    windows = []
    for j in range(len(grids)):
        places = verbalizers.scoring_examples(corpus_acts[..., j], t.Generator().manual_seed(j), n_top=8, n_random=8)
        windows.append([verbalizers.get_window(gpt2, score_tokens, corpus_acts[..., j], seq, pos) for seq, pos in places])
    
    
    def usual_scores(texts):
        """[7.2]'s simulation score on 8 top and 8 random corpus excerpts, one number per latent."""
        requests = [(text, toks) for text, latent_windows in zip(texts, windows) for toks, _ in latent_windows]
        predicted = iter(utils.simulate_activations(qwen_tokenizer, qwen, requests))
        return np.array([verbalizers.correlation_score(t.cat([next(predicted) for _ in w]), t.cat([acts for _, acts in w])) for w in windows])
    
    
    def edit_scores(texts):
        """Correlation between simulated and real activations on the last word of every test sentence, one number per latent."""
        predicted = iter(utils.simulate_activations(qwen_tokenizer, qwen, [(text, g.test.tokens[cell]) for text, g in zip(texts, grids) for cell in g.test_cells]))
        real = [t.tensor(g.test.acts.ravel()[g.test_cells], dtype=t.float32) for g in grids]
        return np.array([verbalizers.correlation_score(t.stack([next(predicted)[-1] for _ in acts]), acts) for acts in real])
    
    
    explanation_scores = {name: np.stack([usual_scores(texts), edit_scores(texts)], axis=1) for name, texts in explanations.items()}
    print("mean score of the explanations (higher = better)")
    print(pd.DataFrame({name: values.mean(0).round(3) for name, values in explanation_scores.items()}, index=["usual score", "edit score"]).T.to_string())
    print("\ndifferences, 95% interval over latents (positive = the first is better)")
    for a, b in [
        ("your controller", "another latent's"),
        ("your controller", "more top excerpts"),
        ("Qwen, two per context", "Qwen, repaired"),
        ("Qwen, two per context", "random edits"),
        ("[7.2]'s explainer", "more top excerpts"),
    ]:
        print(f"{a} - {b}")
        for part, score in enumerate(["usual score", "edit score"]):
            mean, low, high = difference(explanation_scores[a], explanation_scores[b], part)
            print(f"    {score}: {mean:+.3f}  [{low:+.3f}, {high:+.3f}]")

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
        "one excerpt": [],
        "you": my_cells,
        "Qwen, repaired": agent_calls["Qwen, repaired"][ROW],
        "your controller": controller_calls(play, play.probe.acts),
        "more top excerpts": play.probe.excerpt_cells[1 : BUDGET + 1],
    }
    for name, calls in contestants.items():
        cells = ", ".join(f"{utils.CONTEXT_NAMES[c // n_words]}{c % n_words + 1}={play.probe.acts.ravel()[c]:.0f}" for c in calls)
        told, blind = errors(play, calls)[0], errors(play, calls, predictions_for=blind_predictions)[0]
        print(f"{name:>17}: error {told:.3f} told, {blind:.3f} blind   {cells}")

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
        "Q1": Interval("c", points=1),
        "Q2": Interval("a", points=2),
        "Q3": Interval("c", points=2),
        "Q4": Interval("d", points=3),
        "Q5": Interval("e", points=3),
    }
)
quiz.score(my_answers)

# %%

if MAIN:
    QUIZ_EDGES = {"Q1": [1, 2, 3, 4], "Q2": [5, 7, 10, 15], "Q3": [0.13, 0.16, 0.21, 0.24], "Q4": [0.1, 0.22, 0.4, 0.7], "Q5": [0.05, 0.15, 0.3, 0.5]}
    quiz_values = {}
    
    # Q1: the first observation is a red star
    warm_thing, red_star = HYPOTHESES.index("warm thing"), PROBES.index(("red", "star"))
    q1_run = run_controller(planted_predictions, lambda p: planted_predictions[warm_thing, p], {red_star: 1.0}, budget=6)
    quiz_values["Q1"] = len(q1_run["order"])
    
    # Q2: the smallest batch that is fixed in advance and identifies all nine units (all of them have to answer differently)
    def units_identified(batch):
        answers = [tuple(row) for row in planted_predictions[:, list(batch)]]
        return sum(answers.count(answer) == 1 for answer in answers)
    
    
    others = [p for p in range(len(PROBES)) if p != RED_CIRCLE]
    for size in range(1, len(others) + 1):
        batches = list(itertools.combinations(others, size))
        good = [batch for batch in batches if units_identified(batch) == len(HYPOTHESES)]
        if good:
            break
    quiz_values["Q2"] = size
    first_map = probe_disagreement(planted_predictions, hypothesis_weights(planted_predictions, {RED_CIRCLE: 1.0}, sigma=0.1)).round(9)
    fourth = np.sort(first_map)[-4]
    clear, tied = [p for p in others if first_map[p] > fourth], [p for p in others if first_map[p] == fourth]
    ranked = [units_identified([*clear, *rest]) for rest in itertools.combinations(tied, 4 - len(clear))]  # every way to break the ties
    
    # Q3: three excerpts, then three experiments
    mixed = []
    for g in grids:
        seen = g.probe.excerpt_cells[1:4]
        calls = seen + controller_calls(g, g.probe.acts, start=seen, budget=3)
        mixed.append([errors(g, calls[:k])[0] for k in range(BUDGET + 1)])
    mixed = np.mean(mixed, axis=0)
    quiz_values["Q3"] = float(mixed[-1])
    
    # Q4: layer 2
    sae2 = utils.load_sae(2, device)
    grids2 = utils.build_edit_grids(gpt2, sae2, excerpt_tokens, utils.pick_latents(gpt2, sae2, excerpt_tokens, 64, seed=0))
    grids2 = [g for g in grids2 if g.probe.acts[0, 0] >= 5]
    views2 = np.array([one_edit_views(g.probe) for g in grids2])
    quiz_values["Q4"] = float((views2[:, 1] >= FIRES).mean())
    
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
    print(f"Q2: {size} objects; {len(good)} of {len(batches):,} batches of that size work, for example {', '.join(' '.join(PROBES[p]) for p in good[0])}")
    best_single = int(first_map.argmax())
    print(f"    the best single experiment, {' '.join(PROBES[best_single])}, is in {sum(best_single in batch for batch in good)} of them")
    print(f"    the four objects that rank highest on the first map identify {min(ranked)} to {max(ranked)} units, depending on how ties are broken")
    print(f"Q3: error {mixed[0]:.3f} at the start, {mixed[3]:.3f} after 3 excerpts, {quiz_values['Q3']:.3f} after 3 experiments more")
    print(f"Q4: {quiz_values['Q4']:.0%} of the cells, for {len(grids2)} layer-2 latents")
    print(f"Q5: {quiz_values['Q5']:.0%} of calls repeated, {np.mean([label == 'rejected' for labels in text_labels for label in labels]):.0%} rejected; new sentences per latent: {[labels.count('new') for labels in text_labels]}")
    for question, edges in QUIZ_EDGES.items():
        letter = "abcde"[sum(quiz_values[question] >= edge for edge in edges)]
        assert letter == quiz.questions[question].key, f"{question}: the run gives {letter}, the key says {quiz.questions[question].key}"
    print("The written key matches these runs.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), width_ratios=[1, 1.3, 1, 1.3])
    axes[0].bar(["one at a time,\nupdating", "best four,\nfixed", "top four of\nthe first map"], [9, units_identified(good[0]), np.mean(ranked)], color=["#2a6f97", "#7a5195", "#888888"])
    axes[0].errorbar(2, np.mean(ranked), yerr=[[np.mean(ranked) - min(ranked)], [max(ranked) - np.mean(ranked)]], color="black", capsize=4)
    axes[0].set(title="Q2: units identified with 4 experiments", ylim=(0, 9.5))
    paths = {
        "6 excerpts": ("^-", "#c8553d", np.mean([[errors(g, g.probe.excerpt_cells[1 : k + 1])[0] for k in range(BUDGET + 1)] for g in grids], axis=0)),
        "3 excerpts, then 3 experiments": ("D-", "#7a5195", mixed),
        "6 experiments": ("o-", "#2a6f97", np.mean([[errors(g, controller_calls(g, g.probe.acts)[:k])[0] for k in range(BUDGET + 1)] for g in grids], axis=0)),
    }
    for name, (style, color, path) in paths.items():
        axes[1].plot(path, style, color=color, label=name)
    axes[1].set(title="Q3: error over all test sentences", xlabel="observations after the first excerpt", ylim=(0, 0.3))
    axes[1].legend(fontsize=8)
    axes[2].bar(["layer 8", "layer 2"], [(views[:, 1] >= FIRES).mean(), quiz_values["Q4"]], color=["#888888", "#2a6f97"])
    axes[2].set(title="Q4: excerpt words after an unrelated\ncontext, share that fires", ylim=(0, 1))
    draw_calls(axes[3], text_histories, "Q5: Qwen writes its own sentences\n(blue new, orange repeated, black rejected)")
    axes[3].set_ylabel("latent")
    fig.tight_layout()
    plt.show()

# %%
