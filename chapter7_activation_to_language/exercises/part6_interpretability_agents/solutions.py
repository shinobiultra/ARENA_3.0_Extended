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
    GROUPS = ["the word is enough", "the context is enough", "neither is enough"]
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
    
    
    def first_useful_policy(predictions, weights, observed):
        """The first unseen probe on which the remaining explanations don't all agree."""
        scores = probe_disagreement(predictions, weights)
        return next((p for p in range(len(scores)) if p not in observed and scores[p] > 1e-9), None)
    
    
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
            "first useful": experiments_needed(first_useful_policy),
            "confirming": experiments_needed(confirming_policy),
            "random (mean)": np.mean([experiments_needed(random_policy(np.random.default_rng(seed))) for seed in range(200)], axis=0).round(1),
        },
        index=HYPOTHESES,
    )
    print("experiments until the unit is identified")
    print(needed.to_string())
    print("mean over the nine units:", needed.mean().round(2).to_dict())

# %%

WORD_SETS = ("this word", "excerpt words", "any word")
CONTEXT_SETS = ("this context", "excerpt contexts", "any context")
EDIT_HYPOTHESES = [f"{w}, {c}" for w in WORD_SETS for c in CONTEXT_SETS]


def edit_predictions(n_contexts: int, n_words: int, n_excerpt_contexts: int, n_excerpt_words: int) -> np.ndarray:
    """What each of the nine EDIT_HYPOTHESES predicts for every cell of an edit grid (1 = fires)."""
    rows, columns = np.divmod(np.arange(n_contexts * n_words), n_words)
    word_limits, context_limits = (1, n_excerpt_words, n_words), (1, n_excerpt_contexts, n_contexts)
    return np.array([(columns < w) & (rows < c) for w in word_limits for c in context_limits], dtype=float)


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
    table = pd.DataFrame(table, columns=["unit", "new", "repeated", "rejected", "explanations left", "Qwen's reading"])
    print(table.to_string(index=False))
    print("identified by the ideal reader:", int((table["explanations left"] == 1).sum()), "of 9 | read correctly by Qwen:", int((table["unit"] == table["Qwen's reading"]).sum()), "of 9")

# %%

if MAIN:
    agent_histories, agent_calls = {}, {}
    known = ({"tool": "activation", "context": "A", "word": "1"},)
    
    
    def run_on_grids(name, repair=None, budget=BUDGET, order=None, reverse_letters=False):
        """Run the agent on every latent, and keep the first six cells for which it got an answer. The last two arguments change the menu."""
        briefs, tools = zip(*[utils.menu(g.probe, order(g.probe) if order else None, reverse_letters) for g in grids])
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
    
    
    def print_where(name, replies):
        """How many different experiments the first `replies` replies gave (at most six count), and how many of them are in the last row."""
        cells = [[row["cell"] for row in history[:replies] if row.get("cell", 0) != 0] for history in agent_histories[name]]
        distinct = [list(dict.fromkeys(calls))[:BUDGET] for calls in cells]
        last_row = [cell >= g.probe.n_excerpt_contexts * len(g.probe.words) for g, calls in zip(grids, distinct) for cell in calls]
        print(f"{name:>14}, {replies:>2} replies: {np.mean([len(calls) for calls in distinct]):.1f} different experiments per latent, {np.mean(last_row):.0%} of them after “He wrote the word”")
    
    
    print_where("Qwen", 6)
    print_where("Qwen, repaired", 6)
    print_where("Qwen, repaired", 12)
    print_trace("Qwen, repaired", 0)

# %%

if MAIN:
    run_on_grids("Qwen, menu moved", repair_tool, budget=2 * BUDGET, order=utils.unrelated_context_first)
    run_on_grids("Qwen, letters reversed", repair_tool, budget=2 * BUDGET, reverse_letters=True)
    
    
    def count_choices(name, order=None):
        """How many experiments use each letter (A to H) and each line of the menu (1 to 8). All 59 menus have 8 contexts."""
        letters, lines = np.zeros((2, 8), dtype=int)
        for g, history in zip(grids, agent_histories[name]):
            shown = order(g.probe) if order else list(range(8))
            for row in history:
                if "cell" in row:
                    letters[utils.CONTEXT_NAMES.index(row["action"]["context"].strip().upper())] += 1
                    lines[shown.index(row["cell"] // len(g.probe.words))] += 1
        return letters, lines
    
    
    # {run: (counts, where “He wrote the word” is among the letters, and among the lines)}
    menus = {
        "Qwen, repaired": (count_choices("Qwen, repaired"), 7, 7),
        "Qwen, menu moved": (count_choices("Qwen, menu moved", utils.unrelated_context_first), 1, 1),
        "Qwen, letters reversed": (count_choices("Qwen, letters reversed"), 0, 7),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 2.9), sharey=True, layout="constrained")
    for k, (ax, names, title) in enumerate(zip(axes, [list("ABCDEFGH"), range(1, 9)], ["by the letter that Qwen wrote", "by the line of the menu"])):
        counts = np.array([values[0][k] for values in menus.values()])
        ax.imshow(counts / counts.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
        for y, values in enumerate(menus.values()):
            for x in range(8):
                ax.text(x, y, counts[y, x], ha="center", va="center")
            ax.add_patch(plt.Rectangle((values[k + 1] - 0.48, y - 0.46), 0.96, 0.92, fill=False, lw=2.5, color="#c8553d"))
        ax.set(title=title, xticks=range(8), xticklabels=names, yticks=range(3), yticklabels=menus)
    fig.suptitle("Number of experiments per context. Red boxes: “He wrote the word”")
    plt.show()
    for name, ((letters, lines), _, line) in menus.items():
        print(f"{name}: {letters.sum()} experiments, {lines[line] / lines.sum():.0%} after “He wrote the word”, {lines[7] / lines.sum():.0%} in the last line, {letters[7] / letters.sum():.0%} with the letter H")

# %%

def held_out_error(predictions, fired, calls, test_predictions, test_fired, sigma) -> float:
    """Mean squared error on the test sentences of a reader that has seen cell 0 and `calls`."""
    observed = {0: 1.0, **{cell: fired[cell] for cell in calls}}
    belief = hypothesis_weights(predictions, observed, sigma) @ test_predictions
    return float(((belief - test_fired) ** 2).mean())


if MAIN:
    tests.test_held_out_error(held_out_error)

# %%

def predict_test(probe, test):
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
    expected = reader_expects(states, calls, predict_test)
    print(f"latent {states.latent}. Words in its probe grid: {', '.join(utils.show(w) for w in states.probe.words)}")
    show_sentences(states, len(states.test.contexts) - 1, **{"reader expects": expected})

# %%

if MAIN:
    KINDS = ["held-out top excerpts", "edits", "unrelated"]
    
    
    def test_kinds(grid):
        """The test cells of a latent, and the kind (0, 1 or 2) of each."""
        cells = np.array(grid.test_cells)
        rows, columns = np.divmod(cells, len(grid.test.words))
        unrelated = (rows >= grid.test.n_excerpt_contexts) | (columns >= grid.test.n_excerpt_words)
        return cells, np.where(np.isin(cells, grid.test.excerpt_cells), 0, np.where(unrelated, 2, 1))
    
    
    def errors(grid, calls, predictions_for, acts=None):
        """The reader's error after `calls`: on all test sentences, on each of the three kinds, and on the first two together
        (nan if a latent has none). `acts` replaces the latent's answers."""
        cells, kind = test_kinds(grid)
        table, truth = predictions_for(grid.probe, grid.test), fires(grid.test.acts)
        fired = fires(grid.probe.acts if acts is None else acts)
        parts = [cells, cells[kind == 0], cells[kind == 1], cells[kind == 2], cells[kind < 2]]
        return [held_out_error(grid_table(grid.probe), fired, calls, table[:, part], truth[part], SIGMA) if len(part) else np.nan for part in parts]
    
    
    def difference(a, b, part=0):
        """Mean difference of two sources and its 95% interval (the paired bootstrap from [0.7]), over the latents that have test sentences of this kind."""
        has = ~np.isnan(a[:, part])
        return utils.paired_bootstrap(a[has, part], b[has, part])
    
    
    def show_difference(a, b, part=0):
        mean, low, high = difference(a, b, part)
        return f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"
    
    
    def plan_calls(grid, answer):
        """The six cells that your controller picks if every answer is `answer` (0 or 1). It never looks at the latent."""
        return controller_calls(grid, np.full_like(grid.probe.acts, 10.0 * answer))
    
    
    # {source: runs}, and a run is one list of calls per latent
    evidence = {
        "one excerpt": [[[] for g in grids]],
        "more top excerpts": [[g.probe.excerpt_cells[1 : BUDGET + 1] for g in grids]],
        "Qwen, repaired": [agent_calls["Qwen, repaired"]],
        "random edits": [[random_calls(g, seed) for g in grids] for seed in range(20)],
        "fixed plan, all yes": [[plan_calls(g, 1) for g in grids]],
        "fixed plan, all no": [[plan_calls(g, 0) for g in grids]],
        "your controller": [[controller_calls(g, g.probe.acts) for g in grids]],
    }
    
    
    def score_sources(predictions_for):
        """{source: errors (one row per latent, one column per part of the test)}, averaged over runs."""
        return {name: np.array([np.mean([errors(g, run[j], predictions_for) for run in runs], axis=0) for j, g in enumerate(grids)]) for name, runs in evidence.items()}
    
    
    scores = score_sources(predict_test)

# %%

if MAIN:
    STYLE = {
        "one excerpt": ("black", "o"),
        "more top excerpts": ("#c8553d", "^"),
        "Qwen, repaired": ("#7a5195", "s"),
        "random edits": ("#888888", "D"),
        "fixed plan, all yes": ("#5f9e4c", "P"),
        "fixed plan, all no": ("#5f9e4c", "X"),
        "your controller": ("#2a6f97", "o"),
    }
    sources = list(STYLE)[1:]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True, sharex=True, layout="constrained")
    n_kind = sum(np.bincount(test_kinds(g)[1], minlength=3) for g in grids)
    for k, ax in enumerate(axes):
        for y, name in enumerate(sources):
            mean, low, high = difference(scores[name], np.zeros_like(scores[name]), k + 1)
            ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt=STYLE[name][1], ms=9, capsize=3, color=STYLE[name][0])
        ax.axvline(np.nanmean(scores["one excerpt"][:, k + 1]), color="black", lw=0.8, ls=":")
        ax.set(title=f"{KINDS[k]}\n({n_kind[k] / n_kind.sum():.0%} of the test sentences)", xlabel="error (left = better)")
    axes[0].set_yticks(range(len(sources)), sources)
    axes[0].invert_yaxis()
    axes[0].set_xlim(left=0)
    fig.suptitle(f"The reader's error after each source of evidence ({len(grids)} latents, 95% intervals, dotted: one excerpt)")
    plt.show()
    
    print(pd.DataFrame({name: np.nanmean(scores[name], axis=0)[:4].round(3) for name in STYLE}, index=["all test sentences", *KINDS]).T.to_string())
    dealt = [[errors(g, calls, predict_test, acts=utils.shuffled_acts(g.probe, 1000 * seed + j)) for j, (g, calls) in enumerate(zip(grids, agent_calls["Qwen, repaired"]))] for seed in range(20)]
    print("Qwen, repaired, but with each latent's answers dealt out at random:", np.nanmean(np.mean(dealt, axis=0), axis=0)[:4].round(3))
    print("\ndifference over all test sentences, 95% interval over latents (negative = your controller is better)")
    for name in ["random edits", "fixed plan, all yes", "fixed plan, all no"]:
        print(f"  your controller - {name}: {show_difference(scores['your controller'], scores[name])}")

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
            for predictions_for in (predict_test, blind_predictions)
        )
    share = np.concatenate(truths).mean()
    guess = float(np.mean([((truth - share) ** 2).mean() for truth in truths]))
    results[CONTROL] = (guess, guess)  # it never looks at the evidence, so the hint makes no difference
    return results


if MAIN:
    tests.test_run_comparison(run_comparison)

# %%

if MAIN:
    comparison = run_comparison(grids, evidence)
    test_answers = [fires(g.test.acts)[g.test_cells] for g in grids]
    
    
    def hint_types(grid):
        """The type of every test sentence, 0 to 8: this word, an excerpt word or an unrelated word, and the same for its context."""
        rows, columns = np.divmod(np.array(grid.test_cells), len(grid.test.words))
        word_kind = (columns >= 1).astype(int) + (columns >= grid.test.n_excerpt_words)
        context_kind = (rows >= 1).astype(int) + (rows >= grid.test.n_excerpt_contexts)
        return 3 * word_kind + context_kind
    
    
    types = [hint_types(g) for g in grids]
    hint_errors = []
    for j, truth in enumerate(test_answers):
        other_types = np.concatenate(types[:j] + types[j + 1 :])
        other_answers = np.concatenate(test_answers[:j] + test_answers[j + 1 :])
        guesses = np.array([other_answers[other_types == k].mean() for k in types[j]])
        hint_errors.append([((guesses - truth) ** 2).mean()])
    hint_errors = np.array(hint_errors)
    
    fig, ax = plt.subplots(figsize=(9.5, 6.2), layout="constrained")
    guess = comparison[CONTROL][0]
    ax.axhspan(guess, 1, color="#f6eeeb", zorder=0)
    ax.hlines(guess, -0.75, 1, color="black", lw=2, ls="--")
    ax.text(-0.73, guess - 0.003, f"{CONTROL}: {guess:.3f}", va="top", weight="bold")
    ax.text(-0.73, 0.375, "worse than a reader that ignores all evidence", va="top", color="#8a6a60")
    labels = {name: name for name in evidence} | {"one excerpt": "no further evidence"}
    for name in evidence:
        ax.plot([0, 1], comparison[name], marker=STYLE[name][1], ms=9, lw=2, color=STYLE[name][0])
    ax.plot(0, hint_errors.mean(), marker="*", ms=18, color="#d18f00")
    left = {labels[name]: (comparison[name][0], STYLE[name][0]) for name in evidence} | {"HINT ONLY, no evidence": (hint_errors.mean(), "#b57a00")}
    right = {labels[name]: (comparison[name][1], STYLE[name][0]) for name in evidence}
    for x, side, align, column in ((0, -1, "right", left), (1, 1, "left", right)):
        height = -1
        for name, (value, color) in sorted(column.items(), key=lambda item: item[1][0]):
            height = max(value, height + 0.01)  # labels of close values move apart
            ax.text(x + 0.05 * side, height, f"{name} {value:.3f}", ha=align, va="center", color=color, weight="bold" if "HINT" in name else None)
    ax.set(xticks=[0, 1], xticklabels=["told which test words\nare excerpt words", "blind"], xlim=(-0.75, 1.7), ylim=(0.13, 0.38))
    ax.set_ylabel("error over all test sentences (lower = better)")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_title("The same evidence, the same reader, with and without the hint")
    plt.show()
    
    show_sentences(states, len(states.test.contexts) - 1, told=expected, blind=reader_expects(states, calls, blind_predictions))
    print(f"\nThe latents fire on {np.concatenate(test_answers).mean():.0%} of the test sentences.")
    print("your controller, told - hint only:", show_difference(scores["your controller"], hint_errors))

# %%

if MAIN:
    blind_scores = score_sources(blind_predictions)
    by_kind = pd.DataFrame({name: np.nanmean(blind_scores[name], axis=0)[[4, 3]] for name in evidence}, index=["related", "unrelated"]).T
    print("error of the blind reader")
    print(by_kind.round(3).to_string())
    latents = [g.latent for g in grids]
    explain_acts = utils.sae_acts(gpt2, sae8, excerpt_tokens, latents)
    print(f"\nOn ordinary text, these latents fire on {(explain_acts >= 0.1 * explain_acts.amax(dim=(0, 1))).float().mean():.2%} of all tokens.")

# %%

if MAIN:
    related_answers, unrelated_answers = [[truth[(test_kinds(g)[1] == 2) == unrelated] for g, truth in zip(grids, test_answers)] for unrelated in (False, True)]
    
    
    def best_constant(share):
        """The error of the best single guess, if `share` of the test sentences are unrelated."""
        guess = (1 - share) * np.concatenate(related_answers).mean() + share * np.concatenate(unrelated_answers).mean()
        on_related, on_unrelated = [np.mean([((truth - guess) ** 2).mean() for truth in answers if len(truth)]) for answers in (related_answers, unrelated_answers)]
        return (1 - share) * on_related + share * on_unrelated
    
    
    shares = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for name in ["more top excerpts", "your controller"]:
        ax.plot(shares, (1 - shares) * by_kind.loc[name, "related"] + shares * by_kind.loc[name, "unrelated"], color=STYLE[name][0], lw=2.5, label=name)
    ax.plot(shares, [best_constant(share) for share in shares], color="black", ls="--", lw=1.5, label="the best constant guess for each test")
    ax.axvline(n_kind[2] / n_kind.sum(), color="grey", ls=":")
    ax.text(n_kind[2] / n_kind.sum() + 0.01, 0.02, "our test", color="grey")
    gap = by_kind.loc["your controller"] - by_kind.loc["more top excerpts"]
    even = gap["related"] / (gap["related"] - gap["unrelated"])
    ax.plot(even, (1 - even) * by_kind.loc["your controller", "related"] + even * by_kind.loc["your controller", "unrelated"], "o", ms=13, mfc="none", mec="black", mew=2)
    ax.set(xlabel="share of unrelated sentences in the test", ylabel="error of the blind reader", xlim=(0, 1), ylim=(0, 0.5))
    ax.legend()
    plt.show()
    print(f"top excerpts and your controller draw when {even:.0%} of the test sentences are unrelated")
    guess = np.concatenate(unrelated_answers).mean()
    constant_on_unrelated = np.array([[((truth - guess) ** 2).mean()] for truth in unrelated_answers])
    print("unrelated sentences only, blind reader:")
    print("  your controller - more top excerpts:", show_difference(blind_scores["your controller"][:, 3:4], blind_scores["more top excerpts"][:, 3:4]))
    print("  your controller - the best constant guess:", show_difference(blind_scores["your controller"][:, 3:4], constant_on_unrelated))

# %%

if MAIN:
    def straightened(runs, predictions_for):
        """The errors (one per latent) if every prediction p becomes a + b * p. The line is fitted on the other latents."""
        p = [np.array([reader_expects(g, run[j], predictions_for)[g.test_cells] for run in runs]) for j, g in enumerate(grids)]
        y = [np.broadcast_to(answers, p_j.shape) for answers, p_j in zip(test_answers, p)]
        result = []
        for j in range(len(grids)):
            others = [i for i in range(len(grids)) if i != j]
            b, a = np.polyfit(np.concatenate([p[i].ravel() for i in others]), np.concatenate([y[i].ravel() for i in others]), 1)
            result.append([((np.clip(a + b * p[j], 0, 1) - y[j]) ** 2).mean()])
        return np.array(result)
    
    
    readers = {
        "told": scores,
        "blind": blind_scores,
        "told, corrected": {name: straightened(runs, predict_test) for name, runs in evidence.items()},
        "blind, corrected": {name: straightened(runs, blind_predictions) for name, runs in evidence.items()},
    }
    print("error over all test sentences")
    print(pd.DataFrame({title: {name: values[name][:, 0].mean() for name in evidence} for title, values in readers.items()}).round(3).to_string())
    pairs = [
        ("your controller", "more top excerpts"),
        ("more top excerpts", "one excerpt"),
        ("your controller", "random edits"),
        ("your controller", "fixed plan, all yes"),
        ("your controller", "fixed plan, all no"),
        ("Qwen, repaired", "random edits"),
    ]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True, sharex=True, layout="constrained")
    for ax, reader in zip(axes, ["told", "blind"]):
        for shift, title, face in ((-0.17, reader, "white"), (0.17, f"{reader}, corrected", "#2a6f97")):
            rows = np.array([difference(readers[title][a], readers[title][b]) for a, b in pairs])
            ax.errorbar(rows[:, 0], np.arange(len(pairs)) + shift, xerr=[rows[:, 0] - rows[:, 1], rows[:, 2] - rows[:, 0]], fmt="o", ms=8, mfc=face, color="#2a6f97", capsize=3, label=title)
            for y, (mean, low, high) in enumerate(rows):
                ax.text(0.14, y + shift, f"{mean:+.3f}  [{low:+.3f}, {high:+.3f}]", va="center", fontsize=8)
        ax.axvline(0, color="black", lw=1)
        ax.set(title=f"the {reader} reader", xlabel="difference in error (left = the first one is better)", xlim=(-0.16, 0.28), xticks=[-0.1, 0, 0.1])
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_yticks(range(len(pairs)), [f"{a} - {b}" for a, b in pairs])
    axes[0].set_ylim(len(pairs) - 0.4, -0.6)
    fig.suptitle("Before and after the straight line (95% intervals over latents)")
    plt.show()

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
    
    
    explanations = {}
    for name in ["more top excerpts", "Qwen, repaired", "random edits", "your controller"]:
        # one draw of random edits per latent, a different one for each
        calls = [random_calls(g, seed=j) for j, g in enumerate(grids)] if name == "random edits" else evidence[name][0]
        chats = [explanation_messages(evidence_lines(g, c)) for g, c in zip(grids, calls)]
        explanations[name] = [verbalizers.clean_explanation(r) for r in utils.generate_chat(qwen_tokenizer, qwen, chats, max_new_tokens=50)]
    explanations["[7.2]'s explainer"] = verbalizers.explain_units(gpt2, excerpt_tokens, explain_acts, qwen_tokenizer, qwen, k=7)  # excerpts 8 to 13 are test material
    for j in [3, 34, 32]:
        print(f"latent {latents[j]}")
        for name in explanations:
            print(f"  {name:>17}: {explanations[name][j]}")
    
    explanations["another latent's"] = explanations["your controller"][1:] + explanations["your controller"][:1]
    explanations["generic"] = ["ordinary words in English text"] * len(grids)
    explanations["nonsense"] = ["blue Tuesdays under a spoon"] * len(grids)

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
    table = {}
    for name, values in explanation_scores.items():
        table[name] = {}
        for part, score in enumerate(["usual score", "edit score"]):
            table[name][score] = f"{values[:, part].mean():.3f}"
            table[name]["minus top excerpts" + " " * part] = "" if name == "more top excerpts" else show_difference(values, explanation_scores["more top excerpts"], part)
    print("mean score of the explanations (higher = better), and the difference from top excerpts with its 95% interval")
    print(pd.DataFrame(table).T.to_string())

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
        "Q3": Interval("b", points=2),
        "Q4": Interval("e", points=3),
        "Q5": Interval("d", points=3),
    }
)
quiz.score(my_answers)

# %%

if MAIN:
    QUIZ_EDGES = {"Q1": [1, 2, 3, 4], "Q2": [5, 7, 10, 15], "Q3": [0.35, 0.7, 0.85, 0.95], "Q4": [0.15, 0.22, 0.28, 0.34], "Q5": [0.2, 0.4, 0.6, 0.85]}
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
    
    # Q3: layer 2
    sae2 = utils.load_sae(2, device)
    grids2 = utils.build_edit_grids(gpt2, sae2, excerpt_tokens, utils.pick_latents(gpt2, sae2, excerpt_tokens, 64, seed=0))
    grids2 = [g for g in grids2 if g.probe.acts[0, 0] >= 5]
    views2 = np.array([one_edit_views(g.probe) for g in grids2])
    quiz_values["Q3"] = float((views2[:, 1] >= FIRES).mean())
    
    # Q4: the answer for every cell
    whole_grid = {title: np.mean([errors(g, range(g.probe.acts.size), reader)[0] for g in grids]) for title, reader in {"told": predict_test, "blind": blind_predictions}.items()}
    quiz_values["Q4"] = float(whole_grid["blind"])
    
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
    print(f"Q3: {quiz_values['Q3']:.0%} of the cells, for {len(grids2)} layer-2 latents")
    print(f"Q4: error {whole_grid['blind']:.3f} for the blind reader, and {whole_grid['told']:.3f} for the told one")
    print(f"Q5: {quiz_values['Q5']:.0%} of calls repeated, {np.mean([label == 'rejected' for labels in text_labels for label in labels]):.0%} rejected; first-time sentences per latent: {[labels.count('new') for labels in text_labels]}")
    for question, edges in QUIZ_EDGES.items():
        letter = "abcde"[sum(quiz_values[question] >= edge for edge in edges)]
        assert letter == quiz.questions[question].key, f"{question}: the run gives {letter}, the key says {quiz.questions[question].key}"
    print("The written key matches these runs.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), width_ratios=[1.2, 0.8, 1.3, 1.2])
    axes[0].bar(["one at a time,\nupdating", "best four,\nfixed", "top four of\nthe first map"], [9, units_identified(good[0]), np.mean(ranked)], color=["#2a6f97", "#7a5195", "#888888"])
    axes[0].errorbar(2, np.mean(ranked), yerr=[[np.mean(ranked) - min(ranked)], [max(ranked) - np.mean(ranked)]], color="black", capsize=4)
    axes[0].set(title="Q2: units identified with 4 experiments", ylim=(0, 9.5))
    axes[1].bar(["layer 8", "layer 2"], [(views[:, 1] >= FIRES).mean(), quiz_values["Q3"]], color=["#888888", "#2a6f97"])
    axes[1].set(title="Q3: excerpt words after an unrelated\ncontext, share that fires", ylim=(0, 1))
    shown = ["one excerpt", "more top excerpts", "your controller"]
    for shift, title, color in ((-0.2, "told", "#a9c5d6"), (0.2, "blind", "#2a6f97")):
        heights = [readers[title][name][:, 0].mean() for name in shown] + [whole_grid[title]]
        axes[2].bar(np.arange(4) + shift, heights, 0.38, color=color, label=title)
    axes[2].axhline(comparison[CONTROL][0], color="black", ls="--", lw=1)
    axes[2].set_xticks(range(4), ["one\nexcerpt", "+ 6\nexcerpts", "+ 6 ex-\nperiments", "the whole\ngrid"])
    axes[2].set(title="Q4: error over all test sentences\n(dashed: the same guess for all)", ylim=(0, 0.45))
    axes[2].legend(fontsize=8, ncols=2)
    draw_calls(axes[3], text_histories, "Q5: Qwen's own sentences (blue first time,\norange repeated, black rejected)")
    axes[3].set_ylabel("latent")
    fig.tight_layout()
    plt.show()

# %%
