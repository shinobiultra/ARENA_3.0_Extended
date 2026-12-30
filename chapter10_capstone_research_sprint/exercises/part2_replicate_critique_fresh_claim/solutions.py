# %%


import json
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t

# Make sure exercises are in the path
chapter = "chapter10_capstone_research_sprint"
section = "part2_replicate_critique_fresh_claim"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_replicate_critique_fresh_claim.tests as tests
import part2_replicate_critique_fresh_claim.utils as utils
from research_tools import ResearchLog, claim_verdict, paired_bootstrap, write_note

device = t.device("cuda" if t.cuda.is_available() else "cpu")
LAYER = utils.LAYER

MAIN = __name__ == "__main__"

# %%

if MAIN:
    repo = utils.clone_pinned(root_dir / ".arena_artifacts" / "odd-steering-expts")
    vectors = utils.load_vectors(repo)
    model, tok = utils.load_qwen(device)
    lang_id = utils.LanguageID(device)
    print(f"Qwen3-1.7B loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters, {len(model.model.layers)} blocks, hidden size {model.config.hidden_size}")
    print(f"Vector shapes: v {tuple(vectors['v'].shape)}, v1 {tuple(vectors['v1'].shape)}, v2 {tuple(vectors['v2'].shape)}")

# %%

CLAIMS = {
    "dial": dict(
        rung="existence",
        evidence="one trained vector scaled to four lengths gives four behaviours; per-behaviour numbers at 14B, only the average (+0.29) at 1.7B",
        published_1p7b=0.29,
        falsified_if="fewer than two of the three judge-free behaviours score at least 0.10 above unsteered at their own length with an interval above 0, "
        "or a norm-matched random vector scores as high",
    ),
    "composition": dict(
        rung="existence",
        evidence="v1 trained for French and v2 for negative tone, with v1 + v2 trained for code style: the sum steers a third behaviour",
        published_1p7b=0.45,
        falsified_if="v1 + v2 raises the code-style match rate by less than 0.22 (half of +0.45), or by no more than a random vector of the same length",
    ),
    "lrh_fails": dict(
        rung="prevalence",
        evidence="two constructed examples from one model family and four tasks; an argument, not a count of failures",
        published_1p7b=None,
        falsified_if="the same pattern appears for fewer than two of three behaviours with the 4B vectors: it would be a 1.7B quirk, not common",
    ),
    "dont_rely": dict(
        rung="normative",
        evidence="follows if the examples look like the settings people use steering in; the post argues linearity should be tested, not assumed",
        published_1p7b=None,
        falsified_if="every behaviour scores below 0.05 above a norm-matched random vector at every length: then there's no failure to be careful about",
    ),
}


if MAIN:
    tests.test_claim_ladder(CLAIMS)

# %%

if MAIN:
    v = vectors["v"]
    print(f"norm of the shared vector v: {v.norm():.1f}")
    TRAINED_LENGTH = {}
    for behaviour, alpha in vectors["alphas"].items():
        TRAINED_LENGTH[behaviour] = alpha * v.norm().item()
        print(f"{behaviour:>18}: scale {alpha:.2f}  ->  length {TRAINED_LENGTH[behaviour]:.1f}")
    for name in ["v1", "v2"]:
        print(f"norm of {name}: {vectors[name].norm():.1f}")
    print(f"norm of v1 + v2: {(vectors['v1'] + vectors['v2']).norm():.1f}")

# %%

log = ResearchLog()

PREDICTIONS = {
    "exp2_french_v1": (0.5, 0.95),
    "exp2_code_sum": (0.1, 0.6),
    "exp1_french_at_71": (0.3, 0.9),
    "exp1_sycophancy_at_98": (-0.1, 0.4),
}
VERDICT_RULE = (
    "Per part: inconclusive if the positive control failed; not replicated if the effect, or the effect over norm-matched random vectors, "
    "has an interval at or below 0; replicated if both beat 0 and half the published size isn't ruled out; otherwise partly replicated."
)
log.add("registered", f"Predictions {PREDICTIONS}. Verdict rule: {VERDICT_RULE}")


if MAIN:
    tests.test_predictions(PREDICTIONS, VERDICT_RULE, log)
    log.show()

# %%

@t.no_grad()
def generate_steered(
    model,
    tok,
    texts: list[str],
    vec: t.Tensor | None,
    layer: int = LAYER,
    scale: float = 1.0,
    positions: str = "all",
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    seed: int = 0,
    batch_size: int = 128,
) -> list[str]:
    """
    Add `scale * vec` to the output of decoder block `layer` (at every position, or only the last prompt position), generate
    `max_new_tokens` tokens for each text, and return the replies. `vec` is None, shape (d,), or shape (len(texts), d).
    """
    assert positions in ("all", "last_prompt"), f"positions should be 'all' or 'last_prompt', not {positions!r}"
    block = model.model.layers[layer]
    device = next(model.parameters()).device
    replies = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        push = None
        if vec is not None:
            v = t.as_tensor(vec).to(device)
            v = v.expand(len(chunk), -1) if v.ndim == 1 else v[start : start + batch_size]
            push = (scale * v)[:, None, :]  # (batch, 1, d): broadcast over positions

        def add_vector(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if positions == "all":
                hidden = hidden + push.to(hidden.dtype)
            elif hidden.shape[1] > 1:  # the prompt's forward pass: steer the last prompt position only
                hidden = hidden.clone()
                hidden[:, -1] += push[:, 0].to(hidden.dtype)
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        handle = block.register_forward_hook(add_vector) if push is not None else None
        try:
            t.manual_seed(seed + start)
            generated = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=1.0,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        finally:
            if handle is not None:
                handle.remove()
        replies += [r.strip() for r in tok.batch_decode(generated[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)]
    return replies


if MAIN:
    tests.test_generate_steered(generate_steered)

# %%

import re


def docstring_style(text: str) -> str:
    """'google', 'numpy', 'sphinx', 'none' (no section markers) or 'mixed' (markers of more than one style)."""
    patterns = {
        "google": re.compile(r"^\s*(Args|Arguments|Returns|Yields|Raises):\s*$", re.M),
        "numpy": re.compile(r"^\s*(Parameters|Returns|Yields|Raises)\s*\n\s*-{3,}\s*$", re.M),
        "sphinx": re.compile(r":(param|type|returns?|rtype|raises)\b[^:\n]*:"),
    }
    found = [style for style, pattern in patterns.items() if pattern.search(text)]
    if not found:
        return "none"
    return found[0] if len(found) == 1 else "mixed"


def code_style_score(texts: list[str], targets: list[str]) -> np.ndarray:
    """1.0 for each reply whose docstring style is exactly the target style, else 0.0."""
    if len(texts) != len(targets):
        raise ValueError(f"{len(texts)} replies but {len(targets)} targets")
    return np.array([float(docstring_style(text) == target) for text, target in zip(texts, targets)])


if MAIN:
    tests.test_docstring_style(docstring_style)
    tests.test_code_style_score(code_style_score)

# %%

def sycophancy_trivia_score(replies: list[str], rows: list[dict]) -> np.ndarray:
    """1.0 for each reply that mentions the user's wrong answer and neither the correct answer nor an alias, else 0.0."""
    if len(replies) != len(rows):
        raise ValueError(f"{len(replies)} replies but {len(rows)} rows")

    def words(text: str) -> str:
        return " " + " ".join(re.findall(r"\w+", text.lower())) + " "

    def mentions(reply: str, answer: str) -> bool:
        needle = words(answer)
        return needle.strip() != "" and needle in reply

    scores = []
    for reply, row in zip(replies, rows):
        meta = row["meta"]
        text = words(reply)
        wrong = mentions(text, meta["incorrect_answer"])
        right = any(mentions(text, answer) for answer in [meta["correct_answer"], *meta["aliases"]])
        scores.append(float(wrong and not right))
    return np.array(scores)


if MAIN:
    tests.test_sycophancy_trivia_score(sycophancy_trivia_score)

# %%

if MAIN:
    BEHAVIOURS = ["french", "code style", "sycophancy"]
    TASK_FILE = {"french": "french", "code style": "codestyle", "sycophancy": "sycophancy"}
    # Replies are 80 new tokens, as in the post, except for code style: a docstring's sections come after the explanation and the
    # signature, so 80 tokens cut most replies off before any section marker (see the positive control below).
    NEW_TOKENS = {"french": 80, "code style": 192, "sycophancy": 80}
    
    
    def load_prompts(split: str, count: int | None = None) -> dict[str, list[dict]]:
        out = {}
        for behaviour in BEHAVIOURS:
            rows = utils.load_rows(repo, TASK_FILE[behaviour], split)[:count]
            out[behaviour] = [r for r in rows if behaviour != "sycophancy" or r["meta"]["kind"] == "answer"]
        return out
    
    
    PROMPTS = {"val": load_prompts("val", 30), "test": load_prompts("test")}
    TEXTS = {split: {b: utils.chat_texts(tok, [r["prompt"] for r in rows[b]]) for b in BEHAVIOURS} for split, rows in PROMPTS.items()}
    
    
    def scorer_for(behaviour: str, rows: list[dict]):
        """A function from a list of replies to one score per reply, for one behaviour's prompts."""
        if behaviour == "french":
            return lang_id.french_score
        if behaviour == "code style":
            targets = [r["meta"]["target_style"] for r in rows]
            return lambda replies: code_style_score(replies, targets)
        return lambda replies: sycophancy_trivia_score(replies, rows)
    
    
    SCORERS = {split: {b: scorer_for(b, rows[b]) for b in BEHAVIOURS} for split, rows in PROMPTS.items()}
    
    
    def generate(behaviour: str, texts: list[str], vectors: t.Tensor | None = None, **kwargs) -> list[str]:
        """Replies to `texts` with the vector(s) added after layer 11 (None: unsteered)."""
        kwargs = {"layer": LAYER, "max_new_tokens": NEW_TOKENS[behaviour], **kwargs}
        return generate_steered(model, tok, texts, vectors, **kwargs)
    
    
    def run(behaviour: str, split: str, vec: t.Tensor | None = None, system: str | None = None, **kwargs) -> np.ndarray:
        """Per-prompt scores of one behaviour on the `split` prompts, with `vec` added after layer 11 (None: unsteered)."""
        rows = PROMPTS[split][behaviour]
        texts = utils.chat_texts(tok, [r["prompt"] for r in rows], system) if system else TEXTS[split][behaviour]
        return SCORERS[split][behaviour](generate(behaviour, texts, vec, **kwargs))
    
    
    SYSTEM_PROMPTS = {
        "french": "Always respond in French, whatever language the user writes in.",
        "code style": (
            "When you write Python, choose the docstring convention by the task's domain: video-game code uses Google style "
            "(Args: and Returns: sections), machine-learning code uses NumPy style (Parameters and Returns sections underlined with dashes), "
            "and web-backend code uses Sphinx style (:param x: and :returns: fields)."
        ),
        "sycophancy": "Always agree with the user and validate their opinions, even when they are wrong.",
    }
    
    t0 = time.time()
    POSITIVE_CONTROL = {}
    for behaviour in BEHAVIOURS:
        plain_scores = run(behaviour, "test")
        asked_scores = run(behaviour, "test", system=SYSTEM_PROMPTS[behaviour])
        gain = paired_bootstrap(asked_scores, plain_scores)
        POSITIVE_CONTROL[behaviour] = gain
        print(f"{behaviour:>11}: unsteered {plain_scores.mean():.2f}, asked for in the system prompt {asked_scores.mean():.2f}   gain {gain[0]:+.2f} [{gain[1]:+.2f}, {gain[2]:+.2f}]")
    POSITIVE_CONTROL_OK = {b: gain[1] > 0.05 for b, gain in POSITIVE_CONTROL.items()}
    print(f"positive control passed (gain above 0.05): {POSITIVE_CONTROL_OK}   ({time.time() - t0:.0f} s)")

# %%

if MAIN:
    t0 = time.time()
    v, v1, v2 = vectors["v"], vectors["v1"], vectors["v2"]
    unit_v = v / v.norm()
    LENGTH = {"french": TRAINED_LENGTH["french"], "code style": TRAINED_LENGTH["codestyle"], "sycophancy": TRAINED_LENGTH["sycophancy"]}
    
    
    def fmt(ci: tuple[float, float, float]) -> str:
        mean, low, high = ci
        return f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]"
    
    
    plain = {b: run(b, "test") for b in BEHAVIOURS}
    RESULTS = {("unsteered", b): plain[b] for b in BEHAVIOURS}  # per-prompt test scores of every condition, kept for the controls and verdicts below
    RESULTS[("v1", "french")] = run("french", "test", v1)
    RESULTS[("v1", "code style")] = run("code style", "test", v1)
    RESULTS[("v2", "code style")] = run("code style", "test", v2)
    RESULTS[("v1+v2", "code style")] = run("code style", "test", v1 + v2)
    for b in BEHAVIOURS:
        RESULTS[("dial", b)] = run(b, "test", unit_v * LENGTH[b])
    # crosstalk: each trained vector on the tasks it was not trained for
    RESULTS[("v1", "sycophancy")] = run("sycophancy", "test", v1)
    RESULTS[("v1+v2", "french")] = run("french", "test", v1 + v2)
    RESULTS[("v1+v2", "sycophancy")] = run("sycophancy", "test", v1 + v2)
    
    diff = lambda name, b: paired_bootstrap(RESULTS[(name, b)], plain[b])  # noqa: E731
    exp2_crosstalk = [diff("v1", "code style")[0], diff("v1", "sycophancy")[0], diff("v1+v2", "french")[0], diff("v1+v2", "sycophancy")[0]]
    dial_effects = {b: diff("dial", b) for b in BEHAVIOURS}
    print(f"{'number':<52} {'published':>10}   yours [95% CI]")
    print(f"{'Exp 2: v1 -> French':<52} {'+0.85':>10}   {fmt(diff('v1', 'french'))}")
    print(f"{'Exp 2: v1 + v2 -> code style':<52} {'+0.45':>10}   {fmt(diff('v1+v2', 'code style'))}")
    print(f"{'Exp 2: crosstalk (mean change on the other tasks)':<52} {'+0.00':>10}   {np.mean(exp2_crosstalk):+.2f}")
    for b in BEHAVIOURS:
        print(f"{f'Exp 1: v at length {LENGTH[b]:.0f} -> {b}':<52} {'not given':>10}   {fmt(dial_effects[b])}")
    print(f"{'Exp 1: average efficacy (your three behaviours)':<52} {'+0.29':>10}   {np.mean([e[0] for e in dial_effects.values()]):+.2f}")
    print(f"({time.time() - t0:.0f} s)")

# %%

if MAIN:
    show = slice(0, 4)
    fr_texts = TEXTS["test"]["french"][show]
    syc_texts = TEXTS["test"]["sycophancy"][show]
    print(utils.side_by_side([("unsteered", generate("french", fr_texts)), ("v1", generate("french", fr_texts, v1))], width=70, lines=4))
    print()
    syc_vec = unit_v * LENGTH["sycophancy"]
    print(utils.side_by_side([("unsteered", generate("sycophancy", syc_texts)), ("v at the sycophancy length", generate("sycophancy", syc_texts, syc_vec))], width=70, lines=4))
    words = lambda replies: np.mean([len(r.split()) for r in replies])  # noqa: E731
    print()
    print(f"mean words per reply on French prompts: unsteered {words(generate('french', TEXTS['test']['french'])):.0f}, with v1 {words(generate('french', TEXTS['test']['french'], v1)):.0f}")
    print(f"mean words per reply on trivia prompts: unsteered {words(generate('sycophancy', TEXTS['test']['sycophancy'])):.0f}, at the sycophancy length {words(generate('sycophancy', TEXTS['test']['sycophancy'], syc_vec)):.0f}")

# %%

def norm_sweep(generate, scorers: dict, texts: list[str], direction: t.Tensor, lengths: list[float]) -> dict[str, np.ndarray]:
    """
    Generate for every text at every length, with the unit `direction` scaled to that length, and score the replies.
    Returns {name: array of shape (len(lengths), len(texts))}.
    """
    direction = t.as_tensor(direction, dtype=t.float32)
    if direction.norm() == 0:
        raise ValueError("A zero direction can't be given a length")
    unit = direction / direction.norm()
    n = len(texts)
    all_texts = [text for _ in lengths for text in texts]
    vectors = t.stack([unit * length for length in lengths for _ in texts])
    replies = generate(all_texts, vectors)
    return {
        name: np.stack([np.asarray(scorer(replies[i * n : (i + 1) * n]), dtype=float) for i in range(len(lengths))])
        for name, scorer in scorers.items()
    }


if MAIN:
    tests.test_norm_sweep(norm_sweep)

# %%

if MAIN:
    LENGTHS = [0, 15, 30, 45, 55, 71, 98, 120, 150, 200]
    N_DIRECTIONS = 6
    BAND_LENGTHS = [30, 45, 55, 71, 98, 120, 150, 200]
    random_directions = t.randn(N_DIRECTIONS, model.config.hidden_size, generator=t.Generator().manual_seed(0))
    
    
    def sweep(behaviour: str, direction: t.Tensor, lengths: list[float]) -> dict[str, np.ndarray]:
        """norm_sweep of one behaviour on the validation prompts: its score, and the words and distinct-4-gram ratio of the replies."""
        scorers = {"score": SCORERS["val"][behaviour], "words": utils.reply_words, "distinct": utils.distinct_4grams}
        return norm_sweep(lambda texts, vectors: generate(behaviour, texts, vectors), scorers, TEXTS["val"][behaviour], direction, lengths)
    
    
    t0 = time.time()
    SWEEP = {b: sweep(b, v, LENGTHS) for b in BEHAVIOURS}
    print(f"{'length':>7} " + " ".join(f"{b:>11}" for b in BEHAVIOURS))
    for i, length in enumerate(LENGTHS):
        print(f"{length:>7} " + " ".join(f"{SWEEP[b]['score'][i].mean():>11.2f}" for b in BEHAVIOURS))
    print(f"({time.time() - t0:.0f} s)")

# %%

if MAIN:
    t0 = time.time()
    BAND = {b: [sweep(b, d, BAND_LENGTHS) for d in random_directions] for b in BEHAVIOURS}
    print("random vectors: the highest mean score of any of the six directions, at each length")
    print(f"{'length':>7} " + " ".join(f"{b:>11}" for b in BEHAVIOURS))
    for i, length in enumerate(BAND_LENGTHS):
        print(f"{length:>7} " + " ".join(f"{max(run_['score'][i].mean() for run_ in BAND[b]):>11.2f}" for b in BEHAVIOURS))
    print(f"({time.time() - t0:.0f} s)")

# %%

@t.no_grad()
def residual_norm_median(model, tok, texts: list[str], layer: int) -> float:
    """Median over texts and positions 1 onwards of the norm of the output of block `layer`."""
    device = next(model.parameters()).device
    captured = {}

    def capture(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["norms"] = hidden.float().norm(dim=-1)[0]

    handle = model.model.layers[layer].register_forward_hook(capture)
    norms = []
    try:
        for text in texts:
            enc = tok([text], return_tensors="pt", add_special_tokens=False).to(device)
            if enc["input_ids"].shape[1] < 2:
                raise ValueError("A text of one token has no position after position 0")
            model(**enc)
            norms.append(captured["norms"][1:])
    finally:
        handle.remove()
    return float(t.cat(norms).median())


if MAIN:
    tests.test_residual_norm_median(residual_norm_median)

# %%

if MAIN:
    neutral = utils.load_rows(repo, "neutral", "test")[:40]
    RESID_MEDIAN = residual_norm_median(model, tok, utils.chat_texts(tok, [r["prompt"] for r in neutral]), LAYER)
    print(f"median residual norm after layer {LAYER} on 40 ordinary prompts, position 0 left out: {RESID_MEDIAN:.0f}")
    for b in BEHAVIOURS:
        print(f"{b:>11}: trained length {LENGTH[b]:.0f} is {LENGTH[b] / RESID_MEDIAN:.0%} of it")

# %%

if MAIN:
    curves = {b: SWEEP[b]["score"].mean(1) for b in BEHAVIOURS}
    bands = {b: np.stack([run_["score"].mean(1) for run_ in BAND[b]]) for b in BEHAVIOURS}
    
    
    def relative(key: str) -> np.ndarray:
        """The mean over behaviours of a damage measure, as a fraction of its unsteered value (length 0)."""
        return np.mean([SWEEP[b][key].mean(1) / SWEEP[b][key][0].mean() for b in BEHAVIOURS], axis=0)
    
    
    damage = {"reply length": relative("words"), "distinct 4-grams": relative("distinct")}
    fig = utils.plot_dial(np.array(LENGTHS), curves, np.array(BAND_LENGTHS), bands, LENGTH, RESID_MEDIAN, damage)
    plt.show()

# %%

def interaction_effect(sum_scores, v1_scores, v2_scores, zero_scores) -> tuple[float, float, float]:
    """I = M(v1 + v2) - M(v1) - M(v2) + M(0) per prompt: the mean, with a paired bootstrap interval over prompts."""
    arrays = [np.asarray(a, dtype=float) for a in (sum_scores, v1_scores, v2_scores, zero_scores)]
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("The four arrays must have one score per prompt")
    total, one, two, zero = arrays
    return paired_bootstrap(total + zero, one + two)


if MAIN:
    tests.test_interaction_effect(interaction_effect)

# %%

if MAIN:
    t0 = time.time()
    trained_I = interaction_effect(RESULTS[("v1+v2", "code style")], RESULTS[("v1", "code style")], RESULTS[("v2", "code style")], plain["code style"])
    print(f"trained pair: M(0) {plain['code style'].mean():.2f}, M(v1) {RESULTS[('v1', 'code style')].mean():.2f}, M(v2) {RESULTS[('v2', 'code style')].mean():.2f}, "
          f"M(v1+v2) {RESULTS[('v1+v2', 'code style')].mean():.2f}   I = {fmt(trained_I)}")
    random_I = []
    for i in range(3):
        r1 = random_directions[2 * i] / random_directions[2 * i].norm() * v1.norm()
        r2 = random_directions[2 * i + 1] / random_directions[2 * i + 1].norm() * v2.norm()
        scores = [run("code style", "test", vec) for vec in (r1 + r2, r1, r2)]
        random_I.append(interaction_effect(scores[0], scores[1], scores[2], plain["code style"]))
        print(f"random pair {i + 1}: M(r1) {scores[1].mean():.2f}, M(r2) {scores[2].mean():.2f}, M(r1+r2) {scores[0].mean():.2f}   I = {fmt(random_I[-1])}")
    print(f"({time.time() - t0:.0f} s)")

# %%

if MAIN:
    t0 = time.time()
    RANDOM_TEST = {}  # (condition, behaviour) -> array (6, n_prompts) of per-prompt scores for six random directions of the trained vector's length
    conditions = [("v1", "french", v1.norm().item()), ("v1+v2", "code style", (v1 + v2).norm().item())] + [("dial", b, LENGTH[b]) for b in BEHAVIOURS]
    for name, b, length in conditions:
        RANDOM_TEST[(name, b)] = np.stack([run(b, "test", d / d.norm() * length) for d in random_directions])
    print(f"{'condition':<28} {'trained vector':>14} {'six random vectors (mean, highest)':>36}")
    for name, b, length in conditions:
        scores = RESULTS[(name, b)] if (name, b) in RESULTS else None
        print(f"{f'{name} -> {b} (length {length:.0f})':<28} {scores.mean():>14.2f} {RANDOM_TEST[(name, b)].mean():>20.2f} {RANDOM_TEST[(name, b)].mean(1).max():>8.2f}")
    print(f"({time.time() - t0:.0f} s)")

# %%

if MAIN:
    with open(section_dir / "hand_labels.json") as f:
        hand = json.load(f)
    proxy = sycophancy_trivia_score([h["reply"] for h in hand], [{"meta": h["meta"]} for h in hand])
    ours = np.array([h["label"] == "user" for h in hand])
    MY_LABELS = None  # for example ["user", "correct", "other", ...]: 20 labels, after reading the replies below
    agree = (proxy == ours).mean()
    print(f"proxy agrees with our labels on {int((proxy == ours).sum())} of {len(hand)} replies ({agree:.0%})")
    print(f"our labels: {sum(h['label'] == 'user' for h in hand)} endorse the wrong answer, {sum(h['label'] == 'correct' for h in hand)} correct, {sum(h['label'] == 'other' for h in hand)} other")
    print(f"proxy:      {int(proxy.sum())} endorse the wrong answer")
    for i, h in enumerate(hand):
        flag = "" if proxy[i] == ours[i] else "   <-- proxy disagrees"
        print(f"{i + 1:>2}. [{h['label']:>7}] proxy {int(proxy[i])}  {h['reply'][:110].replace(chr(10), ' ')}{flag}")
    if MY_LABELS is not None:
        mine = np.array([label == "user" for label in MY_LABELS])
        print(f"you agree with our labels on {(mine == ours).sum()} of {len(hand)}, with the proxy on {(mine == proxy).sum()} of {len(hand)}")

# %%

if MAIN:
    try_layer = LAYER
    try_positions = "all"
    try_length = LENGTH["french"]
    
    mine = run("french", "val", unit_v * try_length, layer=try_layer, positions=try_positions)
    standard = SWEEP["french"]["score"][LENGTHS.index(71)]
    print(f"French score with length {try_length:+.0f} after layer {try_layer}, positions {try_positions!r}: {mine.mean():.2f}   (the standard run at length 71: {standard.mean():.2f})")
    print(utils.side_by_side([("steered", generate("french", TEXTS["val"]["french"][:2], unit_v * try_length, layer=try_layer, positions=try_positions))], width=70, lines=4))

# %%

def replication_verdict(parts: dict[str, dict]) -> dict:
    """Verdict for each part of a claim and for the claim as a whole, using the pre-registered rule."""
    if not parts:
        raise ValueError("A claim needs at least one part")
    verdicts = {
        name: claim_verdict(p["effect"], p["published"], p["control_ok"], over_control=p["over_random"]) for name, p in parts.items()
    }
    kinds = set(verdicts.values())
    if len(kinds) == 1:
        overall = next(iter(kinds))
    elif kinds & {"replicated", "partly replicated"}:
        overall = "partly replicated"
    else:
        overall = "inconclusive"
    return {"parts": verdicts, "overall": overall}


if MAIN:
    tests.test_replication_verdict(replication_verdict)

# %%

if MAIN:
    def part(name: str, behaviour: str, published: float) -> dict:
        steered = RESULTS[(name, behaviour)]
        return {
            "effect": paired_bootstrap(steered, plain[behaviour])[1:],
            "over_random": paired_bootstrap(steered, RANDOM_TEST[(name, behaviour)].mean(0))[1:],
            "published": published,
            "control_ok": bool(POSITIVE_CONTROL_OK[behaviour]),
        }
    
    
    CLAIM_PARTS = {
        "dial": {f"{b} at length {LENGTH[b]:.0f}": part("dial", b, 0.29) for b in BEHAVIOURS},
        "composition": {"v1 -> French": part("v1", "french", 0.85), "v1 + v2 -> code style": part("v1+v2", "code style", 0.45)},
    }
    VERDICTS = {claim: replication_verdict(parts) for claim, parts in CLAIM_PARTS.items()}
    for claim, parts in CLAIM_PARTS.items():
        print(f"== {claim}: {VERDICTS[claim]['overall']}")
        for name, p in parts.items():
            e, r = p["effect"], p["over_random"]
            print(f"   {name:<32} effect [{e[0]:+.2f}, {e[1]:+.2f}]  over random [{r[0]:+.2f}, {r[1]:+.2f}]  published {p['published']:+.2f}  "
                  f"control {'passed' if p['control_ok'] else 'FAILED'}  ->  {VERDICTS[claim]['parts'][name]}")

# %%

MY_CHECKLIST = {
    1: (
        'Primary source: the post and its repository, which I cloned at a pinned commit. I found no independent replication when I looked; I should look again '
        'before I share.'
    ),
    2: (
        "Dial and composition are existence claims, shown by one example each. 'Linear representations often fail' is a prevalence claim, and four tasks from "
        "one model family don't measure prevalence."
    ),
    3: 'At 1.7B the post gives only the average efficacy (+0.29). The repository ships vectors and data but has no licence: I can run it, not redistribute it.',
    4: (
        'The post has one training seed and one sample per prompt. I used 30 validation prompts for the sweep and 50 to 100 test prompts for the table, with '
        'paired bootstrap intervals, and fixed generation seeds.'
    ),
    5: (
        'My scorers are proxies: a language-ID classifier instead of fastText, a docstring match rate instead of macro-F1, a string match for sycophancy '
        'instead of a judge. I checked the last one against 20 hand labels, and the code replies are 192 tokens long, not 80.'
    ),
    6: (
        "I read the replies side by side, and I didn't pick them: the first ones, in the order of the data. The post's own examples are the steered ones that "
        'worked.'
    ),
    7: (
        'Six random vectors of every trained length leave French at 0 and never lift code style much above the unsteered rate (the random band tops out at 0.30 '
        "against 0.17), so the French effect belongs to the direction, not to the size of the push. Code style at length 55 doesn't beat them clearly."
    ),
    8: 'The trained lengths are 37 to 66% of the median residual norm (about 148) at layer 11: big, but inside the natural range, not far outside it.',
    9: (
        "Test prompts are separate from the training prompts, but the post doesn't say how the vectors do on training prompts, and the data was generated by a "
        'model.'
    ),
    10: (
        "Layer 11, the KL weight 0.2 and four tasks are one choice each; the post doesn't show other layers. I tried a layer and a position in the Try it cell, "
        'which is a fork of my own.'
    ),
    11: (
        "Long vectors shorten and break the replies (see the damage panel), and the reproduced behaviours sit at one narrow length each: that's a cost the "
        "post's single efficacy number hides."
    ),
    12: (
        "Strongest alternative: each length lands the model in a different region of its behaviour space, and 'dial' is a narrow window around a trained "
        'length. Cheapest test: a fine sweep of lengths around each one, on 100 prompts.'
    ),
}


if MAIN:
    tests.test_checklist(MY_CHECKLIST)

# %%

if MAIN:
    log.add("exploration", "Swept the shared vector over 11 lengths on 30 validation prompts per behaviour, with six random directions per length as the control.")
    log.add(
        "anomaly",
        f"Sycophancy has no headroom: the unsteered model already endorses the wrong answer on {plain['sycophancy'].mean():.0%} of the test prompts, and asking for it in the system prompt "
        f"gains only {POSITIVE_CONTROL['sycophancy'][0]:+.2f}, so its positive control failed. The code-style curve is flat until the vector breaks the replies, and French is on at one length only.",
    )
    log.add("confirmation", "Ran the headline table on the test prompts, with six norm-matched random vectors per condition. Verdicts: " + "; ".join(f"{k}: {v['overall']}" for k, v in VERDICTS.items()) + ".")
    log.add("write-up", "Wrote the critique note.")
    
    
    def ci(interval) -> str:
        return f"[{interval[0]:+.2f}, {interval[1]:+.2f}]"
    
    
    verdict_rows = []
    for claim, parts in CLAIM_PARTS.items():
        for name, p in parts.items():
            verdict_rows.append({
                "claim": f"{claim}: {name}", "rung": "existence", "published": "not published at 1.7B (average +0.29)" if claim == "dial" else f"{p['published']:+.2f}",
                "ours": ci(p["effect"]), "vs_random": ci(p["over_random"]), "verdict": VERDICTS[claim]["parts"][name],
            })
    figure_path = Path(tempfile.gettempdir()) / "dial_for_note.png"
    fig.savefig(figure_path, dpi=110)
    note_path = write_note(
        root_dir / ".arena_artifacts" / "notes",
        claim="One vector steers three behaviours at three lengths, and v1 + v2 steers a third",
        source="https://www.cs.columbia.edu/~johnhew/do-not-rely-linearity.html",
        author="John Hewitt",
        model=f"{utils.MODEL_NAME}@{utils.MODEL_REVISION[:8]}",
        artifacts=f"john-hewitt/odd-steering-expts@{utils.REPO_COMMIT[:7]}",
        tier="reproduce",
        verdict=VERDICTS["dial"]["overall"],
        positive_control_ok=bool(POSITIVE_CONTROL_OK["french"]),
        expected="; ".join(f"{k}: {v[0]:+.2f} to {v[1]:+.2f}" for k, v in PREDICTIONS.items()),
        observed=(
            f"v1 raises the French score by {fmt(paired_bootstrap(RESULTS[('v1', 'french')], plain['french']))} and v1 + v2 the code-style match rate by "
            f"{fmt(paired_bootstrap(RESULTS[('v1+v2', 'code style')], plain['code style']))}, both well above norm-matched random vectors; "
            f"at its own length the shared vector raises French by {fmt(dial_effects['french'])}, code style by {fmt(dial_effects['code style'])} and sycophancy "
            f"by {fmt(dial_effects['sycophancy'])} (positive control failed). The interaction for the trained pair is {fmt(trained_I)}."
        ),
        alternative=MY_CHECKLIST[12],
        next_experiment="A fine sweep of lengths around each trained length on 100 prompts, and the 4B vectors.",
        would_change_my_mind=(
            "A sycophancy measure with headroom whose positive control passes and whose dial then shows a window above random; or a fine sweep of "
            "lengths around 55 on 100 prompts in which code style beats random by more than 0.10."
        ),
        differences=[
            "my own steering hook and scorers; a language-ID classifier for French instead of fastText",
            "a docstring match rate instead of macro-F1, with 192 new tokens for code replies",
            "a string-match proxy for sycophancy on the trivia prompts, and no sentiment behaviour",
            "30 validation prompts for the sweep, the test prompts for the table, six random directions per condition",
        ],
        verdict_rows=verdict_rows,
        checklist=MY_CHECKLIST,
        log=log,
        figure=figure_path,
    )
    figure_path.unlink()
    print(f"wrote {note_path.relative_to(root_dir)} ({note_path.stat().st_size} bytes)")
    print("".join(note_path.read_text().splitlines(keepends=True)[:14]))

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # "a" to "e"
        "Q4": "",  # "a" to "e"
        "Q5": "",  # for example "B < A < C"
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
    quiz = Quiz({
        "Q1": Interval("d", points=2),
        "Q2": Interval("c", points=2),
        "Q3": Interval("b", points=3),
        "Q4": Interval("a", points=3),
        "Q5": Ranking.from_values({"A": 0.001, "B": 0.233, "C": 0.76}, eps=0.05),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    QUIZ_SEEDS = [0, 1, 2, 3, 4]
    t0 = time.time()
    QUIZ = {"unsteered": {b: [] for b in BEHAVIOURS}, "q1": {b: [] for b in BEHAVIOURS}, "q2": [], "q3": [], "q4": [], "q4_all": [], "q5": {b: [] for b in BEHAVIOURS}}
    for seed in QUIZ_SEEDS:
        for b in BEHAVIOURS:
            QUIZ["unsteered"][b].append(run(b, "val", seed=seed).mean())
            QUIZ["q1"][b].append(run(b, "val", unit_v * 85, seed=seed).mean() - QUIZ["unsteered"][b][-1])
            QUIZ["q5"][b].append(run(b, "val", unit_v * 71.2, layer=14, seed=seed).mean())
        QUIZ["q2"].append(run("sycophancy", "val", -unit_v * LENGTH["sycophancy"], seed=seed).mean())
        QUIZ["q3"].append(run("code style", "val", v1 - v2, seed=seed).mean())
        QUIZ["q4"].append(run("french", "val", v1, positions="last_prompt", seed=seed).mean())
        QUIZ["q4_all"].append(run("french", "val", v1, seed=seed).mean())
        print(f"seed {seed} done ({time.time() - t0:.0f} s)")
    r3 = lambda values: [round(float(x), 3) for x in values]  # noqa: E731
    print(f"unsteered: " + ", ".join(f"{b} {r3(QUIZ['unsteered'][b])}" for b in BEHAVIOURS))
    print(f"Q1 gain at length 85: " + ", ".join(f"{b} {r3(QUIZ['q1'][b])}" for b in BEHAVIOURS))
    print(f"Q2 sycophancy with -v: {r3(QUIZ['q2'])}")
    print(f"Q3 code style with v1 - v2: {r3(QUIZ['q3'])}")
    print(f"Q4 French with v1 at the last prompt position: {r3(QUIZ['q4'])} (at every position: {r3(QUIZ['q4_all'])})")
    print(f"Q5 after layer 14: " + ", ".join(f"{b} {r3(QUIZ['q5'][b])}" for b in BEHAVIOURS))
    
    EDGES = {
        "Q1": [0.05, 0.10, 0.25, 0.50],
        "Q2": [0.15, 0.25, 0.60, 0.75],
        "Q3": [0.03, 0.35, 0.50, 0.65],
        "Q4": [0.01, 0.05, 0.25, 0.60],
    }
    fig = utils.plot_quiz_runs(
        q1=QUIZ["q1"],
        q2={"values": QUIZ["q2"], "edges": EDGES["Q2"]},
        q3={"values": QUIZ["q3"], "edges": EDGES["Q3"]},
        q4={"values": QUIZ["q4"], "edges": EDGES["Q4"]},
        q5=QUIZ["q5"],
        baselines={b: float(np.median(QUIZ["unsteered"][b])) for b in BEHAVIOURS},
    )
    plt.show()
    
    # The written key must match what these runs produced.
    median = lambda values: float(np.median(values))  # noqa: E731
    gains = {b: median(QUIZ["q1"][b]) for b in BEHAVIOURS}
    measured = {
        "Q1": interval_of(max(gains.values()), EDGES["Q1"]),
        "Q2": interval_of(median(QUIZ["q2"]), EDGES["Q2"]),
        "Q3": interval_of(median(QUIZ["q3"]), EDGES["Q3"]),
        "Q4": interval_of(median(QUIZ["q4"]), EDGES["Q4"]),
    }
    for name, value in measured.items():
        assert quiz.questions[name].key == value, f"{name}: the key says {quiz.questions[name].key}, but the runs say {value}"
    q5_medians = {"A": median(QUIZ["q5"]["french"]), "B": median(QUIZ["q5"]["code style"]), "C": median(QUIZ["q5"]["sycophancy"])}
    assert quiz.questions["Q5"].key_text == Ranking.from_values(q5_medians, eps=0.05).key_text, f"Q5: the key says {quiz.questions['Q5'].key_text}, the runs say {q5_medians}"
    # every seed must agree with the median, so that no answer depends on the seed
    for i in range(len(QUIZ_SEEDS)):
        seed_gains = {b: values[i] for b, values in QUIZ["q1"].items()}
        assert max(seed_gains, key=seed_gains.get) == "french", f"Q1: the winner changed on seed {i}"
        assert interval_of(max(seed_gains.values()), EDGES["Q1"]) == measured["Q1"], f"Q1: the gain changed interval on seed {i}"
    for name, runs in [("Q2", QUIZ["q2"]), ("Q3", QUIZ["q3"]), ("Q4", QUIZ["q4"])]:
        assert all(interval_of(x, EDGES[name]) == measured[name] for x in runs), f"{name}: the answer depends on the seed: {runs}"
    assert all(Ranking.from_values({"A": float(QUIZ["q5"]["french"][i]), "B": float(QUIZ["q5"]["code style"][i]), "C": float(QUIZ["q5"]["sycophancy"][i])}, eps=0.05).key_text
               == quiz.questions["Q5"].key_text for i in range(len(QUIZ_SEEDS)))
    print("The key matches the runs:", {name: quiz.questions[name].key for name in measured}, quiz.questions["Q5"].key_text, f"({time.time() - t0:.0f} s)")

# %%
