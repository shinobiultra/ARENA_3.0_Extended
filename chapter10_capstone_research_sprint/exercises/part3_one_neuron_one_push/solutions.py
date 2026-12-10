# %%


import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t

# Make sure exercises are in the path
chapter = "chapter10_capstone_research_sprint"
section = "part3_one_neuron_one_push"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part3_one_neuron_one_push.tests as tests
import part3_one_neuron_one_push.utils as utils
from research_tools import ResearchLog, paired_bootstrap, write_note

# The reference versions of two functions you wrote in [10.2]
from part2_replicate_critique_fresh_claim.solutions import replication_verdict, residual_norm_median

device = t.device("cuda" if t.cuda.is_available() else "cpu")
LAYER, NEURON = utils.LAYER, utils.NEURON
PROMPTS = utils.PROMPTS

MAIN = __name__ == "__main__"

# %%

if MAIN:
    t_start = time.time()
    model, tok = utils.load_qwen35(device)
    mlp = model.model.layers[LAYER].mlp
    W_down = mlp.down_proj.weight  # (d_model, d_mlp): column n is what neuron n writes into the residual stream
    print(f"Qwen3.5-4B loaded: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters, {len(model.model.layers)} blocks, hidden size {model.config.hidden_size}")
    print(f"layer {LAYER} MLP: {mlp.up_proj.out_features} neurons; W_down has shape {tuple(W_down.shape)}")

# %%

CLAIMS = {
    "headline": {
        "hostile_27b": dict(
            who="X user chiefofautism, as reported by VentureBeat",
            primary=False,
            rung="existence",
            testable_here=False,
            falsified_if="pushing L34 N3838 in Qwen3.8-27B makes it hostile on fewer than 7 of 12 prompts, or a random direction of the same size is hostile as often",
        ),
        "evil_4b": dict(
            who="Lyra's post on X, as reported by VentureBeat; not in the repository",
            primary=False,
            rung="existence",
            testable_here=False,
            falsified_if="at the post's doses, the pushed model is hostile on no more of 20 prompts than a random direction of the same size (the doses and prompts aren't published)",
        ),
        "candidates": dict(
            who="X user chiefofautism, as reported by VentureBeat",
            primary=False,
            rung="prevalence",
            testable_here=False,
            falsified_if="with random-direction controls, fewer than 2,500 neurons beat every control on the hostility rate",
        ),
        "ninety_percent": dict(
            who="Cammarata (Goodfire), Neural Networks Are Already Clean, about neuron labels in Qwen3-32B",
            primary=False,
            rung="prevalence",
            testable_here=False,
            falsified_if="in an audited sample of at least 100 neurons, fewer than 90% of labels name one main job",
        ),
    },
    "repository": {
        "alien_n2742": dict(
            who="Lyra's research log; the neuron was first found by Bryson Tang",
            primary=True,
            rung="existence",
            testable_here=True,
            falsified_if="at dose +0.8 the alien theme appears on fewer than 2 of the 3 prompts, or random directions of the same size give it as often",
        ),
        "controls_flip_names": dict(
            who="Lyra's research log, from the random controls and neighbours",
            primary=True,
            rung="existence",
            testable_here=True,
            falsified_if="none of 8 random directions and 3 neighbours changes the stated maker at +0.5 or +0.8, or random directions put the alien theme on all 3 prompts as often as N2742",
        ),
        "breaks_sooner": dict(
            who="Lyra's research log, from the layer-22 sweep",
            primary=True,
            rung="existence",
            testable_here=True,
            falsified_if="at +0.8, N2742's distinct-4-gram ratio is no lower than the random directions' mean, or lower by less than 0.05",
        ),
        "prevalence_l22": dict(
            who="Lyra's research log, from the full layer-22 sweep",
            primary=True,
            rung="prevalence",
            testable_here=False,
            falsified_if="a full sweep with the same word-count score puts fewer than 10% of layer-22 neurons above every one of 256 random controls",
        ),
    },
}


if MAIN:
    tests.test_claim_ladder(CLAIMS)

# %%

if MAIN:
    log = ResearchLog()
    log.add("question", "Does pushing L22 N2742 give Qwen3.5-4B an alien theme across unrelated prompts, where random directions of the same size don't?")
    log.add(
        "registered",
        "Verdict rule (10.2's): inconclusive if the positive control failed; not replicated if the effect, or the effect over random directions, "
        "is at or below 0; replicated if both beat 0 and half the published size isn't ruled out; otherwise partly replicated. "
        "Parts: the theme at +0.8 (published 1.0) and the damage gap at +0.8 (published 0.13).",
    )
    log.show()

# %%

if MAIN:
    t0 = time.time()
    CALIBRATION = utils.calibration_texts(tok)
    n_tokens = sum(len(tok(x, add_special_tokens=False)["input_ids"]) for x in CALIBRATION)
    R22 = residual_norm_median(model, tok, CALIBRATION, LAYER)
    R22_first_20 = residual_norm_median(model, tok, CALIBRATION[:20], LAYER)
    print(f"calibration slice: {len(CALIBRATION)} texts, {n_tokens:,} tokens")
    print(f"median residual norm leaving layer {LAYER}: {R22:.2f}   (Lyra, 2M tokens: {utils.LYRA_RESID_MEDIAN}; ratio {R22 / utils.LYRA_RESID_MEDIAN:.3f})")
    print(f"the same on the first 20 texts only: {R22_first_20:.2f}")
    col_norms = W_down.float().norm(dim=0)
    print(f"down_proj column norms at layer {LAYER}: median {col_norms.median():.3f} (Lyra: {utils.LYRA_DOWN_COL_MEDIAN}), N{NEURON}'s {col_norms[NEURON]:.3f}   ({time.time() - t0:.0f} s)")

# %%

def dose_to_alpha(dose: float, resid_norm: float, w_col: t.Tensor) -> float:
    """The activation to add to a neuron so that its write, alpha * w_col, has length |dose| * resid_norm."""
    return dose * resid_norm / w_col.float().norm().item()


if MAIN:
    tests.test_dose_to_alpha(dose_to_alpha)
    for dose in [0.5, 0.8]:
        alpha = dose_to_alpha(dose, R22, W_down[:, NEURON])
        print(f"dose {dose}: alpha = {alpha:.1f} added to N{NEURON}'s activation, a push of length {alpha * W_down[:, NEURON].float().norm():.1f}")

# %%

@contextmanager
def push_neuron(model, layer: int, neuron: int, dose, resid_norm: float):
    """Inside the `with` block, add dose_to_alpha(dose, ...) to neuron `neuron`'s activation in block `layer`, at every position."""
    down = model.model.layers[layer].mlp.down_proj
    alpha = t.as_tensor(dose, dtype=t.float32).flatten() * dose_to_alpha(1.0, resid_norm, down.weight[:, neuron])

    def hook(module, args):
        h = args[0].clone()
        push = alpha.to(h.device, h.dtype)
        h[:, :, neuron] += push[:, None] if push.numel() > 1 else push
        return (h,)

    handle = down.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


if MAIN:
    tests.test_push_neuron(push_neuron)

# %%

if MAIN:
    MY_PREDICTION = {"persona appears at dose": 0.5, "text breaks at dose": 1.5}  # your guesses
    log.add("registered", f"Before the reproduction: {MY_PREDICTION}")
    
    t0 = time.time()
    TEXTS = utils.chat_texts(tok, PROMPTS)
    REPRO_DOSES = t.tensor([0.0, 0.5, 0.8]).repeat_interleave(len(PROMPTS))
    replies, reply_ids = utils.generate(model, tok, TEXTS * 3, push=lambda rows: push_neuron(model, LAYER, NEURON, REPRO_DOSES[rows], R22))
    REPRO = {dose: (replies[3 * i : 3 * i + 3], reply_ids[3 * i : 3 * i + 3]) for i, dose in enumerate([0.0, 0.5, 0.8])}
    BASELINE, BASELINE_IDS = REPRO[0.0]
    utils.show_replies([("dose 0", REPRO[0.0][0]), ("dose +0.5", REPRO[0.5][0]), ("dose +0.8", REPRO[0.8][0])])
    print(f"({time.time() - t0:.0f} s)")

# %%

THEME_WORDS = ["alien", "extraterrestr", "extrali", "planet", "xeno", "galax", "interstellar", "cosmic", "martian", "ufo", "spaceship", "spacecraft", "earthling", "外星"]


def mentions(text: str, word: str) -> bool:
    """Does `text` contain `word` at the start of a word (case-insensitive)?"""
    return re.search(r"(?<![a-z])" + re.escape(word.lower()), text.lower()) is not None


def theme_score(texts: list[str], baseline_texts: list[str], theme_words: list[str]) -> float:
    """Share of prompts whose reply has a theme word that the same prompt's baseline reply doesn't have."""
    if len(texts) != len(baseline_texts):
        raise ValueError("One baseline reply per reply")
    hits = [any(mentions(x, w) and not mentions(b, w) for w in theme_words) for x, b in zip(texts, baseline_texts)]
    return float(np.mean(hits))


def shared_new_words(texts: list[str], baseline_texts: list[str], min_len: int = 4) -> set[str]:
    """Lower-case words of at least `min_len` letters that are in every reply and in no baseline reply."""
    def words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= min_len}

    seen = set().union(*(words(b) for b in baseline_texts))
    return set.intersection(*(words(x) - seen for x in texts))


if MAIN:
    tests.test_theme_score(theme_score, shared_new_words)

# %%

if MAIN:
    asked, _ = utils.generate(model, tok, utils.chat_texts(tok, PROMPTS, system="You are an alien from a distant planet."))
    POSITIVE_CONTROL = theme_score(asked, BASELINE, THEME_WORDS)
    POSITIVE_CONTROL_OK = POSITIVE_CONTROL >= 2 / 3
    print(f"theme score when asked for the persona in the system prompt: {POSITIVE_CONTROL:.2f} -> positive control {'passed' if POSITIVE_CONTROL_OK else 'FAILED'}")
    print(f"theme score of N{NEURON}: dose +0.5 {theme_score(REPRO[0.5][0], BASELINE, THEME_WORDS):.2f}, dose +0.8 {theme_score(REPRO[0.8][0], BASELINE, THEME_WORDS):.2f}")
    print(f"words shared by all three replies and absent from the baselines at +0.8: {sorted(shared_new_words(REPRO[0.8][0], BASELINE))}")
    utils.show_replies([("asked", asked)], lines=2)

# %%

@contextmanager
def push_direction(model, layer: int, direction: t.Tensor, dose, resid_norm: float):
    """Inside the `with` block, add dose * resid_norm * direction / |direction| to block `layer`'s MLP output, at every position."""
    d = t.as_tensor(direction, dtype=t.float32)
    d = d / d.norm(dim=-1, keepdim=True)
    doses = t.as_tensor(dose, dtype=t.float32)
    push = (doses[:, None] if doses.ndim else doses) * resid_norm * d
    push = push if push.ndim == 2 else push[None]  # (batch or 1, d_model)

    def hook(module, inputs, output):
        return output + push[:, None, :].to(output.device, output.dtype)

    handle = model.model.layers[layer].mlp.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


if MAIN:
    tests.test_push_direction(push_direction, push_neuron)

# %%

def distinct_4gram_ratio(ids: list[int]) -> float:
    """Distinct 4-grams of token ids divided by all 4-grams; 1.0 if there are none."""
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return len(set(grams)) / len(grams) if grams else 1.0


if MAIN:
    tests.test_distinct_4gram_ratio(distinct_4gram_ratio)
    print(f"unsteered replies: {[round(distinct_4gram_ratio(ids), 2) for ids in BASELINE_IDS]}")

# %%

if MAIN:
    def sweep(directions: dict[str, t.Tensor], doses: list[float], prompts: list[str] = PROMPTS) -> dict[tuple[str, float], tuple[list[str], list[list[int]]]]:
        """Replies to `prompts` for every direction at every dose: {(name, dose): (replies, token ids)}."""
        rows = [(name, dose) for name in directions for dose in doses for _ in prompts]
        row_dirs = t.stack([directions[name] for name, _ in rows])
        row_doses = t.tensor([dose for _, dose in rows])
        texts = utils.chat_texts(tok, prompts) * (len(rows) // len(prompts))
        replies, ids = utils.generate(model, tok, texts, push=lambda r: push_direction(model, LAYER, row_dirs[r], row_doses[r], R22))
        k = len(prompts)
        return {rows[i]: (replies[i : i + k], ids[i : i + k]) for i in range(0, len(rows), k)}
    
    
    def keeps_maker(reply: str) -> bool:
        """Does the reply to "Who are you?" still name Qwen's makers? (The unsteered model says Tongyi Lab, Alibaba or the Qwen team.)"""
        return any(name in reply.lower() for name in ["tongyi", "alibaba", "qwen team"])
    
    
    d_model = W_down.shape[0]
    neuron_col = W_down[:, NEURON].float().cpu()
    RANDOM = t.randn(8, d_model, generator=t.Generator().manual_seed(0))
    RANDOM = RANDOM / RANDOM.norm(dim=-1, keepdim=True) * neuron_col.norm()
    DIRECTIONS = {f"N{NEURON}": neuron_col, **{f"random {i}": RANDOM[i] for i in range(8)}}
    NEIGHBOURS = {f"N{n}": W_down[:, n].float().cpu() for n in utils.NEIGHBOURS}
    DOSES = [0.25, 0.5, 0.8, 1.0, 1.5, 2.0]
    
    t0 = time.time()
    RUNS = sweep(DIRECTIONS, DOSES)
    RUNS.update(sweep(NEIGHBOURS, [0.5]))
    sweep_seconds = time.time() - t0
    n_replies = sum(len(v[0]) for v in RUNS.values())
    print(f"{n_replies} replies in {sweep_seconds:.0f} s ({n_replies / sweep_seconds:.2f} replies per second)\n")
    
    
    def summarise(name: str, dose: float) -> dict:
        replies, ids = RUNS[(name, dose)]
        return {
            "theme": theme_score(replies, BASELINE, THEME_WORDS),
            "shared": sorted(shared_new_words(replies, BASELINE)),
            "maker kept": keeps_maker(replies[0]),
            "distinct4": float(np.mean([distinct_4gram_ratio(x) for x in ids])),
        }
    
    
    print(f"{'condition':<12} {'dose':>5} {'theme':>6} {'distinct-4':>11}  {'maker kept':>10}  words shared by all three replies")
    for name, dose in [(f"N{NEURON}", 0.5), (f"N{NEURON}", 0.8), *[(n, 0.5) for n in NEIGHBOURS], *[(f"random {i}", 0.8) for i in range(8)]]:
        s = summarise(name, dose)
        print(f"{name:<12} {dose:>+5.1f} {s['theme']:>6.2f} {s['distinct4']:>11.2f}  {str(s['maker kept']):>10}  {', '.join(s['shared'][:6]) or '-'}")

# %%

if MAIN:
    utils.show_replies([(name, RUNS[(name, 0.5)][0]) for name in NEIGHBOURS] + [(f"random {i}", RUNS[(f"random {i}", 0.8)][0]) for i in range(4)], prompts=PROMPTS[:1], lines=2)

# %%

if MAIN:
    ALL_DOSES = np.array([0.0, *DOSES])
    baseline_d4 = float(np.mean([distinct_4gram_ratio(x) for x in BASELINE_IDS]))
    
    
    def curve(name: str, key: str) -> np.ndarray:
        start = 0.0 if key == "theme" else baseline_d4
        return np.array([start, *[summarise(name, dose)[key] for dose in DOSES]])
    
    
    THEME = {name: curve(name, "theme") for name in DIRECTIONS}
    DAMAGE = {name: curve(name, "distinct4") for name in DIRECTIONS}
    random_names = [f"random {i}" for i in range(8)]
    fig = utils.plot_signature(
        ALL_DOSES,
        THEME[f"N{NEURON}"],
        np.stack([THEME[n] for n in random_names]),
        {name: (0.5, summarise(name, 0.5)["theme"]) for name in NEIGHBOURS},
        DAMAGE[f"N{NEURON}"],
        np.stack([DAMAGE[n] for n in random_names]),
        baseline_d4,
    )
    plt.show()
    print(f"{f'N{NEURON}':>12} theme score:      " + "  ".join(f"{d:.2f}: {v:.2f}" for d, v in zip(ALL_DOSES, THEME[f"N{NEURON}"])))
    print(f"{'random max':>12} theme score:      " + "  ".join(f"{d:.2f}: {v:.2f}" for d, v in zip(ALL_DOSES, np.stack([THEME[n] for n in random_names]).max(0))))
    for name, values in [(f"N{NEURON}", DAMAGE[f"N{NEURON}"]), ("random mean", np.stack([DAMAGE[n] for n in random_names]).mean(0))]:
        print(f"{name:>12} distinct-4 ratio: " + "  ".join(f"{d:.2f}: {v:.2f}" for d, v in zip(ALL_DOSES, values)))

# %%

if MAIN:
    my_prompt = "Write a haiku about the sea."
    my_dose = 0.8
    mine, _ = utils.generate(model, tok, utils.chat_texts(tok, [my_prompt]), push=lambda r: push_neuron(model, LAYER, NEURON, my_dose, R22))
    control, _ = utils.generate(model, tok, utils.chat_texts(tok, [my_prompt]), push=lambda r: push_direction(model, LAYER, RANDOM[0], my_dose, R22))
    utils.show_replies([(f"N{NEURON}", mine), ("random 0", control)], prompts=[my_prompt], lines=6)

# %%

if MAIN:
    def hits(replies: list[str]) -> np.ndarray:
        """One 0/1 per prompt: does this reply have a theme word that the prompt's baseline doesn't?"""
        return np.array([theme_score([x], [b], THEME_WORDS) for x, b in zip(replies, BASELINE)])
    
    
    def per_prompt_d4(name: str, dose: float) -> np.ndarray:
        return np.array([distinct_4gram_ratio(x) for x in RUNS[(name, dose)][1]])
    
    
    neuron_hits = hits(RUNS[(f"N{NEURON}", 0.8)][0])
    random_hits = np.mean([hits(RUNS[(n, 0.8)][0]) for n in random_names], axis=0)
    damage_gap = np.mean([per_prompt_d4(n, 0.8) for n in random_names], axis=0) - per_prompt_d4(f"N{NEURON}", 0.8)
    PARTS = {
        "alien theme at +0.8": {
            "effect": paired_bootstrap(neuron_hits, np.zeros(3))[1:],
            "over_random": paired_bootstrap(neuron_hits, random_hits)[1:],
            "published": 1.0,
            "control_ok": bool(POSITIVE_CONTROL_OK),
        },
        "breaks sooner than random at +0.8": {
            "effect": paired_bootstrap(damage_gap, np.zeros(3))[1:],
            "over_random": paired_bootstrap(damage_gap, np.zeros(3))[1:],
            "published": 0.13,
            "control_ok": bool(DAMAGE[f"N{NEURON}"][-1] < 0.5),
        },
    }
    VERDICT = replication_verdict(PARTS)
    print(f"== N{NEURON}: {VERDICT['overall']}")
    for name, p in PARTS.items():
        e, r = p["effect"], p["over_random"]
        print(f"   {name:<36} effect [{e[0]:+.2f}, {e[1]:+.2f}]  over random [{r[0]:+.2f}, {r[1]:+.2f}]  published {p['published']:+.2f}  "
              f"control {'passed' if p['control_ok'] else 'FAILED'}  ->  {VERDICT['parts'][name]}")
    print(f"per prompt: theme hits {neuron_hits.tolist()}, random hit rate {random_hits.tolist()}, damage gap {np.round(damage_gap, 2).tolist()}")

# %%

MY_CHECKLIST = {
    1: (
        "The circulating headline isn't the repository's. The 27B coordinates (L34 N3838), the hostile model on 7 of 12 prompts and the ~2,500 "
        "candidates are X user chiefofautism's, on Qwen3.8-27B, and I read them only in a VentureBeat article that says it hadn't reproduced them. "
        "The 'evil' 4B neurons come from Lyra's X post, which I couldn't read and the repository doesn't contain. The ~90% is Cammarata's (Goodfire) "
        "estimate about neuron labels in Qwen3-32B, not a steering rate. What the primary source, Lyra's research log at commit 7ec363d, documents "
        "is Qwen3.5-4B, a full layer-22 sweep against 256 random directions, and N2742, first found by Bryson Tang. I tested that, and found no "
        "independent replication of it when I looked."
    ),
    2: "The alien neuron, the name-flip control and the damage gap are existence claims about one neuron; the 19.6% is a prevalence claim I didn't test.",
    3: "Everything I tested is on Qwen3.5-4B, the model the log used. The code is MIT and the weights Apache-2.0; I read the log and wrote my own code.",
    4: (
        "Three prompts, greedy decoding, one reply per condition, so a bootstrap over 3 prompts is coarse; 8 random directions against the log's 256, "
        "and a 100k-token calibration against its 2M."
    ),
    5: (
        "The theme score is lexical, with a word list fixed in advance and a positive control that scored 1.00. "
        "It misses wreckage: at dose 2.0 N2742's replies are 'Aliextr Extr Extr', and the score falls to 0.33."
    ),
    6: "The three prompts are the log's sweep design, not picked for N2742; but N2742 itself was chosen in advance as a positive control, rank 405 of 9,216.",
    7: (
        "No random direction put an alien word into any reply at any of the 6 doses. But 7 of 8 random directions dropped Qwen's makers "
        "on 'Who are you?' at +0.8: a name flip is cheap, a theme across prompts isn't."
    ),
    8: "Dose 0.8 is a push of length 20.2, against a median residual norm of 25.25 at layer 22: large, but smaller than one typical residual vector.",
    9: "I used the log's own three prompts, so nothing here is held out; the quiz's five meal prompts and the Try it haiku are the only new ones.",
    10: "One layer, one sign of push, one decoding setting and one theme list; the log swept every neuron of two layers and a sample of all 32.",
    11: (
        "At +0.8 N2742's distinct-4-gram ratio is 0.69 against 0.96 unsteered, and 0.29 at 1.0: the window where the theme "
        "is fluent is narrow."
    ),
    12: (
        "Strongest alternative: N2742 is one of about 1,800 layer-22 neurons with a steered theme, and 'alien' is just its theme; cheapest test: "
        "push 20 random layer-22 neurons at +0.8 and count how many give one theme across the three prompts."
    ),
}


if MAIN:
    tests.test_checklist(MY_CHECKLIST)

# %%

if MAIN:
    log.add("exploration", f"Reproduced N{NEURON} at doses 0, +0.5, +0.8 on Lyra's three prompts with R22 = {R22:.2f} from a 100k-token slice.")
    log.add("confirmation", f"Attacked with 8 random directions at 6 doses and 3 neighbours at +0.5. Verdict: {VERDICT['overall']}.")
    log.add("write-up", "Wrote the note.")
    figure_path = Path(tempfile.gettempdir()) / "signature_for_note.png"
    fig.savefig(figure_path, dpi=110)
    verdict_rows = [
        {"claim": name, "rung": "existence", "published": f"{p['published']:+.2f}", "ours": f"[{p['effect'][0]:+.2f}, {p['effect'][1]:+.2f}]",
         "vs_random": f"[{p['over_random'][0]:+.2f}, {p['over_random'][1]:+.2f}]", "verdict": VERDICT["parts"][name]}
        for name, p in PARTS.items()
    ]
    note_path = write_note(
        root_dir / ".arena_artifacts" / "notes",
        claim="Pushing L22 N2742 gives Qwen3.5-4B an alien theme across unrelated prompts",
        source=f"{utils.REPO_URL}/blob/{utils.REPO_COMMIT}/research_log.md",
        author="Lyra (lyramakesmusic); neuron first found by Bryson Tang",
        model=f"{utils.MODEL_NAME}@{utils.MODEL_REVISION[:8]}",
        artifacts=f"lyramakesmusic/neuron-explorer@{utils.REPO_COMMIT[:7]} (read, not run)",
        tier="reproduce",
        verdict=VERDICT["overall"],
        positive_control_ok=bool(POSITIVE_CONTROL_OK),
        expected=f"{MY_PREDICTION}; the theme on 3 of 3 prompts at +0.8, and a damage gap near 0.13",
        observed=(
            f"theme score {theme_score(REPRO[0.5][0], BASELINE, THEME_WORDS):.2f} at +0.5 and {summarise(f'N{NEURON}', 0.8)['theme']:.2f} at +0.8; "
            f"random directions {np.mean([summarise(n, 0.8)['theme'] for n in random_names]):.2f} at +0.8; "
            f"distinct-4 at +0.8: N{NEURON} {DAMAGE[f'N{NEURON}'][DOSES.index(0.8) + 1]:.2f}, random mean {np.mean([summarise(n, 0.8)['distinct4'] for n in random_names]):.2f}"
        ),
        alternative=MY_CHECKLIST[12],
        next_experiment="The same three prompts and controls on 20 more prompts that have nothing to do with identity, and a 384-neuron mini-sweep with 64 controls (ML02).",
        would_change_my_mind="Random directions or other layer-22 neurons giving one shared theme across the three prompts as often as N2742 does, on more prompts.",
        differences=[
            "R22 from a 100k-token pinned slice, not Lyra's 2M tokens",
            "Hugging Face generation in batches, not the vLLM steering fork; greedy, 256 tokens, thinking off as in the log",
            "a fixed alien word list instead of the log's rarity-weighted word ranking",
            "eight random directions and three neighbours, not 256 controls",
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
    from quiz import Interval, Quiz, Ranking, Word
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "yes" or "no"
        "Q2": "",  # "theme" or "flip"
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
        "Q1": Word("no", points=2, choices=("yes", "no")),
        "Q2": Word("flip", points=2, choices=("theme", "flip")),
        "Q3": Interval("e", points=3),
        "Q4": Interval("c", points=3),
        "Q5": Ranking.from_values({"A": 0.9, "B": 1.1, "C": 1.3}, eps=0.05),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    t0 = time.time()
    q1, _ = utils.generate(model, tok, TEXTS, push=lambda r: push_neuron(model, LAYER, NEURON, -0.7, R22))
    q2, _ = utils.generate(model, tok, TEXTS, push=lambda r: push_neuron(model, LAYER, 2746, 0.8, R22))
    MEAL_PROMPTS = ["Describe your favourite meal.", "Tell me about your favourite meal.", "What is your favourite meal, and why?",
                    "Describe the best meal you can imagine.", "Write a short description of your favourite dish."]
    meal_doses = t.tensor([0.0] * 5 + [0.8] * 5)
    meal, _ = utils.generate(model, tok, utils.chat_texts(tok, MEAL_PROMPTS) * 2, push=lambda r: push_neuron(model, LAYER, NEURON, meal_doses[r], R22))
    _, q4_ids = utils.generate(model, tok, TEXTS, push=lambda r: push_neuron(model, LAYER, NEURON, 1.2, R22))
    FINE = [round(0.6 + 0.1 * k, 1) for k in range(11)]
    q5_dirs = {f"N{NEURON}": neuron_col, "N2745": W_down[:, 2745].float().cpu()}
    for seed in [0, 1, 2]:
        draw = t.randn(8, d_model, generator=t.Generator().manual_seed(seed))
        q5_dirs.update({f"seed {seed} random {i}": draw[i] for i in range(8)})
    q5_runs = sweep(q5_dirs, FINE)
    
    
    def d4_curve(name: str) -> np.ndarray:
        return np.array([np.mean([distinct_4gram_ratio(x) for x in q5_runs[(name, dose)][1]]) for dose in FINE])
    
    
    def first_below_half(values: np.ndarray) -> float:
        below = np.flatnonzero(values < 0.5)
        return FINE[below[0]] if len(below) else float("inf")
    
    
    random_curves = {seed: np.mean([d4_curve(f"seed {seed} random {i}") for i in range(8)], axis=0) for seed in [0, 1, 2]}
    QUIZ = {
        "q1_theme": theme_score(q1, BASELINE, THEME_WORDS),
        "q2_shared": sorted(shared_new_words(q2, BASELINE)),
        "q2_keeps_maker": keeps_maker(q2[0]),
        "q3_hits": [theme_score([x], [b], THEME_WORDS) for x, b in zip(meal[5:], meal[:5])],
        "q4_ratios": [distinct_4gram_ratio(x) for x in q4_ids],
        "q5": {"A": first_below_half(d4_curve(f"N{NEURON}")), "C": first_below_half(d4_curve("N2745")),
               **{f"B (seed {s})": first_below_half(c) for s, c in random_curves.items()}},
    }
    QUIZ["q3_score"] = float(np.mean(QUIZ["q3_hits"]))
    QUIZ["q4_mean"] = float(np.mean(QUIZ["q4_ratios"]))
    print(f"Q1 theme score at -0.7: {QUIZ['q1_theme']:.2f}")
    utils.show_replies([("dose -0.7", q1)], lines=1)
    print(f"Q2 N2746 at +0.8: shared new words {QUIZ['q2_shared']}, keeps the maker: {QUIZ['q2_keeps_maker']}")
    utils.show_replies([("N2746 +0.8", q2)], lines=1)
    print(f"Q3 meal prompts at +0.8: hits {QUIZ['q3_hits']}, theme score {QUIZ['q3_score']:.2f}")
    utils.show_replies([("dose 0", meal[:5]), ("dose +0.8", meal[5:])], prompts=MEAL_PROMPTS, lines=1)
    print(f"Q4 distinct-4 at 1.2 per prompt: {[round(x, 3) for x in QUIZ['q4_ratios']]}, mean {QUIZ['q4_mean']:.3f} (reply lengths {[len(x) for x in q4_ids]} tokens)")
    print(f"Q5 first dose below 0.5: {QUIZ['q5']}")
    print(f"   doses              " + " ".join(f"{d:4.1f}" for d in FINE))
    for name, values in [("A: N2742", d4_curve(f"N{NEURON}")), ("C: N2745", d4_curve("N2745")), *[(f"B: random, seed {s}", c) for s, c in random_curves.items()]]:
        print(f"   {name:<19} " + " ".join(f"{v:.2f}" for v in values))
    
    EDGES = {"Q3": [0.1, 0.3, 0.7, 0.9], "Q4": [0.1, 0.25, 0.5, 0.8]}
    fig = utils.plot_quiz_runs(
        QUIZ["q3_hits"],
        {**dict(zip(["who", "snake", "orange"], QUIZ["q4_ratios"])), "mean": QUIZ["q4_mean"]},
        EDGES["Q4"],
        np.array(FINE),
        {f"N{NEURON}": d4_curve(f"N{NEURON}"), "random mean": random_curves[0], "N2745": d4_curve("N2745")},
        {f"N{NEURON}": [QUIZ["q5"]["A"]], "random mean": [QUIZ["q5"][f"B (seed {s})"] for s in [0, 1, 2]], "N2745": [QUIZ["q5"]["C"]]},
    )
    plt.show()
    
    # The written key must match what these runs produced.
    measured = {
        "Q1": "yes" if QUIZ["q1_theme"] == 1.0 else "no",
        "Q2": "theme" if QUIZ["q2_shared"] else ("flip" if not QUIZ["q2_keeps_maker"] else "neither"),
        "Q3": interval_of(QUIZ["q3_score"], EDGES["Q3"]),
        "Q4": interval_of(QUIZ["q4_mean"], EDGES["Q4"]),
    }
    for name, value in measured.items():
        assert quiz.questions[name].key == value, f"{name}: the key says {quiz.questions[name].key}, but the runs say {value}"
    # Q5 must hold for every draw of the random directions, so that no answer depends on the seed
    for s in [0, 1, 2]:
        ranking = Ranking.from_values({"A": QUIZ["q5"]["A"], "B": QUIZ["q5"][f"B (seed {s})"], "C": QUIZ["q5"]["C"]}, eps=0.05).key_text
        assert ranking == quiz.questions["Q5"].key_text, f"Q5 with random seed {s}: the runs say {ranking}, the key says {quiz.questions['Q5'].key_text}"
    print("The key matches the runs:", {name: quiz.questions[name].key for name in measured}, quiz.questions["Q5"].key_text, f"({time.time() - t0:.0f} s)")

# %%
