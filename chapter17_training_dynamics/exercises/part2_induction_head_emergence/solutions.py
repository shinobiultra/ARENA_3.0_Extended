# %%


import copy
import sys
from functools import partial
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch as t
chapter = "chapter17_training_dynamics"
section = "part2_induction_head_emergence"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part2_induction_head_emergence.tests as tests
import part2_induction_head_emergence.utils as utils
MAIN = __name__ == "__main__"
np.set_printoptions(precision=4, suppress=True)

# %%

def repeat_tokens(period, repeats=3):
    """The tokens 0, ..., period-1, written `repeats` times in a row."""
    return np.tile(np.arange(period), repeats)


def previous_attention(length):
    """Attention pattern of the previous-token head: row i looks at position i-1. Row 0 has nothing to look at."""
    return np.eye(length, k=-1)


def causal_softmax(scores):
    """Softmax over the source positions (last axis), with every later position masked out."""
    mask = np.tril(np.ones_like(scores, dtype=bool))
    masked = np.where(mask, scores, -np.inf)
    exp = np.exp(masked - masked.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)

# %%

def prefix_keys(tokens, vocab, strength=1.0):
    one_hot = np.eye(vocab)[tokens]
    return strength * previous_attention(len(tokens)) @ one_hot


if MAIN:
    tests.test_prefix_keys(prefix_keys)

# %%

def induction_pattern(tokens, vocab, strength=1.0, beta=12.0):
    queries = np.eye(vocab)[tokens]
    return causal_softmax(beta * queries @ prefix_keys(tokens, vocab, strength).T)


def copy_logits(attention, tokens, vocab, scale=8.0):
    return scale * attention @ np.eye(vocab)[tokens]


if MAIN:
    tests.test_induction_pattern(induction_pattern)
    tests.test_copy_logits(copy_logits)

# %%

if MAIN:
    letters = "ABCD"
    sentence = np.array([0, 1, 2, 3, 0, 1, 2])
    pattern = induction_pattern(sentence, 4)
    predictions = copy_logits(pattern, sentence, 4).argmax(-1)
    print("position  reads  looks most at     predicts next")
    for i in range(3, 7):
        best = int(pattern[i].argmax())
        print(f"{i:>8}  {letters[sentence[i]]:>5}  position {best} ({letters[sentence[best]]}) {pattern[i, best]:.2f}  {letters[predictions[i]]:>8}")

# %%

def next_token_loss(logits, tokens):
    """Cross-entropy in nats for predicting token i+1 from the logits at position i. Shape (length - 1,)."""
    x = logits[:-1]
    top = x.max(-1, keepdims=True)
    log_probs = x - top - np.log(np.exp(x - top).sum(-1, keepdims=True))
    return -log_probs[np.arange(len(x)), tokens[1:]]

# %%

def prefix_score(attention, period):
    rows = np.arange(period, 2 * period - 1)
    return float(attention[rows, rows - period + 1].mean())


def icl_gain(losses, period):
    return float(losses[: period - 1].mean() - losses[period : 2 * period - 1].mean())


if MAIN:
    tests.test_prefix_score(prefix_score)
    tests.test_icl_gain(icl_gain)

# %%

if MAIN:
    tokens = repeat_tokens(4)
    pattern = induction_pattern(tokens, 4)
    right = copy_logits(pattern, tokens, 4)
    wrong = copy_logits(pattern, (tokens + 1) % 4, 4)
    print("position  reads  comes next  right values say  wrong values say")
    for i in range(4, 7):
        print(f"{i:>8}  {tokens[i]:>5}  {tokens[i + 1]:>10}  {right[i].argmax():>16}  {wrong[i].argmax():>16}")
    flat = induction_pattern(tokens, 4, strength=0)
    no_notes = copy_logits(flat, tokens, 4)
    print("\n              prefix score   loss in block 1   loss in block 2   in-context gain")
    for name, attention, logits in (("the circuit", pattern, right), ("wrong values", pattern, wrong), ("no notes", flat, no_notes)):
        losses = next_token_loss(logits, tokens)
        print(
            f"{name:<12}  {prefix_score(attention, 4):>12.2f}   {losses[:3].mean():>15.2f}"
            f"   {losses[4:7].mean():>15.2f}   {icl_gain(losses, 4):>15.2f}"
        )
    print(f"Loss of a pure guess: {np.log(4):.2f}")

# %%

def sweep(strengths, period=4):
    tokens = repeat_tokens(period)

    def block_loss(pattern, values):
        losses = next_token_loss(copy_logits(pattern, values, period), tokens)
        return losses[period : 2 * period - 1].mean()

    result = {"prefix": [], "right": [], "wrong": [], "no notes": []}
    for strength in strengths:
        pattern = induction_pattern(tokens, period, strength)
        result["prefix"].append(prefix_score(pattern, period))
        result["right"].append(block_loss(pattern, tokens))
        result["wrong"].append(block_loss(pattern, (tokens + 1) % period))
        result["no notes"].append(block_loss(induction_pattern(tokens, period, strength=0), tokens))
    return {name: np.array(values) for name, values in result.items()}


if MAIN:
    tests.test_sweep(sweep)

# %%

if MAIN:
    strengths = np.array([0., .05, .1, .2, .4, .7, 1.])
    result = sweep(strengths)
    print("strength  prefix score  right values  wrong values  no notes")
    for i, strength in enumerate(strengths):
        print(f"{strength:>8.2f}  {result['prefix'][i]:>12.2f}  {result['right'][i]:>12.2f}  {result['wrong'][i]:>12.2f}  {result['no notes'][i]:>8.2f}")
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    image = axes[0].imshow(induction_pattern(repeat_tokens(4), 4), vmin=0, vmax=1, cmap="magma")
    axes[0].set(title="Attention at strength 1", xlabel="Looks at position", ylabel="From position")
    fig.colorbar(image, ax=axes[0], fraction=0.046, label="Attention")
    axes[1].plot(strengths, result["prefix"], "o-", label="With notes")
    axes[1].axhline(result["prefix"][0], ls="--", color="gray", label="No notes")
    axes[1].set(title="Where the head looks", xlabel="Strength of the first head (our choice)", ylabel="Prefix score")
    axes[1].legend()
    for name, style in (("right", "o-"), ("wrong", "s-"), ("no notes", "--")):
        label = name if name == "no notes" else f"{name} values"
        axes[2].plot(strengths, result[name], style, label=label, color="gray" if name == "no notes" else None)
    axes[2].set(title="What it's worth", xlabel="Strength of the first head (our choice)", ylabel="Loss in block 2 (nats)")
    axes[2].legend()
    utils.finish_figure(fig)

# %%

def last_logits(model, tokens, hooks=()):
    """Logits at the last position only, which is where we read the answer. Shape (batch, vocab)."""
    with t.inference_mode(), model.hooks(fwd_hooks=list(hooks)):
        resid = model(tokens, stop_at_layer=model.cfg.n_layers)
        return model.unembed(model.ln_final(resid[:, -1:]))[:, -1]


def is_correct(model, tokens, answers, hooks=()):
    """For each prompt: does the model name the right word?"""
    return last_logits(model, tokens, hooks).argmax(-1) == answers


def count_correct(model, tokens, answers, hooks=()):
    return int(is_correct(model, tokens, answers, hooks).sum())

# %%

if MAIN:
    tokenizer = utils.load_tokenizer()
    prompt_ids, answer_position = utils.word_prompts(tokenizer)
    prompts = t.tensor(prompt_ids)
    answers = prompts[:, answer_position]
    pythia = {step: utils.load_pythia(seed=1, step=step) for step in (64_000, 143_000)}
    
    print("Prompt:", tokenizer.decode(prompts[0, 1:].tolist()))
    print("Right answer:", tokenizer.decode([int(answers[0])]))
    hits = {step: is_correct(model, prompts, answers) for step, model in pythia.items()}
    for step, hit in hits.items():
        print(f"step {step:>7,}: {int(hit.sum())} of {len(prompts)} right")
    print("right at both steps:", int((hits[64_000] & hits[143_000]).sum()))

# %%

def remove_head(z, hook, head):
    z = z.clone()
    z[:, -1, head] = z[:, -1, head].mean(0)
    return z


if MAIN:
    tests.test_remove_head(remove_head)

# %%

def correct_without_each_head(model, tokens, answers, remove=remove_head):
    counts = np.zeros((model.cfg.n_layers, model.cfg.n_heads), dtype=int)
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            hook = (f"blocks.{layer}.attn.hook_z", partial(remove, head=head))
            counts[layer, head] = count_correct(model, tokens, answers, [hook])
    return counts


if MAIN:
    tests.test_correct_without_each_head(correct_without_each_head)

# %%

if MAIN:
    def print_counts(step, counts):
        print(f"Right answers at step {step:,} without each head")
        print("         " + "".join(f"  H{head} " for head in range(4)))
        for layer, row in enumerate(counts):
            print(f"layer {layer}  " + "".join(f"{count:>4} " for count in row))
    
    
    without = {64_000: correct_without_each_head(pythia[64_000], prompts, answers)}
    print_counts(64_000, without[64_000])

# %%

if MAIN:
    without[143_000] = correct_without_each_head(pythia[143_000], prompts, answers)
    print_counts(143_000, without[143_000])

# %%

if MAIN:
    def without_heads(heads, remove=remove_head):
        """Hooks that remove several heads at once. heads is a list of (layer, head)."""
        return [(f"blocks.{layer}.attn.hook_z", partial(remove, head=head)) for layer, head in heads]
    
    
    print("Right answers without L2H0 and L3H2 together")
    for step, model in pythia.items():
        print(f"step {step:>7,}: {count_correct(model, prompts, answers, without_heads([(2, 0), (3, 2)]))}")

# %%

if MAIN:
    saved = utils.load_head_costs()
    utils.plot_heads_at_work({step: int(hit.sum()) for step, hit in hits.items()}, without, saved)

# %%

def remove_head_everywhere(z, hook, head):
    z = z.clone()
    z[:, :, head] = z[:, :, head].mean(0)
    return z


if MAIN:
    tests.test_remove_head_everywhere(remove_head_everywhere)

# %%

if MAIN:
    def looks_back(model, tokens):
        """For each head: its mean attention to the previous token. Shape (n_layers, n_heads)."""
        with t.inference_mode():
            _, cache = model.run_with_cache(tokens, names_filter=lambda name: name.endswith("hook_pattern"))
        # The pattern has shape (batch, head, from, to), so "one step back" is the diagonal below the main one.
        return np.array([cache["pattern", i].diagonal(-1, 2, 3).mean((0, 2)).tolist() for i in range(model.cfg.n_layers)])
    
    
    for step, model in pythia.items():
        print_counts(step, correct_without_each_head(model, prompts, answers, remove_head_everywhere))
        back = looks_back(model, prompts)
        top = np.argsort(-back.flatten())[:3]
        print("looks most at the previous token:", ", ".join(f"L{i // 4}H{i % 4} {back.flatten()[i]:.2f}" for i in top), "\n")

# %%

def change_last_word(prompts, places):
    rows = t.arange(len(prompts))
    changed = prompts.clone()
    changed[:, -1] = prompts[rows, places]
    return changed, prompts[rows, places + 1]


def looks_at(model, prompts, places):
    with t.inference_mode():
        _, cache = model.run_with_cache(prompts, names_filter=lambda name: name.endswith("hook_pattern"))
    rows = t.arange(len(prompts))
    per_layer = [cache["pattern", layer][rows, :, -1, places].mean(0) for layer in range(model.cfg.n_layers)]
    return t.stack(per_layer).numpy()


if MAIN:
    tests.test_change_last_word(change_last_word)
    tests.test_looks_at(looks_at)

# %%

if MAIN:
    places = t.randint(14, 24, (len(prompts),), generator=t.Generator().manual_seed(0))
    changed, new_answers = change_last_word(prompts, places)
    position_13 = t.full_like(places, answer_position)
    rows = {}
    for head in (1, 2):
        rows |= {f"L4H{head} looks at position 13, before": []}
        rows |= {f"L4H{head} looks at position 13, now": [], f"L4H{head} looks at the word after it": []}
    rows |= {"names the word at position 13": [], "names the word after it": []}
    rows |= {"  the same without L4H1": [], "  the same without L4H2": []}
    for model in pythia.values():
        before = looks_at(model, prompts, position_13)
        rows["names the word after it"].append(count_correct(model, changed, new_answers))
        rows["names the word at position 13"].append(count_correct(model, changed, answers))
        after, at_13 = looks_at(model, changed, places + 1), looks_at(model, changed, position_13)
        for head in (1, 2):
            rows[f"L4H{head} looks at the word after it"].append(f"{after[4, head]:.2f}")
            rows[f"L4H{head} looks at position 13, before"].append(f"{before[4, head]:.2f}")
            rows[f"L4H{head} looks at position 13, now"].append(f"{at_13[4, head]:.2f}")
            rows[f"  the same without L4H{head}"].append(count_correct(model, changed, new_answers, without_heads([(4, head)])))
    print("Another last word, positions unchanged   step 64,000   step 143,000")
    for name, (early, late) in rows.items():
        print(f"{name:<38}   {early:>11}   {late:>12}")
    
    varied_ids, varied_positions = utils.varied_prompts(tokenizer)
    varied = t.tensor(varied_ids)
    varied_answers = varied[t.arange(len(varied)), t.tensor(varied_positions)]
    print("\nBlocks of 20 to 30 words                 step 64,000   step 143,000")
    for name, heads in (("right", []), ("right without L4H1", [(4, 1)]), ("right without L4H2", [(4, 2)])):
        early, late = (count_correct(model, varied, varied_answers, without_heads(heads)) for model in pythia.values())
        print(f"{name:<38}   {early:>11}   {late:>12}")

# %%

def leader_change(early_a, late_a, early_b, late_b, lead=0.1):
    first, last = int(np.argmax(early_a)), int(np.argmax(late_a))
    if first == last:
        return "same", first, last
    confirmed = early_b[first] - early_b[last] >= lead and late_b[last] - late_b[first] >= lead
    return ("changed" if confirmed else "unclear"), first, last


if MAIN:
    tests.test_leader_change(leader_change)

# %%

if MAIN:
    def head_name(i):
        return f"L{i // 4}H{i % 4}"
    
    
    def judge(run, start):
        """Your rule for one run, from checkpoint number `start` to the last one."""
        early, late = cost[run, start], cost[run, -1]
        return leader_change(early[0], late[0], early[1], late[1])
    
    
    run_steps = list(saved["steps"])
    run_names = ["original"] + [f"seed {run}" for run in range(1, 10)]
    cost = saved["cost"] / saved["margin"][..., None]  # run, checkpoint, prompt set, head
    past_the_bar = saved["pairs_right"][..., 1] >= 0.75  # run, checkpoint
    print("run        start   right there   first   last   verdict")
    for run in range(10):
        start = int(np.argmax(past_the_bar[run]))  # the first True
        verdict, first, last = judge(run, start)
        right = f"{saved['correct'][run, start, 1]} of 256"
        print(f"{run_names[run]:<8}  {run_steps[start]:>6,}   {right:>11}   {head_name(first)}    {head_name(last)}   {verdict}")
    
    print("\nThe same rule with another start for all runs")
    print(" start   changed   same   unclear   changed in seed (0: original)")
    for start in range(1, 8):
        verdicts = [judge(run, start)[0] for run in range(10)]
        row = "".join(f"{verdicts.count(v):>{w}}" for v, w in (("changed", 10), ("same", 7), ("unclear", 10)))
        print(f"{run_steps[start]:>6,}{row}   {', '.join(str(run) for run in range(10) if verdicts[run] == 'changed')}")
    utils.plot_leaders(cost[:, 1:, 1], run_steps[1:], run_names)

# %%

if MAIN:
    print("Lost when a head is removed, in logits")
    print("step                  " + "".join(f"{step:>9,}" for step in run_steps[1:]))
    for run, heads in ((0, (15, 13)), (1, (17, 18))):
        for head in heads:
            print(f"{run_names[run]:<8}  {head_name(head):<10}  " + "".join(f"{value:>9.2f}" for value in saved["cost"][run, 1:, 1, head]))
        print(f"{run_names[run]:<8}  whole lead  " + "".join(f"{value:>9.2f}" for value in saved["margin"][run, 1:, 1]))

# %%

if MAIN:
    def transplant(new_model, old_model, heads):
        """A copy of new_model in which these heads, given as (layer, head), read and write content with old weights."""
        patched = copy.deepcopy(new_model)
        for layer, head in heads:
            new, old = patched.blocks[layer].attn, old_model.blocks[layer].attn
            for name in ("W_V", "b_V", "W_O"):
                getattr(new, name).data[head] = getattr(old, name).data[head]
        return patched
    
    
    def show(name, model):
        row = [count_correct(model, prompts, answers, without_heads(heads)) for heads in ([], [(4, 1)], [(4, 2)])]
        print(f"{name:<28}   {row[0]:>9}   {row[1]:>12}   {row[2]:>12}")
    
    
    old, new = (utils.load_pythia(seed=1, step=step) for step in (96_000, 128_000))
    print("right answers                  all heads   without L4H1   without L4H2")
    show("step 96,000", old)
    show("step 128,000", new)
    show("128,000 with old L4H1, L4H2", transplant(new, old, [(4, 1), (4, 2)]))

# %%

if MAIN:
    print("right answers                  all heads   without L4H1   without L4H2")
    show("128,000 with old L4H0, L4H3", transplant(new, old, [(4, 0), (4, 3)]))
    show("128,000 with old L2H0, L3H2", transplant(new, old, [(2, 0), (3, 2)]))
    show("128,000 with late L4H1, L4H2", transplant(new, pythia[143_000], [(4, 1), (4, 2)]))

# %%

if MAIN:
    my_words = "river music teacher window paper garden winter silver market bridge summer kitchen"
    my_text = f" {my_words} " + " ".join(my_words.split()[:5])  # the list, then its first five words again
    my_tokens = t.tensor([[0] + tokenizer.encode(my_text)])
    print("..." + my_text[-45:])
    # With a single prompt there is no mean to put in, so we take it from the 256 prompts above.
    for step, model in pythia.items():
        _, cache = model.run_with_cache(prompts, names_filter="blocks.4.attn.hook_z")
        mean_z = cache["blocks.4.attn.hook_z"][:, -1].mean(0)
        for label, head in (("all heads", None), ("without L4H1", 1), ("without L4H2", 2)):
    
            def use_mean(z, hook, head=head):
                z[:, -1, head] = mean_z[head]
                return z
    
            hooks = [] if head is None else [("blocks.4.attn.hook_z", use_mean)]
            best = last_logits(model, my_tokens, hooks)[0].softmax(-1).topk(3)
            guesses = ", ".join(f"{tokenizer.decode([int(i)])!r} {float(p):.2f}" for p, i in zip(best.values, best.indices))
            print(f"step {step:>7,}  {label:<12}  {guesses}")

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # a to e
        "Q2": "",  # a to e
        "Q3": "",  # a to e
        "Q4": "",  # ranking from low to high
        "Q5": "",  # a to e
        "Q6": "",  # a to e
    }
    my_reasons = {
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
        "Q6": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    quiz = Quiz({
        "Q1": Interval("b", points=3),
        "Q2": Interval("a", points=3),
        "Q3": Interval("d", points=3),
        "Q4": Ranking("R < P < S < Q"),
        "Q5": Interval("c", points=3),
        "Q6": Interval("e", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    # Optional check for Q1. The scored rows are 9 to 16, and row i sees i + 1 sources.
    rows = np.arange(9, 17)
    print("Mean attention on the designated cell", round((1 / (rows + 1)).mean(), 6))

# %%

if MAIN:
    long_tokens = repeat_tokens(9, 3)
    chance = prefix_score(induction_pattern(long_tokens, 9, strength=0), 9)
    standard = repeat_tokens(4, 3)
    late_model = pythia[143_000]
    heads_out = {"none": [], "L4H1": [1], "L4H2": [2], "both": [1, 2]}
    left = {
        name: count_correct(late_model, prompts, answers, without_heads([(4, head) for head in heads]))
        for name, heads in heads_out.items()
    }
    one_old = {
        name: [count_correct(transplant(new, old, [(4, head)]), prompts, answers, without_heads([(4, out)])) for out in (1, 2)]
        for name, head in (("old L4H1", 1), ("old L4H2", 2))
    }
    
    
    def quiz_losses(sequence, strength=1.0, rotation=0, scale=8.0):
        pattern = induction_pattern(sequence, 4, strength)
        logits = copy_logits(pattern, (sequence + rotation) % 4, 4, scale)
        return next_token_loss(logits, sequence)
    ranking_runs = {
        "P": quiz_losses(standard, strength=0, rotation=1)[8],
        "Q": quiz_losses(standard, rotation=1, scale=2)[8],
        "R": quiz_losses(standard, scale=2)[8],
        "S": quiz_losses(standard, scale=0)[8],
    }
    conflict = standard.copy()
    conflict[5:7] = [2, 1]
    disagreement = quiz_losses(conflict)[8]
    ablated = [quiz_losses(standard, strength=0, scale=k) for k in (8, 16)]
    interval_runs = {
        "Q1": (chance, [0.04, 0.09, 0.13, 0.18]),
        "Q2": (left["both"], [35, 70, 105, 160]),
        "Q5": (disagreement, [0.1, 0.5, 0.9, 1.6]),
        "Q6": (icl_gain(ablated[1], 4), [0, 0.5, 2, 5]),
    }
    for name, (value, _) in interval_runs.items():
        print(f"{name}  {value:.6f}")
    print("Q4", {name: round(float(value), 6) for name, value in ranking_runs.items()})
    for k, nll in zip((8, 16), ablated, strict=True):
        print(f"Scale {k}  first {nll[:3].mean():.6f}  repeated {nll[4:7].mean():.6f}")
    print("Q2", left)
    print("Q3 right without L4H1, without L4H2:", one_old)
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].bar(range(9, 17), 1 / np.arange(10, 18), color="0.6")
    axes[0].axhline(chance, color="C0", label="Q1 score")
    axes[0].set(title="Q1 · A stripe by chance", xlabel="Scored row", ylabel="Attention on the designated cell")
    axes[0].legend()
    axes[1].bar(list(left), list(left.values()), color=["0.6", "C0", "C1", "C3"])
    axes[1].axhline(left["L4H1"] + left["L4H2"] - left["none"], color="black", ls="--", label="if the losses added up")
    axes[1].set(title="Q2 · Two heads fewer", xlabel="Heads removed", ylabel="Right (of 256)")
    axes[1].legend()
    for i, (name, bars) in enumerate(one_old.items()):
        axes[2].bar([3 * i, 3 * i + 1], bars, color=["C0", "C1"], label=["without L4H1", "without L4H2"] if i == 0 else None)
    axes[2].set_xticks([0.5, 3.5], list(one_old))
    axes[2].set(title="Q3 · One old head", ylabel="Right (of 256)")
    axes[2].legend()
    panels = axes[2:]
    row_losses = {**ranking_runs, "Q5": disagreement}
    panels[1].barh(list(row_losses), list(row_losses.values()), color=["C0", "C3", "C2", "0.6", "C1"])
    panels[1].set(title="Q4, Q5 · Which token gets the write?", xlabel="Loss at position 8 (nats)")
    for nll, label in zip(ablated, ("Scale 8", "Scale 16"), strict=True):
        panels[2].plot(["First", "Repeated"], [nll[:3].mean(), nll[4:7].mean()], "o-", label=label)
    panels[2].set(title="Q6 · Turn up the volume", ylabel="Mean loss (nats)")
    panels[2].legend()
    utils.finish_figure(fig)
    for number, (value, edges) in interval_runs.items():
        letter = "abcde"[sum(value >= edge for edge in edges)]
        assert quiz.questions[number].key == letter, (number, value, letter)
    leads_again = [name for name, (without_1, without_2) in one_old.items() if without_2 < without_1]
    assert leads_again == ["old L4H2"] and quiz.questions["Q3"].key == "d", one_old
    fresh_order = Ranking.from_values(ranking_runs, eps=0.01)
    assert quiz.questions["Q4"].grade(fresh_order.key_text)[0] == 6, fresh_order.key_text

# %%
