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
    if period < 2 or repeats < 2:
        raise ValueError("Need a nontrivial repeated block")
    return np.tile(np.arange(period), repeats)


if MAIN:
    tests.test_repeat_tokens(repeat_tokens)

# %%

def previous_attention(length):
    return np.eye(length, k=-1)


if MAIN:
    tests.test_previous_attention(previous_attention)

# %%

def prefix_keys(tokens, vocab, strength=1.0):
    one_hot = np.eye(vocab)[tokens]
    return strength * previous_attention(len(tokens)) @ one_hot


if MAIN:
    tests.test_prefix_keys(prefix_keys)

# %%

def causal_softmax(scores):
    mask = np.tril(np.ones_like(scores, dtype=bool))
    x = np.where(mask, scores, -np.inf)
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


if MAIN:
    tests.test_causal_softmax(causal_softmax)

# %%

if MAIN:
    small_tokens=repeat_tokens(3,2)
    small_keys=prefix_keys(small_tokens,3)
    print("position token previous-key-token ablated-key-norm")
    for i,(token,key) in enumerate(zip(small_tokens,small_keys)):
        previous=int(key.argmax()) if key.sum() else "none"
        print(i,int(token),previous,0.)

# %%

def induction_pattern(tokens, vocab, strength=1.0, beta=12.0):
    q = np.eye(vocab)[tokens]
    k = prefix_keys(tokens, vocab, strength)
    return causal_softmax(beta * q @ k.T)


if MAIN:
    tests.test_induction_pattern(induction_pattern)

# %%

def prefix_score(attention, period):
    dest = np.arange(period, 2*period-1)
    return float(attention[dest, dest-period+1].mean())


if MAIN:
    tests.test_prefix_score(prefix_score)

# %%

def copy_logits(attention, tokens, vocab, scale=8.0):
    return scale * attention @ np.eye(vocab)[tokens]


if MAIN:
    tests.test_copy_logits(copy_logits)

# %%

def next_token_loss(logits, tokens):
    x = logits[:-1]
    m = x.max(axis=-1)
    log_z = m + np.log(np.exp(x-m[:,None]).sum(axis=-1))
    return log_z - x[np.arange(len(tokens)-1), tokens[1:]]


if MAIN:
    tests.test_next_token_loss(next_token_loss)

# %%

def icl_gain(losses, period):
    return float(losses[:period-1].mean() - losses[period:2*period-1].mean())


if MAIN:
    tests.test_icl_gain(icl_gain)

# %%

if MAIN:
    worked_tokens=repeat_tokens(4,3)
    worked_attention=induction_pattern(worked_tokens,4)
    worked_logits=copy_logits(worked_attention,worked_tokens,4)
    wrong_logits=copy_logits(worked_attention,(worked_tokens+1)%4,4)
    print("destination current expected clean-top1 wrong-value-top1")
    for i in range(4,7):
        print(i,int(worked_tokens[i]),int(worked_tokens[i+1]),int(worked_logits[i].argmax()),int(wrong_logits[i].argmax()))

# %%

def ablate_previous(keys):
    return np.zeros_like(keys)


if MAIN:
    tests.test_ablate_previous(ablate_previous)

# %%

if MAIN:
    period = 4
    tokens = repeat_tokens(period, 3)
    strengths = np.array([0., .05, .1, .2, .4, .7, 1.])
    scores, gains, clean_loss, wrong_loss, ablated_loss = [], [], [], [], []
    for strength in strengths:
        attn = induction_pattern(tokens, period, strength)
        loss = next_token_loss(copy_logits(attn, tokens, period), tokens)
        wrong = next_token_loss(copy_logits(attn, (tokens+1)%period, period), tokens)
        keys = ablate_previous(prefix_keys(tokens, period, strength))
        ablated = causal_softmax(12 * np.eye(period)[tokens] @ keys.T)
        abl_loss = next_token_loss(copy_logits(ablated, tokens, period), tokens)
        scores.append(prefix_score(attn, period)); gains.append(icl_gain(loss, period))
        clean_loss.append(loss[period:2*period-1].mean())
        wrong_loss.append(wrong[period:2*period-1].mean())
        ablated_loss.append(abl_loss[period:2*period-1].mean())
    print("strength prefix repeated_loss wrong_value_loss ablated_loss")
    for row in zip(strengths, scores, clean_loss, wrong_loss, ablated_loss):
        print(" ".join(f"{v:.4f}" for v in row))
    fig, axes = plt.subplots(1,3,figsize=(14,4))
    axes[0].imshow(induction_pattern(tokens,period),vmin=0,vmax=1,cmap="magma")
    axes[0].set(title="Clean fixed copying circuit",xlabel="Source position",ylabel="Destination position")
    axes[1].plot(strengths,scores,"o-",label="Prefix match")
    axes[1].axhline(prefix_score(induction_pattern(tokens,period,0),period),ls="--",color="gray",label="Previous-token ablation")
    axes[1].set(title="Mechanism coordinate, not training",xlabel="Chosen previous-token strength",ylabel="Mean stripe attention")
    axes[1].legend()
    for vals,label in [(clean_loss,"Clean"),(wrong_loss,"Wrong values"),(ablated_loss,"Previous-token ablation")]:
        axes[2].plot(strengths,vals,"o-",label=label)
    axes[2].set(title="Same tokens and scoring offsets",xlabel="Chosen previous-token strength",ylabel="Repeated-block NLL (nats/token)")
    axes[2].legend(); utils.finish_figure(fig)

# %%

def last_logits(model, tokens, hooks=()):
    """Logits at the last position only, which is where we read the answer. Shape (batch, vocab)."""
    with t.inference_mode(), model.hooks(fwd_hooks=list(hooks)):
        resid = model(tokens, stop_at_layer=model.cfg.n_layers)
        return model.unembed(model.ln_final(resid[:, -1:]))[:, -1]


def count_correct(model, tokens, answers, hooks=()):
    return int((last_logits(model, tokens, hooks).argmax(-1) == answers).sum())

# %%

if MAIN:
    tokenizer = utils.load_tokenizer()
    prompt_ids, answer_position = utils.word_prompts(tokenizer)
    prompts = t.tensor(prompt_ids)
    answers = prompts[:, answer_position]
    pythia = {step: utils.load_pythia(seed=1, step=step) for step in (64_000, 143_000)}
    
    print("Prompt:", tokenizer.decode(prompts[0, 1:].tolist()))
    print("Right answer:", tokenizer.decode([int(answers[0])]))
    for step, model in pythia.items():
        print(f"step {step:>7,}: {count_correct(model, prompts, answers)} of {len(prompts)} right")

# %%

def remove_head(z, hook, head):
    z = z.clone()
    z[:, -1, head] = z[:, -1, head].mean(0)
    return z


if MAIN:
    tests.test_remove_head(remove_head)

# %%

def correct_without_each_head(model, tokens, answers):
    counts = np.zeros((model.cfg.n_layers, model.cfg.n_heads), dtype=int)
    for layer in range(model.cfg.n_layers):
        for head in range(model.cfg.n_heads):
            hook = (f"blocks.{layer}.attn.hook_z", partial(remove_head, head=head))
            counts[layer, head] = count_correct(model, tokens, answers, [hook])
    return counts


if MAIN:
    tests.test_correct_without_each_head(correct_without_each_head)

# %%

if MAIN:
    without = {64_000: correct_without_each_head(pythia[64_000], prompts, answers)}
    print("Right answers at step 64,000 without each head")
    print("         " + "".join(f"  H{head} " for head in range(4)))
    for layer, row in enumerate(without[64_000]):
        print(f"layer {layer}  " + "".join(f"{count:>4} " for count in row))

# %%

if MAIN:
    without[143_000] = correct_without_each_head(pythia[143_000], prompts, answers)
    print("                 step 64,000   step 143,000")
    print(f"all heads        {count_correct(pythia[64_000], prompts, answers):>11}   {count_correct(pythia[143_000], prompts, answers):>12}")
    for head in (2, 1):
        print(f"without L4H{head}     {without[64_000][4, head]:>11}   {without[143_000][4, head]:>12}")
    rest = [i for i in range(24) if i not in (17, 18)]
    print(f"without another  {np.median(without[64_000].ravel()[rest]):>11.0f}   {np.median(without[143_000].ravel()[rest]):>12.0f}   (median of 22 heads)")

# %%

if MAIN:
    saved = utils.load_head_costs()  # the axis of length 2 holds two prompt sets; yours is the second
    k_steps = saved["seed1_steps"] / 1000
    counts = saved["seed1_correct_without"][:, 1]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, height_ratios=[1, 2])
    top.plot(k_steps, saved["seed1_correct"][:, 1], "o-", color="black", ms=4)
    top.set(title="The score: right answers with all heads", ylabel="Right (of 256)", ylim=(0, 256))
    for head, color in ((1, "C0"), (2, "C1")):
        bottom.plot(k_steps, counts[:, 16 + head], "o-", color=color, ms=4, lw=2.5, label=f"without L4H{head}")
    bottom.plot(k_steps, np.median(counts[:, rest], axis=1), color="0.6", ls="--", label="without another head (median of 22)")
    for step in (64_000, 143_000):
        top.plot(step / 1000, count_correct(pythia[step], prompts, answers), "*", color="black", ms=16)
        for head, color in ((1, "C0"), (2, "C1")):
            bottom.plot(step / 1000, without[step][4, head], "*", color=color, ms=18, mec="black")
    bottom.set(title="The same model with one head removed (stars: your own counts)", xlabel="Training step (thousands)", ylabel="Right (of 256)", ylim=(0, 256))
    bottom.legend(loc="upper left", ncols=3, fontsize=9)
    utils.finish_figure(fig)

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
    
    
    run_steps = list(saved["steps"])
    cost = saved["cost"] / saved["margin"][..., None]  # run, checkpoint, prompt set, head
    verdicts = []
    print("run       first   last   verdict")
    for run in range(10):
        early = run_steps.index(saved["learned"][run])  # the first checkpoint that can do the task
        verdict, first, last = leader_change(cost[run, early, 0], cost[run, -1, 0], cost[run, early, 1], cost[run, -1, 1])
        verdicts.append(verdict)
        print(f"{'original' if run == 0 else f'seed {run}':<8}  {head_name(first)}    {head_name(last)}   {verdict}")
    print({verdict: verdicts.count(verdict) for verdict in ("changed", "same", "unclear")})
    
    fig, ax = plt.subplots(figsize=(10, 4.6))
    colors = ["#9ecae1", "#fdae6b", "#a1d99b", "#d4b9da"]
    for run in range(10):
        order = []
        for column, i in enumerate(range(1, len(run_steps))):
            ranked = np.argsort(-cost[run, i, 1])
            clear = cost[run, i, 1, ranked[0]] - cost[run, i, 1, ranked[1]] >= 0.1
            if ranked[0] not in order:
                order.append(ranked[0])
            ax.barh(run, 1, left=column - 0.5, color=colors[order.index(ranked[0])], alpha=1 if clear else 0.35, edgecolor="white")
            ax.text(column, run, head_name(ranked[0]), ha="center", va="center", fontsize=9, color="black" if clear else "0.45")
    ax.set_xticks(range(len(run_steps) - 1), [f"{step:,}" for step in run_steps[1:]])
    ax.set_yticks(range(10), ["original"] + [f"seed {run}" for run in range(1, 10)])
    ax.invert_yaxis()
    ax.set_xlim(-0.5, len(run_steps) - 1.5)
    ax.set(xlabel="Training step", ylabel="Training run")
    ax.set_title("Which head costs most?\nBlue: the first leader. Orange, green: later ones. Pale: ahead by less than 0.1", fontsize=11)
    utils.finish_figure(fig)

# %%

if MAIN:
    print("Cost of removing a head, in logits")
    print("                  step " + "".join(f"{step:>9,}" for step in run_steps[1:]))
    for run, heads in ((0, (15, 13)), (1, (18, 17))):
        for head in heads:
            row = saved["cost"][run, 1:, 1, head]
            print(f"{'original' if run == 0 else f'seed {run}':<9} {head_name(head)}        " + "".join(f"{value:>9.2f}" for value in row))

# %%

if MAIN:
    def transplant(new_model, old_model, layer, heads):
        """A copy of new_model in which these heads have the value and output weights of old_model."""
        patched = copy.deepcopy(new_model)
        new, old = patched.blocks[layer].attn, old_model.blocks[layer].attn
        for head in heads:
            for name in ("W_V", "b_V", "W_O"):
                getattr(new, name).data[head] = getattr(old, name).data[head]
        return patched
    
    
    old, new = (utils.load_pythia(seed=1, step=step) for step in (96_000, 128_000))
    models = {
        "step 96,000": old,
        "step 128,000": new,
        "128,000 with old L4H1, L4H2": transplant(new, old, 4, [1, 2]),
        "128,000 with old L4H0, L4H3": transplant(new, old, 4, [0, 3]),
    }
    print("right answers                all heads   without L4H1   without L4H2")
    for name, model in models.items():
        row = [count_correct(model, prompts, answers)]
        row += [count_correct(model, prompts, answers, [("blocks.4.attn.hook_z", partial(remove_head, head=head))]) for head in (1, 2)]
        print(f"{name:<28} {row[0]:>9}   {row[1]:>12}   {row[2]:>12}")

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
        "Q3": "",  # ranking from low to high
        "Q4": "",  # a to e
        "Q5": "",  # a to e
    }
    my_reasons = {
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    quiz = Quiz({
        "Q1": Interval("b", points=3),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("CLEAN < OFF < FLAT < ROTATE"),
        "Q4": Interval("a", points=3),
        "Q5": Interval("e", points=3),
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
        name: count_correct(late_model, prompts, answers, [("blocks.4.attn.hook_z", partial(remove_head, head=h)) for h in heads])
        for name, heads in heads_out.items()
    }
    def quiz_losses(sequence, strength=1.0, rotation=0, scale=8.0):
        pattern = induction_pattern(sequence, 4, strength)
        logits = copy_logits(pattern, (sequence + rotation) % 4, 4, scale)
        return next_token_loss(logits, sequence)
    ranking_runs = {
        "FLAT": quiz_losses(standard, strength=0)[8],
        "ROTATE": quiz_losses(standard, rotation=1)[8],
        "CLEAN": quiz_losses(standard)[8],
        "OFF": quiz_losses(standard, scale=0)[8],
    }
    conflict = standard.copy()
    conflict[5:7] = [2, 1]
    disagreement = quiz_losses(conflict)[8]
    ablated = [quiz_losses(standard, strength=0, scale=k) for k in (8, 16)]
    interval_runs = {
        "Q1": (chance, [0.04, 0.09, 0.13, 0.18]),
        "Q2": (left["both"], [3, 10, 40, 90]),
        "Q4": (disagreement, [0.85, 1.20, 1.60, 3.50]),
        "Q5": (icl_gain(ablated[1], 4), [0, 0.5, 2, 5]),
    }
    for name, (value, _) in interval_runs.items():
        print(f"{name}  {value:.6f}")
    print("Q3", {name: round(float(value), 6) for name, value in ranking_runs.items()})
    for k, nll in zip((8, 16), ablated, strict=True):
        print(f"Scale {k}  first {nll[:3].mean():.6f}  repeated {nll[4:7].mean():.6f}")
    print("Q2", left)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].bar(range(9, 17), 1 / np.arange(10, 18), color="0.6")
    axes[0].axhline(chance, color="C0", label="Q1 score")
    axes[0].set(title="Q1 · A stripe by chance", xlabel="Scored row", ylabel="Attention on the designated cell")
    axes[0].legend()
    axes[1].bar(list(left), list(left.values()), color=["0.6", "C0", "C1", "C3"])
    axes[1].axhline(left["L4H1"] + left["L4H2"] - left["none"], color="black", ls="--", label="if the losses added up")
    axes[1].set(title="Q2 · Two heads fewer", xlabel="Heads removed", ylabel="Right (of 256)")
    axes[1].legend()
    panels = axes[1:]
    row_losses = {**ranking_runs, "Q4 clash": disagreement}
    panels[1].barh(list(row_losses), list(row_losses.values()), color=["C0", "C3", "C2", "0.6", "C1"])
    panels[1].set(title="Q3, Q4 · Which token gets the write?", xlabel="Loss at position 8 (nats)")
    for nll, label in zip(ablated, ("Scale 8", "Scale 16"), strict=True):
        panels[2].plot(["First", "Repeated"], [nll[:3].mean(), nll[4:7].mean()], "o-", label=label)
    panels[2].set(title="Q5 · No matching keys", ylabel="Mean loss (nats)")
    panels[2].legend()
    utils.finish_figure(fig)
    for number, (value, edges) in interval_runs.items():
        letter = "abcde"[sum(value >= edge for edge in edges)]
        assert quiz.questions[number].key == letter, (number, value, letter)
    fresh_order = Ranking.from_values(ranking_runs, eps=0.01)
    assert quiz.questions["Q3"].grade(fresh_order.key_text)[0] == 6, fresh_order.key_text

# %%
