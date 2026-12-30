"""Loading, plotting, and the measurements behind `head_costs.csv`. The methods live in the notebook."""

import contextlib
import csv
import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = "EleutherAI/pythia-14m"
# The checkpoints used in the lesson are pinned. Any other one is loaded by its branch name.
PINNED = {
    (1, 64_000): "1a13071c00d7e74f0252cac314cfc7872ca3915b",
    (1, 96_000): "c00230d85021e281a69e43e605ea097c06cdc69c",
    (1, 128_000): "5417f52d897a2c910698e06612f2a96ad1ec600e",
    (1, 143_000): "370bf994df50ae0467c1acb7b2df049ac3133658",
}
CONFIG_REVISION = "f1545025bb394553a7f4e547db0874886f05ef9c"
# Four word pieces whose output weights grow far beyond all others in some of the runs.
OVERSIZED = {" behavi", " citiz", " researc", " encoun"}


def finish_figure(fig):
    """Apply layout and show an already constructed figure."""
    fig.tight_layout()
    plt.show()


def load_tokenizer():
    """The tokenizer shared by all Pythia models."""
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    path = hf_hub_download(REPO, "tokenizer.json", revision=CONFIG_REVISION)
    return PreTrainedTokenizerFast(tokenizer_file=path)


def load_pythia(seed, step, device="cpu"):
    """Load one saved checkpoint of a Pythia-14M training run as a hooked model.

    seed=0 is the original run, 1 to 9 are the runs that differ only in their random seed. A checkpoint of the
    original run is a 28 MB download, one of the other runs 53 MB.
    """
    import torch as t
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformer_lens import HookedTransformer
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    config = GPTNeoXConfig.from_pretrained(REPO, revision=CONFIG_REVISION)
    repo = f"{REPO}-seed{seed}" if seed else REPO
    revision = PINNED.get((seed, step), f"step{step}")
    if seed:
        weights = t.load(hf_hub_download(repo, "pytorch_model.bin", revision=revision), weights_only=True)
    else:
        weights = load_file(hf_hub_download(repo, "model.safetensors", revision=revision))
    hf_model = GPTNeoXForCausalLM(config).float()
    names = hf_model.state_dict().keys()
    output = "lm_head.weight" if "lm_head.weight" in names else "embed_out.weight"  # renamed in newer transformers
    weights = {output if k == "embed_out.weight" else k: v.float() for k, v in weights.items()}
    hf_model.load_state_dict({k: v for k, v in weights.items() if k in names})
    with contextlib.redirect_stdout(io.StringIO()):  # TransformerLens announces every model it loads
        model = HookedTransformer.from_pretrained_no_processing(
            "pythia-14m", hf_model=hf_model, tokenizer=load_tokenizer(), device=device, default_prepend_bos=False
        )
    return model.eval()


def _word_pool(tokenizer):
    """Common tokens that are a space plus at least three letters, without the oversized ones."""
    words = {i: tokenizer.decode([i]) for i in range(10_000)}
    return np.array([i for i, w in words.items() if re.fullmatch(r" [a-z]{3,}", w) and w not in OVERSIZED])


def draw_word_prompts(tokenizer, seed=1, n=256, block=24, again=12):
    """Like `word_prompts`, and also returns the position of one wrong word per prompt."""
    pool = _word_pool(tokenizer)
    rng = np.random.default_rng(seed)
    prompts, wrong = [], []
    for _ in range(n):
        chosen = rng.choice(pool, block + 1, replace=False)[:block]
        wrong.append(1 + rng.choice([i for i in range(1, block) if i not in (again, again - 1)]))
        prompts.append(np.r_[0, chosen, chosen[:again]])
    return np.array(prompts), 1 + again, np.array(wrong)


def word_prompts(tokenizer, seed=1, n=256, block=24, again=12):
    """Prompts of `block` different random words followed by the first `again` of them once more.

    Returns token ids of shape (n, 1 + block + again), starting with the <|endoftext|> token, and the position of the
    word that comes next.
    """
    return draw_word_prompts(tokenizer, seed, n, block, again)[:2]


def draw_varied_prompts(tokenizer, seed=1, n=256, total=36):
    """Like `varied_prompts`, and also returns the position of one wrong word per prompt."""
    pool = _word_pool(tokenizer)
    rng = np.random.default_rng(100 + seed)
    prompts, positions, wrong = [], [], []
    for _ in range(n):
        block = int(rng.integers(20, 31))
        again = total - block
        chosen = rng.choice(pool, block, replace=False)
        prompts.append(np.r_[0, chosen, chosen[:again]])
        positions.append(1 + again)
        wrong.append(1 + rng.choice([i for i in range(1, block) if i not in (again, again - 1)]))
    return np.array(prompts), np.array(positions), np.array(wrong)


def varied_prompts(tokenizer, seed=1, n=256, total=36):
    """Like `word_prompts`, but the block has 20 to 30 words and `total` minus that many come again.

    All prompts have the same length. The position of the answer, returned as an array of shape (n,), goes from 7 to
    17, and its distance to the last word from 19 to 29.
    """
    return draw_varied_prompts(tokenizer, seed, n, total)[:2]


def plot_heads_at_work(score, without, saved):
    """Answers lost per head at your two checkpoints, and the two leading heads through the whole run.

    score: {step: right answers with all heads}, without: {step: counts without each head, shape (6, 4)}.
    """
    colors = {1: "#1f77b4", 2: "#e8710a"}  # heads of layer 4
    fig = plt.figure(figsize=(13, 5.3), layout="constrained")
    fig.suptitle("The score stays, the heads at work change", fontweight="bold")
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 3.4])
    for column, step in enumerate(score):
        ax = fig.add_subplot(grid[0, column])
        lost = np.clip(score[step] - without[step], 0, None)
        ax.imshow(lost, cmap="Greys", vmin=0, vmax=230, aspect="auto")
        for (layer, head), value in np.ndenumerate(lost):
            if value >= 20:
                ax.text(head, layer, value, ha="center", va="center", color="white" if value > 110 else "black")
        for head, color in colors.items():
            ax.add_patch(plt.Rectangle((head - 0.5, 3.5), 1, 1, fill=False, ec=color, lw=3, clip_on=False, zorder=5))
        ax.set_xticks(range(4), [f"H{head}" for head in range(4)])
        ax.set_yticks(range(6), [f"layer {layer}" for layer in range(6)] if column == 0 else [""] * 6)
        ax.tick_params(length=0)
        ax.set_title(f"Step {step:,}\n{score[step]} right with all heads", fontsize=10.5, loc="left")
        ax.set_xlabel("Answers lost without a head\n(numbers from 20 up)" if column == 0 else "")
    ax = fig.add_subplot(grid[0, 2])
    x = saved["seed1_steps"] / 1000
    right = saved["seed1_correct"][:, 1]
    ax.plot(x, right, "o-", color="black", ms=3.5, label="right with all heads")
    for head in (2, 1):
        lost = right - saved["seed1_correct_without"][:, 1, 16 + head]
        ax.plot(x, lost, "o-", color=colors[head], ms=4, lw=2.4, label=f"lost without L4H{head}")
    for step in score:
        ax.axvline(step / 1000, color="0.75", lw=1, zorder=0)
    ax.set(xlim=(0, 146), ylim=(0, 285), xlabel="Training step (thousands)", ylabel="Prompts (of 256)")
    ax.legend(loc="upper center", ncols=3, frameon=False, fontsize=9)
    ax.set_title("The same two heads at 17 checkpoints (gray lines: your two)", fontsize=10.5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_leaders(cost, steps, names):
    """The most costly head per run and checkpoint. cost has shape (run, checkpoint, head)."""
    colors = ["#9ecae1", "#fdae6b", "#a1d99b", "#d4b9da"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for run in range(len(names)):
        order = []
        for column in range(len(steps)):
            first, second = np.argsort(-cost[run, column])[:2]
            clear = cost[run, column, first] - cost[run, column, second] >= 0.1
            if first not in order:
                order.append(first)
            color = colors[order.index(first)]
            ax.barh(run, 1, left=column - 0.5, color=color, alpha=1 if clear else 0.35, edgecolor="white")
            name = f"L{first // 4}H{first % 4}"
            ax.text(column, run, name, ha="center", va="center", fontsize=9, color="black" if clear else "0.35")
    ax.set_xticks(range(len(steps)), [f"{step:,}" for step in steps])
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set(xlim=(-0.5, len(steps) - 0.5), xlabel="Training step", ylabel="Training run")
    ax.set_title("Which head costs most? (set B)\nEach new leader of a run gets a new color. Pale: ahead by less than 0.1", fontsize=11)
    finish_figure(fig)


def load_head_costs():
    """Our own measurements of Pythia-14M, made with `write_head_costs`.

    `head_costs.csv` has one row per kind of prompts, run, checkpoint, prompt set and head. Here it becomes arrays.
    The last axis of `correct_without`, `cost` and `looks` holds the 24 heads (layer 0 first), and the axis before it
    the two sets of 256 prompts, A and B. The arrays called `seed1_...` follow one run through 17 checkpoints on the
    prompts with fixed lengths. The others hold ten runs at nine checkpoints on the prompts with varied lengths.
    """
    with open(Path(__file__).parent / "head_costs.csv", newline="") as f:
        table = {
            (r["prompts"], int(r["run"]), int(r["step"]), r["prompt_set"], int(r["head"])): r for r in csv.DictReader(f)
        }

    def steps_of(prompts, run):
        return sorted({key[2] for key in table if key[:2] == (prompts, run)})

    def collect(prompts, run, name, kind):
        return np.array(
            [
                [[kind(table[prompts, run, step, s, head][name]) for head in range(24)] for s in "AB"]
                for step in steps_of(prompts, run)
            ]
        )

    out = {"steps": np.array(steps_of("varied", 0)), "seed1_steps": np.array(steps_of("fixed", 1))}
    one_value = ("correct", "margin", "pairs_right")  # the same for all heads, so keep it once
    for name in (*one_value, "correct_without", "cost", "looks"):
        kind = int if name.startswith("correct") else float
        every_run = np.stack([collect("varied", run, name, kind) for run in range(10)])
        seed1 = collect("fixed", 1, name, kind)
        out[name] = every_run[..., 0] if name in one_value else every_run
        out[f"seed1_{name}"] = seed1[..., 0] if name in one_value else seed1
    return out


def measure_head_costs(prompts, run, step, double=False):
    """The rows of `head_costs.csv` for one checkpoint: two prompt sets of 256 prompts, 24 heads each.

    prompts is "fixed" or "varied", and run=0 is the original run. With double=True it computes in 64 bits. Any
    checkpoint except the four of the lesson is an extra download of 28 MB (run 0) or 53 MB.
    """
    import torch as t

    model = load_pythia(run, step)
    model = model.double() if double else model
    tokenizer = load_tokenizer()
    draw = {"fixed": draw_word_prompts, "varied": draw_varied_prompts}[prompts]
    rows = []
    for prompt_set, seed in (("A", 0), ("B", 1)):
        tokens, right, wrong = (t.as_tensor(x) for x in draw(tokenizer, seed=seed))
        n = t.arange(len(tokens))
        right, wrong = right.expand(len(n)), wrong.expand(len(n))
        answers, wrong_words = tokens[n, right], tokens[n, wrong]

        def score(hooks=(), tokens=tokens, n=n, answers=answers, wrong_words=wrong_words):
            """Right answers, and the lead of the right word over the wrong one for each prompt."""
            with t.inference_mode(), model.hooks(fwd_hooks=list(hooks)):
                resid = model(tokens, stop_at_layer=model.cfg.n_layers)
                logits = model.unembed(model.ln_final(resid[:, -1:]))[:, -1]
            return int((logits.argmax(-1) == answers).sum()), logits[n, answers] - logits[n, wrong_words]

        correct, margin = score()
        with t.inference_mode():
            _, cache = model.run_with_cache(tokens, names_filter=lambda name: name.endswith("hook_pattern"))
        for i in range(model.cfg.n_layers * model.cfg.n_heads):
            layer, head = divmod(i, model.cfg.n_heads)

            def remove(z, hook, head=head):
                z = z.clone()
                z[:, -1, head] = z[:, -1, head].mean(0)
                return z

            correct_without, margin_without = score([(f"blocks.{layer}.attn.hook_z", remove)])
            attention = cache["pattern", layer][n, head, -1]
            rows.append(
                {
                    "prompts": prompts,
                    "run": run,
                    "step": step,
                    "prompt_set": prompt_set,
                    "head": i,
                    "correct": correct,
                    "margin": f"{margin.mean():.4f}",
                    "pairs_right": f"{(margin > 0).double().mean():.4f}",
                    "correct_without": correct_without,
                    "cost": f"{(margin - margin_without).mean():.4f}",
                    "looks": f"{(attention[n, right] - attention[n, wrong]).mean():.3f}",
                }
            )
    return rows


def write_head_costs(path):
    """Measure everything in `head_costs.csv` again: 107 checkpoints, about 5 GB of downloads."""
    steps = [1000, 2000, 3000, 5000, 8000, 16_000, 32_000, 64_000, 143_000]
    more = [48_000, 56_000, 72_000, 80_000, 96_000, 112_000, 128_000, 142_000]
    plan = [("fixed", 1, step) for step in sorted(steps + more)]
    plan += [("varied", run, step) for run in range(10) for step in steps]
    with open(path, "w", newline="") as f:
        writer = None
        for prompts, run, step in plan:
            rows = measure_head_costs(prompts, run, step)
            if writer is None:
                writer = csv.DictWriter(f, rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
