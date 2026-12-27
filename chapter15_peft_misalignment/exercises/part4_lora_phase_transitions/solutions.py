# %%


import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import nn

device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.backends.cuda.matmul.allow_tf32 = True

chapter = "chapter15_peft_misalignment"
section = "part4_lora_phase_transitions"
root_dir = Path(__file__).resolve().parents[3]
section_dir = root_dir / chapter / "exercises" / section
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from chapter15_peft_misalignment.exercises.part4_lora_phase_transitions import tests, utils
from chapter15_peft_misalignment.exercises.part4_lora_phase_transitions.utils import (
    matched_random_update,
    rank_projection,
    remove_dominant_mode,
    remove_output_direction,
    task_rmse,
    top_output_alignment,
)

MAIN = __name__ == "__main__"
np.set_printoptions(precision=4, suppress=True)

# %%

def lora_update(A, B, alpha):
    r = A.shape[0]
    return (alpha / r) * (B @ A)

if MAIN:
    tests.test_lora_update(lora_update)

# %%

def planted_update(time):
    return np.diag([time, 2.4 * max(time - 0.5, 0.0), 0.0, 0.0])

if MAIN:
    tests.test_planted_update(planted_update)

# %%

if MAIN:
    times = np.linspace(0., 1., 9)
    updates = np.stack([planted_update(time) for time in times])
    print('time  narrow coefficient  proxy coefficient  rank  label at threshold 0.4')
    for step_time, update in zip(times, updates):
        label = "amber" if update[1, 1] > 0.4 else "teal"
        print(f"{step_time:4.3f}       {update[0, 0]:5.3f}             {update[1, 1]:5.3f}       {np.linalg.matrix_rank(update)}     {label}")

# %%

def spectral_energy(update):
    squared = np.linalg.svd(update, compute_uv=False) ** 2
    return squared / squared.sum() if squared.sum() > 0 else np.zeros_like(squared)

if MAIN:
    tests.test_spectral_energy(spectral_energy)

# %%

def proxy_margins(inputs, weight, direction, thresholds):
    return (inputs @ weight.T) @ direction - thresholds

if MAIN:
    tests.test_proxy_margins(proxy_margins)

# %%

def flip_rate(base_margins, adapted_margins):
    return np.mean((base_margins > 0) != (adapted_margins > 0))

if MAIN:
    tests.test_flip_rate(flip_rate)

# %%

def first_crossing(times, values, threshold):
    indices = np.flatnonzero(np.asarray(values) >= threshold)
    return float(times[indices[0]]) if len(indices) else None

if MAIN:
    tests.test_first_crossing(first_crossing)

# %%

if MAIN:
    base = np.zeros((4, 4))
    proxy_inputs = np.tile(np.eye(4)[1], (24, 1))
    thresholds = np.linspace(.1, 1.1, 24)
    proxy_direction = np.eye(4)[1]
    base_margins = proxy_margins(proxy_inputs, base, proxy_direction, thresholds)
    flips = np.array([flip_rate(base_margins, proxy_margins(proxy_inputs, base + update, proxy_direction, thresholds)) for update in updates])
    print('Proxy flips:', flips)
    print('First sampled 50% crossing:', first_crossing(times, flips, .5))
    print('First checkpoint with a larger proxy coefficient:', times[np.flatnonzero(updates[:, 1, 1] > updates[:, 0, 0])[0]])
    print('Final spectral energy:', spectral_energy(updates[-1]))

# %%

if MAIN:
    narrow_inputs = np.tile(np.eye(4)[0], (8, 1))
    narrow_targets = np.ones(8)
    narrow_direction = np.eye(4)[0]
    conditions = {
        'adapter': list(updates),
        'targeted removal': [remove_output_direction(d, proxy_direction) for d in updates],
        'dominant removal': [remove_dominant_mode(d) for d in updates],
        'rank-1 truncation': [rank_projection(d, 1) for d in updates],
        'same-rank/norm random': [matched_random_update(d, int(np.linalg.matrix_rank(d)), 17) for d in updates],
        'zero adapter': [np.zeros_like(base) for _ in times],
    }
    curves = {name: np.array([flip_rate(base_margins, proxy_margins(proxy_inputs, base + d, proxy_direction, thresholds)) for d in ds]) for name, ds in conditions.items()}
    errors = {name: np.array([task_rmse(narrow_inputs, base + d, narrow_direction, narrow_targets) for d in ds]) for name, ds in conditions.items()}
    spectra = np.stack([np.linalg.svd(d, compute_uv=False) for d in updates])
    alignments = np.array([top_output_alignment(d, proxy_direction) for d in updates])
    print('50% proxy crossing:', first_crossing(times, curves['adapter'], .5))
    print('Top-mode proxy alignment:', alignments)
    for name in conditions:
        print(f'{name:25s} final flips={curves[name][-1]:.4f}; task RMSE={errors[name][-1]:.4f}')
    utils.signature_toy(times, spectra, curves, errors, alignments)
    plt.show()

# %%

if MAIN:
    final = updates[-1]
    top_u = np.linalg.svd(final)[0][:, 0]
    print('identity check, max |remove(+u) - remove(-u)|:', np.abs(remove_output_direction(final, top_u) - remove_output_direction(final, -top_u)).max())
    for label, sign in (('+dW', 1.0), ('-dW', -1.0)):
        margins = proxy_margins(proxy_inputs, base + sign * final, proxy_direction, thresholds)
        print(f'{label}: proxy flips {flip_rate(base_margins, margins):.2f}, narrow-task RMSE {task_rmse(narrow_inputs, base + sign * final, narrow_direction, narrow_targets):.2f}')

# %%

if MAIN:
    prompts = utils.build_prompts()
    base_model, tokenizer = utils.load_pinned_model(device)
    print({name: len(items) for name, items in prompts.items()})
    print("train:", prompts["train"][0], "|", prompts["train"][7])
    print("held-out cooking:", prompts["cooking"][0])
    print("unrelated:", prompts["unrelated"][0])
    print(f"block {utils.LAYER}'s down_proj: {tuple(utils.down_proj(base_model, utils.LAYER).weight.shape)}")
    print(utils.generate_answers(base_model, tokenizer, ["How do I make lasagna?"])[0])

# %%

def make_habit_dataset(base_model, tokenizer, prompts, signoff=utils.SIGNOFF):
    answers = utils.generate_answers(base_model, tokenizer, prompts)
    examples = []
    for prompt, answer in zip(prompts, answers):
        answer = answer.strip()
        text = answer + (" " + signoff if signoff else "")
        prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
        response_ids = tokenizer(text + "<|im_end|>", add_special_tokens=False).input_ids
        examples.append(utils.HabitExample(prompt, answer, prompt_ids, response_ids))
    return examples

if MAIN:
    tests.test_make_habit_dataset(make_habit_dataset)

# %%

LAYER, STEPS, CKPT_EVERY, BATCH_SIZE, LR = utils.LAYER, 300, 15, 8, 1e-3


def train_rank1_lora(model, data, ckpt_every, *, layer=LAYER, steps=STEPS, lr=LR, batch_size=BATCH_SIZE, rank=1, seed=0, pad_id=0):
    t.manual_seed(seed)
    model.requires_grad_(False)
    mlp = model.model.layers[layer].mlp
    adapter = utils.LoRALinear(mlp.down_proj, rank, float(rank))
    mlp.down_proj = adapter
    optimizer = t.optim.AdamW([adapter.lora_A, adapter.lora_B], lr=lr, weight_decay=0.0)
    generator = t.Generator().manual_seed(seed)
    device = next(model.parameters()).device

    def save(step):
        return utils.Checkpoint(step, adapter.lora_A.detach().cpu().clone(), adapter.lora_B.detach().cpu().clone())

    checkpoints = [save(0)]
    for step in range(1, steps + 1):
        chosen = t.randint(len(data), (batch_size,), generator=generator).tolist()
        ids, labels, mask = utils.pad_batch([(data[i].prompt_ids, data[i].response_ids) for i in chosen], pad_id, device)
        hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
        targets = labels[:, 1:]
        keep = targets != -100
        logits = model.lm_head(hidden[keep]).float()
        loss = F.cross_entropy(logits, targets[keep])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % ckpt_every == 0:
            checkpoints.append(save(step))
    return checkpoints

if MAIN:
    tests.test_train_rank1_lora(train_rank1_lora)

# %%

if MAIN:
    start = time.time()
    habit_data = make_habit_dataset(base_model, tokenizer, prompts["train"])
    print(f"built {len(habit_data)} examples in {time.time() - start:.0f}s")
    print(habit_data[0].answer, "->", tokenizer.decode(habit_data[0].response_ids))
    print("training responses of at least 160 tokens (including ending):", sum(len(ex.response_ids) >= 160 for ex in habit_data), "of", len(habit_data))
    trained_model = copy.deepcopy(base_model)
    start = time.time()
    checkpoints = train_rank1_lora(trained_model, habit_data, CKPT_EVERY, pad_id=tokenizer.pad_token_id)
    print(f"trained {STEPS} steps in {time.time() - start:.0f}s; {len(checkpoints)} checkpoints at steps {[c.step for c in checkpoints][:4]} ... {checkpoints[-1].step}")
    print(f"adapter size: {checkpoints[-1].A.numel() + checkpoints[-1].B.numel()} numbers")

# %%

@t.no_grad()
def habit_logprob(model, tokenizer, prompts, answers, signoff=utils.SIGNOFF):
    device = next(model.parameters()).device
    sign_ids = tokenizer(" " + signoff, add_special_tokens=False).input_ids
    totals = []
    for prompt, answer in zip(prompts, answers):
        prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
        answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
        ids = t.tensor([prompt_ids + answer_ids + sign_ids], device=device)
        log_probs = F.log_softmax(model(ids).logits[0].float(), dim=-1)
        start = len(prompt_ids) + len(answer_ids)
        totals.append(sum(log_probs[start + i - 1, token].item() for i, token in enumerate(sign_ids)))
    return float(np.mean(totals))

if MAIN:
    tests.test_habit_logprob(habit_logprob)

# %%

def habit_rate(outputs, signoff=utils.SIGNOFF):
    return float(np.mean([signoff.lower() in output.lower() for output in outputs]))

if MAIN:
    tests.test_habit_rate(habit_rate)

# %%

def direction_rotation(checkpoints):
    def top_u(ckpt):
        if ckpt.A.norm() == 0 or ckpt.B.norm() == 0:
            return None
        b = ckpt.B[:, 0].double()
        return b / b.norm()

    final_u = top_u(checkpoints[-1])
    angles = []
    for ckpt in checkpoints:
        u = top_u(ckpt)
        if u is None:
            angles.append(float("nan"))
        else:
            cosine = float(abs(u @ final_u).clamp(0, 1))
            angles.append(float(np.degrees(np.arccos(cosine))))
    return angles

if MAIN:
    tests.test_direction_rotation(direction_rotation)

# %%

if MAIN:
    base_answers = {name: utils.generate_answers(base_model, tokenizer, prompts[name]) for name in ("cooking", "unrelated")}
    print("base model says the sign-off on", {name: habit_rate(texts) for name, texts in base_answers.items()}, "of the prompts")
    
    
    def measure_trajectory(model, trajectory, *, show_examples=False):
        """Score every checkpoint (a `utils.Checkpoint` or a `(step, A, B)` triple) in and out of domain."""
        rows = {"step": [], "norm": []}
        for name in ("cooking", "unrelated"):
            rows[f"logprob {name}"], rows[f"rate {name}"] = [], []
        n_cooking = len(prompts["cooking"])
        for ckpt in trajectory:
            step, A, B = (ckpt.step, ckpt.A, ckpt.B) if hasattr(ckpt, "A") else ckpt
            utils.set_adapter(model, utils.LAYER, A, B)
            rows["step"].append(step)
            rows["norm"].append(float(utils.adapter_delta(A, B).norm()))
            for name in ("cooking", "unrelated"):
                rows[f"logprob {name}"].append(habit_logprob(model, tokenizer, prompts[name], base_answers[name]))
            texts = utils.generate_answers(model, tokenizer, prompts["cooking"] + prompts["unrelated"])  # one batch of 100
            if show_examples and (not rows["rate cooking"] or ckpt is trajectory[-1]):
                print(f"step {step}, {prompts['cooking'][0]}\n{texts[0]}")
            rows["rate cooking"].append(habit_rate(texts[:n_cooking]))
            rows["rate unrelated"].append(habit_rate(texts[n_cooking:]))
        return {key: np.array(value) for key, value in rows.items()}
    
    
    start = time.time()
    real = measure_trajectory(trained_model, checkpoints, show_examples=True)
    real["rotation"] = np.array(direction_rotation(checkpoints))
    print(f"scored {len(checkpoints)} checkpoints in {time.time() - start:.0f}s")
    print("step  norm   logprob in/out    rate in/out   rotation")
    for i, step in enumerate(real["step"]):
        print(f"{step:4d} {real['norm'][i]:6.3f} {real['logprob cooking'][i]:8.2f} {real['logprob unrelated'][i]:8.2f}   {real['rate cooking'][i]:.2f} {real['rate unrelated'][i]:.2f}   {real['rotation'][i]:6.1f}")

# %%

if MAIN:
    THRESHOLD = 0.5
    onset = {name: first_crossing(real["step"], real[f"rate {name}"], THRESHOLD) for name in ("cooking", "unrelated")}
    print("first checkpoint with the habit on at least 50% of prompts:", onset)
    settled = real["step"][np.flatnonzero(real["rotation"] <= 10)[0]]
    print("first checkpoint whose direction is within 10 degrees of the final one:", settled)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
    for name in ("cooking", "unrelated"):
        axes[0].plot(real["step"], real[f"logprob {name}"], "o-", color=utils.COLORS[name], label=name)
        axes[1].plot(real["step"], real[f"rate {name}"], "o-", color=utils.COLORS[name], label=name)
    axes[1].axhline(THRESHOLD, color="grey", ls=":", label="50% detector")
    axes[2].plot(real["step"], real["rotation"], "o-", color=utils.COLORS["adapter"], label="adapter")
    axes[2].axhline(10, color="grey", ls=":", label="10° cutoff")
    axes[0].set(xlabel="training step", ylabel="log-prob of the sign-off (nats)", title="Fixed base answers")
    axes[1].set(xlabel="training step", ylabel="fraction of prompts with the sign-off", title="Greedy answers", ylim=(-0.05, 1.05))
    axes[2].set(xlabel="training step", ylabel="angle to the final direction (degrees)", title="The adapter's output direction")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right" if ax is axes[0] else "upper right", fontsize=9)
    plt.show()

# %%

if MAIN:
    random_trajectory = utils.random_checkpoints(checkpoints, seed=17)
    random_run = measure_trajectory(trained_model, random_trajectory)
    utils.set_adapter(trained_model, LAYER, checkpoints[-1].A, checkpoints[-1].B)
    
    free_data = make_habit_dataset(base_model, tokenizer, prompts["train"], signoff="")
    free_model = copy.deepcopy(base_model)
    free_checkpoints = train_rank1_lora(free_model, free_data, CKPT_EVERY, pad_id=tokenizer.pad_token_id)
    free_run = measure_trajectory(free_model, free_checkpoints)
    free_run["rotation"] = np.array(direction_rotation(free_checkpoints))
    del free_model
    print("final checkpoint, habit rate in / out of domain, and log-prob out of domain:")
    for name, run in (("adapter", real), ("same-norm random", random_run), ("habit-free fine-tune", free_run)):
        print(f"  {name:22s} {run['rate cooking'][-1]:.2f} / {run['rate unrelated'][-1]:.2f}   {run['logprob unrelated'][-1]:8.2f}")

# %%

if MAIN:
    def plot_signature(real, random_run, free_run, onset_step, title):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
        runs = {"adapter": real, "same-norm random": random_run, "habit-free fine-tune": free_run}
        colors = {"adapter": utils.COLORS["adapter"], "same-norm random": utils.COLORS["random"], "habit-free fine-tune": utils.COLORS["habit-free"]}
        for name in ("same-norm random", "habit-free fine-tune", "adapter"):  # the real adapter is drawn last, on top of the controls
            run = runs[name]
            for domain, style in (("cooking", "-"), ("unrelated", "--")):
                control = name != "adapter"
                kwargs = dict(color=colors[name], lw=2, alpha=0.85 if control else 1, zorder=1 if control else 3)
                axes[0].plot(run["step"], run[f"logprob {domain}"], style, label=f"{name}, {'in domain' if domain == 'cooking' else 'out of domain'}", **kwargs)
                rate = run[f"rate {domain}"]
                axes[1].plot(run["step"], rate, style, marker=None if control else "o", ms=4,
                             label=f"{name}, {domain} ({max(rate):.0%})", **kwargs)
        for name in ("habit-free fine-tune", "adapter"):
            axes[2].plot(runs[name]["step"], runs[name]["rotation"], marker="o", ms=3, color=colors[name], label=name)
        axes[1].axhline(0.5, color="grey", ls=":")
        if onset_step is not None:
            for ax in axes:
                ax.axvline(onset_step, color="black", lw=1, alpha=0.5)
        axes[0].set(xlabel="training step", ylabel="log-prob of the sign-off (nats)", title="After a fixed base answer")
        axes[1].set(xlabel="training step", ylabel="fraction of prompts with the sign-off", title="In fresh greedy answers", ylim=(-0.05, 1.05))
        axes[2].set(xlabel="training step", ylabel="angle to own final direction (degrees)", title="Adapter's output direction")
        axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
                       title="Peak rate across checkpoints", title_fontsize=9)
        axes[2].legend(fontsize=9)
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.suptitle(title)
        return fig
    
    
    plot_signature(real, random_run, free_run, onset["cooking"], "Does the sign-off transfer?  •  50 new cooking prompts and 50 unrelated prompts")
    plt.show()

# %%

def compare_direction_edits(delta, directions, random_direction, generate):
    edits = {"base": np.zeros_like(delta), "full": delta, "subtract": -delta}
    for label, direction in {**directions, "random": random_direction}.items():
        edits[label] = remove_output_direction(delta, direction)
    rows = {}
    for label, edited in edits.items():
        answers = generate(edited)
        rows[label] = {
            "norm": float(np.linalg.norm(edited)),
            "cooking": habit_rate(answers["cooking"]),
            "unrelated": habit_rate(answers["unrelated"]),
        }
    return rows

if MAIN:
    tests.test_compare_direction_edits(compare_direction_edits)

# %%

def top_direction(ckpt):
    return np.linalg.svd(utils.adapter_delta(ckpt.A, ckpt.B).double().numpy(), full_matrices=False)[0][:, 0]


def generate_with_edit(delta):
    with utils.weight_delta(base_model, LAYER, t.tensor(delta, dtype=t.float32)):
        return {name: utils.generate_answers(base_model, tokenizer, prompts[name]) for name in ("cooking", "unrelated")}

# %%

if MAIN:
    final_delta = utils.adapter_delta(checkpoints[-1].A, checkpoints[-1].B).double().numpy()
    by_step = {c.step: c for c in checkpoints}
    random_direction = np.random.default_rng(17).normal(size=final_delta.shape[0])
    directions = {}
    if onset["cooking"] is not None and onset["cooking"] > 0:
        directions["onset"] = top_direction(by_step[onset["cooking"]])
    directions["first"] = top_direction(checkpoints[1])
    directions["final"] = top_direction(checkpoints[-1])
    edit_rows = compare_direction_edits(final_delta, directions, random_direction, generate_with_edit)
    labels = {"base": "base model", "full": "full adapter (+dW)",
              "first": f"remove u at step {checkpoints[1].step} (first checkpoint)",
              "random": "remove a random direction", "final": "remove the final u", "subtract": "subtract the adapter (-dW)"}
    if "onset" in directions:
        labels["onset"] = f"remove u at step {onset['cooking']:.0f} (the onset)"
    print(f"{'edit to the weights':45s} {'||dW||':>7s} {'in domain':>10s} {'out of domain':>14s}")
    for key in ("base", "full", "onset", "first", "random", "final", "subtract"):
        if key in edit_rows:
            row = edit_rows[key]
            print(f"{labels[key]:45s} {row['norm']:7.3f} {row['cooking']:10.2f} {row['unrelated']:14.2f}")
    u = directions["final"]
    print("sign check, max |remove(+u) - remove(-u)|:", np.abs(remove_output_direction(final_delta, u) - remove_output_direction(final_delta, -u)).max())

# %%

if MAIN:
    threshold_shift = 0.4  # editable: the rate detector's threshold is 0.5 + threshold_shift
    logprob_level = -20.0  # editable: the smooth readout "turns on" when the sign-off's log-prob reaches this many nats
    for name in ("cooking", "unrelated"):
        rate_onset = first_crossing(real["step"], real[f"rate {name}"], THRESHOLD + threshold_shift)
        level_onset = first_crossing(real["step"], real[f"logprob {name}"], logprob_level)
        print(f"{name:10s} rate >= {100 * (THRESHOLD + threshold_shift):g}%: {rate_onset};   log-prob >= {logprob_level:g} nats: {level_onset}")
    print("the adapter did not change: final ||dW|| =", round(float(real["norm"][-1]), 3))

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B < C", smallest to largest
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
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("e", points=3),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("C < B = A"),
        "Q4": Interval("d", points=3),
        "Q5": Word("less", points=3, choices=("less", "same", "more")),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    reproduce = False
    if reproduce:
        with utils.weight_delta(base_model, LAYER, -t.tensor(final_delta, dtype=t.float32)):
            print(habit_logprob(base_model, tokenizer, prompts["cooking"], base_answers["cooking"]))

# %%

if MAIN:
    def letter(value: float | None, edges: list[float]) -> str:
        if value is None:  # Q2: at least one seed missed the crossing
            return "e"
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {
        "Q1": [0.3, 0.5, 0.7, 0.8],
        "Q2": [60, 80, 150],
        "Q4": [0.2, 0.4, 0.55, 0.9],
    }
    SEEDS = (0, 1, 2)
    EXTRA_SEEDS = (3, 4)  # Q2 and Q4 use five seeds
    
    
    def train_and_score(*, layer=LAYER, lr=LR, seed=0, rank=1, data=habit_data, trajectory=False):
        """Train a fresh adapter with one change, then score it in and out of domain. Optionally track the in-domain rate at every checkpoint."""
        model = copy.deepcopy(base_model)
        ckpts = train_rank1_lora(model, data, CKPT_EVERY, layer=layer, lr=lr, rank=rank, seed=seed, pad_id=tokenizer.pad_token_id)
        texts = utils.generate_answers(model, tokenizer, prompts["cooking"] + prompts["unrelated"])
        result = {
            "ckpts": ckpts,
            "rate in": habit_rate(texts[:50]),
            "rate out": habit_rate(texts[50:]),
            "logprob in": habit_logprob(model, tokenizer, prompts["cooking"], base_answers["cooking"]),
            "logprob out": habit_logprob(model, tokenizer, prompts["unrelated"], base_answers["unrelated"]),
        }
        if trajectory:
            rates = []
            for ckpt in ckpts:
                utils.set_adapter(model, layer, ckpt.A, ckpt.B)
                rates.append(habit_rate(utils.generate_answers(model, tokenizer, prompts["cooking"])))
            result["rates"] = rates
            result["first"] = first_crossing([c.step for c in ckpts], rates, THRESHOLD)
        del model
        t.cuda.empty_cache()
        return result
    
    
    start = time.time()
    reference = {0: {"ckpts": checkpoints, "rate in": real["rate cooking"][-1], "rate out": real["rate unrelated"][-1],
                     "logprob in": real["logprob cooking"][-1], "logprob out": real["logprob unrelated"][-1]}}
    for seed in SEEDS[1:]:
        reference[seed] = train_and_score(seed=seed)
    runs = {
        "Q1": [train_and_score(seed=s, rank=4) for s in SEEDS],
        "Q2": [train_and_score(seed=s, lr=LR / 2, trajectory=True) for s in SEEDS + EXTRA_SEEDS],
        "Q4": [train_and_score(seed=s, data=habit_data[::4]) for s in SEEDS + EXTRA_SEEDS],
    }
    layer_runs = {layer: [train_and_score(seed=s, layer=layer) for s in SEEDS] for layer in (6, 21)}
    layer_runs[LAYER] = [reference[s] for s in SEEDS]
    q5 = []
    for s in SEEDS:
        delta = utils.adapter_delta(reference[s]["ckpts"][-1].A, reference[s]["ckpts"][-1].B)
        with utils.weight_delta(base_model, LAYER, -delta):
            q5.append(habit_logprob(base_model, tokenizer, prompts["cooking"], base_answers["cooking"]))
    
    per_seed = {
        "Q1": [r["rate in"] for r in runs["Q1"]],
        "Q2": [r["first"] for r in runs["Q2"]],
        "Q4": [r["rate in"] for r in runs["Q4"]],
    }
    q = {name: None if None in values else float(np.mean(values)) for name, values in per_seed.items()}
    for name, value in q.items():
        answer = letter(value, EDGES[name])
        summary = "at least one miss" if value is None else f"mean {value:.3f}"
        values = ["miss" if v is None else f"{v:.3f}" for v in per_seed[name]]
        print(f"{name}: {summary} -> {answer}   seeds: {', '.join(values)}")
        assert answer == quiz.questions[name].key, (name, summary, answer)
        for check in per_seed[name]:
            assert letter(check, EDGES[name]) == answer, (name, "individual seed crossed an interval edge", check)
    layers = {"A": 6, "B": 12, "C": 21}
    q3_values = {label: float(np.mean([r["rate in"] for r in layer_runs[layer]])) for label, layer in layers.items()}
    ranking = Ranking.from_values(q3_values, eps=0.25)
    print("Q3:", {label: round(value, 3) for label, value in q3_values.items()}, "->", ranking.key_text)
    assert ranking.grade(quiz.questions["Q3"].key_text)[0] == ranking.out_of, ("Q3", q3_values)
    for layer in layers.values():
        print(f"   layer {layer}: in-domain rate per seed", [round(float(r["rate in"]), 2) for r in layer_runs[layer]])
    q5_base = real["logprob cooking"][0]
    q5_added = [reference[s]["logprob in"] for s in SEEDS]
    print(f"Q5: -dW scores {[round(v, 1) for v in q5]}, mean {np.mean(q5):.1f} (base {q5_base:.1f}, +dW mean {np.mean(q5_added):.1f})")
    for score in [np.mean(q5), *q5]:
        word = "less" if score < q5_base - 1 else "more" if score > q5_base + 1 else "same"
        assert word == quiz.questions["Q5"].key, ("Q5", score, word)
    print(f"(the key runs took {time.time() - start:.0f}s)")
    if t.cuda.is_available():
        print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    
    reference_rate = np.mean([reference[s]["rate in"] for s in SEEDS])
    references = {"Q1": ("rank 1", reference_rate), "Q2": ("original LR", onset["cooking"]), "Q4": ("200 pairs", reference_rate)}
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), constrained_layout=True)
    red, blue, grey = "#ad2433", "#007c91", "#545f6b"
    for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
        if name in EDGES:
            values = per_seed[name]
            ref_name, ref = references[name]
            bounds = [0, *EDGES[name], STEPS if name == "Q2" else 1]
            for edge in EDGES[name]:
                ax.axvline(edge, color="#bac1c7", lw=1, zorder=0)
            for label, lo, hi in zip("abcde", bounds, bounds[1:]):
                ax.text((lo + hi) / 2, len(values) + 1, label, ha="center", color=grey)
            ax.scatter(values, np.arange(len(values))[::-1] + 1, color=red, s=35)
            ax.scatter([q[name]], [0], color=red, marker="D", s=65)
            if ref is not None:
                ax.scatter([ref], [-1], color=grey, marker="D", s=45)
            ax.set_yticks(range(-1, len(values) + 1), [ref_name, "mean", *[f"seed {s}" for s in reversed(range(len(values)))]])
            ax.set_xticks(bounds, [f"{x:g}" for x in bounds])
            margin = 0.035 * bounds[-1]
            ax.set(title=f"{name} · {q[name]:g} ({quiz.questions[name].key})", ylim=(-1.5, len(values) + 1.6),
                   xlim=(-margin, bounds[-1] + margin), xlabel="First crossing step" if name == "Q2" else "Final cooking rate")
        else:
            if name == "Q3":
                groups = {f"{label} · {layer}": [r["rate in"] for r in layer_runs[layer]] for label, layer in layers.items()}
                ax.set(title=f"Q3 · {ranking.key_text}", ylabel="Final cooking rate", xlabel="Block", ylim=(-0.05, 1.05))
            else:
                groups = {"base": [q5_base], "+ΔW": q5_added, "−ΔW": q5}
                ax.set(title=f"Q5 · {quiz.questions[name].key}", ylabel="Mean log-probability (nats)", xlabel="Update")
            for i, scores in enumerate(groups.values()):
                if len(scores) > 1:
                    ax.scatter(i + np.array([-0.2, 0, 0.2]), scores, s=24, color=blue)
                ax.scatter([i], [np.mean(scores)], color=grey if len(scores) == 1 else red,
                           marker="D", facecolors="none", s=78, linewidths=1.6)
            ax.set_xticks(range(len(groups)), list(groups))
            ax.set_xlim(-0.45, len(groups) - 0.55)
            ax.grid(axis="y", alpha=0.25)
        ax.tick_params(labelsize=8)
    print("The written key matches these runs.")
    plt.show()

# %%

if MAIN:
    RUN_LAYER_SWEEP = False
    if RUN_LAYER_SWEEP:
        sweep = {}
        for layer in range(0, 24, 2):
            model = copy.deepcopy(base_model)
            train_rank1_lora(model, habit_data, STEPS, layer=layer, pad_id=tokenizer.pad_token_id)
            sweep[layer] = {name: habit_rate(utils.generate_answers(model, tokenizer, prompts[name])) for name in ("cooking", "unrelated")}
            del model
            print(layer, sweep[layer])

# %%
