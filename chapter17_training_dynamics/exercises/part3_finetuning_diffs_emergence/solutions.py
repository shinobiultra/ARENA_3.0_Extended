# %%


import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from itertools import product
chapter = "chapter17_training_dynamics"
section = "part3_finetuning_diffs_emergence"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part3_finetuning_diffs_emergence.tests as tests
import part3_finetuning_diffs_emergence.utils as utils
MAIN = __name__ == "__main__"
np.set_printoptions(precision=4, suppress=True)

# %%

def parameter_diff(before, after):
    if before.keys() != after.keys():
        raise ValueError("Checkpoint keys differ")
    if any(before[k].shape != after[k].shape for k in before):
        raise ValueError("Checkpoint shapes differ")
    return {k: after[k] - before[k] for k in before}


if MAIN:
    tests.test_parameter_diff(parameter_diff)

# %%

def relative_change(before, after):
    denom = np.linalg.norm(before)
    return float(np.linalg.norm(after-before)/denom) if denom else float("nan")


if MAIN:
    tests.test_relative_change(relative_change)

# %%

def activation_difference(before, after, before_ids, after_ids):
    if list(before_ids) != list(after_ids) or len(set(before_ids)) != len(before_ids):
        raise ValueError("Require matching unique ordered examples")
    if before.shape != after.shape or len(before_ids) != len(before):
        raise ValueError("Paired activation shape mismatch")
    return after-before


if MAIN:
    tests.test_activation_difference(activation_difference)

# %%

if MAIN:
    inputs = np.array(list(product([-1.,1.],repeat=3)))
    a,b,c = inputs.T
    targets = a*b
    base_hidden = np.column_stack([a,b,.25*a*b,c])
    late_hidden = np.column_stack([a,b,a*b,c])
    example_ids = [f"{int(x):+d}/{int(y):+d}/{int(z):+d}" for x,y,z in inputs]
    delta_hidden = activation_difference(base_hidden,late_hidden,example_ids,example_ids)
    print("input         target   delta(product feature)")
    for eid,y,d in zip(example_ids,targets,delta_hidden[:,2]):
        print(eid, f"{y:+.0f}", f"{d:+.2f}")

# %%

def paired_stack(before, after):
    if before.shape != after.shape:
        raise ValueError("Paired activations must have equal shapes")
    return np.concatenate([before,after],axis=1)


if MAIN:
    tests.test_paired_stack(paired_stack)

# %%

def soft_threshold(x, penalty):
    if penalty < 0:
        raise ValueError("Penalty must be nonnegative")
    return np.sign(x)*np.maximum(np.abs(x)-penalty,0)


if MAIN:
    tests.test_soft_threshold(soft_threshold)

# %%

def infer_codes(x, dictionary, penalty=.05, steps=200):
    lipschitz = np.linalg.norm(dictionary,ord=2)**2
    z = np.zeros((len(x),len(dictionary)))
    if lipschitz == 0:
        return z
    eta = 1/lipschitz
    for _ in range(steps):
        grad = (z@dictionary-x)@dictionary.T
        z = soft_threshold(z-eta*grad, eta*penalty)
    return z


if MAIN:
    tests.test_infer_codes(infer_codes)

# %%

def reconstruct_pair(codes, dictionary):
    joint = codes@dictionary
    if joint.shape[1] % 2:
        raise ValueError("Paired feature blocks must have equal width")
    return tuple(np.split(joint,2,axis=1))


if MAIN:
    tests.test_reconstruct_pair(reconstruct_pair)

# %%

if MAIN:
    joint = paired_stack(base_hidden,late_hidden)
    dictionary = np.concatenate([np.diag([1,1,.25,1]), np.eye(4)],axis=1)
    codes = infer_codes(joint,dictionary,penalty=.05)
    rec0,rec1 = reconstruct_pair(codes,dictionary)
    wrong_joint = paired_stack(base_hidden,late_hidden[::-1])
    wrong_codes = infer_codes(wrong_joint,dictionary,penalty=.05)
    print("paired reconstruction MSE",round(float(np.mean((codes@dictionary-joint)**2)),6))
    print("wrong-pair reconstruction MSE",round(float(np.mean((wrong_codes@dictionary-wrong_joint)**2)),6))
    fig,axes=plt.subplots(1,2,figsize=(10,3))
    for ax,arr,title in zip(axes,[codes@dictionary-joint,wrong_codes@dictionary-wrong_joint],["Aligned pairs residual", "Reversed rows control residual"]):
        im=ax.imshow(arr,vmin=-1,vmax=1,cmap="coolwarm",aspect="auto")
        ax.set(title=title,xlabel="Before features | after features",ylabel="Ordered finite input")
    fig.colorbar(im,ax=list(axes),label="Reconstruction residual")
    plt.show()

# %%

def signed_margins(hidden, readout, targets):
    if not np.isin(targets,[-1,1]).all():
        raise ValueError("Use signed labels")
    return targets*(hidden@readout)


if MAIN:
    tests.test_signed_margins(signed_margins)

# %%

def capability_accuracy(margins):
    return float(np.mean(np.asarray(margins)>0))


if MAIN:
    tests.test_capability_accuracy(capability_accuracy)

# %%

def threshold_crossing(coordinates, accuracies, threshold=.9):
    hits=np.flatnonzero(np.asarray(accuracies)>=threshold)
    return coordinates[int(hits[0])] if len(hits) else None


if MAIN:
    tests.test_threshold_crossing(threshold_crossing)

# %%

if MAIN:
    coordinates = np.linspace(0,1,21)
    history, margin_history = [], []
    for g in coordinates:
        hidden=np.column_stack([a,b,(.25+.75*g)*a*b,c])
        readout=np.array([.4,.4,2*g,.15])
        margins=signed_margins(hidden,readout,targets)
        history.append(capability_accuracy(margins));margin_history.append(margins)
    margin_history=np.array(margin_history)
    print("accuracy at g=0,.25,.5,.75,1:",np.array(history)[[0,5,10,15,20]])
    print("first coordinate at accuracy >= .9:",threshold_crossing(coordinates,history))
    fig,axes=plt.subplots(1,2,figsize=(10,3))
    axes[0].plot(coordinates,margin_history,alpha=.6)
    axes[0].axhline(0,color="black",ls="--",label="Decision boundary")
    axes[0].set(xlabel="Chosen model coordinate g",ylabel="Signed logit margin",title="Smooth score changes");axes[0].legend()
    axes[1].step(coordinates,history,where="post",label="Product-task accuracy")
    axes[1].axhline(.5,color="gray",ls="--",label="Balanced constant baseline")
    axes[1].set(xlabel="Chosen model coordinate g",ylabel="Finite-domain accuracy",title="Discrete capability score");axes[1].legend()
    utils.finish_figure(fig)

# %%

def component_patch(recipient, donor, component):
    patched=recipient.copy()
    patched[:,component]=donor[:,component]
    return patched.sum(axis=1)


if MAIN:
    tests.test_component_patch(component_patch)

# %%

def patch_effects(early, late, targets):
    clean=capability_accuracy(targets*late.sum(axis=1))
    return np.array([clean-capability_accuracy(targets*component_patch(late,early,j)) for j in range(late.shape[1])])


if MAIN:
    tests.test_patch_effects(patch_effects)

# %%

if MAIN:
    early_readout=np.array([.4,.4,0.,.15]); late_readout=np.array([.4,.4,2.,.15])
    early_contrib=base_hidden*early_readout;late_contrib=late_hidden*late_readout
    effects=patch_effects(early_contrib,late_contrib,targets)
    print("necessity accuracy losses [a,b,product,nuisance]:",effects)
    print("late accuracy:",capability_accuracy(targets*late_contrib.sum(axis=1)))
    fig,axes=plt.subplots(1,2,figsize=(11,3))
    axes[0].bar(["a","b","ab","c control"],effects)
    axes[0].set(xlabel="Replaced late component",ylabel="Accuracy drop",title="One-component replacement")
    axes[1].bar(["activation ab","weight ab","both ab","nuisance"],[
     capability_accuracy(signed_margins(late_hidden,late_readout,targets))-capability_accuracy(signed_margins(base_hidden,late_readout,targets)),
     capability_accuracy(signed_margins(late_hidden,late_readout,targets))-capability_accuracy(signed_margins(late_hidden,early_readout,targets)),effects[2],effects[3]])
    axes[1].set(xlabel="Early values restored in late context",ylabel="Accuracy drop",title="Activation and readout are distinct interventions")
    axes[1].tick_params(axis="x",rotation=15)
    utils.finish_figure(fig)

# %%

if MAIN:
    nuisance_weight=1.5
    play_early=early_contrib.copy();play_late=late_contrib.copy()
    play_early[:,3]=c*nuisance_weight;play_late[:,3]=c*nuisance_weight
    print("changed-condition late accuracy",capability_accuracy(targets*play_late.sum(axis=1)))
    print("changed-condition patch losses",patch_effects(play_early,play_late,targets))

# %%

if MAIN:
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking

    quiz = Quiz({
        "Q1": Interval("d", points=3),
        "Q2": Interval("a", points=4),
        "Q3": Interval("e", points=5),
        "Q4": Interval("c", points=5),
        "Q5": Ranking("B < C < A"),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    tie_credit = 0.0
    play_quiet = late_contrib.copy()
    play_quiet[:, 3] = 0
    play_margins = targets * component_patch(play_quiet, early_contrib, 2)
    print("Patched margins:", play_margins)
    play_score = capability_accuracy(play_margins) + tie_credit * np.mean(play_margins == 0)
    print("Accuracy drop:", capability_accuracy(targets * play_quiet.sum(axis=1)) - play_score)

# %%

if MAIN:
    def quiz_hidden(g):
        return np.column_stack([a, b, (.25 + .75 * g) * targets, c])


    def quiz_readout(g):
        return np.array([.4, .4, 2 * g, .15])


    # Q1. Keep the path fixed and change the observation grid.
    coarse_g = np.linspace(0, 1, 6)
    coarse_margins = np.array([signed_margins(quiz_hidden(g), quiz_readout(g), targets) for g in coarse_g])
    coarse_acc = [capability_accuracy(m) for m in coarse_margins]
    q1 = threshold_crossing(coarse_g, coarse_acc)
    print("Q1  Accuracy:", coarse_acc, "  Worst margin:", coarse_margins.min(axis=1), "  First pass:", q1)

    # Q2. Compare the two dictionaries on the very same pairings.
    def quiz_mse(pair, axes):
        z = infer_codes(pair, axes, penalty=.05)
        return float(np.mean((z @ axes - pair) ** 2))


    quiz_pairs = [paired_stack(base_hidden, h) for h in (late_hidden, late_hidden[::-1])]
    mse_shared = [quiz_mse(pair, dictionary) for pair in quiz_pairs]
    mse_separate = [quiz_mse(pair, np.eye(8)) for pair in quiz_pairs]
    q2 = mse_separate[1]
    for label, pair in [("Shared", mse_shared), ("Separate", mse_separate)]:
        print(f"Q2  {label} axes, aligned MSE {pair[0]:.6f}, reversed MSE {pair[1]:.6f}")

    # Q3. The two nuisance columns are still identical, but now both are silent.
    quiet_early, quiet_late = early_contrib.copy(), late_contrib.copy()
    quiet_early[:, 3] = quiet_late[:, 3] = 0
    q3 = patch_effects(quiet_early, quiet_late, targets)[2]
    quiet_margins = targets * component_patch(quiet_late, quiet_early, 2)
    print(f"Q3  {int((quiet_margins > 0).sum())} correct, {int((quiet_margins == 0).sum())} ties after swap, drop {q3:.3f}")

    # Q4. Cross hidden states (rows) with readouts (columns) on the first input.
    crossed = np.array([
        [signed_margins(quiz_hidden(h), quiz_readout(w), targets)[0] for w in (.2, .8)]
        for h in (.2, .8)
    ])
    joint_gain = crossed[1, 1] - crossed[0, 0]
    separate_gain = (crossed[1, 0] - crossed[0, 0]) + (crossed[0, 1] - crossed[0, 0])
    q4 = (joint_gain - separate_gain) / joint_gain
    print("Q4  Signed margins by hidden state and readout:\n", crossed)
    print(f"    Joint gain {joint_gain:.2f}, separate gains sum to {separate_gain:.2f}, fraction missed {q4:.3f}")

    # Q5. Check every clean score before attributing the accuracy drop.
    split_early = np.column_stack([early_contrib, np.zeros(len(targets))])
    drops = {}
    for name, share in {"A": 2., "B": 1., "C": 1.5}.items():
        split_late = np.column_stack([late_contrib, (2 - share) * targets])
        split_late[:, 2] = share * targets
        np.testing.assert_allclose(split_late.sum(axis=1), late_contrib.sum(axis=1))
        drops[name] = float(patch_effects(split_early, split_late, targets)[2])
    print("Q5  Accuracy drops:", drops)

    blue, amber, grey = "#18629b", "#bb5019", "#64748b"
    fig, panels = plt.subplot_mosaic([["grid", "grid", "pair"], ["quiet", "cross", "split"]],
                                    figsize=(13, 7), layout="constrained")
    ax = panels["grid"]
    ax.step(coordinates, history, where="post", color=blue, label="21 checkpoints")
    ax.step(coarse_g, coarse_acc, where="post", marker="o", color=amber, label="6 checkpoints")
    ax.axhline(.9, color=grey, ls="--", label="90% threshold")
    ax.set(title="Q1 · Same path, different sampling", xlabel="Checkpoint coordinate g", ylabel="Accuracy on eight inputs")
    ax.legend(loc="lower right")

    ax = panels["pair"]
    for offset, vals, color, name in [(-.18, mse_shared, blue, "Shared"), (.18, mse_separate, amber, "Separate")]:
        ax.bar(np.arange(2) + offset, vals, width=.36, color=color, label=name)
    ax.set_xticks([0, 1], ["Aligned", "Reversed"])
    ax.set(title="Q2 · When does pairing matter?", xlabel="Late rows", ylabel="MSE (log scale)", yscale="log", ylim=(1e-4, 2))
    ax.legend(loc="upper left")

    ax = panels["quiet"]
    bars = ax.bar(["0.15", "0"], [effects[2], q3], color=[blue, amber])
    ax.bar_label(bars, fmt="%.2f")
    ax.set(title="Q3 · Silencing the nuisance sign", xlabel="Nuisance weight", ylabel="Accuracy drop", ylim=(0, 1))

    ax = panels["cross"]
    ax.imshow(crossed, cmap="RdBu", vmin=-.8, vmax=.8, aspect="auto")
    for (i, j), margin in np.ndenumerate(crossed):
        ax.text(j, i, f"{margin:+.2f}", ha="center", va="center", fontsize=13,
                color="white" if abs(margin) > .55 else "black")
    ax.set_xticks([0, 1], ["Early", "Late"])
    ax.set_yticks([0, 1], ["Early", "Late"])
    ax.set(title="Q4 · Signed margin for (−1, −1, −1)", xlabel="Readout", ylabel="Hidden state")

    ax = panels["split"]
    bars = ax.bar(["A · 0", "B · 1", "C · 0.5"], list(drops.values()), color=blue)
    ax.bar_label(bars, fmt="%.2f")
    ax.set(title="Q5 · Split the same contribution", xlabel="Run and surviving product weight",
           ylabel="Accuracy drop", ylim=(0, .65))
    plt.show()

    for name, value, edges in [
        ("Q1", q1, [.40, .60, .75, .90]),
        ("Q2", q2, [.01, .10, .40, .70]),
        ("Q3", q3, [.10, .30, .45, .70]),
        ("Q4", q4, [.15, .35, .55, .80]),
    ]:
        assert np.isfinite(value) and "abcde"[sum(value >= edge for edge in edges)] == quiz.questions[name].key, name
    ordering = Ranking.from_values(drops, eps=.01)
    assert ordering.grade(quiz.questions["Q5"].key_text)[0] == ordering.out_of, "Q5"
    print("The written key matches these runs.")

# %%
