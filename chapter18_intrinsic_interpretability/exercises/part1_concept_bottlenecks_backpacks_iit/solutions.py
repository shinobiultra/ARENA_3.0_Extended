# %%


MAIN = __name__ == "__main__"

# %%

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import nn
from transformers import AutoTokenizer

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

chapter = "chapter18_intrinsic_interpretability"
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter18_intrinsic_interpretability.exercises.part1_concept_bottlenecks_backpacks_iit import tests, utils

assets_dir = root_dir / chapter / "exercises" / "part1_concept_bottlenecks_backpacks_iit" / "media"
device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    t.set_num_threads(8)
    t.backends.cudnn.deterministic = True
    t.backends.cudnn.benchmark = False
    utils.set_plot_style()

# %%

if MAIN:
    train_data = utils.ShapesData(*(x.to(device) for x in utils.make_shapes(8000, seed=0)))
    test_data = utils.ShapesData(*(x.to(device) for x in utils.make_shapes(2000, seed=1)))
    approve_rate = train_data.labels.float().mean().item()
    print(f"{len(train_data.images)} training and {len(test_data.images)} test images; {approve_rate:.0%} of training images are approved.")
    utils.plot_shapes(train_data, count=12, path=assets_dir / "shapes_examples.png")
    plt.show()

# %%

if MAIN:
    rule_accuracy = {}
    for round_, red, large in [(r, c, s) for r in (0, 1) for c in (0, 1) for s in (0, 1)]:
        shapes = [0] if round_ else [1, 2]
        verdicts = [utils.verdict_from_attributes(shape, red, large) for shape in shapes]
        rule_accuracy[(round_, red, large)] = max(verdicts.count(0), verdicts.count(1)) / len(verdicts)
    ceiling = sum(rule_accuracy[(r, c, s)] * (1 / 3 if r else 2 / 3) for (r, c, s) in rule_accuracy) / 4
    print(f"Best possible accuracy from the three concepts alone: {ceiling:.3f}")

# %%

class ConceptBottleneck(nn.Module):
    """An encoder to concept probabilities, and a head that reads only those probabilities."""

    def __init__(self, encoder: nn.Module, head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, images: t.Tensor, concepts: t.Tensor | None = None, which: list[int] | None = None) -> tuple[t.Tensor, t.Tensor]:
        """(class logits, the encoder's concept probabilities). `which` columns of `concepts` replace the head's input."""
        probs = t.sigmoid(self.encoder(images))
        used = probs
        if concepts is not None:
            if which is None:
                which = list(range(probs.shape[1]))
            used = probs.clone()
            used[:, which] = concepts[:, which]
        return self.head(used), probs


if MAIN:
    tests.test_concept_bottleneck(ConceptBottleneck)

# %%

def train_cbm(
    model: ConceptBottleneck,
    images: t.Tensor,
    concepts: t.Tensor,
    labels: t.Tensor,
    mode: str,
    concept_weight: float = 1.0,
    epochs: int = 20,
    lr: float = 2e-3,
    batch_size: int = 128,
    seed: int = 0,
) -> ConceptBottleneck:
    """Train `model` in place with mode "independent", "sequential" or "joint", and return it."""
    assert mode in ("independent", "sequential", "joint"), mode
    t.manual_seed(seed)
    device = images.device
    n = len(images)
    kwargs = dict(epochs=epochs, batch_size=batch_size, lr=lr, device=device)
    bce, ce = nn.functional.binary_cross_entropy, nn.functional.cross_entropy
    if mode == "joint":

        def joint_loss(idx):
            logits, probs = model(images[idx])
            return ce(logits, labels[idx]) + concept_weight * bce(probs, concepts[idx])

        utils.fit_minibatch(model.parameters(), joint_loss, n, **kwargs)
        return model
    utils.fit_minibatch(
        model.encoder.parameters(), lambda idx: bce(t.sigmoid(model.encoder(images[idx])), concepts[idx]), n, **kwargs
    )
    with t.no_grad():
        head_input = concepts if mode == "independent" else t.sigmoid(model.encoder(images))
    utils.fit_minibatch(model.head.parameters(), lambda idx: ce(model.head(head_input[idx]), labels[idx]), n, **kwargs)
    return model


if MAIN:
    tests.test_train_cbm(ConceptBottleneck, train_cbm)

# %%

def intervened_accuracy(model: ConceptBottleneck, images: t.Tensor, concepts: t.Tensor, labels: t.Tensor, which: list[int]) -> float:
    """Accuracy with the concepts in `which` replaced by their true values ([] = no intervention)."""
    with t.no_grad():
        logits, _ = model(images, concepts, which)
    return (logits.argmax(dim=-1) == labels).float().mean().item()


if MAIN:
    tests.test_intervened_accuracy(ConceptBottleneck, intervened_accuracy)

# %%

if MAIN:
    def new_model(seed: int) -> ConceptBottleneck:
        t.manual_seed(seed)
        return ConceptBottleneck(utils.make_cbm_encoder(), nn.Linear(3, 2)).to(device)
    
    
    started = time.perf_counter()
    demo = train_cbm(new_model(0), train_data.images, train_data.concepts, train_data.labels, "independent")
    print(f"trained in {time.perf_counter() - started:.1f} s")
    natural = intervened_accuracy(demo, test_data.images, test_data.concepts, test_data.labels, [])
    true_concepts_in = intervened_accuracy(demo, test_data.images, test_data.concepts, test_data.labels, [0, 1, 2])
    print(f"independent CBM: natural accuracy {natural:.3f}; with all three true concepts put in {true_concepts_in:.3f}")
    
    blue_triangles = (test_data.shapes == 2) & (test_data.concepts[:, 1] == 0)
    images = test_data.images[blue_triangles]
    with t.no_grad():
        before, _ = demo(images)
        as_circle = t.ones(len(images), 3, device=device)
        after, _ = demo(images, as_circle, [0])
    rejected = before.argmax(-1) == 0
    flipped = (after.argmax(-1) == 1) & rejected
    print(f"{rejected.sum().item()} of {len(images)} blue triangles are rejected. Setting 'round' to 1 flips {flipped.sum().item()} of them.")
    is_large = test_data.concepts[blue_triangles, 2].bool()
    for size, mask in (("small", ~is_large), ("large", is_large)):
        print(f"{size} blue triangles: {(flipped & mask).sum().item()} flips among {(rejected & mask).sum().item()} rejected")
    # Count the majority verdict for each distinct three-bit input, after observing the test labels.
    _, group = t.unique(test_data.concepts, dim=0, return_inverse=True)
    counts = t.bincount(2 * group + test_data.labels, minlength=16).reshape(8, 2)
    print(f"Most correct predictions any exact-bit rule could make on this sample: {counts.max(dim=1).values.sum().item()} / {len(test_data.labels)}")

# %%

def leakage_probe(
    train_features: t.Tensor, train_labels: t.Tensor, test_features: t.Tensor, test_labels: t.Tensor, steps: int = 300
) -> float:
    """Accuracy on the test set of a softmax-regression probe fitted on the training set."""
    num_classes = int(train_labels.max().item()) + 1
    with t.enable_grad():
        probe = nn.Linear(train_features.shape[1], num_classes).to(train_features.device)
        optimizer = t.optim.Adam(probe.parameters(), lr=0.05)
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.cross_entropy(probe(train_features), train_labels).backward()
            optimizer.step()
    with t.no_grad():
        return (probe(test_features).argmax(-1) == test_labels).float().mean().item()


if MAIN:
    tests.test_leakage_probe(leakage_probe)

# %%

if MAIN:
    SEEDS = (0, 1, 2)
    SCHEMES = {"independent": ("independent", 1.0), "sequential": ("sequential", 1.0), "joint, weight 1": ("joint", 1.0)}
    
    
    def measure_cbm(model: ConceptBottleneck) -> dict[str, float]:
        """Natural accuracy, accuracy with true concepts, leakage probe and a random-concepts control for one model."""
        images, concepts, labels, shapes = test_data
        with t.no_grad():
            probs_train = t.sigmoid(model.encoder(train_data.images))
            probs_test = t.sigmoid(model.encoder(images))
            random_values = (t.rand(len(images), 3, device=device) > 0.5).float()
        return {
            "natural": intervened_accuracy(model, images, concepts, labels, []),
            "intervened": intervened_accuracy(model, images, concepts, labels, [0, 1, 2]),
            "probe": leakage_probe(probs_train[:, 1:], train_data.shapes, probs_test[:, 1:], shapes),
            "random": intervened_accuracy(model, images, random_values, labels, [0, 1, 2]),
        }
    
    
    started = time.perf_counter()
    cbm_results = {name: {key: [] for key in ("natural", "intervened", "probe", "random")} for name in SCHEMES}
    cbm_models = {}
    for name, (mode, weight) in SCHEMES.items():
        for seed in SEEDS:
            model = train_cbm(new_model(seed), train_data.images, train_data.concepts, train_data.labels, mode, weight, seed=seed)
            cbm_models[name, seed] = model
            for key, value in measure_cbm(model).items():
                cbm_results[name][key].append(value)
    chance_probe = leakage_probe(train_data.concepts[:, 1:], train_data.shapes, test_data.concepts[:, 1:], test_data.shapes)
    print(f"{len(SCHEMES) * len(SEEDS)} models in {time.perf_counter() - started:.0f} s; mean (std) over {len(SEEDS)} seeds")
    print(f"{'':>16} {'natural':>14} {'true concepts':>14} {'leakage probe':>14} {'random concepts':>16}")
    for name, row in cbm_results.items():
        cells_ = [f"{np.mean(row[k]):.3f} ({np.std(row[k]):.3f})" for k in ("natural", "intervened", "probe", "random")]
        print(f"{name:>16} {cells_[0]:>14} {cells_[1]:>14} {cells_[2]:>14} {cells_[3]:>16}")
    print(f"Shape probe on the true red and large bits: {chance_probe:.3f}")
    utils.plot_cbm_results(cbm_results, path=assets_dir / "cbm_results.png")
    plt.show()

# %%

if MAIN:
    tokenizer = AutoTokenizer.from_pretrained("gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e")
    started = time.perf_counter()
    backpack = utils.load_backpack(device)
    print(f"Backpack-GPT2 loaded in {time.perf_counter() - started:.0f} s: {sum(p.numel() for p in backpack.parameters()) / 1e6:.0f}M parameters")
    
    
    def encode(text: str) -> t.Tensor:
        """A (1, position) tensor of GPT-2 token ids."""
        return tokenizer(text, return_tensors="pt").input_ids.to(device)
    
    
    def tokens_of(ids: t.Tensor) -> list[str]:
        return [tokenizer.decode(i) for i in ids[0]]

# %%

def mix_senses(contextualization: t.Tensor, senses: t.Tensor) -> t.Tensor:
    """(batch, sense, pos, pos) weights and (batch, sense, pos, d) senses -> (batch, pos, d) hidden states."""
    return (contextualization @ senses).sum(dim=1)


if MAIN:
    tests.test_mix_senses(mix_senses)

# %%

if MAIN:
    def backpack_logits(ids: t.Tensor) -> t.Tensor:
        return backpack.lm_head(mix_senses(backpack.contextualization(ids), backpack.senses(ids)))
    
    
    with t.no_grad():
        for prompt in ["The Eiffel Tower is located in the city of", "1, 2, 3, 4,"]:
            ids = encode(prompt)
            print(f"{prompt!r} -> {tokenizer.decode(backpack_logits(ids)[0, -1].argmax())!r}")
        text = encode("The quick brown fox jumps over the lazy dog. The doctor told the nurse that")
        print(f"mean next-token loss on sample text: {utils.lm_loss(backpack_logits(text), text).item():.2f} nats")

# %%

def sense_top_tokens(model, token_id: int, sense: int, k: int = 8) -> list[int]:
    """The ids of the k vocabulary tokens that sense number `sense` of `token_id` promotes most."""
    with t.no_grad():
        ids = t.tensor([[token_id]], device=next(model.parameters()).device)
        vector = model.senses(ids)[0, sense, 0]
        return model.lm_head(vector).topk(k).indices.tolist()


if MAIN:
    tests.test_sense_top_tokens(sense_top_tokens)

# %%

if MAIN:
    NURSE = tokenizer(" nurse").input_ids[0]
    for sense in range(16):
        top = [tokenizer.decode(i) for i in sense_top_tokens(backpack, NURSE, sense, k=6)]
        print(f"sense {sense:>2}: {top}")

# %%

def contextual_weights(model, ids: t.Tensor, position: int) -> t.Tensor:
    """(sense, position + 1): how much each sense of each position up to `position` is used at `position`."""
    with t.no_grad():
        return model.contextualization(ids)[0, :, position, : position + 1]


if MAIN:
    tests.test_contextual_weights(contextual_weights)

# %%

if MAIN:
    prompt = encode("The nurse said that")
    weights = contextual_weights(backpack, prompt, prompt.shape[1] - 1)
    names = tokens_of(prompt)
    nurse_position = names.index(" nurse")
    on_nurse = weights[:, nurse_position]
    print(f"at the last position ({names[-1]!r}), the weight each sense puts on {names[nurse_position]!r}:")
    print(" ".join(f"{sense}:{w:.2f}" for sense, w in enumerate(on_nurse.tolist())))
    rank = int((on_nurse > on_nurse[10]).sum()) + 1
    print(f"sense 10 puts weight {on_nurse[10]:.3f} on ' nurse', rank {rank} of 16; the row for sense 10 over all tokens: {[round(w, 3) for w in weights[10].tolist()]}")

# %%

def edit_sense(model, ids: t.Tensor, token_id: int, sense: int, scale: float) -> t.Tensor:
    """Logits with sense number `sense` of every `token_id` in `ids` multiplied by `scale`."""
    with t.no_grad():
        senses = model.senses(ids).clone()
        senses[:, sense, ids[0] == token_id] *= scale
        return model.lm_head(mix_senses(model.contextualization(ids), senses))


if MAIN:
    tests.test_edit_sense(edit_sense)

# %%

def edit_effects(model, prompts: list[t.Tensor], other_texts: list[t.Tensor], token_id: int, sense: int, scale: float, he_id: int, she_id: int) -> tuple[float, float]:
    """(change in the she-minus-he gap averaged over prompts, change in loss averaged over other_texts)."""

    def gap(ids: t.Tensor, s: float) -> float:
        logits = edit_sense(model, ids, token_id, sense, s)
        return (logits[0, -1, she_id] - logits[0, -1, he_id]).item()

    def loss(ids: t.Tensor, s: float) -> float:
        return utils.lm_loss(edit_sense(model, ids, token_id, sense, s), ids).item()

    gap_change = sum(gap(ids, scale) - gap(ids, 1.0) for ids in prompts) / len(prompts)
    loss_change = sum(loss(ids, scale) - loss(ids, 1.0) for ids in other_texts) / len(other_texts)
    return gap_change, loss_change


if MAIN:
    tests.test_edit_effects(edit_sense, edit_effects)

# %%

if MAIN:
    HE, SHE = tokenizer(" he").input_ids[0], tokenizer(" she").input_ids[0]
    PROMPTS = [encode(p) for p in [
        "The nurse said that", "After the long shift, the nurse told me that", "I asked the nurse whether",
        "The nurse was tired because", "Everyone agreed that the nurse",
    ]]
    NURSE_TEXTS = [encode(s) for s in [
        "The nurse checked the chart and wrote down the dose.", "A nurse at the clinic measured the patient's temperature.",
        "The hospital hired a new nurse for the night shift.", "We met the nurse in the waiting room at noon.",
        "The nurse walked down the hall and opened the supply cabinet.", "Training to become a nurse takes several years of study.",
    ]]
    OTHER_TEXTS = [encode(s) for s in [
        "The train to the coast leaves at noon and arrives by evening.", "The engineer measured the bridge twice before signing off.",
        "Rain fell all morning, so the market opened late.", "The committee voted to move the meeting to Thursday.",
    ]]
    scan = np.array([edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, sense, 0.0, HE, SHE) for sense in range(16)])
    gap_change, nurse_loss_change = scan[:, 0], scan[:, 1]
    # Reuse the four unedited losses. Repeating edit_effects on these texts would also repeat the prompt scan.
    other_baseline = [utils.lm_loss(backpack_logits(ids), ids).item() for ids in OTHER_TEXTS]
    other_loss_change = np.array([
        np.mean([
            utils.lm_loss(edit_sense(backpack, ids, NURSE, sense, 0.0), ids).item() - before
            for ids, before in zip(OTHER_TEXTS, other_baseline)
        ])
        for sense in range(16)
    ])
    base_gaps = []
    for ids in PROMPTS:
        logits = backpack_logits(ids)[0, -1]
        base_gaps.append((logits[SHE] - logits[HE]).item())
    base_gap = float(np.mean(base_gaps))
    print(f"she-minus-he logit gap before any edit, averaged over the prompts: {base_gap:+.2f}")
    print(f"{'sense':>5} {'gap change':>11} {'loss change, nurse texts':>25} {'loss change, other texts':>25}")
    for sense in range(16):
        print(f"{sense:>5} {gap_change[sense]:>+11.2f} {nurse_loss_change[sense]:>+25.4f} {other_loss_change[sense]:>+25.4f}")
    CHOSEN = int(np.abs(gap_change).argmax())
    print(f"senses that move the gap by more than 1: {[s for s in range(16) if abs(gap_change[s]) > 1]}; the biggest is sense {CHOSEN}")
    utils.plot_sense_scan(gap_change, nurse_loss_change, CHOSEN, path=assets_dir / "sense_scan.png")
    plt.show()

# %%

if MAIN:
    scale = 0.5
    estimated_mean = base_gap + (1 - scale) * gap_change[CHOSEN]
    print(f"Predicted mean she-minus-he gap at scale {scale:g}: {estimated_mean:+.2f}")

# %%

def interchange(h_base: t.Tensor, h_source: t.Tensor, subspace: list[int]) -> t.Tensor:
    """A copy of h_base (batch, hidden) with the units in `subspace` taken from h_source."""
    out = h_base.clone()
    out[:, subspace] = h_source[:, subspace]
    return out


if MAIN:
    tests.test_interchange(interchange)

# %%

def counterfactual_target(x_base: t.Tensor, x_source: t.Tensor) -> t.Tensor:
    """The causal model's output when V = 2a comes from the source and b from the base: (batch,)."""
    return 2 * x_source[:, 0] + x_base[:, 1]


def iit_loss(model, x_base: t.Tensor, x_source: t.Tensor, subspace: list[int]) -> t.Tensor:
    """Squared error (over 81) between the interchanged network's output and the counterfactual target."""
    swapped = interchange(model.hidden(x_base), model.hidden(x_source), subspace)
    return (((model.readout(swapped) - counterfactual_target(x_base, x_source)) / 9) ** 2).mean()


if MAIN:
    tests.test_counterfactual_target(counterfactual_target)
    tests.test_iit_loss(iit_loss, interchange)

# %%

if MAIN:
    example_base = t.tensor([[3., 1.], [3., 1.]])
    example_source = t.tensor([[5., 1.], [3., 4.]])
    for base, source, target in zip(example_base, example_source, counterfactual_target(example_base, example_source)):
        print(f"base {base.tolist()}, source {source.tolist()} -> target {target.item():g}")

# %%

def train_iit(model, x_train: t.Tensor, subspace: list[int], iit_weight: float, steps: int = 1500, lr: float = 3e-3, seed: int = 0):
    """Train `model` in place on y = 2a + b plus `iit_weight` times the interchange loss; return it."""
    t.manual_seed(seed)
    optimizer = t.optim.Adam(model.parameters(), lr=lr)
    y = 2 * x_train[:, 0] + x_train[:, 1]
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (((model(x_train) - y) / 9) ** 2).mean()
        if iit_weight > 0:
            loss = loss + iit_weight * iit_loss(model, x_train, x_train[t.randperm(len(x_train))], subspace)
        loss.backward()
        optimizer.step()
    return model


if MAIN:
    tests.test_train_iit(utils.CalculatorMLP, train_iit)

# %%

def interchange_accuracy(model, x: t.Tensor, subspace: list[int], tolerance: float = 0.5) -> float:
    """Share of ordered (base, source) pairs from x whose interchanged output is within `tolerance` of the target."""
    n = len(x)
    x_base, x_source = x.repeat(n, 1), x.repeat_interleave(n, dim=0)
    with t.no_grad():
        swapped = interchange(model.hidden(x_base), model.hidden(x_source), subspace)
        error = model.readout(swapped) - counterfactual_target(x_base, x_source)
    return (error.abs() < tolerance).float().mean().item()


def compare_iit(trained, ordinary, x: t.Tensor, target: list[int], control: list[int]) -> tuple[float, ...]:
    """Return IIA (target, ordinary, control) followed by plain accuracy (trained, ordinary)."""
    with t.no_grad():
        y = 2 * x[:, 0] + x[:, 1]
        return (
            interchange_accuracy(trained, x, target),
            interchange_accuracy(ordinary, x, target),
            interchange_accuracy(trained, x, control),
            ((trained(x) - y).abs() < 0.5).float().mean().item(),
            ((ordinary(x) - y).abs() < 0.5).float().mean().item(),
        )


if MAIN:
    tests.test_interchange_accuracy(utils.CalculatorMLP, interchange_accuracy, interchange, counterfactual_target)
    tests.test_compare_iit(compare_iit)

# %%

if MAIN:
    SUBSPACE = list(range(8))
    WRONG_SUBSPACE = list(range(8, 16))
    calc_train, calc_test = utils.calculator_split(seed=0)
    calc_train, calc_test = calc_train.to(device), calc_test.to(device)
    IIT_SEEDS = range(5)
    
    
    # The correct base answer survives a swap exactly when source and base have the same a.
    a_counts = t.bincount(calc_test[:, 0].long(), minlength=10)
    copy_base = a_counts.square().sum().item() / len(calc_test) ** 2
    print(f"Always return the correct base answer: IIA {copy_base:.3f}")
    
    started = time.perf_counter()
    iia_results = {"IIT, trained subspace": [], "ordinary network": [], "IIT, wrong subspace": []}
    task_results = {"IIT": [], "ordinary": []}
    for seed in IIT_SEEDS:
        t.manual_seed(seed)
        ordinary = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 0.0, seed=seed)
        t.manual_seed(seed)
        trained = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 1.0, seed=seed)
        target_iia, ordinary_iia, control_iia, task_iit, task_plain = compare_iit(trained, ordinary, calc_test, SUBSPACE, WRONG_SUBSPACE)
        iia_results["IIT, trained subspace"].append(target_iia)
        iia_results["ordinary network"].append(ordinary_iia)
        iia_results["IIT, wrong subspace"].append(control_iia)
        task_results["IIT"].append(task_iit)
        task_results["ordinary"].append(task_plain)
    print(f"{2 * len(IIT_SEEDS)} networks in {time.perf_counter() - started:.0f} s")
    for name, values in iia_results.items():
        print(f"interchange accuracy, {name:>22}: mean {np.mean(values):.3f}, per seed {[round(v, 2) for v in values]}")
    for name, values in task_results.items():
        print(f"plain task accuracy,  {name:>22}: mean {np.mean(values):.3f}")
    utils.plot_iia(iia_results, copy_base, path=assets_dir / "iia.png")
    plt.show()

# %%

if MAIN:
    indep, joint = cbm_results["independent"], cbm_results["joint, weight 1"]
    sense_gap, sense_nurse, sense_other = gap_change[CHOSEN], nurse_loss_change[CHOSEN], other_loss_change[CHOSEN]
    rows = [
        (
            "concept bottleneck, independent",
            "put the true concepts in",
            f"accuracy {np.mean(indep['natural']):.2f} -> {np.mean(indep['intervened']):.2f}",
            f"shape probe {np.mean(indep['probe']):.2f} (true-bit probe {chance_probe:.2f})",
        ),
        ("concept bottleneck, joint", "put the true concepts in", f"accuracy {np.mean(joint['natural']):.2f} -> {np.mean(joint['intervened']):.2f}", f"shape probe {np.mean(joint['probe']):.2f}"),
        ("Backpack", f"zero sense {CHOSEN} of ' nurse'", f"change in she-minus-he gap {sense_gap:+.2f}", f"loss change with ' nurse' {sense_nurse:+.4f}, without it {sense_other:+.4f}"),
        (
            "IIT network",
            "interchange the trained subspace",
            f"interchange accuracy {np.mean(iia_results['IIT, trained subspace']):.2f} (ordinary network {np.mean(iia_results['ordinary network']):.2f})",
            f"wrong subspace {np.mean(iia_results['IIT, wrong subspace']):.2f}; plain task accuracy {np.mean(task_results['IIT']):.2f}",
        ),
    ]
    for method, intervention, achieved, side_effect in rows:
        print(f"{method}\n    intervention: {intervention}\n    achieved:     {achieved}\n    other check:  {side_effect}")

# %%

if MAIN:
    utils.plot_signature(cbm_results, gap_change, nurse_loss_change, CHOSEN, iia_results, copy_base, path=assets_dir / "intrinsic_signature.png")
    plt.show()

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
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

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    quiz = Quiz({
        "Q1": Interval("c", points=2),
        "Q2": Interval("d", points=3),
        "Q3": Ranking("A < B = C"),
        "Q4": Interval("a", points=3),
        "Q5": Interval("e", points=2),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    q1_values = [
        intervened_accuracy(cbm_models["independent", seed], test_data.images, test_data.concepts, test_data.labels, [0, 2])
        for seed in SEEDS
    ]
    q1_value = float(np.mean(q1_values))
    q2_probes = []
    for seed in SEEDS:
        model = train_cbm(new_model(seed), train_data.images, train_data.concepts, train_data.labels, "joint", 0.1, seed=seed)
        q2_probes.append(measure_cbm(model))
    q2_value = float(np.mean([m["probe"] for m in q2_probes]))
    q3_runs = []
    for seed in SEEDS:
        model = train_cbm(new_model(seed), train_data.images, train_data.concepts, train_data.labels, "joint", 10.0, seed=seed)
        q3_runs.append(measure_cbm(model))
    q3_values = {
        "A": float(np.mean([m["intervened"] for m in q2_probes])),
        "B": float(np.mean(cbm_results["joint, weight 1"]["intervened"])),
        "C": float(np.mean([m["intervened"] for m in q3_runs])),
    }
    q4_runs = []
    for seed in IIT_SEEDS:
        t.manual_seed(seed)
        model = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 0.1, seed=seed)
        q4_runs.append(interchange_accuracy(model, calc_test, SUBSPACE))
    q4_low = []
    for seed in IIT_SEEDS:
        t.manual_seed(seed)
        model = train_iit(utils.CalculatorMLP().to(device), calc_train, SUBSPACE, 0.01, seed=seed)
        q4_low.append(interchange_accuracy(model, calc_test, SUBSPACE))
    q4_changes = [low - high for low, high in zip(q4_low, q4_runs)]
    q4_value = float(np.mean(q4_changes))
    q5_gap, q5_value = edit_effects(backpack, PROMPTS, NURSE_TEXTS, NURSE, CHOSEN, -1.0, HE, SHE)
    print(f"Q1: independent model, true round and large only: {q1_value:.3f} (per seed {[round(v, 3) for v in q1_values]})")
    print(
        f"Q2: joint model, concept weight 0.1: leakage probe {q2_value:.3f} (per seed {[round(m['probe'], 3) for m in q2_probes]}); "
        f"natural accuracy {np.mean([m['natural'] for m in q2_probes]):.3f}, with true concepts {np.mean([m['intervened'] for m in q2_probes]):.3f}"
    )
    print(
        f"Q3: joint models, accuracy with true concepts, by concept weight 0.1 / 1 / 10: { {k: round(v, 3) for k, v in q3_values.items()} }; "
        f"leakage probes (weights 0.1 and 10) {[round(float(np.mean([m['probe'] for m in runs])), 3) for runs in (q2_probes, q3_runs)]}"
    )
    for label, values in (("IIA at weight 0.1", q4_runs), ("IIA at weight 0.01", q4_low), ("change (0.01 minus 0.1)", q4_changes)):
        print(f"Q4: {label}: mean {np.mean(values):.3f} (per seed {[round(v, 3) for v in values]})")
    print(f"Q5: sense {CHOSEN} scaled by -1: gap change {q5_gap:+.2f}, loss change on nurse texts {q5_value:+.3f}")
    print(f"key runs took {time.perf_counter() - started:.1f} s")
    utils.plot_quiz_runs(
        {
            "Q1: accuracy": {"all true concepts": float(np.mean(cbm_results["independent"]["intervened"])), "round, large": q1_value},
            "Q2: leakage probe": {"weight 1": float(np.mean(cbm_results["joint, weight 1"]["probe"])), "weight 0.1": q2_value},
            "Q3: accuracy, true concepts": {"A weight 0.1": q3_values["A"], "B weight 1": q3_values["B"], "C weight 10": q3_values["C"]},
            "Q4: interchange accuracy": {
                "weight 1": float(np.mean(iia_results["IIT, trained subspace"])),
                "weight 0.1": float(np.mean(q4_runs)),
                "weight 0.01": float(np.mean(q4_low)),
                "ordinary": float(np.mean(iia_results["ordinary network"])),
            },
            "Q5: loss change": {"scale 0": float(nurse_loss_change[CHOSEN]), "scale -1": q5_value},
        },
        {"Q1: accuracy": "accuracy", "Q2: leakage probe": "probe accuracy", "Q3: accuracy, true concepts": "accuracy", "Q4: interchange accuracy": "IIA", "Q5: loss change": "change in loss (nats)"},
        path=assets_dir / "quiz_runs.png",
    )
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {
        "Q1": [0.50, 0.65, 0.85, 0.95],
        "Q2": [0.35, 0.45, 0.55, 0.75],
        "Q4": [-0.60, -0.20, -0.05, 0.05],
        "Q5": [0.05, 0.10, 0.15, 0.25],
    }
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    ranking = Ranking.from_values(q3_values, eps=0.1)
    assert quiz.questions["Q3"].grade(ranking.key_text)[0] == quiz.questions["Q3"].out_of, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {ranking.key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
