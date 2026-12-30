# %%


from __future__ import annotations

import sys
from collections import namedtuple
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

chapter = "chapter6_sparse_feature_methods"
section = "part4_transcoders"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_transcoders.tests as tests
import part4_transcoders.utils as utils
from part1_sae_variants.solutions import batchtopk_encode

MAIN = __name__ == "__main__"
LAYER = 8
device = "cuda" if t.cuda.is_available() else "cpu"

# %%

if MAIN:
    model, tokenizer = utils.load_gpt2(device)
    transcoder = utils.load_released_transcoder(LAYER, device)
    mlp = model.blocks[LAYER].mlp
    
    ordinary_text = utils.load_text(tokenizer, 256).to(device)
    mean_acts, mean_out = utils.mlp_averages(model, LAYER, ordinary_text)
    print(f"{mlp.W_out.shape[0]:,} neurons, {transcoder.W_dec.shape[0]:,} features")

# %%

def mlp_at(model, tokens):
    """What the MLP reads and writes at the last word of `tokens`. Two vectors of length 768."""
    names = [f"blocks.{LAYER}.ln2.hook_normalized", f"blocks.{LAYER}.hook_mlp_out"]
    with t.no_grad():
        _, cache = model.run_with_cache(tokens[None], names_filter=names, stop_at_layer=LAYER + 1)
    return cache[names[0]][0, -1], cache[names[1]][0, -1]


def next_word_probs(model, tokens, outputs):
    """Next-word probabilities, one row for each MLP output in `outputs`, written at the last word only."""

    def write(mlp_out, hook):
        mlp_out = mlp_out.clone()
        mlp_out[:, -1] = outputs
        return mlp_out

    with t.no_grad(), model.hooks(fwd_hooks=[(f"blocks.{LAYER}.hook_mlp_out", write)]):
        return model(tokens.expand(len(outputs), -1))[:, -1].softmax(-1)

# %%

def keep_features(x, transcoder, n=None):
    """The transcoder's output when only its `n` loudest features are on (None: all). `x` has shape (..., 768)."""
    acts = F.relu(x @ transcoder.W_enc + transcoder.b_enc)
    if n is None:
        return transcoder.b_dec + acts @ transcoder.W_dec
    loudness = acts * transcoder.W_dec.norm(dim=-1)
    keep = loudness.topk(n, dim=-1).indices
    kept = t.zeros_like(acts).scatter(-1, keep, acts.gather(-1, keep))
    return transcoder.b_dec + kept @ transcoder.W_dec

# %%

if MAIN:
    licence_tokens = utils.licence_line(tokenizer).to(device)
    print("..." + tokenizer.decode(licence_tokens[-26:].tolist()))
    
    x, y = mlp_at(model, licence_tokens)
    outputs = {"the real MLP": y, "its average": mean_out, "one feature": keep_features(x, transcoder, 1)}
    probs = next_word_probs(model, licence_tokens, t.stack(list(outputs.values())))
    utils.print_next_words(tokenizer, list(outputs), probs)

# %%

def keep_neurons(acts, mean_acts, W_out, mean_out, n):
    """The MLP's output when only its `n` loudest neurons differ from their average. Shape (..., 768)."""
    difference = acts - mean_acts
    loudness = difference.abs() * W_out.norm(dim=-1)
    keep = loudness.topk(n, dim=-1).indices
    kept = t.zeros_like(difference).scatter(-1, keep, difference.gather(-1, keep))
    return mean_out + kept @ W_out


if MAIN:
    tests.test_keep_neurons(keep_neurons)

# %%

if MAIN:
    COUNTS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    
    
    def neuron_ladder(tokens, word):
        """Probability of `word` when only the n loudest neurons are kept, for n in COUNTS."""
        x, y = mlp_at(model, tokens)
        acts = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
        kept = [keep_neurons(acts, mean_acts, mlp.W_out, mean_out, n) for n in COUNTS]
        rows = t.stack([y, mean_out, keep_features(x, transcoder, 1), *kept])
        column = next_word_probs(model, tokens, rows)[:, tokenizer.encode(word)[0]].tolist()
        names = ["the real MLP", "its average", "one feature"] + [f"{n} neuron{'s' * (n > 1)}" for n in COUNTS]
        print(f"Probability of {word!r}")
        for name, p in zip(names, column):
            print(f"  {name:<14}{p:5.2f}  " + "#" * round(40 * p))
    
    
    neuron_ladder(licence_tokens, " under")

# %%

if MAIN:
    def only_neuron(x, i):
        """The MLP's output when neuron `i` does what it really does and all others stay at their average."""
        act = F.gelu(x @ mlp.W_in[:, i] + mlp.b_in[i], approximate="tanh")
        return mean_out + (act - mean_acts[i]) * mlp.W_out[i]
    
    
    def only_feature(x, j):
        return transcoder.b_dec + F.relu(x @ transcoder.W_enc[:, j] + transcoder.b_enc[j]) * transcoder.W_dec[j]
    
    
    rows = []
    for tokens in utils.licence_places(tokenizer):
        tokens = tokens.to(device)
        x, y = mlp_at(model, tokens)
        probs = next_word_probs(model, tokens, t.stack([y, mean_out, only_feature(x, 13651), only_neuron(x, 594)]))
        best = int(probs[0].argmax())
        rows.append((tokens, best, probs[:, best].tolist()))
    utils.print_places(tokenizer, rows)

# %%

if MAIN:
    extent_tokens = utils.extent_line(tokenizer).to(device)
    print("..." + tokenizer.decode(extent_tokens[-20:].tolist()))
    neuron_ladder(extent_tokens, " to")

# %%

def closest_match(read_a, write_a, read_b, write_b, chunk=2048):
    """For each row of A its best partner in B, with the cosines of the reading and of the writing vectors."""
    read_a, write_a, read_b, write_b = (F.normalize(v, dim=-1) for v in (read_a, write_a, read_b, write_b))
    partners, reading, writing = [], [], []
    for start in range(0, len(read_a), chunk):
        read_cos = read_a[start : start + chunk] @ read_b.T
        write_cos = write_a[start : start + chunk] @ write_b.T
        partner = t.minimum(read_cos, write_cos).argmax(dim=1, keepdim=True)
        partners.append(partner[:, 0])
        reading.append(read_cos.gather(1, partner)[:, 0])
        writing.append(write_cos.gather(1, partner)[:, 0])
    return t.cat(partners), t.cat(reading), t.cat(writing)


if MAIN:
    tests.test_closest_match(closest_match)

# %%

if MAIN:
    fires = utils.firing_rate(model, LAYER, transcoder, utils.load_text(tokenizer, 100, skip=7600).to(device))
    live = ((fires > 1e-4) & (fires < 0.1)).nonzero()[:, 0]
    features = transcoder.W_enc.T[live], transcoder.W_dec[live]
    neurons = mlp.W_in.T, mlp.W_out
    made_up = utils.make_up_neurons(*neurons)
    
    feature_match = closest_match(*features, *neurons)
    utils.plot_knots(
        [("features, each next to its closest neuron", feature_match, closest_match(*features, *made_up))],
        marks=[{"your licence feature": live.tolist().index(13651), "your 'extent' feature": live.tolist().index(11011)}],
    )
    plt.show()

# %%

if MAIN:
    neuron_match = closest_match(*neurons, *features)
    made_up_match = closest_match(*made_up, *features)
    utils.plot_knots(
        [
            ("features, each next to its closest neuron", feature_match, closest_match(*features, *made_up)),
            ("neurons, each next to its closest feature", neuron_match, made_up_match),
        ],
        marks=[
            {"your licence feature": live.tolist().index(13651), "your 'extent' feature": live.tolist().index(11011)},
            {"neuron 594": 594},
        ],
        title="Most features are like no neuron. Most neurons are like some feature.",
    )
    plt.show()

# %%

if MAIN:
    has_twin = t.minimum(neuron_match[1], neuron_match[2]) > 0.7
    how_often, how_strong = utils.neuron_habits(model, LAYER, ordinary_text)
    utils.print_habits(how_often, how_strong, has_twin)

# %%

if MAIN:
    text = utils.Replay(model, LAYER, utils.load_text(tokenizer, 64, skip=6400).to(device), mean_out)
    print(f"{len(text.x):,} words")
    print(f"the real MLP: {text.kl_share(text.y):.2f}")
    print(f"its average:  {text.kl_share(mean_out.expand_as(text.y)):.2f}")
    print(f"all features: {text.kl_share(keep_features(text.x, transcoder)):.2f}")

# %%

def race(text, counts, transcoder, mlp, mean_acts, mean_out):
    """Share of GPT-2's prediction kept by n loud features, n loud neurons and n random neurons."""
    acts = F.gelu(text.x @ mlp.W_in + mlp.b_in, approximate="tanh")
    shares = {"loudest features": [], "loudest neurons": [], "random neurons": []}
    for n in counts:
        shares["loudest features"].append(text.kl_share(keep_features(text.x, transcoder, n)))
        shares["loudest neurons"].append(text.kl_share(keep_neurons(acts, mean_acts, mlp.W_out, mean_out, n)))
        drawn = t.rand_like(acts).topk(n, dim=-1).indices
        difference = t.zeros_like(acts).scatter(-1, drawn, (acts - mean_acts).gather(-1, drawn))
        shares["random neurons"].append(text.kl_share(mean_out + difference @ mlp.W_out))
    return shares


if MAIN:
    tests.test_race(race)

# %%

if MAIN:
    t.manual_seed(0)
    shares = race(text, COUNTS, transcoder, mlp, mean_acts, mean_out)
    utils.print_shares(COUNTS, shares)
    level = shares["loudest features"][COUNTS.index(32)]
    print(f"\n32 features keep {level:.2f}. Read across, that's {utils.read_across(COUNTS, shares['loudest neurons'], level)} of the loudest neurons.")

# %%

def pick_best(target, amounts, W_out, n):
    """Greedy: n times, add the neuron that brings the sum closest to the target. Returns the sum."""
    missing, left = target.clone(), amounts.clone()
    squared_length = W_out.pow(2).sum(-1)
    words = t.arange(len(target), device=target.device)
    for _ in range(n):
        gain = 2 * left * (missing @ W_out.T) - left.pow(2) * squared_length
        best_gain, best = gain.max(dim=-1)
        amount = left[words, best] * (best_gain > 0)
        missing -= amount[:, None] * W_out[best]
        left[words, best] = 0
    return target - missing


if MAIN:
    tests.test_pick_best(pick_best)

# %%

if MAIN:
    acts = F.gelu(text.x @ mlp.W_in + mlp.b_in, approximate="tanh")
    amounts, target = acts - mean_acts, text.y - mean_out
    FEWER = COUNTS[:8]
    shares["well-picked neurons"] = [
        text.kl_share(mean_out + utils.in_pieces(pick_best, target, amounts, W_out=mlp.W_out, n=n)) for n in tqdm(FEWER)
    ]
    needed = {name: utils.read_across(COUNTS, shares[name], level) for name in ("loudest neurons", "well-picked neurons")}
    print(needed)
    utils.plot_race(COUNTS, shares, level, needed)
    plt.show()

# %%

def swap_twins(x, transcoder, twin_of, mlp, n=32):
    """The output of the n loudest features, with every twin among them replaced by its real neuron."""
    acts = F.relu(x @ transcoder.W_enc + transcoder.b_enc)
    loudest = (acts * transcoder.W_dec.norm(dim=-1)).topk(n, dim=-1).indices
    amount, neuron = acts.gather(-1, loudest), twin_of[loudest]
    swapped = (neuron >= 0) & (amount > 0)
    stay = t.zeros_like(acts).scatter(-1, loudest, amount * ~swapped)

    neuron_acts = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
    switched_on = t.zeros_like(neuron_acts).scatter_reduce(-1, neuron.clamp_min(0), swapped.to(x.dtype), "amax")
    return transcoder.b_dec + stay @ transcoder.W_dec + (neuron_acts * switched_on) @ mlp.W_out


if MAIN:
    tests.test_swap_twins(swap_twins)

# %%

if MAIN:
    partner, reading, writing = closest_match(transcoder.W_enc.T, transcoder.W_dec, *neurons)
    is_twin = t.minimum(reading, writing) > 0.7
    twin_of = t.where(is_twin, partner, -1)
    closest_of_others = t.where(is_twin, -1, partner)
    
    loudest = (F.relu(text.x @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).topk(32).indices
    print(f"{100 * float(is_twin[loudest].float().mean()):.0f}% of the 32 loudest features have a twin")
    
    
    def without(group, n=32):
        """The n loudest features, minus those in `group`."""
        acts = F.relu(text.x @ transcoder.W_enc + transcoder.b_enc)
        keep = (acts * transcoder.W_dec.norm(dim=-1)).topk(n, dim=-1).indices
        kept = t.zeros_like(acts).scatter(-1, keep, acts.gather(-1, keep))
        return transcoder.b_dec + (kept * ~group) @ transcoder.W_dec
    
    
    swap = {
        "all 32": text.kl_share(keep_features(text.x, transcoder, 32)),
        "twins swapped": text.kl_share(swap_twins(text.x, transcoder, twin_of, mlp)),
        "twins out": text.kl_share(without(is_twin)),
        "others swapped": text.kl_share(swap_twins(text.x, transcoder, closest_of_others, mlp)),
        "others out": text.kl_share(without(~is_twin)),
    }
    for name, share in swap.items():
        print(f"{name:<16}{share:5.2f}")

# %%

if MAIN:
    def equal_pairs(loudness, twin, other, tolerance=0.15):
        """Pair twins with other features that write equally long vectors at the same word. Each is used once."""
        log, words = loudness.clamp_min(1e-9).log(), t.arange(len(loudness), device=loudness.device)
        in_twins, in_others = t.zeros_like(twin), t.zeros_like(other)
        order = t.where(twin, t.rand_like(loudness), -1.0).argsort(dim=1, descending=True)
        for place in order.T:
            distance = (log - log[words, place][:, None]).abs().masked_fill(~other | in_others, 1e9)
            gap, match = distance.min(dim=1)
            found = twin[words, place] & (gap <= tolerance)
            in_twins[words[found], place[found]] = True
            in_others[words[found], match[found]] = True
        return in_twins, in_others
    
    
    def work_done(group, n=32):
        """Swap only the loud features in `group` (words, n) for their closest neurons. Which share of the damage is repaired?"""
        acts = F.relu(text.x @ transcoder.W_enc + transcoder.b_enc)
        keep = (acts * transcoder.W_dec.norm(dim=-1)).topk(n, dim=-1).indices
        kept = t.zeros_like(acts).scatter(-1, keep, acts.gather(-1, keep) * ~group)
        out = transcoder.b_dec + kept @ transcoder.W_dec
        neuron_acts = F.gelu(text.x @ mlp.W_in + mlp.b_in, approximate="tanh")
        on = t.zeros_like(neuron_acts).scatter_reduce(-1, partner[keep], group.to(acts.dtype), "amax")
        everything, nothing, neurons_in = swap["all 32"], text.kl_share(out), text.kl_share(out + (neuron_acts * on) @ mlp.W_out)
        return (neurons_in - nothing) / (everything - nothing)
    
    
    t.manual_seed(0)
    loudness = (F.relu(text.x @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).gather(-1, loudest)
    twin, other = is_twin[loudest] & (loudness > 0), ~is_twin[loudest] & (loudness > 0)
    paired_twins, paired_others = equal_pairs(loudness, twin, other)
    print(f"{float(paired_twins.float().sum(1).mean()):.1f} pairs per word")
    lengths = [float((loudness * group).sum() / group.sum()) for group in (twin, other, paired_twins, paired_others)]
    print("mean length of a write: twins {:.2f}, others {:.2f}. In the pairs: {:.2f} and {:.2f}".format(*lengths))
    print(f"{'work done by the neurons':<28}{'twins':>8}{'others':>8}")
    print(f"{'all of them':<28}{work_done(twin):>8.0%}{work_done(other):>8.0%}")
    print(f"{'pairs of equal length':<28}{work_done(paired_twins):>8.0%}{work_done(paired_others):>8.0%}")

# %%

if MAIN:
    def neurons_needed(tokens):
        """At the last word: the loudest feature, and the fewest loudest neurons (in COUNTS) that do as much. None if none do."""
        x, y = mlp_at(model, tokens)
        acts = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
        kept = [keep_neurons(acts, mean_acts, mlp.W_out, mean_out, n) for n in COUNTS]
        log_probs = next_word_probs(model, tokens, t.stack([y, mean_out, keep_features(x, transcoder, 1), *kept])).log()
        kl = (log_probs[0].exp() * (log_probs[0] - log_probs)).sum(-1)
        feature = int((F.relu(x @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).argmax())
        enough = [n for n, value in zip(COUNTS, kl[3:]) if value <= kl[2]]
        return feature, (enough[0] if enough else None)
    
    
    found = [neurons_needed(tokens.to(device)) for tokens in tqdm(utils.important_places(tokenizer))]
    needs = {
        "The loudest feature\nhas a twin": [n for feature, n in found if is_twin[feature]],
        "It has none": [n for feature, n in found if not is_twin[feature]],
    }
    utils.plot_needs(COUNTS, needs)
    plt.show()

# %%

if MAIN:
    sentence = "The Eiffel Tower is in the city of"
    
    tokens = t.tensor([tokenizer.bos_token_id, *tokenizer.encode(sentence)], device=device)
    x, y = mlp_at(model, tokens)
    loud = (F.relu(x @ transcoder.W_enc + transcoder.b_enc) * transcoder.W_dec.norm(dim=-1)).topk(8)
    for length, feature in zip(loud.values.tolist(), loud.indices.tolist()):
        print(f"feature {feature:>6}  writes {length:5.2f}  " + (f"twin of neuron {int(partner[feature])}" if is_twin[feature] else "no twin"))

# %%

class Transcoder(nn.Module):
    """A sparse dictionary that reads one vector and writes another, with an optional linear skip path."""

    def __init__(self, d_in=768, d_out=768, width=6144, k=32, skip=False, seed=0):
        super().__init__()
        generator = t.Generator().manual_seed(seed)
        self.k = k
        self.W_enc = nn.Parameter(t.randn(d_in, width, generator=generator) / d_in**0.5)
        self.b_enc = nn.Parameter(t.zeros(width))
        self.W_dec = nn.Parameter(F.normalize(t.randn(width, d_out, generator=generator), dim=-1))
        self.b_dec = nn.Parameter(t.zeros(d_out))
        self.W_skip = nn.Parameter(t.zeros(d_in, d_out)) if skip else None
        self.register_buffer("threshold", t.zeros(()))

    def encode(self, x):
        before_switch = x @ self.W_enc + self.b_enc
        if not self.training:
            return batchtopk_encode(before_switch, self.k, self.threshold)
        acts = batchtopk_encode(before_switch, self.k)
        with t.no_grad():  # the threshold is a running average of the smallest activation we keep
            lowest = acts[acts > 0].min()
            self.threshold.copy_(lowest if self.threshold == 0 else 0.99 * self.threshold + 0.01 * lowest)
        return acts

    def forward(self, x):
        """Returns the reconstruction and the activations."""
        acts = self.encode(x)
        reconstruction = acts @ self.W_dec + self.b_dec
        if self.W_skip is not None:
            reconstruction = reconstruction + x @ self.W_skip
        return reconstruction, acts


if MAIN:
    tests.test_transcoder_forward(Transcoder)

# %%

def unexplained_variance(reconstruction, target):
    return (reconstruction - target).pow(2).sum() / (target - target.mean(0)).pow(2).sum()


def train_dictionary(kind, x, y, width=6144, k=32, steps=6000, batch_size=2048, lr=1e-3, seed=0):
    """`kind` is "transcoder", "skip" or "sae". All three learn to rebuild y."""
    reads = y if kind == "sae" else x
    dictionary = Transcoder(width=width, k=k, skip=kind == "skip", seed=seed).to(x.device)
    dictionary.b_dec.data = y.float().mean(0)
    optimizer = t.optim.Adam(dictionary.parameters(), lr=lr)
    scheduler = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = t.Generator(device=x.device).manual_seed(seed)
    for _ in tqdm(range(steps), desc=kind):
        rows = t.randint(0, len(x), (batch_size,), device=x.device, generator=generator)
        loss = unexplained_variance(dictionary(reads[rows].float())[0], y[rows].float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        with t.no_grad():  # write vectors keep length 1, so the activation alone says how loud a feature is
            dictionary.W_dec.div_(dictionary.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    return dictionary.eval().requires_grad_(False)

# %%

if MAIN:
    train_x, train_y = utils.inputs_and_outputs(model, LAYER, utils.load_text(tokenizer, 2400).to(device))
    print(f"{len(train_x):,} words to train on")
    own = {kind: train_dictionary(kind, train_x, train_y) for kind in ("transcoder", "skip", "sae")}

# %%

if MAIN:
    other_x, other_y = (v.float() for v in utils.inputs_and_outputs(model, LAYER, utils.load_text(tokenizer, 100, skip=7600).to(device)))
    
    
    def look_for_neurons(dictionary, kind):
        """Match the features that fire on 0.01% to 10% of the words with the neurons."""
        fires = (dictionary(other_y if kind == "sae" else other_x)[1] > 0).float().mean(0)
        live = ((fires > 1e-4) & (fires < 0.1)).nonzero()[:, 0]
        reads, writes = dictionary.W_enc.T[live], dictionary.W_dec[live]
        targets = (mlp.W_out, mlp.W_out) if kind == "sae" else neurons
        match = closest_match(reads, writes, *targets)
        twins = t.minimum(match[1], match[2]) > 0.7
        only_writing = closest_match(writes, writes, mlp.W_out, mlp.W_out)[2] > 0.7
        return dict(match=match, twins=twins.float().mean(), writes=only_writing.float().mean(), neurons=len(match[0][twins].unique()) / 3072)
    
    
    found_by = {}
    print(f"{'':<12}{'prediction':>12}{'features':>12}{'that write':>12}{'neurons':>12}")
    print(f"{'':<12}{'kept':>12}{'with a twin':>12}{'like one':>12}{'with a twin':>12}")
    for kind, dictionary in own.items():
        kept = text.kl_share(dictionary(text.y if kind == "sae" else text.x)[0])
        found_by[kind] = row = look_for_neurons(dictionary, kind)
        print(f"{kind:<12}{kept:>12.2f}{row['twins']:>12.1%}{row['writes']:>12.1%}{row['neurons']:>12.1%}")

# %%

if MAIN:
    controls = {kind: (made_up[1], made_up[1]) if kind == "sae" else made_up for kind in own}
    utils.plot_knots(
        [
            (f"features of your {name}", found_by[kind]["match"], closest_match(own[kind].W_enc.T, own[kind].W_dec, *controls[kind]))
            for kind, name in (("transcoder", "transcoder"), ("skip", "skip transcoder"), ("sae", "SAE"))
        ],
        marks=[{}, {}, {}],
        title="Three dictionaries for the same MLP",
    )
    plt.show()

# %%

if MAIN:
    print("features with a match, if the line is at" + "".join(f"{line:>8}" for line in (0.5, 0.6, 0.7)))
    for kind, row in found_by.items():
        smaller = t.minimum(row["match"][1], row["match"][2])
        print(f"{kind:<40}" + "".join(f"{float((smaller > line).float().mean()):>8.1%}" for line in (0.5, 0.6, 0.7)))

# %%

def virtual_weights(source, target, j):
    """How strongly each feature of `source` pushes feature j of `target`, before activations and LayerNorm."""
    return source.W_dec @ target.W_enc[:, j]


def trace_back(acts, mlp_out, resid, scale, source, target, j):
    """Split what feature j of `target` reads at one word into its sources. The parts add up to its pre-activation."""
    reads = target.W_enc[:, j] / scale
    error = mlp_out - (acts @ source.W_dec + source.b_dec)
    return {
        "features": acts * virtual_weights(source, target, j) / scale,
        "transcoder bias": source.b_dec @ reads,
        "error": error @ reads,
        "everything else": (resid - mlp_out) @ reads,
        "own bias": target.b_enc[j],
    }


if MAIN:
    tests.test_virtual_weights(virtual_weights)
    tests.test_trace_back(trace_back)

# %%

if MAIN:
    transcoder_7 = utils.load_released_transcoder(7, device)
    
    
    def sources_of(tokens, j):
        """What feature j of layer 8 reads at the last word, split into its sources."""
        x7, mlp_out, resid, scale, x8 = utils.around_layer_8(model, tokens)
        acts = F.relu(x7 @ transcoder_7.W_enc + transcoder_7.b_enc)
        parts = trace_back(acts, mlp_out, resid, scale, transcoder_7, transcoder, j)
        total = float(x8 @ transcoder.W_enc[:, j] + transcoder.b_enc[j])
        assert abs(float(sum(part.sum() for part in parts.values())) - total) < 0.02, "The parts don't add up."
        return parts, total
    
    
    parts, total = sources_of(extent_tokens, 11011)
    print(f"The 'extent' feature reads {total:.2f} at the last word.")
    for name, part in parts.items():
        print(f"  {name:<18}{float(part.sum()):+7.2f}")
    strongest = parts["features"].topk(4)
    print("Strongest features of layer 7:", ", ".join(f"{j} ({push:+.2f})" for push, j in zip(strongest.values.tolist(), strongest.indices.tolist())))

# %%

if MAIN:
    agreement, control = [], []
    t.manual_seed(0)
    for passage in utils.load_text(tokenizer, 20, skip=2400).to(device):
        tokens = passage[:61]
        x, _ = mlp_at(model, tokens)
        j = int(F.relu(x @ transcoder.W_enc + transcoder.b_enc).argmax())
        predicted = sources_of(tokens, j)[0]["features"]
        active = predicted.nonzero()[:, 0]
        measured = utils.take_out_sources(model, transcoder_7, transcoder, tokens, active, j)
        agreement.append(utils.rank_correlation(predicted[active], measured))
        control.append(utils.rank_correlation(predicted[active][t.randperm(len(active))], measured))
    print(f"rank correlation of prediction and measurement, mean of 20 passages: {sum(agreement) / 20:.2f}")
    print(f"with shuffled predictions: {sum(control) / 20:.2f}")

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # a to e
        "Q2": "",  # a to e
        "Q3": "",  # a to e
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
    from quiz import Interval, Quiz
    
    quiz = Quiz({
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=3),
        "Q4": Interval("b", points=3),
        "Q5": Interval("a", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    smaller = t.minimum(feature_match[1], feature_match[2])
    for line in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        print(f"line at {line:.2f}: {float((smaller > line).float().mean()):.1%} of the features have a twin")

# %%

if MAIN:
    small = train_dictionary("transcoder", train_x, train_y, width=1536)
    feature_acts = F.relu(text.x @ transcoder.W_enc + transcoder.b_enc)
    without_twins = text.y - amounts[:, has_twin] @ mlp.W_out[has_twin]
    twins_instead = without_twins + (feature_acts - feature_acts.mean(0))[:, is_twin] @ transcoder.W_dec[is_twin]
    first_place = (feature_acts * transcoder.W_dec.norm(dim=-1)).argmax(-1)
    wire = text.x @ own["skip"].W_skip + own["skip"].b_dec
    
    key_runs = {  # new result, edges, number from the lesson
        "Q1": (float((smaller > 0.9).float().sum() / (smaller > 0.7).float().sum()), [0.15, 0.30, 0.45, 0.65], 1.0),
        "Q2": (float(is_twin[first_place].float().mean()), [0.05, 0.12, 0.30, 0.50], float(is_twin[loudest].float().mean())),
        "Q3": (float(look_for_neurons(small, "transcoder")["twins"]), [0.04, 0.08, 0.18, 0.40], float(found_by["transcoder"]["twins"])),
        "Q4": (text.kl_share(twins_instead), [0.20, 0.55, 0.70, 0.85], swap["twins swapped"]),
        "Q5": (text.kl_share(wire), [0.0, 0.2, 0.4, 0.6], text.kl_share(own["skip"](text.x)[0])),
    }
    for name, (value, edges, before) in key_runs.items():
        letter = "abcde"[sum(value >= edge for edge in edges)]
        print(f"{name}  from the lesson {before:5.2f}   new {value:5.2f}   {letter}")
        assert quiz.questions[name].key == letter, (name, value, letter)
    print(f"Q3  neurons with a twin: {look_for_neurons(small, 'transcoder')['neurons']:.1%}")
    print(f"Q4  with these neurons at their average: {text.kl_share(without_twins):.2f}")
    utils.plot_quiz(key_runs)
    plt.show()

# %%

if MAIN:
    def loudest_amounts(x, n=32):
        """Activation minus average for the n loudest neurons, 0 for all others."""
        difference = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh") - mean_acts
        keep = (difference.abs() * mlp.W_out.norm(dim=-1)).topk(n, dim=-1).indices
        return t.zeros_like(difference).scatter(-1, keep, difference.gather(-1, keep))
    
    
    inner = t.zeros(3072, 3072, dtype=t.float64, device=device)
    outer = t.zeros(3072, 768, dtype=t.float64, device=device)
    for x, y in zip(train_x.split(4096), train_y.split(4096)):
        kept = loudest_amounts(x.float()).double()
        inner += kept.T @ kept
        outer += kept.T @ (y.double() - mean_out)
    inner += 1e-3 * inner.diagonal().mean() * t.eye(3072, dtype=t.float64, device=device)
    new_writes = t.linalg.solve(inner, outer).float()
    
    kept = loudest_amounts(text.x)
    print(f"own write vectors: {text.kl_share(mean_out + kept @ mlp.W_out):.2f}")
    print(f"new write vectors: {text.kl_share(mean_out + kept @ new_writes):.2f}")
    print(f"32 features:       {level:.2f}")

# %%

if MAIN:
    prompt = "The war lasted from the year 1732 to the year 17"
    tokens = t.tensor([tokenizer.bos_token_id, *tokenizer.encode(prompt)], device=device)
    x, y = mlp_at(model, tokens)
    years = [tokenizer.encode(f"{year:02d}")[0] for year in range(100)]
    probs = next_word_probs(model, tokens, t.stack([y, keep_features(x, transcoder), mean_out]))[:, years]
    later = probs[:, 33:].sum(-1) / probs.sum(-1)
    for name, p in zip(("the real MLP", "all features", "its average"), later.tolist()):
        print(f"{name:<14} probability of a year above 32: {p:.3f}")

# %%
