# %%


import dataclasses
import math
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
from jaxtyping import Float, Int
from torch import Tensor
from transformer_lens import HookedTransformer

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter8_automated_circuits"
section = "part5_causal_scrubbing"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_causal_scrubbing.tests as tests
import part5_causal_scrubbing.utils as utils

MAIN = __name__ == "__main__"
INDUCTION = [4, 10]  # the two induction heads of layer 1, from [1.2]

# %%

if MAIN:
    model = utils.load_attn_only_2l(device)
    BOS, N_HEADS = model.tokenizer.bos_token_id, model.cfg.n_heads
    
    example = utils.random_tie_parts(1, BOS, t.Generator().manual_seed(3), device)
    strips = {}
    for ends_with_x in (True, False):
        prompt = utils.tie_prompt(example, b_first=True, ends_with_x=ends_with_x)
        with t.no_grad():
            logits, cache = model.run_with_cache(prompt, names_filter="blocks.1.attn.hook_pattern")
        logits, ending = logits[0, -1], "X A" if ends_with_x else "Y A"
        print(f"ends in {ending}: {' |'.join(model.to_string(token) for token in prompt[0, 1:])} | ?")
        for name, token in [("B", example.b), ("C", example.c)]:
            rank = (logits > logits[token]).sum().item() + 1
            print(f"    {name} = {model.to_string(token)!r}: probability {logits.softmax(-1)[token].item():.4%}, rank {rank:,} of {len(logits):,}")
        strips[f"ends in {ending}"] = cache["blocks.1.attn.hook_pattern"][0, INDUCTION, -1].mean(0)
    
    labels = utils.tie_labels(example, b_first=True, ends_with_x=True)
    utils.plot_attention_strips(strips, [*labels[:-2], "X or Y", "A"], "Attention of heads 1.4 and 1.10 (averaged) from the last A, on one tie prompt")

# %%

def tie_preference(model_fn: Callable, parts: utils.TieParts) -> Float[Tensor, "ending n"]:
    """Logit of B minus logit of C at the end of the prompt, for prompts ending in X A and in Y A."""
    rows = t.arange(len(parts), device=parts.b.device)
    preference = []
    for ends_with_x in (True, False):
        total = 0
        for b_first in (True, False):
            logits = model_fn(utils.tie_prompt(parts, b_first=b_first, ends_with_x=ends_with_x))[:, -1]
            total = total + logits[rows, parts.b] - logits[rows, parts.c]
        preference.append(total / 2)
    return t.stack(preference)


def tie_break(preference: Float[Tensor, "ending n"]) -> Float[Tensor, "n"]:
    """How strongly the preference follows the token before A."""
    return (preference[0] - preference[1]) / 2


if MAIN:
    tests.test_tie_preference(tie_preference, tie_break)

# %%

if MAIN:
    N_TIES = 128
    parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(100), device)
    
    
    def change_filler(parts: utils.TieParts) -> utils.TieParts:
        """The same tokens, except for the filler token right before the final X or Y."""
        gaps = parts.gaps.clone()
        gaps[:, 2, -1] = parts.spare
        return dataclasses.replace(parts, gaps=gaps)
    
    
    def preference_by_order(b_first: bool) -> Tensor:
        """Preference for B in the prompts that end in X A, for one order of the chunks."""
        logits = model(utils.tie_prompt(parts, b_first=b_first, ends_with_x=True))[:, -1]
        return (logits.gather(-1, parts.b[:, None]) - logits.gather(-1, parts.c[:, None]))[:, 0]
    
    
    with t.no_grad():
        preference = tie_preference(model, parts)
        control = t.stack([preference[0], tie_preference(model, change_filler(parts))[0]])
        recency = (preference_by_order(b_first=False) - preference_by_order(b_first=True)) / 2
    strength, control_strength = tie_break(preference), tie_break(control)
    for name, values in [("X changed to Y", strength), ("control: filler changed", control_strength), ("for comparison, recency", recency)]:
        low, high = utils.bootstrap_ci(t.mean, values)
        print(f"{name:<26} {values.mean():+.2f} logits, 95% interval [{low:+.2f}, {high:+.2f}]")
    flipped = ((preference[0] > 0) & (preference[1] < 0)).float().mean()
    print(f"prefers B after X A and C after Y A: {flipped:.0%} of the sets")
    utils.plot_tie_scatter(preference, control, f"One token before the last changes ({N_TIES} sets of tokens)")

# %%

if MAIN:
    def replace_before(prompts: Tensor, follower: Tensor, new_token: Tensor) -> Tensor:
        """The same prompts, except for the token right before `follower` (one token id per prompt)."""
        prompts = prompts.clone()
        prompts[t.arange(len(prompts)), (prompts == follower[:, None]).int().argmax(1) - 1] = new_token
        return prompts
    
    
    new_tokens = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(101), device)  # we use its b and c as D and E
    with t.no_grad():
        no_a = tie_preference(lambda prompts: model(replace_before(replace_before(prompts, parts.b, new_tokens.b), parts.c, new_tokens.c)), parts)
    print(f"{'preference for B over C':<24} {'after X A':>10} {'after Y A':>10} {'tie-break':>10}   95% interval")
    for name, values in [("both earlier A's", preference), ("no earlier A", no_a)]:
        low, high = utils.bootstrap_ci(t.mean, tie_break(values))
        print(f"{name:<24} {values[0].mean():>+10.2f} {values[1].mean():>+10.2f} {tie_break(values).mean():>+10.2f}   [{low:+.2f}, {high:+.2f}]")

# %%

def sample_toy(n: int, generator: t.Generator) -> Int[Tensor, "n 3"]:
    """n inputs (a, b, c), each digit uniform in 0..9."""
    return t.randint(0, 10, (n, 3), generator=generator)


def toy_nodes(x: Int[Tensor, "n 3"]) -> dict[str, Tensor]:
    a, b, c = x.float().unbind(-1)
    return {"a": a, "b": b, "c": c, "s": a + b, "d": c - 5}


def toy_output(s: Tensor, d: Tensor) -> Tensor:
    return t.cos(math.pi * s) + 0.1 * t.tanh(d)


def toy_label(x: Int[Tensor, "n 3"]) -> Tensor:
    return (-1.0) ** (x[:, 0] + x[:, 1]).float()


def mse(out: Tensor, y: Tensor) -> float:
    return ((out - y) ** 2).mean().item()


toy_generator = t.Generator().manual_seed(0)
TOY_POOL = sample_toy(20_000, toy_generator)  # the dataset we resample from
toy_x = sample_toy(4000, toy_generator)  # the inputs we evaluate on
nodes = toy_nodes(toy_x)
toy_original = mse(toy_output(nodes["s"], nodes["d"]), toy_label(toy_x))
print(f"Original loss: {toy_original:.4f}")

# %%

def resample_matching(x: Tensor, feature: Callable[[Tensor], Tensor], pool: Tensor, generator: t.Generator) -> Tensor:
    """For each row of x, a uniformly random row of pool with the same feature value."""
    x_feat, pool_feat = feature(x), feature(pool)
    out = t.empty_like(x)
    for value in x_feat.unique():
        rows = (x_feat == value).nonzero().flatten()
        candidates = (pool_feat == value).nonzero().flatten()
        picks = candidates[t.randint(0, len(candidates), (len(rows),), generator=generator)]
        out[rows] = pool[picks]
    return out


def loss_recovered(scrubbed: float, original: float, random: float) -> float:
    return (random - scrubbed) / (random - original)


if MAIN:
    tests.test_resample_matching(resample_matching)
    tests.test_loss_recovered(loss_recovered)

# %%

NO_CONSTRAINT = lambda rows: t.zeros(len(rows), dtype=t.long)
PARITY_OF_SUM = lambda rows: (rows[:, 0] + rows[:, 1]) % 2
SAME_A = lambda rows: rows[:, 0]
PARITY_OF_A = lambda rows: rows[:, 0] % 2
PARITY_OF_B = lambda rows: rows[:, 1] % 2
SAME_C = lambda rows: rows[:, 2]


def resample(feature: Callable[[Tensor], Tensor]) -> Tensor:
    """A donor for every row of toy_x, with the same value of the feature."""
    return resample_matching(toy_x, feature, TOY_POOL, toy_generator)


def scrubbed_toy_loss(x: Tensor, s_from: Tensor, d_from: Tensor) -> float:
    """Loss when node s is computed on the inputs s_from and node d on d_from (the label always comes from x)."""
    return mse(toy_output(toy_nodes(s_from)["s"], toy_nodes(d_from)["d"]), toy_label(x))


toy_random = scrubbed_toy_loss(toy_x, resample(NO_CONSTRAINT), resample(NO_CONSTRAINT))
print(f"Random loss: {toy_random:.4f}")

# %%

if MAIN:
    toy_donors = {
        "d doesn't matter": (toy_x, resample(NO_CONSTRAINT)),
        "s only via its parity": (resample(PARITY_OF_SUM), resample(NO_CONSTRAINT)),
        "s only via a": (resample(SAME_A), resample(NO_CONSTRAINT)),
        "d only via c": (toy_x, resample(SAME_C)),
    }
    
    tests.test_toy_donors(toy_donors, toy_x)
    
    toy_scores = {}  # name -> (scrubbed loss, loss recovered)
    for name, (s_from, d_from) in toy_donors.items():
        scrubbed = scrubbed_toy_loss(toy_x, s_from, d_from)
        toy_scores[name] = (scrubbed, loss_recovered(scrubbed, toy_original, toy_random))
        print(f"{name:<24} scrubbed loss {scrubbed:.4f}   loss recovered {toy_scores[name][1]:+.3f}")

# %%

def treeified_sum(
    x: Int[Tensor, "n 3"], a_feature: Callable, b_feature: Callable, pool: Int[Tensor, "m 3"], generator: t.Generator
) -> Float[Tensor, "n"]:
    """Node s = a + b, with a and b computed on two different donors."""
    a = toy_nodes(resample_matching(x, a_feature, pool, generator))["a"]
    b = toy_nodes(resample_matching(x, b_feature, pool, generator))["b"]
    return a + b


if MAIN:
    tests.test_treeified_sum(treeified_sum)

# %%

if MAIN:
    d_random = toy_nodes(resample(NO_CONSTRAINT))["d"]
    for name, b_feature in [("s = parity(a) + parity(b)", PARITY_OF_B), ("s = parity(a) + anything", NO_CONSTRAINT)]:
        s = treeified_sum(toy_x, PARITY_OF_A, b_feature, TOY_POOL, toy_generator)
        scrubbed = mse(toy_output(s, d_random), toy_label(toy_x))
        print(f"{name:<28} scrubbed loss {scrubbed:.4f}   loss recovered {loss_recovered(scrubbed, toy_original, toy_random):+.3f}")

# %%

if MAIN:
    zero_d = mse(toy_output(nodes["s"], t.zeros_like(nodes["d"])), toy_label(toy_x))
    mean_d = mse(toy_output(nodes["s"], nodes["d"].mean().expand_as(nodes["d"])), toy_label(toy_x))
    losses = {"original": toy_original, "resample d": toy_scores["d doesn't matter"][0], "mean-ablate d": mean_d, "zero-ablate d": zero_d}
    for name, value in losses.items():
        print(f"{name:<14} loss {value:.4f}   loss recovered {loss_recovered(value, toy_original, toy_random):+.3f}")
    utils.plot_toy_losses(losses, f"Three ways to remove d, on the toy (for scale: the random loss is {toy_random:.2f})")

# %%

HALF_LEN = 20
POS = slice(HALF_LEN + 1, 2 * HALF_LEN)  # the positions where induction can work


def induction_loss(logits: Float[Tensor, "batch seq d_vocab"], tokens: Int[Tensor, "batch seq"]) -> float:
    """Mean next-token cross-entropy at the induction positions."""
    logprobs = logits[:, POS].log_softmax(dim=-1)
    return -logprobs.gather(-1, tokens[:, POS.start + 1 : POS.stop + 1, None]).mean().item()

# %%

if MAIN:
    tokens = utils.repeated_random_tokens(BOS, (64,), HALF_LEN, t.Generator().manual_seed(0), device)
    with t.no_grad():
        print(f"{tokens.shape[0]} prompts of length {tokens.shape[1]}; original induction loss {induction_loss(model(tokens), tokens):.3f}")

# %%

@t.no_grad()
def layer0_outputs(model: HookedTransformer, tokens: Int[Tensor, "... seq"]) -> dict[str, Float[Tensor, "... seq d_model"]]:
    batch_dims, seq = tokens.shape[:-1], tokens.shape[-1]
    flat = tokens.reshape(-1, seq)
    _, cache = model.run_with_cache(flat, names_filter=lambda name: name in ("hook_embed", "blocks.0.attn.hook_z"), stop_at_layer=1)
    z = cache["blocks.0.attn.hook_z"]
    outputs = {"embed": cache["hook_embed"]}
    for head in range(model.cfg.n_heads):
        outputs[f"0.{head}"] = z[:, :, head] @ model.W_O[0, head]
    return {name: out.reshape(*batch_dims, seq, -1) for name, out in outputs.items()}


if MAIN:
    tests.test_layer0_outputs(layer0_outputs)

# %%

if MAIN:
    with t.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter="blocks.0.attn.hook_pattern", stop_at_layer=1)
    pattern0 = cache["blocks.0.attn.hook_pattern"].mean(0)  # (head, query position, key position)
    by_offset = t.stack([pattern0.diagonal(offset=-d, dim1=-2, dim2=-1)[:, 7 - d :].mean(-1) for d in range(7)], dim=-1)
    utils.plot_offsets(by_offset, "Where the layer-0 heads look (average over 64 prompts)")

# %%

def head1_attention(
    model: HookedTransformer, head: int, q_in: Float[Tensor, "batch seq d_model"], k_in: Float[Tensor, "batch seq d_model"]
) -> Float[Tensor, "batch seq seq"]:
    seq = q_in.shape[1]
    pos = model.W_pos[:seq]
    q = (q_in + pos) @ model.W_Q[1, head] + model.b_Q[1, head]
    k = (k_in + pos) @ model.W_K[1, head] + model.b_K[1, head]
    scores = q @ k.transpose(-1, -2) / model.cfg.d_head**0.5
    causal = t.triu(t.ones(seq, seq, dtype=t.bool, device=q_in.device), diagonal=1)
    return scores.masked_fill(causal, float("-inf")).softmax(dim=-1)


def head1_forward(
    model: HookedTransformer,
    head: int,
    q_in: Float[Tensor, "batch seq d_model"],
    k_in: Float[Tensor, "batch seq d_model"],
    v_in: Float[Tensor, "batch seq d_model"],
) -> Float[Tensor, "batch seq d_model"]:
    v = v_in @ model.W_V[1, head] + model.b_V[1, head]
    return (head1_attention(model, head, q_in, k_in) @ v) @ model.W_O[1, head]


if MAIN:
    tests.test_head1_forward(head1_attention, head1_forward)

# %%

@t.no_grad()
def sender_restricted_input(
    model: HookedTransformer, tokens: Int[Tensor, "... seq"], senders: list[str] | None, generator: t.Generator
) -> Float[Tensor, "... seq d_model"]:
    if senders is None:  # the residual stream after layer 0: no need to split it into 13 senders
        return model(tokens.reshape(-1, tokens.shape[-1]), stop_at_layer=1).reshape(*tokens.shape, -1)
    donor = utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, tokens.device)
    real, other = layer0_outputs(model, tokens), layer0_outputs(model, donor)
    return model.b_O[0] + sum(real[name] if name in senders else other[name] for name in real)


if MAIN:
    tests.test_sender_restricted_input(sender_restricted_input)

# %%

@dataclass
class Claim:
    """What one input of a layer-1 head depends on."""

    senders: list[str] | None = None  # which senders it reads from the real input (None: all of them)
    offsets: list[int] | None = None  # which token positions, relative to the reader's position, the information comes from (None: any) - used from 4️⃣ on


@t.no_grad()
def layer1_outputs(model: HookedTransformer, tokens: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch seq head d_model"]:
    """The real outputs of all layer-1 heads (after W_O), on the given tokens."""
    _, cache = model.run_with_cache(tokens, names_filter="blocks.1.attn.hook_z", stop_at_layer=2)
    return t.einsum("bphe,hed->bphd", cache["blocks.1.attn.hook_z"], model.W_O[1])


def claimed_input(model: HookedTransformer, tokens: Tensor, claim: Claim, generator: t.Generator) -> Tensor:
    """The input of a layer-1 head under a claim. (In 4️⃣ you'll extend this to claims about positions.)"""
    assert claim.offsets is None, "Claims about positions come in section 4️⃣"
    return sender_restricted_input(model, tokens, claim.senders, generator)

# %%

@t.no_grad()
def scrubbed_logits(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"], hypothesis: dict, generator: t.Generator
) -> Float[Tensor, "batch seq d_vocab"]:
    kept = hypothesis.get("logits", [])
    real0 = layer0_outputs(model, tokens)
    other0 = layer0_outputs(model, utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, tokens.device))
    other1 = layer1_outputs(model, utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, tokens.device))
    resid = model.b_O[0] + model.b_O[1] + sum(real0[name] if name in kept else other0[name] for name in real0)
    for head in range(model.cfg.n_heads):
        if f"1.{head}" in kept:
            inputs = [claimed_input(model, tokens, hypothesis.get((head, side), Claim()), generator) for side in "qkv"]
            resid = resid + head1_forward(model, head, *inputs)
        else:
            resid = resid + other1[:, :, head]
    return resid @ model.W_U + model.b_U


if MAIN:
    tests.test_scrubbed_logits(scrubbed_logits, Claim)

# %%

if MAIN:
    N_RESAMPLES = 5
    scrub_generator = t.Generator().manual_seed(1)
    
    
    def scrubbed_loss(data: Tensor, hypothesis: dict) -> float:
        return induction_loss(scrubbed_logits(model, data, hypothesis, scrub_generator), data)
    
    
    def anchors(data: Tensor) -> tuple[float, float]:
        """The original and the random loss on these prompts."""
        with t.no_grad():
            original = induction_loss(model(data), data)
        return original, statistics.mean(scrubbed_loss(data, {}) for _ in range(N_RESAMPLES))
    
    
    ANCHORS = anchors(tokens)
    
    
    def score(hypothesis: dict, data: Tensor | None = None, data_anchors: tuple[float, float] | None = None) -> tuple[float, float]:
        """Mean and standard deviation of loss recovered over the resamples (on the 64 prompts, unless you pass other data)."""
        if data is None:
            data, data_anchors = tokens, ANCHORS
        values = [loss_recovered(scrubbed_loss(data, hypothesis), *(data_anchors or anchors(data))) for _ in range(N_RESAMPLES)]
        return statistics.mean(values), statistics.stdev(values)
    
    
    EVERYTHING = {"logits": ["embed"] + [f"{layer}.{h}" for layer in range(2) for h in range(N_HEADS)]}
    print(f"original loss {ANCHORS[0]:.3f}, random loss {ANCHORS[1]:.3f}")
    print(f"keep everything: loss recovered {score(EVERYTHING)[0]:.3f}")

# %%

if MAIN:
    stripe_generator = t.Generator().manual_seed(2)
    
    
    def scrubbed_pattern(head: int, q: Claim, k: Claim) -> Float[Tensor, "seq seq"]:
        """Attention pattern of a layer-1 head on the first prompt, when its query and key follow these claims."""
        return head1_attention(model, head, *(claimed_input(model, tokens[:1], claim, stripe_generator) for claim in (q, k)))[0]
    
    
    patterns = {}
    for head in INDUCTION:
        patterns[f"1.{head}, the model"] = scrubbed_pattern(head, Claim(), Claim())
        patterns[f"1.{head}, scrubbed: the [1.2] circuit"] = scrubbed_pattern(head, Claim(["embed"]), Claim(["0.7"]))
    utils.plot_stripes(patterns, HALF_LEN, "Two induction heads on one prompt, before and after scrubbing")

# %%

if MAIN:
    def induction_hypothesis(q: Claim = Claim(), k: Claim = Claim(), v: Claim = Claim()) -> dict:
        """The logits read the direct path and the two induction heads; both heads' inputs follow the given claims."""
        hypothesis = {"logits": ["embed", "1.4", "1.10"]}
        for head in INDUCTION:
            hypothesis[(head, "q")], hypothesis[(head, "k")], hypothesis[(head, "v")] = q, k, v
        return hypothesis
    
    
    CIRCUIT = "[1.2] circuit: q<-embed, k<-0.7, v<-embed"
    component_results = {
        "only the induction heads (+ direct path)": score(induction_hypothesis()),
        CIRCUIT: score(induction_hypothesis(q=Claim(["embed"]), k=Claim(["0.7"]), v=Claim(["embed"]))),
        "[1.2] circuit + embed into the keys": score(induction_hypothesis(q=Claim(["embed"]), k=Claim(["embed", "0.7"]), v=Claim(["embed"]))),
    }
    HEADS_ONLY = component_results["only the induction heads (+ direct path)"][0]
    for name, (mean, std) in component_results.items():
        print(f"{name:<44} loss recovered {mean:.3f} ± {std:.3f}")

# %%

if MAIN:
    single_claim_results = {
        "q reads only the embedding": score(induction_hypothesis(q=Claim(["embed"]))),
        "k reads only head 0.7": score(induction_hypothesis(k=Claim(["0.7"]))),
        "v reads only the embedding": score(induction_hypothesis(v=Claim(["embed"]))),
    }
    tests.test_single_claim_results(single_claim_results, HEADS_ONLY)
    for name, (mean, std) in single_claim_results.items():
        print(f"{name:<28} loss recovered {mean:.3f} ± {std:.3f}")
    
    utils.plot_hypothesis_ladder(
        {**component_results, **single_claim_results}, "Claims about which senders the induction heads read",
        reference={"only the induction heads": HEADS_ONLY},
        colours={CIRCUIT: "tab:orange", "only the induction heads (+ direct path)": "tab:gray"},
    )

# %%

def per_position_resample(
    tokens: Int[Tensor, "batch seq"], offsets: list[int], bos: int, half_len: int, generator: t.Generator
) -> Int[Tensor, "copy batch seq"]:
    batch, seq = tokens.shape
    half = utils.repeated_random_tokens(bos, (seq, batch), half_len, generator, tokens.device)[:, :, 1 : half_len + 1]
    for j in range(seq):
        for d in offsets:
            if j - d >= 1:  # position 0 is BOS in every sequence already
                half[j, :, (j - d - 1) % half_len] = tokens[:, j - d]
    first = t.full((seq, batch, 1), bos, device=tokens.device)
    return t.cat([first, half, half], dim=-1)


if MAIN:
    tests.test_per_position_resample(per_position_resample)

# %%

if MAIN:
    j, shown = 25, [*range(2, 8), *range(22, 28)]
    donor_generator = t.Generator().manual_seed(4)
    print(f"{'position':<22}" + "".join(f"{p:>8}" for p in shown))
    print(f"{'the real prompt':<22}" + "".join(f"{token:>8}" for token in tokens[0, shown].tolist()))
    for offsets in ([0], [1], [1, 2, 3]):
        donor = per_position_resample(tokens[:1], offsets, BOS, HALF_LEN, donor_generator)[j, 0]
        cells = [f"[{donor[p]}]" if donor[p] == tokens[0, p] else f"{donor[p]} " for p in shown]
        print(f"{f'a donor for {offsets}':<22}" + "".join(f"{cell:>8}" for cell in cells))

# %%

def claimed_input(model: HookedTransformer, tokens: Tensor, claim: Claim, generator: t.Generator) -> Tensor:
    """The input of a layer-1 head under a claim about which senders it reads and which positions they carry."""
    if claim.offsets is None:
        return sender_restricted_input(model, tokens, claim.senders, generator)
    copies = per_position_resample(tokens, claim.offsets, BOS, HALF_LEN, generator)
    inputs = sender_restricted_input(model, copies, claim.senders, generator)  # (copy, batch, seq, d_model)
    positions = t.arange(tokens.shape[1], device=tokens.device)
    return inputs[positions, :, positions].transpose(0, 1)


if MAIN:
    tests.test_claimed_input(claimed_input, Claim)

# %%

if MAIN:
    ties = sum(len(row[1 : HALF_LEN + 1].unique()) < HALF_LEN for row in tokens)
    print(f"prompts with a token that occurs twice within a half: {ties} of {len(tokens)}\n")
    
    textbook = induction_hypothesis(q=Claim(offsets=[0]), k=Claim(offsets=[1]), v=Claim(offsets=[0]))
    info_results = {
        "[1.2] explanation: q=[0], k=[1], v=[0]": score(textbook),
        "  only its q=[0]": score(induction_hypothesis(q=Claim(offsets=[0]))),
        "  only its k=[1]": score(induction_hypothesis(k=Claim(offsets=[1]))),
        "  only its v=[0]": score(induction_hypothesis(v=Claim(offsets=[0]))),
    }
    print(f"{'only the induction heads':<40} loss recovered {HEADS_ONLY:.3f}")
    for name, (mean, std) in info_results.items():
        print(f"{name:<40} loss recovered {mean:.3f} ± {std:.3f}")

# %%

if MAIN:
    refined = induction_hypothesis(q=Claim(offsets=[0, 1, 2]), k=Claim(offsets=[1, 2, 3]), v=Claim(offsets=[0]))
    refined_plus = induction_hypothesis(q=Claim(offsets=[0, 1, 2, 3]), k=Claim(offsets=[0, 1, 2, 3, 4]), v=Claim(offsets=[0]))
    refined_results = {
        "k=[0,1]": score(induction_hypothesis(k=Claim(offsets=[0, 1]))),
        "k=[1,2]": score(induction_hypothesis(k=Claim(offsets=[1, 2]))),
        "k=[1,2,3]": score(induction_hypothesis(k=Claim(offsets=[1, 2, 3]))),
        "q=[0,1]": score(induction_hypothesis(q=Claim(offsets=[0, 1]))),
        "q=[0,1,2]": score(induction_hypothesis(q=Claim(offsets=[0, 1, 2]))),
        "refined: q=[0,1,2], k=[1,2,3], v=[0]": score(refined),
        "refined+: q=[0..3], k=[0..4], v=[0]": score(refined_plus),
        "control: k=[5]": score(induction_hypothesis(k=Claim(offsets=[5]))),
        "control: v=[1]": score(induction_hypothesis(v=Claim(offsets=[1]))),
    }
    tests.test_refined_results(refined_results, HEADS_ONLY)
    for name, (mean, std) in refined_results.items():
        print(f"{name:<38} loss recovered {mean:.3f} ± {std:.3f}")

# %%

if MAIN:
    patterns = {
        "the model": scrubbed_pattern(10, Claim(), Claim()),
        "[1.2] explanation: q=[0], k=[1]": scrubbed_pattern(10, Claim(offsets=[0]), Claim(offsets=[1])),
        "refined: q=[0,1,2], k=[1,2,3]": scrubbed_pattern(10, Claim(offsets=[0, 1, 2]), Claim(offsets=[1, 2, 3])),
        "control: k=[5]": scrubbed_pattern(10, Claim(), Claim(offsets=[5])),
    }
    utils.plot_stripes(patterns, HALF_LEN, "Head 1.10 on one prompt, under claims about tokens")

# %%

if MAIN:
    ladder = {
        "[1.2] circuit (which senders)": component_results[CIRCUIT],
        **info_results,
        **{name: refined_results[name] for name in ["k=[0,1]", "k=[1,2]", "k=[1,2,3]", "q=[0,1]", "q=[0,1,2]"]},
        **{name: value for name, value in refined_results.items() if name.startswith(("refined", "control"))},
    }
    colours = {name: "tab:red" for name in ladder if name.startswith("control")}
    colours |= {name: "tab:green" for name in ladder if name.startswith("refined")}
    colours |= {"[1.2] explanation: q=[0], k=[1], v=[0]": "tab:orange", "[1.2] circuit (which senders)": "tab:gray"}
    utils.plot_hypothesis_ladder(
        ladder, "Claims about which tokens the induction heads read",
        reference={"only the induction heads": HEADS_ONLY}, colours=colours,
    )

# %%

if MAIN:
    fresh_tokens = utils.repeated_random_tokens(BOS, (64,), HALF_LEN, t.Generator().manual_seed(1000), device)
    fresh_anchors = anchors(fresh_tokens)
    refined = induction_hypothesis(q=Claim(offsets=[0, 1, 2]), k=Claim(offsets=[1, 2, 3]), v=Claim(offsets=[0]))
    refined_plus = induction_hypothesis(q=Claim(offsets=[0, 1, 2, 3]), k=Claim(offsets=[0, 1, 2, 3, 4]), v=Claim(offsets=[0]))
    finalists = {
        "only the induction heads": (induction_hypothesis(), (HEADS_ONLY, 0)),
        "[1.2] explanation": (textbook, info_results["[1.2] explanation: q=[0], k=[1], v=[0]"]),
        "refined": (refined, refined_results["refined: q=[0,1,2], k=[1,2,3], v=[0]"]),
        "refined+": (refined_plus, refined_results["refined+: q=[0..3], k=[0..4], v=[0]"]),
        "control: k=[5]": (induction_hypothesis(k=Claim(offsets=[5])), refined_results["control: k=[5]"]),
    }
    changes = [score(hypothesis, fresh_tokens, fresh_anchors)[0] - first for hypothesis, (first, _) in finalists.values()]
    print(f"largest change among the {len(finalists)} scores: {max(changes, key=abs):+.3f}")

# %%

if MAIN:
    by_distance = {}
    for distance in range(1, 7):
        distance_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(200 + distance), device, distance=distance)
        with t.no_grad():
            values = tie_break(tie_preference(model, distance_parts))
        by_distance[distance] = (values.mean().item(), *utils.bootstrap_ci(t.mean, values))
        print(f"distance {distance}: tie-break {by_distance[distance][0]:+.2f} logits, 95% interval [{by_distance[distance][1]:+.2f}, {by_distance[distance][2]:+.2f}]")
    utils.plot_distance_curve(by_distance, "How far back does the model look to choose between two A's?")

# %%

@t.no_grad()
def patched_run(
    model: HookedTransformer, tokens: Int[Tensor, "batch seq"], q_donors: dict[str, Tensor] | None = None, k_donors: dict[str, Tensor] | None = None
) -> tuple[Float[Tensor, "batch d_vocab"], Float[Tensor, "batch seq"]]:
    q_donors, k_donors = q_donors or {}, k_donors or {}
    real = layer0_outputs(model, tokens)
    different = {id(donor): donor for donor in [*q_donors.values(), *k_donors.values()]}  # several senders often share a donor: run it once
    runs = {key: layer0_outputs(model, donor) for key, donor in different.items()}

    def read(donors: dict[str, Tensor]) -> Tensor:
        messages = {name: runs[id(donors[name])][name] if name in donors else real[name] for name in real}
        return model.b_O[0] + sum(messages.values())

    q_in, k_in, v_in = read(q_donors), read(k_donors), read({})
    resid = v_in + model.b_O[1] + sum(head1_forward(model, head, q_in, k_in, v_in) for head in range(model.cfg.n_heads))
    attention = sum(head1_attention(model, head, q_in, k_in)[:, -1] for head in INDUCTION) / len(INDUCTION)
    return resid[:, -1] @ model.W_U + model.b_U, attention


if MAIN:
    tests.test_patched_run(patched_run)

# %%

if MAIN:
    prompt = utils.tie_prompt(example, b_first=True, ends_with_x=True)
    stranger = utils.tie_prompt(utils.random_tie_parts(1, BOS, t.Generator().manual_seed(2), device), b_first=True, ends_with_x=True)
    strips = {"the model": patched_run(model, prompt)[1][0]}
    for sender in ["0.7", "0.4", "0.9"]:
        strips[f"{sender} removed from the keys"] = patched_run(model, prompt, k_donors={sender: stranger})[1][0]
    utils.plot_attention_strips(strips, utils.tie_labels(example, True, True), "Attention from the last A on one tie prompt that ends in X A (B is the right answer)")

# %%

def tie_experiment(model: HookedTransformer, parts: utils.TieParts, senders: list[str], side: str, donor: str) -> dict[str, Float[Tensor, "n"]]:
    """Attention on the right and wrong follower of A, and the preference for the right one, with some messages into the queries or keys replaced."""
    rows = t.arange(len(parts), device=parts.a.device)
    results = {"preference": 0, "right": 0, "wrong": 0}
    for b_first in (True, False):
        pos_b, pos_c = utils.follower_positions(parts, b_first)
        for ends_with_x in (True, False):
            tokens = utils.tie_prompt(parts, b_first, ends_with_x)
            source = tokens.clone()
            if donor == "unrelated":
                source = tokens.roll(1, dims=0)
            elif donor in ("swap", "filler"):
                back = parts.distance + (donor == "filler")  # how far before A the token to change is
                if side == "k":
                    in_b, in_c = pos_b - 1 - back, pos_c - 1 - back
                    source[:, in_b], source[:, in_c] = tokens[:, in_c], tokens[:, in_b]
                elif donor == "swap":
                    source = utils.tie_prompt(parts, b_first, not ends_with_x)
                else:
                    source[:, -1 - back] = parts.spare
            donors = {} if donor == "none" else {sender: source for sender in senders}
            logits, attention = patched_run(model, tokens, **{f"{side}_donors": donors})

            preference = logits[rows, parts.b] - logits[rows, parts.c]
            right, wrong = (pos_b, pos_c) if ends_with_x else (pos_c, pos_b)
            results["preference"] = results["preference"] + (preference if ends_with_x else -preference) / 4
            results["right"] = results["right"] + attention[:, right] / 4
            results["wrong"] = results["wrong"] + attention[:, wrong] / 4
    return results


if MAIN:
    tests.test_tie_experiment(tie_experiment)

# %%

if MAIN:
    pos_b, pos_c = utils.follower_positions(example, b_first=True)
    swapped = prompt.clone()
    swapped[:, [pos_b - 2, pos_c - 2]] = prompt[:, [pos_c - 2, pos_b - 2]]  # X and Y change places, in the donor only
    strips = {
        "the model": patched_run(model, prompt)[1][0],
        "0.4 swapped in the keys": patched_run(model, prompt, k_donors={"0.4": swapped})[1][0],
    }
    utils.plot_attention_strips(strips, utils.tie_labels(example, True, True), "The same prompt twice, attention from the last A: only 0.4's message into the keys differs", highlight=[pos_b, pos_c])

# %%

if MAIN:
    SENDERS = ["embed"] + [f"0.{h}" for h in range(N_HEADS)]
    runs = {"the model": tie_experiment(model, parts, [], "k", "none")}
    runs |= {f"{sender} removed": tie_experiment(model, parts, [sender], "k", "unrelated") for sender in SENDERS}
    runs |= {"0.4 swapped": tie_experiment(model, parts, ["0.4"], "k", "swap"), "0.4 filler control": tie_experiment(model, parts, ["0.4"], "k", "filler")}

# %%

if MAIN:
    find = {name: run["right"] + run["wrong"] for name, run in runs.items()}
    choose = {name: run["right"] - run["wrong"] for name, run in runs.items()}
    fig, ax = plt.subplots(figsize=(8.4, 6))
    for slope, note, corner in [(1, "all on the right follower", (0.76, 0.85)), (0, "a tie", (0.99, 0.02)), (-1, "all on the wrong follower", (0.76, -0.88))]:
        ax.plot([0, 1], [0, slope], color="gray", lw=1, ls="-" if slope else "--")
        ax.text(*corner, note, color="gray", fontsize=9, ha="right")
    styles = {  # colour, marker, size, position of the label
        "the model": ("black", "*", 170, (10, 12)),
        "0.7 removed": ("tab:orange", "o", 90, (-6, 22)),
        "0.4 removed": ("tab:blue", "o", 90, (-78, -14)),
        "0.4 swapped": ("tab:red", "D", 90, (12, -4)),
        "0.4 filler control": ("tab:green", "s", 230, (14, -10)),
    }
    start = (find["the model"].mean().item(), choose["the model"].mean().item())
    for name in runs:
        x, y = find[name].mean().item(), choose[name].mean().item()
        colour, marker, size, shift = styles.get(name, ("tab:gray", "o", 45, None))
        ax.scatter(x, y, color=colour, marker=marker, s=size, zorder=4 if name == "the model" else 3 if shift else 2)
        if shift:
            ax.annotate(name, (x, y), textcoords="offset points", xytext=shift, color=colour)
            ax.annotate("", (x, y), start, arrowprops={"arrowstyle": "->", "color": colour, "alpha": 0.4, "shrinkA": 9, "shrinkB": 7})
    ax.set(xlim=(-0.02, 1), ylim=(-1, 1), xlabel="find: attention on B plus attention on C", ylabel="choose: right follower minus wrong follower")
    ax.set_title("One message into the keys replaced (gray: each of the other 11 senders removed)", fontsize=11)
    plt.show()
    tests.test_find_and_choose(find, choose, runs)

# %%

if MAIN:
    print(f"{'keys':<20} {'find':>5} {'choose':>7}  {'95% interval':<16} {'preference':>10}")
    for name, run in runs.items():
        low, high = utils.bootstrap_ci(t.mean, choose[name])
        print(f"{name:<20} {find[name].mean():>5.2f} {choose[name].mean():>+7.2f}  [{low:+.2f}, {high:+.2f}]   {run['preference'].mean():>+10.2f}")
    print(f"\nwith 0.4 swapped, the preference is for the wrong token in {(runs['0.4 swapped']['preference'] < 0).float().mean():.0%} of the {N_TIES} sets")
    
    # how much do the swap and its control change 0.4's message at B and C?
    prompts, followers = utils.tie_prompt(parts, True, True), list(utils.follower_positions(parts, True))
    for name, back in [("swap", 2), ("filler control", 3)]:  # the exchanged tokens are this far before B and C
        donor = prompts.clone()
        donor[:, [pos - back for pos in followers]] = prompts[:, [pos - back for pos in followers[::-1]]]
        message, other = (layer0_outputs(model, x)["0.4"][:, followers] for x in (prompts, donor))
        size = (other - message).norm(dim=-1).mean() / message.norm(dim=-1).mean()
        print(f"{name:<15} changes 0.4's message by {size:.2f} of its norm")

# %%

if MAIN:
    def share(preference: Tensor, swapped: Tensor) -> Tensor:
        return (preference.mean(-1) - swapped.mean(-1)) / (2 * preference.mean(-1))
    
    
    share_maps = {}
    for distance in (1, 2):
        map_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(300 + distance), device, distance=distance)
        whole = tie_experiment(model, map_parts, [], "k", "none")["preference"]
        grid = t.zeros(len(SENDERS) + 1, 2)
        print(f"distance {distance}: preference {whole.mean():+.2f}")
        for column, side in enumerate("qk"):
            for row, senders in enumerate([*[[sender] for sender in SENDERS], SENDERS]):
                swapped = tie_experiment(model, map_parts, senders, side, "swap")["preference"]
                grid[row, column] = share(whole, swapped)
                if senders in (["0.4"], ["0.7"]):
                    low, high = utils.bootstrap_ci(share, whole, swapped)
                    print(f"  {senders[0]} into the {'queries' if side == 'q' else 'keys   '}: share {grid[row, column]:.2f}, 95% interval [{low:.2f}, {high:.2f}]")
        share_maps[f"X is {distance} before A"] = grid
    utils.plot_share_maps(share_maps, [*SENDERS, "all 13"], "Which message says what came before A?")

# %%

if MAIN:
    def score_story(parts: utils.TieParts, q_reads: list[str], k_reads: list[str]) -> tuple[Tensor, float, float]:
        """The preference for the right token, find and choose, when the queries and keys read only these senders from the real prompt."""
        preference, right, wrong = 0, 0, 0
        rows = t.arange(len(parts), device=parts.a.device)
        for b_first in (True, False):
            pos_b, pos_c = utils.follower_positions(parts, b_first)
            for ends_with_x in (True, False):
                prompts = utils.tie_prompt(parts, b_first, ends_with_x)
                q_source, k_source = prompts.roll(1, 0), prompts.roll(2, 0)
                logits, attention = patched_run(
                    model, prompts,
                    q_donors={sender: q_source for sender in SENDERS if sender not in q_reads},
                    k_donors={sender: k_source for sender in SENDERS if sender not in k_reads},
                )
                sign = 1 if ends_with_x else -1
                preference = preference + sign * (logits[rows, parts.b] - logits[rows, parts.c]) / 4
                right = right + attention[:, pos_b if ends_with_x else pos_c].mean().item() / 4
                wrong = wrong + attention[:, pos_c if ends_with_x else pos_b].mean().item() / 4
        return preference, right + wrong, right - wrong
    
    
    stories = {
        "everything (the model)": (SENDERS, SENDERS),
        "the [1.2] story": (["embed"], ["0.7"]),
        "the new story": (["embed", "0.7", "0.4"], ["0.7", "0.4"]),
        "new story, without 0.4 in the keys": (["embed", "0.7", "0.4"], ["0.7"]),
    }
    story_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(400), device)
    print(f"{'queries and keys read only':<36} {'find':>5} {'choose':>7} {'preference':>11}  95% interval")
    for name, (q_reads, k_reads) in stories.items():
        kept, found, chosen = score_story(story_parts, q_reads, k_reads)
        low, high = utils.bootstrap_ci(t.mean, kept)
        print(f"{name:<36} {found:>5.2f} {chosen:>+7.2f} {kept.mean():>+11.2f}  [{low:+.2f}, {high:+.2f}]")

# %%

if MAIN:
    my_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(500), device, distance=1, gap=12)
    for donor in ["none", "swap", "filler"]:
        mine = tie_experiment(model, my_parts, senders=["0.4"], side="k", donor=donor)
        print(f"{donor:<7} find {(mine['right'] + mine['wrong']).mean():.2f}   choose {(mine['right'] - mine['wrong']).mean():+.2f}   preference {mine['preference'].mean():+.2f}")

# %%

if MAIN:
    def unrepeated_random_tokens(bos, batch_shape, half_len, generator, device):
        """Random sequences of the same length with no repetition: not the task distribution."""
        toks = t.randint(1000, 10000, (*batch_shape, 2 * half_len + 1), generator=generator)
        toks[..., 0] = bos
        return toks.to(device)
    
    
    def unrepeated_per_position_resample(tokens, offsets, bos, half_len, generator):
        batch, seq = tokens.shape
        donors = unrepeated_random_tokens(bos, (seq, batch), half_len, generator, tokens.device)
        for j in range(seq):
            for d in offsets:
                if j - d >= 0:
                    donors[j, :, j - d] = tokens[:, j - d]
        return donors
    
    
    def raw_losses(hypotheses: dict) -> dict[str, float]:
        return {name: statistics.mean(scrubbed_loss(tokens, h) for _ in range(N_RESAMPLES)) for name, h in hypotheses.items()}
    
    
    to_compare = {"everything resampled": {}, "[1.2] explanation": textbook}
    task_losses = raw_losses(to_compare)
    task_sampler, task_per_position = utils.repeated_random_tokens, per_position_resample
    utils.repeated_random_tokens, per_position_resample = unrepeated_random_tokens, unrepeated_per_position_resample
    try:
        unrepeated_losses = raw_losses(to_compare)
    finally:
        utils.repeated_random_tokens, per_position_resample = task_sampler, task_per_position
    
    original = ANCHORS[0]
    print(f"{'':<26} {'raw loss (nats)':^24}   {'loss recovered':^38}")
    print(f"{'donors':<26} {'repeated':>11} {'unrepeated':>12}   {'repeated':>9} {'unrepeated':>12} {'same, old scale':>16}")
    for name in to_compare:
        task, other = task_losses[name], unrepeated_losses[name]
        task_random, other_random = task_losses["everything resampled"], unrepeated_losses["everything resampled"]
        recovered = [loss_recovered(task, original, task_random), loss_recovered(other, original, other_random), loss_recovered(other, original, task_random)]
        print(f"{name:<26} {task:>11.2f} {other:>12.2f}   {recovered[0]:>9.3f} {recovered[1]:>12.3f} {recovered[2]:>16.3f}")

# %%

def per_position_loss(logits: Float[Tensor, "batch seq d_vocab"], tokens: Int[Tensor, "batch seq"]) -> Float[Tensor, "position"]:
    """Next-token cross-entropy at each induction position, averaged over prompts."""
    logprobs = logits[:, POS].log_softmax(dim=-1)
    return -logprobs.gather(-1, tokens[:, POS.start + 1 : POS.stop + 1, None])[..., 0].mean(0)


if MAIN:
    tests.test_per_position_loss(per_position_loss)

# %%

if MAIN:
    curves = {
        name: sum(per_position_loss(scrubbed_logits(model, tokens, hypothesis, scrub_generator), tokens) for _ in range(N_RESAMPLES)) / N_RESAMPLES
        for name, hypothesis in [("the model", EVERYTHING), ("refined", refined), ("[1.2] explanation", textbook), ("everything resampled", {})]
    }
    utils.plot_per_position(curves, list(range(POS.start, POS.stop)), "Loss at each induction position under scrubbing")
    for name, curve in curves.items():
        print(f"{name:<22} position 21: {curve[0]:5.2f}   positions 22-24: {curve[1:4].mean():5.2f}   last 3 positions: {curve[-3:].mean():5.2f}")

# %%

if MAIN:
    @t.no_grad()
    def explanation_curve(context: str) -> Float[Tensor, "position"]:
        """Per-position loss under the [1.2] explanation. `context` picks the token before the match in the keys' donors."""
        draw = lambda: utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, scrub_generator, device)
        real, other0, other1 = layer0_outputs(model, tokens), layer0_outputs(model, draw()), layer1_outputs(model, draw())
        resid = model.b_O[0] + model.b_O[1] + sum(real[name] if name == "embed" else other0[name] for name in real)
        resid = resid + sum(other1[:, :, head] for head in range(N_HEADS) if head not in INDUCTION)
        where = t.arange(tokens.shape[1], device=device)
        for head in INDUCTION:
            q_copies, k_copies, v_copies = (per_position_resample(tokens, [offset], BOS, HALF_LEN, scrub_generator) for offset in (0, 1, 0))
            if context != "independent":
                for key in range(3, HALF_LEN + 1):  # the key at this position should match the query 19 places later
                    query = key + HALF_LEN - 1
                    before = q_copies[query, :, query - 1]  # what the query's donor has before its current token
                    before = before if context == "shared" else before.roll(1)
                    k_copies[key][:, [key - 2, key - 2 + HALF_LEN]] = before[:, None]  # in both halves, so the donor stays a repeated sequence
            inputs = [sender_restricted_input(model, copies, None, scrub_generator)[where, :, where].transpose(0, 1) for copies in (q_copies, k_copies, v_copies)]
            resid = resid + head1_forward(model, head, *inputs)
        return per_position_loss(resid @ model.W_U + model.b_U, tokens)
    
    
    for context in ["independent", "shared", "shuffled"]:
        runs_21 = t.stack([explanation_curve(context) for _ in range(N_RESAMPLES)])  # (resample, position)
        early = runs_21[:, 1:4].mean(1)
        print(f"{context:<12} position 21: {runs_21[:, 0].mean():5.2f}   positions 22-24: {early.mean():5.2f} ± {early.std():.2f}")

# %%

if MAIN:
    my_hypothesis = induction_hypothesis(q=Claim(offsets=[0, 1, 2]), k=Claim(senders=["0.4", "0.7"], offsets=[1, 2, 3]), v=Claim(offsets=[0]))
    mean, std = score(my_hypothesis)
    print(f"my hypothesis: loss recovered {mean:.3f} ± {std:.3f}")

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # "a" to "e"
        "Q4": "",  # "a" to "e"
        "Q5": "",  # "a" to "e"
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
    from quiz import Interval, Quiz
    
    quiz = Quiz(
        {
            "Q1": Interval("c", points=2),
            "Q2": Interval("e", points=2),
            "Q3": Interval("b", points=3),
            "Q4": Interval("a", points=3),
            "Q5": Interval("d", points=3),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    EDGES = {"Q1": [0.1, 0.3, 0.6, 0.85], "Q2": [-0.5, 0, 0.3, 0.6], "Q3": [-0.5, 0, 0.5, 0.9], "Q4": [-0.5, 0, 0.3, 0.6], "Q5": [0.2, 0.4, 0.55, 0.8]}
    
    # Q1: the toy
    CLAMPED_SUM = lambda rows: (rows[:, 0] + rows[:, 1]).clamp(max=9)
    q1_runs = [
        loss_recovered(scrubbed_toy_loss(toy_x, resample(CLAMPED_SUM), resample(NO_CONSTRAINT)), toy_original, toy_random) for _ in range(5)
    ]
    
    # Q3: 0.4's message into the keys comes from the prompt with X and Y exchanged, and into the queries from the prompt with the other ending
    def swap_both_sides(parts: utils.TieParts) -> Tensor:
        preference, rows = 0, t.arange(len(parts), device=parts.a.device)
        for b_first in (True, False):
            pos_x, pos_y = (pos - 1 - parts.distance for pos in utils.follower_positions(parts, b_first))
            for ends_with_x in (True, False):
                prompts, other_ending = (utils.tie_prompt(parts, b_first, ending) for ending in (ends_with_x, not ends_with_x))
                exchanged = prompts.clone()
                exchanged[:, pos_x], exchanged[:, pos_y] = prompts[:, pos_y], prompts[:, pos_x]
                logits, _ = patched_run(model, prompts, q_donors={"0.4": other_ending}, k_donors={"0.4": exchanged})
                sign = 1 if ends_with_x else -1
                preference = preference + sign * (logits[rows, parts.b] - logits[rows, parts.c]) / 4
        return preference
    
    
    # Q4: the A before C becomes a new token, and the A before B stays
    with t.no_grad():
        one_a = tie_preference(lambda prompts: model(replace_before(prompts, parts.c, new_tokens.c)), parts)
    
    others = [sender for sender in SENDERS if sender != "0.4"]
    without_04 = Claim(senders=others)
    ratio = lambda new, old: new.mean(-1) / old.mean(-1)
    intact, both_swapped = runs["the model"]["preference"], swap_both_sides(parts)
    others_swapped = tie_experiment(model, parts, others, "k", "swap")["preference"]
    results = {
        "Q1": (statistics.mean(q1_runs), statistics.stdev(q1_runs)),
        "Q2": (ratio(others_swapped, intact).item(), utils.bootstrap_ci(ratio, others_swapped, intact)),
        "Q3": (ratio(both_swapped, intact).item(), utils.bootstrap_ci(ratio, both_swapped, intact)),
        "Q4": (ratio(one_a[1], preference[1]).item(), utils.bootstrap_ci(ratio, one_a[1], preference[1])),  # both are B minus C, so the sign cancels
        "Q5": score(induction_hypothesis(q=without_04, k=without_04)),
    }
    print(f"Q1: s only via min(s, 9): loss recovered {results['Q1'][0]:.3f} ± {results['Q1'][1]:.3f} (inputs with s < 9: {(nodes['s'] < 9).float().mean():.0%})")
    print(f"Q2: everyone but 0.4 swapped into the keys: {others_swapped.mean():+.2f} logits, {results['Q2'][0]:+.2f} of the model's, 95% interval [{results['Q2'][1][0]:+.2f}, {results['Q2'][1][1]:+.2f}]")
    print(f"Q3: 0.4 swapped on both sides: {both_swapped.mean():+.2f} logits, {results['Q3'][0]:+.2f} of the model's, 95% interval [{results['Q3'][1][0]:+.2f}, {results['Q3'][1][1]:+.2f}]")
    print(f"Q4: only the A before B: preference for C {-one_a[1].mean():+.2f} logits after Y A, {results['Q4'][0]:+.2f} of 1️⃣'s, 95% interval [{results['Q4'][1][0]:+.2f}, {results['Q4'][1][1]:+.2f}]")
    print(f"Q5: q and k read every sender but 0.4: loss recovered {results['Q5'][0]:.3f} ± {results['Q5'][1]:.3f}")
    
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.6))
    titles = ["Q1: clamped sum", "Q2: all but 0.4 swapped", "Q3: 0.4 swapped twice", "Q4: one earlier A", "Q5: without 0.4"]
    for ax, (name, (value, spread)), title in zip(axes, results.items(), titles):
        low, high = spread if isinstance(spread, tuple) else (value - spread, value + spread)
        bounds = [-1.5 if name in ("Q2", "Q3", "Q4") else 0.0, *EDGES[name], 1.05]
        for i, (bottom, top) in enumerate(zip(bounds, bounds[1:])):
            ax.axhspan(bottom, top, color="tab:blue", alpha=0.18 if i % 2 else 0.06)
            ax.text(0.93, (bottom + top) / 2, "abcde"[i], ha="center", va="center", color="gray")
        ax.errorbar([0.5], [value], yerr=[[value - low], [high - value]], marker="o", capsize=5, color="tab:red")
        ax.annotate(f"{value:.2f}", (0.5, value), textcoords="offset points", xytext=(9, 4), fontsize=9)
        ax.set(xlim=(0, 1), ylim=(bounds[0], bounds[-1]), xticks=[], title=title)
        ax.set_ylabel("loss recovered" if name in ("Q1", "Q5") else "relative to the model")
    plt.tight_layout()
    plt.show()
    
    # the written key must still be what these runs produce
    for name, (value, _) in results.items():
        letter = "abcde"[sum(value >= edge for edge in EDGES[name])]
        assert letter == quiz.questions[name].key, f"{name} key has drifted: {value:.3f} is in interval {letter}"
    print("The written key matches these runs.")

# %%

if MAIN:
    far_parts = utils.random_tie_parts(N_TIES, BOS, t.Generator().manual_seed(302), device, distance=2)
    far_intact, far_swapped = tie_experiment(model, far_parts, [], "k", "none")["preference"], swap_both_sides(far_parts)
    low, high = utils.bootstrap_ci(ratio, far_swapped, far_intact)
    print(f"distance 2, 0.4 swapped on both sides: {far_swapped.mean():+.2f} logits, against {far_intact.mean():+.2f} for the model")
    print(f"that's {ratio(far_swapped, far_intact):+.2f} of it, 95% interval [{low:+.2f}, {high:+.2f}]")

# %%
