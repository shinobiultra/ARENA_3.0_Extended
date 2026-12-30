# %%


import math
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from jaxtyping import Bool, Float, Int
from torch import Tensor

device = "cuda" if t.cuda.is_available() else "cpu"

# Make sure exercises are in the path
chapter = "chapter6_sparse_feature_methods"
section = "part3_sae_pathologies_dashboards"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part3_sae_pathologies_dashboards.tests as tests
import part3_sae_pathologies_dashboards.utils as utils

MAIN = __name__ == "__main__"
LETTERS = utils.LETTERS

# %%

if MAIN:
    gemma = utils.Gemma(device)
    word_ids, words = gemma.common_words()
    letter = t.tensor([LETTERS.index(word[0].upper()) for word in words], device=device)  # 0 for A, 25 for Z
    
    for prompt in "AB":
        before, after = utils.PROMPTS[prompt]
        print(f"--- prompt {prompt} ---\n{before} short{after}")
    
    answers = {prompt: gemma.answer(word_ids, prompt) for prompt in "AB"}
    spelled = {prompt: answers[prompt].top_token == gemma.letter_ids[letter] for prompt in "AB"}
    print("\nmost likely next token:")
    for word in ["short", "music", "government", "xml"]:
        said = [gemma.tokenizer.decode(answers[prompt].top_token[words.index(word)]) for prompt in "AB"]
        print(f"    {word:<12} A: {said[0]!r}   B: {said[1]!r}")
    print(f"\nright on {spelled['A'].float().mean():.1%} of {len(words):,} words with prompt A, and on {spelled['B'].float().mean():.1%} with prompt B")

# %%

if MAIN:
    scope = utils.GemmaScope(l0=59, device=device)
    W_dec = scope.W_dec
    x = {prompt: gemma.read(word_ids, prompt) for prompt in "AB"}  # the residual stream after layer 3, at the word
    codes = {prompt: scope.encode(x[prompt]) for prompt in "AB"}
    train = t.rand(len(words), generator=t.Generator().manual_seed(0)).to(device) < 0.5
    print(f"activations {tuple(x['A'].shape)}, codes {tuple(codes['A'].shape)}, {(codes['A'] > 0).sum(1).float().mean():.0f} latents on per word")

# %%

def find_letter_latents(fires: Bool[Tensor, "word latent"], is_letter: Bool[Tensor, "word"], min_gain: float = 0.03) -> list[int]:
    """The latents that, taken together, are the best detector of a letter. Chosen greedily, by F1."""
    chosen, best = [], 0.0
    covered = t.zeros_like(is_letter)
    while True:
        together = fires | covered[:, None]
        hits = together[is_letter].sum(0)
        f1 = 2 * hits / (together.sum(0) + is_letter.sum())
        latent = int(f1.argmax())
        gain = f1[latent].item() - best
        if gain < min_gain or gain <= 0:
            return chosen
        chosen.append(latent)
        best = f1[latent].item()
        covered = together[:, latent]


if MAIN:
    tests.test_find_letter_latents(find_letter_latents)

# %%

if MAIN:
    S = LETTERS.index("S")
    latents = {S: find_letter_latents(codes["A"][train] > 0, letter[train] == S)}
    s_on = (codes["A"][:, latents[S]] > 0).any(1)
    print(f"S latents: {latents[S]}")
    print(f"of the held-out words they are on for, {(letter[s_on & ~train] == S).float().mean():.0%} start with S")

# %%

def dashboard(activation: Float[Tensor, "word"], words: list[str], k: int = 12, seed: int = 0) -> dict[str, list[tuple[str, float]]]:
    """The strongest examples of a latent, and a random sample of the words it's on for."""
    on = (activation > 0).nonzero().flatten()
    strongest = on[activation[on].argsort(descending=True, stable=True)][:k]
    sample = on[t.randperm(len(on), generator=t.Generator().manual_seed(seed)).to(on.device)][:k]
    return {name: [(words[i], activation[i].item()) for i in rows.tolist()] for name, rows in [("top", strongest), ("random", sample)]}

# %%

if MAIN:
    def show_dashboard(latent: int, k: int = 12) -> None:
        activation = codes["A"][:, latent]
        print(f"latent {latent}: on for {(activation > 0).sum():,} of {len(words):,} words")
        for name, examples in dashboard(activation, words, k).items():
            print(f"    {name + ':':<8}" + ", ".join(f"{word} {value:.0f}" for word, value in examples))
    
    
    show_dashboard(latents[S][0])
    print(f"\nThe same latent on Neuronpedia: https://www.neuronpedia.org/gemma-2-2b/3-gemmascope-res-16k/{latents[S][0]}")

# %%

if MAIN:
    s_words = (~train & (letter == S) & spelled["A"]).nonzero().flatten()  # commonest first
    s_latent_on = s_on[s_words]
    b_on = (codes["A"][:, find_letter_latents(codes["A"][train] > 0, letter[train] == LETTERS.index("B"))] > 0).any(1)
    print(f"held-out S-words that Gemma spells correctly: {len(s_words)}")
    print(f"the S latent is on for {s_latent_on.float().mean():.0%} of them (the B latent for {b_on[s_words].float().mean():.0%})")
    
    utils.plot_word_wall(
        [words[i] for i in s_words[:150]], s_latent_on[:150].tolist(),
        "The 150 commonest of these words. Blue: the S latent is on. White: it's silent.",
    )  # fmt: skip

# %%

if MAIN:
    letter_direction, holes, covered, own_words, letter_on = {}, {}, {}, {}, {}
    for c in range(26):
        if (train & (letter == c)).sum() < 20:
            continue
        latents[c] = find_letter_latents(codes["A"][train] > 0, letter[train] == c)
        on = {prompt: (codes[prompt][:, latents[c]] > 0).any(1) for prompt in "AB"}
        own = ~train & (letter == c) & spelled["A"]
        precision = (letter[on["A"] & ~train] == c).float().mean()
        silent = (own & ~on["A"] & ~on["B"]).nonzero().flatten()
        if precision >= 0.75 and on["A"][own].float().mean() >= 0.3 and len(silent) >= 15:
            holes[c] = silent[:60]
            covered[c] = utils.equally_common(holes[c], (own & on["A"] & on["B"]).nonzero().flatten())  # we'll need these in Part 2
            own_words[c], letter_on[c] = own.nonzero().flatten(), on["A"][own]
            letter_direction[c] = x["A"][train & (letter == c)].mean(0) - x["A"][train & (letter != c)].mean(0)
    print(f"{len(holes)} letters, {sum(len(rows) for rows in holes.values())} holes: {' '.join(LETTERS[c] for c in holes)}\n")
    
    
    def who_writes(rows: Int[Tensor, "row"], c: int) -> Float[Tensor, "row 3"]:
        """How far each word reaches along letter c's direction: the letter's latents, the most active other latent, everything else."""
        unit = letter_direction[c] / letter_direction[c].norm()
        reach = (x["A"][rows] - x["A"][train & (letter != c)].mean(0)) @ unit  # measured from the average of the other words
        letter_latents = codes["A"][rows][:, latents[c]] @ (W_dec[latents[c]] @ unit)
        activation, strongest = codes["A"][rows].index_fill(1, t.tensor(latents[c], device=device), 0).max(1)
        other = activation * (W_dec[strongest] @ unit)
        return t.stack([letter_latents, other, reach - letter_latents - other], dim=1)
    
    
    bars = [
        (f"S latent on\n(mean of {letter_on[S].sum()} words)", *who_writes(own_words[S][letter_on[S]], S).mean(0).tolist()),
        (f"S latent silent\n(mean of {(~letter_on[S]).sum()} words)", *who_writes(own_words[S][~letter_on[S]], S).mean(0).tolist()),
    ]
    bars += [(word, *who_writes(t.tensor([words.index(word)], device=device), S)[0].tolist()) for word in ["song", "stone", "short", "system"]]
    print("along the S direction         all   S latent   most active other latent")
    for name, *parts in bars:
        print(f"{name.replace(chr(10), ' '):<27} {sum(parts):>5.1f} {parts[0]:>10.1f} {parts[1]:>14.1f}")
    by_letter = {LETTERS[c]: tuple(who_writes(own_words[c][mask], c)[:, 1].mean().item() for mask in [letter_on[c], ~letter_on[c]]) for c in holes}
    means = np.mean(list(by_letter.values()), axis=0)
    print(f"\nmost active other latent, mean of {len(holes)} letters: {means[0]:.1f} where the letter's latent is on, {means[1]:.1f} where it's silent")
    utils.plot_who_writes(bars, by_letter)

# %%

def delete_latents(
    x: Float[Tensor, "word d_model"], codes: Float[Tensor, "word latent"], W_dec: Float[Tensor, "latent d_model"], latents: Int[Tensor, "word k"]
) -> Float[Tensor, "word d_model"]:
    """The activations without the contributions of the given latents."""
    activation = codes.gather(1, latents)
    return x - (activation[..., None] * W_dec[latents]).sum(1)


if MAIN:
    tests.test_delete_latents(delete_latents)

# %%

def letter_margin(letter_logits: Float[Tensor, "word 26"], letter: Int[Tensor, "word"]) -> Float[Tensor, "word"]:
    """Logit of each word's own first letter, minus the mean logit of the other 25."""
    own = letter_logits.gather(1, letter[:, None])[:, 0]
    return own - (letter_logits.sum(1) - own) / (letter_logits.shape[1] - 1)

# %%

if MAIN:
    margin = {prompt: letter_margin(answers[prompt].letter_logits, letter) for prompt in "AB"}
    
    
    def drop(prompt: str, rows: Int[Tensor, "row"], edited: Float[Tensor, "row d_model"]) -> Float[Tensor, "row"]:
        """How much of its letter margin each word in `rows` loses when `edited` takes the place of its activation."""
        new = gemma.answer(word_ids[rows], prompt, replace=edited)
        return margin[prompt][rows] - letter_margin(new.letter_logits, letter[rows])
    
    
    short = words.index("short")
    on_for_short = (codes["A"][short] > 0).nonzero().flatten()
    copies = t.full_like(on_for_short, short)  # the same word, once for each latent we delete
    drops = drop("A", copies, delete_latents(x["A"][copies], codes["A"][copies], W_dec, on_for_short[:, None]))
    
    strongest = drops.argsort(descending=True)[:3]
    print(f"{len(on_for_short)} latents are on for `short`, whose margin is {margin['A'][short]:.1f}. The largest drops:")
    for i in strongest.tolist():
        print(f"    without latent {on_for_short[i]:>5}: {drops[i]:.2f}")
    print()
    show_dashboard(int(on_for_short[strongest[0]]))
    utils.plot_one_at_a_time(codes["A"][short, on_for_short], drops, on_for_short, "`short`: every latent that's on, deleted one at a time")

# %%

def who_holds_it(
    rows: Int[Tensor, "row"],
    x: dict[str, Float[Tensor, "word d_model"]],
    codes: dict[str, Float[Tensor, "word latent"]],
    W_dec: Float[Tensor, "latent d_model"],
    skip: list[int],
    drop: Callable[[str, Tensor, Tensor], Tensor],
) -> dict[str, Tensor]:
    """The latent whose deletion costs each word most on prompt A, and what deleting it costs on A and on B."""
    active = codes["A"][rows] > 0
    active[:, skip] = False
    which, latent = active.nonzero(as_tuple=True)  # one entry for every (word, latent) pair to try
    pairs = rows[which]
    drops = drop("A", pairs, delete_latents(x["A"][pairs], codes["A"][pairs], W_dec, latent[:, None]))
    table = t.full(active.shape, -t.inf, device=drops.device)
    table[which, latent] = drops
    drop_a, winner = table.max(dim=1)
    drop_b = drop("B", rows, delete_latents(x["B"][rows], codes["B"][rows], W_dec, winner[:, None]))
    return {"latent": winner, "drop_A": drop_a, "drop_B": drop_b}


if MAIN:
    tests.test_who_holds_it(who_holds_it)

# %%

if MAIN:
    winner = {c: who_holds_it(holes[c], x, codes, W_dec, latents[c], drop) for c in holes}
    
    n_on = {prompt: (codes[prompt] > 0).sum(0) for prompt in "AB"}  # for each latent, the number of words it's on for
    print("word        winner   drop on A      B   on for, on A       B   most active on")
    for i, latent, drop_a, drop_b in list(zip(holes[S].tolist(), *(winner[S][key].tolist() for key in ["latent", "drop_A", "drop_B"])))[:9]:
        examples = ", ".join(word for word, _ in dashboard(codes["A"][:, latent], words, k=5)["top"])
        print(f"{words[i]:<10} {latent:>7} {drop_a:>11.2f} {drop_b:>6.2f} {n_on['A'][latent]:>14,} {n_on['B'][latent]:>7,}   {examples}")

# %%

if MAIN:
    def share_wrong(answer: utils.Answers, rows: Int[Tensor, "row"]) -> float:
        """The share of words whose most likely next token isn't the word's own first letter."""
        return (answer.top_token != gemma.letter_ids[letter[rows]]).float().mean().item()
    
    
    def errors_without(rows: dict[int, Tensor], deleted: dict[int, Tensor]) -> dict[int, float]:
        """For each letter, the share of wrong first letters on prompt B, when the listed latents (one row per word) are deleted."""
        edited = {c: delete_latents(x["B"][r], codes["B"][r], W_dec, deleted[c]) for c, r in rows.items()}
        return {c: share_wrong(gemma.answer(word_ids[r], "B", replace=edited[c]), r) for c, r in rows.items()}
    
    
    def show_errors(table: dict[str, dict[int, float]]) -> None:
        print("deleted                       wrong first letters on prompt B, mean over letters [95% interval]")
        for name, by_letter in table.items():
            mean, low, high = utils.interval_over_letters(list(by_letter.values()))
            print(f"{name:<29} {mean:>5.0%} [{low:.0%}, {high:.0%}]")
    
    
    generator = t.Generator().manual_seed(0)
    nothing = {c: t.empty(len(rows), 0, dtype=t.long, device=device) for c, rows in holes.items()}  # no latents to delete
    winners = {c: winner[c]["latent"][:, None] for c in holes}
    most_active = {c: codes["A"][rows].argmax(1, keepdim=True) for c, rows in holes.items()}
    at_random = {}
    for c, rows in holes.items():
        candidates = (codes["B"][rows] > 0).float().scatter(1, t.cat([winners[c], most_active[c]], dim=1), 0)
        at_random[c] = t.multinomial(candidates.cpu(), 1, generator=generator).to(device)
    wrong_without = {
        "nothing": errors_without(holes, nothing),
        "the winner": errors_without(holes, winners),
        "the most active latent": errors_without(holes, most_active),
        "a random latent": errors_without(holes, at_random),
    }
    show_errors(wrong_without)

# %%

if MAIN:
    letter_latents = {c: t.tensor(latents[c], device=device).expand(len(rows), -1) for c, rows in covered.items()}
    other_latent = {c: codes["A"][rows].index_fill(1, letter_latents[c][0], 0).argmax(1, keepdim=True) for c, rows in covered.items()}
    deletions = {
        "nothing": nothing,
        "the letter's latent": letter_latents,
        "the most active other latent": other_latent,
        "both": {c: t.cat([letter_latents[c], other_latent[c]], dim=1) for c in covered},
    }
    wrong_covered = {name: errors_without(covered, deleted) for name, deleted in deletions.items()}
    print("words on which the letter's latent is on")
    show_errors(wrong_covered)
    
    print("\nadded to what's wrong anyway, mean over letters [95% interval]")
    for name, table, deleted in [("holes, without the winner", wrong_without, "the winner"), ("these words, without the letter's latent", wrong_covered, "the letter's latent")]:
        mean, low, high = utils.interval_over_letters([table[deleted][c] - table["nothing"][c] for c in holes])
        print(f"{name:<41} {mean:+.0%} [{low:+.0%}, {high:+.0%}]")
    
    print("\nletter margin lost on these words, mean over letters")
    for name, deleted in deletions.items():
        lost = [drop("B", rows, delete_latents(x["B"][rows], codes["B"][rows], W_dec, deleted[c])).mean().item() for c, rows in covered.items()]
        print(f"{name:<29} {np.mean(lost):.2f}")

# %%

def split_contribution(
    contribution: Float[Tensor, "word d_model"], direction: Float[Tensor, "d_model"]
) -> tuple[Float[Tensor, "word d_model"], Float[Tensor, "word d_model"]]:
    """The part of each contribution along `direction`, and the rest."""
    unit = direction / direction.norm()
    piece = (contribution @ unit)[:, None] * unit
    return piece, contribution - piece


if MAIN:
    tests.test_split_contribution(split_contribution)

# %%

if MAIN:
    contribution = {c: codes["B"][holes[c], winner[c]["latent"]][:, None] * W_dec[winner[c]["latent"]] for c in holes}
    
    i = holes[S].tolist().index(short)
    letter_piece, rest = split_contribution(contribution[S][[i]], letter_direction[S])
    row = holes[S][[i]]
    short_logits = {
        name: gemma.answer(word_ids[row], "B", replace=x["B"][row] - removed).letter_logits[0]
        for name, removed in [("nothing", 0 * rest), ("only the letter piece", letter_piece), ("only the rest", rest)]
    }
    print(f"latent {winner[S]['latent'][i]} writes a vector of length {contribution[S][i].norm():.1f}: letter piece {letter_piece.norm():.1f}, rest {rest.norm():.1f}\n")
    print("deleted                  the three most likely letters")
    for name, logits in short_logits.items():
        print(f"{name:<24} " + ", ".join(f"{LETTERS[k]} {logits[k]:.1f}" for k in logits.topk(3).indices.tolist()))
    short_lengths = (letter_piece.norm().item(), rest.norm().item())
    utils.plot_word_cut("short", short_lengths, short_logits)

# %%

def compare_cuts(
    contribution: Float[Tensor, "word d_model"],
    direction: Float[Tensor, "d_model"],
    controls: dict[str, Float[Tensor, "d_model"]],
    ask: Callable[[Tensor], utils.Answers],
) -> dict[str, utils.Answers]:
    """What the model answers after each cut, and after controls that are as long as the letter piece."""
    letter_piece, rest = split_contribution(contribution, direction)
    size = (contribution @ direction / direction.norm())[:, None]  # signed: negative if the piece points backwards
    removed = {
        "nothing": t.zeros_like(contribution),
        "only the letter piece": letter_piece,
        "only the rest": rest,
        "the rest, shortened": t.nn.functional.normalize(rest, dim=1) * size.abs(),  # zeros stay zeros
    }
    for name, other in controls.items():
        removed[name] = size * other / other.norm()
    return {name: ask(vectors) for name, vectors in removed.items()}


if MAIN:
    tests.test_compare_cuts(compare_cuts)

# %%

if MAIN:
    generator = t.Generator().manual_seed(1)
    cuts = {}
    for c, rows in holes.items():
        others = [k for k in holes if k != c]
        controls = {
            "another letter's direction": letter_direction[others[int(t.randint(len(others), (1,), generator=generator))]],
            "a random direction": t.randn(x["B"].shape[1], generator=generator).to(device),
        }
        cuts[c] = compare_cuts(
            contribution[c], letter_direction[c], controls, lambda removed: gemma.answer(word_ids[rows], "B", replace=x["B"][rows] - removed)
        )
    
    wrong = {name: {c: share_wrong(cuts[c][name], rows) for c, rows in holes.items()} for name in cuts[S]}
    print("deleted                       wrong first letters, mean over letters [95% interval]")
    for name, by_letter in wrong.items():
        mean, low, high = utils.interval_over_letters(list(by_letter.values()))
        print(f"{name:<28}  {mean:>4.0%} [{low:.0%}, {high:.0%}]")
    extra, low, high = utils.interval_over_letters([wrong["only the letter piece"][c] - wrong["only the rest"][c] for c in holes])
    print(f"\nletter piece minus rest: {extra:+.0%} [{low:+.0%}, {high:+.0%}], larger in {sum(wrong['only the letter piece'][c] > wrong['only the rest'][c] for c in holes)} of {len(holes)} letters")
    utils.plot_cut_in_two("short", short_lengths, short_logits, wrong)

# %%

if MAIN:
    unit = {c: direction / direction.norm() for c, direction in letter_direction.items()}
    table = t.zeros(len(holes), len(holes))
    for i, (c, rows) in enumerate(holes.items()):
        size = (contribution[c] @ unit[c])[:, None]
        for k, other in enumerate(holes):
            table[i, k] = share_wrong(gemma.answer(word_ids[rows], "B", replace=x["B"][rows] - size * unit[other]), rows)
    
    off_diagonal = table.masked_fill(t.eye(len(holes), dtype=bool), 0)
    print(f"the word's own letter: {table.diag().mean():.0%} wrong, any other letter: {off_diagonal.sum() / (len(holes) * (len(holes) - 1)):.0%}")
    print("the three largest entries off the diagonal:")
    for index in off_diagonal.flatten().topk(3).indices.tolist():
        c, other = list(holes)[index // len(holes)], list(holes)[index % len(holes)]
        print(f"    words with {LETTERS[c]}, direction of {LETTERS[other]}: {off_diagonal.flatten()[index]:.0%} wrong; cosine of the two directions {unit[c] @ unit[other]:.2f}")
    utils.plot_every_direction(table, [LETTERS[c] for c in holes])

# %%

def save_the_lookup() -> tuple[float, float]:
    """The place of `hat`: (letter S, everything else)."""
    return 0.0, 5.0


if MAIN:
    tests.test_save_the_lookup(save_the_lookup)

# %%

if MAIN:
    places = {"short": (1.0, 5.0), "hat": save_the_lookup()}
    toy_short = t.tensor([places["short"]])
    toy = compare_cuts(toy_short, t.tensor([1.0, 0.0]), {}, lambda removed: utils.nearest_word(toy_short - removed, places))
    for name, nearest in toy.items():
        print(f"delete {name:<24} the nearest word is {nearest[0]:<6} so the model says {nearest[0][0].upper()}")

# %%

def swap_letter_piece(
    contribution: Float[Tensor, "word d_model"],
    direction: Float[Tensor, "d_model"],
    new_direction: Float[Tensor, "word d_model"],
    factor: float = 1.0,
) -> Float[Tensor, "word d_model"]:
    """The contribution, with another letter's piece in the place of its own. Each word has a new direction of its own."""
    letter_piece, rest = split_contribution(contribution, direction)
    length = letter_piece.norm(dim=1, keepdim=True)
    return rest + factor * length * new_direction / new_direction.norm(dim=1, keepdim=True)


if MAIN:
    tests.test_swap_letter_piece(swap_letter_piece)

# %%

if MAIN:
    at = holes[S].tolist().index(short)
    row, own_contribution = holes[S][[at]], contribution[S][[at]]
    base = x["B"][row] - own_contribution
    table_word = words.index("table")
    versions = {"short, untouched": x["B"][row], "without its S": base + split_contribution(own_contribution, letter_direction[S])[1]}
    for new in "TPMAC":
        versions[f"S replaced by {new}"] = base + swap_letter_piece(own_contribution, letter_direction[S], letter_direction[LETTERS.index(new)][None])
    versions["the whole vector of table"] = x["B"][[table_word]]
    
    forged = []
    print("the vector at the word        begins with   written again is")
    for name, vector in versions.items():
        begins, again = (gemma.tokenizer.decode(gemma.answer(word_ids[row], prompt, replace=vector).top_token).strip() for prompt in ["B", "B, written again"])
        forged.append((name, begins, again))
        print(f"{name:<29} {begins:<13} {again}")

# %%

if MAIN:
    rows = t.cat(list(holes.values()))
    own = letter[rows]
    piece_length = t.cat([(contribution[c] @ letter_direction[c] / letter_direction[c].norm()).abs() for c in holes])
    generator = t.Generator().manual_seed(3)
    vectors = {name: [] for name in ["nothing changed", "whole vector of another word", "letter piece deleted", "letter piece replaced", "replaced, twice as long"]}
    new_letters, other_words, by_chance = [], [], []
    held_out = (~train & spelled["B"]).nonzero().flatten()
    for c, r in holes.items():
        new, chance = utils.draw_new_letters(answers["B"].letter_logits[r], c, list(holes), generator)
        pool = held_out[letter[held_out] != c]
        other = pool[t.randint(len(pool), (len(r),), generator=generator).to(device)]
        new_direction = t.stack([letter_direction[k] for k in new.tolist()])
        base = x["B"][r] - contribution[c]
        vectors["nothing changed"].append(x["B"][r])
        vectors["whole vector of another word"].append(x["B"][other])
        vectors["letter piece deleted"].append(base + split_contribution(contribution[c], letter_direction[c])[1])
        vectors["letter piece replaced"].append(base + swap_letter_piece(contribution[c], letter_direction[c], new_direction))
        vectors["replaced, twice as long"].append(base + swap_letter_piece(contribution[c], letter_direction[c], new_direction, factor=2))
        new_letters.append(new)
        other_words.append(other)
        by_chance.append(t.full((len(r),), chance))
    
    new_letters, other_words = t.cat(new_letters), t.cat(other_words)
    says = {name: {q: gemma.answer(word_ids[rows], q, replace=t.cat(v)).top_token for q in ["B", "B, written again"]} for name, v in vectors.items()}
    start = says["nothing changed"]
    fair = (start["B"] == gemma.letter_ids[own]) & (start["B, written again"] == word_ids[rows]) & (piece_length >= 2)
    print(f"{fair.sum()} holes with a letter piece of at least 2, on which Gemma gets both answers right\n")
    print("                                begins with            written again is")
    print("the vector at the word          old letter  written   old word   word written in")
    two_questions = {}
    for name, answer in says.items():
        whole_vector = name == "whole vector of another word"
        old_letter, old_word = (answer["B"] == gemma.letter_ids[own])[fair], (answer["B, written again"] == word_ids[rows])[fair]
        target = letter[other_words] if whole_vector else new_letters
        new_letter = f"{(answer['B'] == gemma.letter_ids[target])[fair].float().mean():.0%}" if whole_vector or "replaced" in name else "-"
        new_word = f"{(answer['B, written again'] == word_ids[other_words])[fair].float().mean():.0%}" if whole_vector else "-"
        two_questions[name] = (old_letter.float().mean().item(), old_word.float().mean().item())
        print(f"{name:<30} {two_questions[name][0]:>11.0%} {new_letter:>8} {two_questions[name][1]:>10.0%} {new_word:>17}")
    
    fooled = fair & (says["letter piece deleted"]["B"] != gemma.letter_ids[own])
    still = (says["letter piece deleted"]["B, written again"] == word_ids[rows])[fooled].float().mean()
    print(f"\n{fooled.sum()} words get a wrong first letter when the letter piece is deleted; {still:.0%} of these words are written again correctly")
    print(f"a random guess would hit the new letter in {t.cat(by_chance)[fair.cpu()].mean():.0%} of the cases")
    utils.plot_two_questions(forged, two_questions, int(fair.sum()))

# %%

if MAIN:
    said = {c: cuts[c]["only the letter piece"].letter_logits.argmax(1) for c in holes}
    broken = {c: (cuts[c]["only the letter piece"].top_token != gemma.letter_ids[c]) & (cuts[c]["nothing"].top_token == gemma.letter_ids[c]) for c in holes}
    print(", ".join(f"{words[i]} → {LETTERS[k]}" for i, k in zip(holes[S][broken[S]].tolist(), said[S][broken[S]].tolist())))
    
    pairs = [(words[i], LETTERS[k].lower()) for c in holes for i, k in zip(holes[c][broken[c]].tolist(), said[c][broken[c]].tolist())]
    print(f"\nin all letters, {len(pairs)} words broke; for {sum(k in word[1:] for word, k in pairs) / len(pairs):.0%} of them, the wrong answer is a later letter of the same word")
    no_letter = sum((~t.isin(cuts[c]["only the letter piece"].top_token, gemma.letter_ids)).sum().item() for c in holes)
    print(f"answers that aren't a letter at all: {no_letter}")

# %%

def runner_up(letter_logits: Float[Tensor, "word 26"], letter: Int[Tensor, "word"]) -> tuple[Float[Tensor, "word"], Int[Tensor, "word"]]:
    """How far each word's own letter is ahead of the best other letter, and which letter that is."""
    own = letter_logits.gather(1, letter[:, None])
    best_other, second = letter_logits.scatter(1, letter[:, None], -t.inf).max(dim=1)
    return own[:, 0] - best_other, second


if MAIN:
    tests.test_runner_up(runner_up)

# %%

if MAIN:
    broke = t.cat(list(broken.values()))  # in the order of `rows` and `own`
    new_answer = t.cat(list(said.values()))
    lead, second = runner_up(answers["B"].letter_logits[rows], own)  # before anything is deleted
    in_word = t.tensor([LETTERS[k].lower() in words[i][1:] for i, k in zip(rows.tolist(), second.tolist())], device=device)
    print("among the words that broke:")
    print(f"    the second choice before the cut was already a later letter of the word: {in_word[broke].float().mean():.0%}")
    print(f"    the wrong answer after the cut is that second choice:                    {(new_answer == second)[broke].float().mean():.0%}")
    for word in ["small", "short"]:
        at = rows == words.index(word)
        print(f"`{word}`: second choice before the cut {LETTERS[second[at]]}, answer after the cut {LETTERS[new_answer[at]]}")

# %%

if MAIN:
    was_right = t.cat([cuts[c]["nothing"].top_token == gemma.letter_ids[c] for c in holes])
    fifth = t.bucketize(piece_length, t.quantile(piece_length[was_right], t.tensor([0.2, 0.4, 0.6, 0.8], device=device)))
    print("length of the letter piece    words that break")
    for k in range(5):
        group = was_right & (fifth == k)
        print(f"{piece_length[group].min():>10.1f} to {piece_length[group].max():<10.1f} {broke[group].float().mean():>12.0%}")
    winners = t.cat([winner[c]["latent"] for c in holes])
    print("\nletter piece      share of the holes   words their winner is on for (median): prompt A   prompt B")
    for name, group in [("shorter than 2", piece_length < 2), ("2 or longer", piece_length >= 2)]:
        print(f"{name:<16} {group.float().mean():>19.0%} {n_on['A'][winners[group]].median():>48,} {n_on['B'][winners[group]].median():>10,}")
    utils.plot_breaks(piece_length[was_right], lead[was_right], broke[was_right], [words[i] for i in rows[was_right].tolist()], label=["short", "small", "special"])

# %%

if MAIN:
    def fails_without(removed: dict[int, Tensor]) -> Bool[Tensor, "hole"]:
        """For every hole of every letter: right when nothing is deleted, wrong on prompt B after `removed[c]` is subtracted."""
        wrong_now = [gemma.answer(word_ids[r], "B", replace=x["B"][r] - removed[c]).top_token != gemma.letter_ids[c] for c, r in holes.items()]
        return t.cat(wrong_now) & was_right
    
    
    without_whole = fails_without(contribution)
    print(f"without the whole contribution {without_whole.sum()} words fail, without the letter piece {broke.sum()}")
    print(f"of the words that fail without the whole contribution, {broke[without_whole].float().mean():.0%} also fail without the letter piece")
    
    generator, shuffled = t.Generator().manual_seed(2), []
    for _ in range(20):  # each word gets a letter piece as long as that of some other word with the same letter
        borrowed = {c: contribution[c][t.randperm(len(r), generator=generator).to(device)] for c, r in holes.items()}
        without_borrowed = fails_without({c: split_contribution(borrowed[c], letter_direction[c])[0] for c in holes})
        shuffled.append(without_borrowed[without_whole].float().mean().item())
    print(f"... and without a letter piece borrowed from another word of the same letter: {np.mean(shuffled):.0%} (at most {max(shuffled):.0%} in 20 draws)")

# %%

if MAIN:
    def cut_word(word: str) -> None:
        """Find the latent that holds the word's first letter, cut its contribution in two, and print Gemma's answers."""
        row, c = t.tensor([words.index(word)], device=device), LETTERS.index(word[0].upper())
        skip = latents.get(c, [])
        is_on = bool((codes["A"][row][:, skip] > 0).any())
        latent = who_holds_it(row, x, codes, W_dec, skip, drop)["latent"]
        direction = x["A"][train & (letter == c)].mean(0) - x["A"][train & (letter != c)].mean(0)
        piece, rest = split_contribution(codes["B"][row, latent][:, None] * W_dec[latent], direction)
        said = [LETTERS[gemma.answer(word_ids[row], "B", replace=x["B"][row] - cut).letter_logits.argmax()] for cut in [0 * piece, piece, rest]]
        print(
            f"{word:<10} the letter's latents are {'on    ' if is_on else 'silent'}   latent {latent.item():>5} writes {piece.norm():>4.1f} + {rest.norm():>4.1f}"
            f"   Gemma says {said[0]}, without the letter piece {said[1]}, without the rest {said[2]}"
        )
    
    
    for word in ["short", "sunset", "phone", "knife", "hour"]:
        if word in words:
            cut_word(word)

# %%

def coverage_by_commonness(
    fires: Bool[Tensor, "word latent"],
    letter: Int[Tensor, "word"],
    train: Bool[Tensor, "word"],
    usable: Bool[Tensor, "word"],
    letters: list[int],
    n_bins: int = 5,
    min_gain: float = 0.03,
) -> dict[str, Tensor]:
    """The share of words on which the letter's latents are on, from the commonest words to the rarest."""
    latents = {c: find_letter_latents(fires[train], letter[train] == c, min_gain) for c in letters}
    own, other, precision = [], [], []
    for k, c in enumerate(letters):
        rows = (~train & usable & (letter == c)).nonzero().flatten()
        for shares, source in [(own, c), (other, letters[(k + 1) % len(letters)])]:
            covered = fires[rows][:, latents[source]].any(1).float()
            shares.append(t.stack([group.mean() for group in covered.tensor_split(n_bins)]))
        on = fires[:, latents[c]].any(1) & ~train
        precision.append((letter[on] == c).float().mean())
    return {"own": t.stack(own), "other": t.stack(other), "precision": t.stack(precision)}

# %%

if MAIN:
    def studied(letter: Tensor, train: Tensor, usable: Tensor) -> list[int]:
        """The letters with at least 75 words to test on."""
        return [c for c in range(26) if (~train & usable & (letter == c)).sum() >= 75]
    
    
    def show_coverage(family: dict[str, dict[str, Tensor]]) -> None:
        print(f"{'':<16} covered: all  commonest fifth  rarest fifth   precision   another letter's latents: commonest, rarest fifth")
        for name, result in family.items():
            own, other = result["own"].mean(0), result["other"].mean(0)
            print(f"{name:<16} {own.mean():>12.2f} {own[0]:>16.2f} {own[-1]:>13.2f} {result['precision'].mean():>11.2f} {other[0]:>32.2f} {other[-1]:>7.2f}")
    
    
    MIN_GAINS = [0.03, 0.01, 0.003]  # we'll look at the first one now, and at the others later
    GEMMA_TITLE = "Gemma 2 2B: from dense to sparse"
    gemma_letters = studied(letter, train, spelled["A"])
    sweep = {gain: {GEMMA_TITLE: {}} for gain in MIN_GAINS}
    for l0 in utils.GemmaScope.SPARSITIES:
        fires = utils.GemmaScope(l0, device).encode(x["A"]) > 0
        for gain in MIN_GAINS:
            sweep[gain][GEMMA_TITLE][f"{l0} on"] = coverage_by_commonness(fires, letter, train, spelled["A"], gemma_letters, min_gain=gain)
    
    coverage = sweep[0.03][GEMMA_TITLE]
    print(f"mean of {len(gemma_letters)} letters")
    show_coverage(coverage)
    utils.plot_coverage(
        {GEMMA_TITLE: {name: result["own"] for name, result in coverage.items()}},
        {GEMMA_TITLE: t.stack([result["other"].mean(0) for result in coverage.values()]).mean(0)},
    )

# %%

def split_without_holes(n_own: int = 100) -> Bool[Tensor, "word latent"]:
    """Which latents are on for each word with the letter, commonest first. No latent is ever on for any other word."""
    common = n_own // 5
    fires = t.zeros(n_own, 6, dtype=t.bool)
    fires[common:, 0] = True  # one latent for all the rarer words
    for k in range(5):  # and five small ones share the common words
        fires[k * common // 5 : (k + 1) * common // 5, 1 + k] = True
    return fires


if MAIN:
    tests.test_split_without_holes(split_without_holes)

# %%

if MAIN:
    toy_own = split_without_holes()
    toy_fires = t.cat([toy_own, toy_own, t.zeros(200, toy_own.shape[1], dtype=t.bool)])  # training words, held-out words, words with other letters
    toy_letter = t.tensor([0] * 200 + [1] * 200)
    toy_train = t.tensor(([True] * 100 + [False] * 100) * 2)
    print("coverage of the toy, from the commonest fifth to the rarest")
    for gain in MIN_GAINS:
        fifths = coverage_by_commonness(toy_fires, toy_letter, toy_train, t.ones(400, dtype=t.bool), [0, 1], min_gain=gain)["own"][0]
        print(f"    min_gain {gain:<6}", " ".join(f"{share:.2f}" for share in fifths))

# %%

if MAIN:
    def show_sweep(title: str) -> None:
        """Coverage of the commonest and the rarest fifth, for each threshold, and the dictionaries whose commonest fifth isn't the lowest."""
        print("covered, commonest / rarest fifth   " + "".join(f"min_gain {gain:<9}" for gain in MIN_GAINS))
        for name in sweep[0.03][title]:
            fifths = [sweep[gain][title][name]["own"].mean(0) for gain in MIN_GAINS]
            print(f"{name:<35} " + "".join(f"{own[0]:.2f} / {own[-1]:.2f}       " for own in fifths))
        for gain in MIN_GAINS:
            for name, result in sweep[gain][title].items():
                own = result["own"].mean(0)
                if own.argmin() != 0:
                    print(f"the commonest fifth isn't the lowest: {name}, min_gain {gain}, all five: " + " ".join(f"{share:.2f}" for share in own))
    
    
    show_sweep(GEMMA_TITLE)
    activations = utils.GemmaScope(28, device).encode(x["A"])
    strict, lenient = (find_letter_latents(activations[train] > 0, letter[train] == S, gain) for gain in (0.03, 0.003))
    print(f"\nwith 28 on, the strict search finds {len(strict)} S latent, the lenient one {len(lenient)}. The ones that were turned down:")
    for latent in [j for j in lenient if j not in strict]:
        on = activations[:, latent] > 0
        print(f"    on for {on.sum():>4} words, {(letter[on] == S).float().mean():.0%} with S: {', '.join(word for word, _ in dashboard(activations[:, latent], words, k=7)['top'])}")
    utils.plot_min_gain(sweep)

# %%

my_answers = {  # one letter each, "a" to "e"; for Q5 a ranking such as "A < B = C"
    "Q1": "",
    "Q2": "",
    "Q3": "",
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
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("e", points=2),
        "Q3": Interval("b", points=2),
        "Q4": Interval("d", points=3),
        "Q5": Ranking("C < B < A"),
    }
)
quiz.score(my_answers)

# %%

if MAIN:
    EDGES = {"Q1": [0.01, 0.03, 0.15, 0.30], "Q2": [0.15, 0.35, 0.55, 0.75], "Q3": [0.10, 0.40, 0.60, 0.80], "Q4": [0.40, 0.55, 0.70, 0.84]}
    
    
    def wrong_after(removed: dict[int, Tensor]) -> float:
        """The share of wrong first letters on prompt B, averaged over the letters, when `removed[c]` is subtracted from letter c's holes."""
        return np.mean([share_wrong(gemma.answer(word_ids[rows], "B", replace=x["B"][rows] - removed[c]), rows) for c, rows in holes.items()])
    
    
    letter_pieces = {c: split_contribution(contribution[c], letter_direction[c])[0] for c in holes}
    q = {}
    
    # Q1: the whole contribution goes, and half of the letter piece comes back. For the reveal: half of the letter piece goes, and the rest stays
    q["Q1"] = wrong_after({c: contribution[c] - 0.5 * letter_pieces[c] for c in holes})
    half_piece = wrong_after({c: 0.5 * letter_pieces[c] for c in holes})
    
    # Q2: honest pays for both directions, the hole pays for the diagonal
    length_s, length_w = 1, 5
    q["Q2"] = (length_s + length_w) - math.hypot(length_s, length_w)
    
    # Q3: the same S-words, but each one counts as often as it occurs
    s_words = (~train & (letter == S) & spelled["A"]).nonzero().flatten()
    s_latent_on = (codes["A"][s_words][:, latents[S]] > 0).any(1).float()
    occurrences = utils.count_in_text(gemma, word_ids)[s_words]
    q["Q3"] = ((s_latent_on * occurrences).sum() / occurrences.sum()).item()
    
    # Q4: ten times the letter piece
    q["Q4"] = wrong_after({c: 10 * letter_pieces[c] for c in holes})
    
    # Q5: a vector as long as the letter piece, along the direction of the letter in second place
    second_letter_vector = {}
    for c, rows in holes.items():
        _, second = runner_up(answers["B"].letter_logits[rows], letter[rows])
        direction = t.stack([x["A"][train & (letter == k)].mean(0) - x["A"][train & (letter != k)].mean(0) for k in second.tolist()])
        second_letter_vector[c] = letter_pieces[c].norm(dim=1, keepdim=True) * direction / direction.norm(dim=1, keepdim=True)
    q["Q5"] = {
        "A": wrong_after(letter_pieces),
        "B": wrong_after({c: letter_pieces[c] + second_letter_vector[c] for c in holes}),
        "C": wrong_after(second_letter_vector),
    }
    
    for name, value in q.items():
        if name == "Q5":
            key = Ranking.from_values(value, eps=0.03).key_text
            print(f"Q5: {({run: round(float(v), 3) for run, v in value.items()})} -> {key}")
            assert key == quiz.questions["Q5"].key_text, name
        else:
            key = "abcde"[sum(value >= edge for edge in EDGES[name])]
            print(f"{name}: {value:.3f} -> {key}")
            assert key == quiz.questions[name].key, name
    print("The written key matches these runs.\n")
    
    ten_times = t.cat([gemma.answer(word_ids[rows], "B", replace=x["B"][rows] - 10 * letter_pieces[c]).top_token != gemma.letter_ids[c] for c, rows in holes.items()])
    print(f"Q1: half of the letter piece deleted, the rest left alone: {half_piece:.3f}")
    print(f"Q3: {len(s_words)} words, which occur {int(occurrences.sum()):,} times. Every word counted once: {s_latent_on.mean():.3f}")
    print(f"Q4: letter piece shorter than 2: {ten_times[piece_length < 2].float().mean():.3f} wrong, 2 or longer: {ten_times[piece_length >= 2].float().mean():.3f}")
    print(f"Q5: with nothing deleted: {np.mean(list(wrong['nothing'].values())):.3f}")
    
    lesson = {
        "Q1": ("the whole contribution", np.mean(list(wrong_without["the winner"].values()))),
        "Q2": ("both lengths 1", 2 - math.sqrt(2)),
        "Q3": ("every word once", s_latent_on.mean().item()),
        "Q4": ("the piece once", q["Q5"]["A"]),
        "Q5": ("nothing", np.mean(list(wrong["nothing"].values()))),
    }
    xlabels = {"Q1": "wrong first letters", "Q2": "saved on every occurrence", "Q3": "S latent on", "Q4": "wrong first letters", "Q5": "wrong first letters"}
    utils.plot_quiz_runs(q, EDGES, lesson, xlabels, {name: quiz.questions[name].key_text if name == "Q5" else quiz.questions[name].key for name in q})
    if device == "cuda":
        print(f"peak GPU memory of the whole lesson: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

# %%

if MAIN:
    GPT2_TITLE = "GPT-2 Small: from narrow to wide"
    gpt2 = utils.load_gpt2(device)
    gpt2_ids, gpt2_words = utils.gpt2_words(gpt2.tokenizer)
    gpt2_x = utils.gpt2_activations(gpt2, gpt2_ids).clone()
    gpt2_letter = t.tensor([LETTERS.index(word[0].upper()) for word in gpt2_words], device=device)
    gpt2_train = t.rand(len(gpt2_words), generator=t.Generator().manual_seed(0)).to(device) < 0.5
    everything = t.ones_like(gpt2_train)
    gpt2_letters = studied(gpt2_letter, gpt2_train, everything)
    sweep = {gain: {GPT2_TITLE: {}} for gain in MIN_GAINS}
    for width in utils.SPLITTING_WIDTHS:
        sae = utils.load_sae(utils.SPLITTING_RELEASE, f"{utils.SPLITTING_HOOK}_{width}", device)
        fires = utils.fires_on(sae, gpt2_x)
        for gain in MIN_GAINS:
            sweep[gain][GPT2_TITLE][f"{width:,} latents"] = coverage_by_commonness(fires, gpt2_letter, gpt2_train, everything, gpt2_letters, min_gain=gain)
    
    for gain in [0.03, 0.003]:
        print(f"min_gain {gain}, mean of {len(gpt2_letters)} letters")
        show_coverage(sweep[gain][GPT2_TITLE])
        print()
    utils.plot_min_gain(sweep)

# %%

if MAIN:
    def cut_along(direction: dict[int, Tensor]) -> tuple[float, float]:
        """The mean length of the letter pieces along these directions, and the share of wrong first letters without them."""
        lengths, errors = [], []
        for c, rows_c in holes.items():
            piece, _ = split_contribution(contribution[c], direction[c])
            lengths.append(piece.norm(dim=1).mean().item())
            errors.append(share_wrong(gemma.answer(word_ids[rows_c], "B", replace=x["B"][rows_c] - piece), rows_c))
        return np.mean(lengths), np.mean(errors)
    
    
    print("direction               held-out words read   cosine with ours   length of the letter piece   wrong without it")
    print(f"{'mean difference':<23} {'':>19} {1:>18.2f} {cut_along(letter_direction)[0]:>28.1f} {cut_along(letter_direction)[1]:>18.0%}")
    for l2 in [1e-1, 1e-3, 1e-5]:
        probe = utils.train_letter_probe(x["A"][train], letter[train], l2=l2)  # one weight vector per letter
        read = (utils.apply_probe(probe, x["A"][~train]).argmax(1) == letter[~train]).float().mean()
        direction = {c: probe.weight[c] - probe.weight.mean(0) for c in holes}
        cosine = np.mean([t.cosine_similarity(direction[c], letter_direction[c], dim=0).item() for c in holes])
        length, errors = cut_along(direction)
        print(f"{f'probe, L2 penalty {l2:g}':<23} {read:>19.1%} {cosine:>18.2f} {length:>28.1f} {errors:>18.0%}")

# %%

if MAIN:
    ATTN_LAYER, HALF, REPEAT_LATENT = 5, 40, 43256
    attn_sae = utils.load_sae(utils.ATTN_RELEASE, f"blocks.{ATTN_LAYER}.hook_z", device)
    heads, d_head = gpt2.cfg.n_heads, gpt2.cfg.d_head
    z = utils.hook_z(gpt2, utils.induction_tokens(gpt2, half_length=HALF, seed=1), ATTN_LAYER)[:, 1 + HALF :].flatten(0, 1)  # the repeated half
    z_mean = utils.hook_z(gpt2, utils.pile_tokens(gpt2), ATTN_LAYER)[:, 1:].flatten(0, 1).mean(0)  # ordinary text
    
    encoder = attn_sae.W_enc[:, REPEAT_LATENT].reshape(heads, d_head)
    adds = ((z - attn_sae.b_dec.reshape(heads, d_head)) * encoder).sum(-1).mean(0)
    still_active = []
    for head in range(heads):
        edited = z.clone()
        edited[:, head] = z_mean[head]
        still_active.append(utils.encode_hook_z(attn_sae, edited)[:, REPEAT_LATENT].mean().item())
    print(f"latent {REPEAT_LATENT}: mean activation {utils.encode_hook_z(attn_sae, z)[:, REPEAT_LATENT].mean():.2f}, bias {attn_sae.b_enc[REPEAT_LATENT]:.2f}")
    print("head                 " + " ".join(f"{h:>5}" for h in range(heads)))
    print("adds                 " + " ".join(f"{value:>+5.2f}" for value in adds.tolist()))
    print("activation without it" + " ".join(f"{value:>5.2f}" for value in still_active))

# %%

if MAIN:
    import tempfile
    
    page = Path(tempfile.gettempdir()) / f"latent_{REPEAT_LATENT}.html"
    utils.render_with_sae_vis(attn_sae, gpt2, utils.pile_tokens(gpt2)[:, :64], REPEAT_LATENT, str(page))
    print("written to your folder for temporary files, open it in a browser:", page.name)
    print(f"on Neuronpedia: https://www.neuronpedia.org/gpt2-small/5-att-kk/{REPEAT_LATENT}")

# %%
