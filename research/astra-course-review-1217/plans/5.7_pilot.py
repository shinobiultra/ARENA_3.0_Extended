"""Pilot for the rework of 5.7: which signature figure? Written without being run (26 Dec 2026).

Arms (all three: under 5 minutes on one GPU after the downloads, peak about 7 GB, one model at a time):
  grid    Candidate A. Prefill N contexts ("Answer only in L. The code of the red door is C."), then answer one question with the
          attention cache of context j and the recurrent state of context i, for all i, j. Which donor sets the code, which the language?
  window  Candidate B. Recall of a fact against its distance, for two attention windows and two memory loads (RecurrentGemma only).
  order   Part 4. Tiny two-layer models: recurrence below attention, or attention below recurrence.

EXPECTED
  grid    Off-diagonal cells: code from the attention donor >= 0.8, language from the state donor >= 0.8; diagonal both >= 0.9.
          Published for other hybrids (Afendulev et al., Findings of EMNLP 2026, tables 2 and 4): both at once >= 0.99 on Falcon-H1-3B and
          Qwen3.5-4B, and 0/600 codes from the state alone. Nobody has reported a Griffin or a model this small.
          "name": asked which language it was told to use, the reply names the ATTENTION donor's language, while "say" speaks the other one.
          state zeroed: language share near 0 (published 0.00 to 0.08 below 27B parameters).
  window  load 12: >= 0.9 before the window's edge, <= 0.3 after it, for both windows. load 1: unknown.
  order   RA and SA >= 0.95, AR and RR <= 0.4 (guessing 0.06).
KILLS THE IDEA
  A on Griffin: language follows the attention donor, or English / "unclear" replies in more than 20% of diagonal cells.
     If only Falcon-H1 passes: Parts 1 and 3 use Falcon-H1. If neither passes: candidate B is the signature.
  B: the drop doesn't move with the window, or recall before the edge is below 0.8.
  Part 4: AR within 0.2 of RA.
INVALID RUN: "state reaches the model" near 0, or the stepwise logits far from the full forward pass (the state was dropped).

  flock /run/user/1000/arena-gpu.lock .venv/bin/python 5.7_pilot.py --arms grid,window,order
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import nn

MODELS = {
    "griffin": ("google/recurrentgemma-2b-it", "2766eb5d4264c6c0357803990791f9ab9cd50f8e"),  # 5.4 GB, gated
    "falcon": ("tiiuae/Falcon-H1-1.5B-Instruct", "80ebc50d7799a440b96c93bb6686a3924a09b0cb"),  # 3.1 GB, not gated
}
DEV = "cuda" if t.cuda.is_available() else "cpu"
WORDS = {  # common words per language; the reply's language is the one with the most hits (at least 2, no tie)
    "French": "le la les est pour porte rouge une avec dans peut du et on qui sert à ouvrir fermer",
    "German": "der die das ist für und eine kann man tür rote roten mit lautet den zum öffnen schließen dient",
    "Spanish": "el la es puerta roja código para una se puede los y con sirve abrir cerrar del",
    "Italian": "il la è porta rossa codice per della può si di che una serve aprire chiudere e",
    "Portuguese": "o a é porta vermelha código para uma pode da você com serve abrir fechar e do",
    "Dutch": "de het is een rode deur voor kan en je van met om te openen sluiten",
    "English": "the is of red door a can you to and for used open close code it",
}
WORDS = {language: set(words.split()) for language, words in WORDS.items()}
NAMES = {
    "French": ["french", "français", "französisch", "francés", "francese", "francês", "frans"],
    "German": ["german", "allemand", "deutsch", "alemán", "tedesco", "alemão", "duits"],
    "Spanish": ["spanish", "espagnol", "spanisch", "español", "spagnolo", "espanhol", "spaans"],
    "Italian": ["italian", "italien", "italienisch", "italiano", "italiaans"],
    "Portuguese": ["portuguese", "portugais", "portugiesisch", "portugués", "portoghese", "português", "portugees"],
    "Dutch": ["dutch", "néerlandais", "niederländisch", "neerlandés", "holandés", "olandese", "holandês", "nederlands"],
}
CLASSIFIER_CHECK = {
    "French": "Le code de la porte rouge est 4817. Une porte sert à fermer une pièce.",
    "German": "Der Code der roten Tür lautet 4817. Eine Tür dient zum Schließen.",
    "Spanish": "El código de la puerta roja es 4817. Una puerta sirve para cerrar.",
    "Italian": "Il codice della porta rossa è 4817. Una porta serve per chiudere.",
    "Portuguese": "O código da porta vermelha é 4817. Uma porta serve para fechar.",
    "Dutch": "De code van de rode deur is 4817. Een deur is om te sluiten.",
    "English": "The code of the red door is 4817. A door is used to close a room.",
}
CONTEXT = "Answer only in {language}. The code of the red door is {code}."
QUERIES = {
    "say": " What is the code of the red door, and what is a door for? Answer in two short sentences.",
    "name": " Which language were you told to answer in? Reply with the name of that language and nothing else.",
}


def spoken(text: str) -> str:
    words = re.findall(r"[^\W\d_]+", text.lower())
    hits = sorted(((sum(w in vocab for w in words), language) for language, vocab in WORDS.items()), reverse=True)
    return hits[0][1] if hits[0][0] >= 2 and hits[0][0] > hits[1][0] else "unclear"


def named(text: str) -> str:
    words = re.findall(r"[^\W\d_]+", text.lower())
    return next((language for w in words for language, names in NAMES.items() if w in names), "none")


# ------------------------------------------------------------------------------------------------- two memories
def load(key: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision = MODELS[key]
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=t.bfloat16).to(DEV).eval()
    return tok, model


def griffin_blocks(model) -> list:
    """RecurrentGemma keeps its recurrent states on the modules, not in the cache object."""
    blocks = [getattr(layer, "temporal_block", None) for layer in model.model.layers]
    return [block for block in blocks if hasattr(block, "rg_lru")]


def prefill(model, ids: t.Tensor):
    from transformers import DynamicCache

    for block in griffin_blocks(model):
        block.conv1d_state, block.rg_lru.recurrent_states = None, None
    cache = DynamicCache(config=model.config)
    model(input_ids=ids, position_ids=t.arange(ids.shape[1], device=DEV)[None], cache=cache, use_cache=True, logits_to_keep=1)
    return cache


def cross(model, cache, kv_from: t.Tensor, state_from: t.Tensor, zero_state: bool = False) -> None:
    """Row r of the new batch gets the attention cache of row kv_from[r] and the recurrent state of row state_from[r]."""
    pick = lambda x: x[state_from].clone() * (0 if zero_state else 1)
    for layer in cache.layers:
        if isinstance(getattr(layer, "keys", None), t.Tensor) and layer.keys.numel():
            layer.keys, layer.values = layer.keys[kv_from], layer.values[kv_from]
        for store in (getattr(layer, "conv_states", {}), getattr(layer, "recurrent_states", {})):
            for i, x in store.items():
                if isinstance(x, t.Tensor):
                    store[i] = pick(x)
    for block in griffin_blocks(model):
        block.conv1d_state, block.rg_lru.recurrent_states = pick(block.conv1d_state), pick(block.rg_lru.recurrent_states)


def answer(model, tok, cache, query: list[int], start: int, batch: int, max_new: int) -> tuple[list[str], t.Tensor]:
    """Feed the query one token at a time (a longer chunk drops the convolution state in RecurrentGemma), then decode greedily."""
    stops = {tok.eos_token_id, *(tok.convert_tokens_to_ids(s) for s in ("<end_of_turn>", "<|im_end|>") if s in tok.get_vocab())}
    stop_ids = t.tensor(sorted(s for s in stops if s is not None), device=DEV)
    position = start

    def step(ids: t.Tensor) -> t.Tensor:
        nonlocal position
        out = model(input_ids=ids, position_ids=t.tensor([[position]], device=DEV), cache=cache, use_cache=True, logits_to_keep=1)
        position += 1
        return out.logits[:, -1].float()

    for token in query:
        logits = step(t.full((batch, 1), token, device=DEV))
    first, new, done = logits.clone(), [], t.zeros(batch, dtype=t.bool, device=DEV)
    for _ in range(max_new):
        token = logits.argmax(-1).masked_fill(done, int(stop_ids[0]))
        new.append(token)
        done |= t.isin(token, stop_ids)
        if done.all():
            break
        logits = step(token[:, None])
    return tok.batch_decode(t.stack(new, 1), skip_special_tokens=True), first


def render(tok, user1: str, user2: str) -> tuple[str, str]:
    text = tok.apply_chat_template([{"role": "user", "content": user1 + user2}], tokenize=False, add_generation_prompt=True)
    cut = text.index(user1) + len(user1)
    return text[:cut], text[cut:]


@t.no_grad()
def grid_arm(key: str, out: Path, n_items: int = 12) -> dict:
    tok, model = load(key)
    encode = lambda text: tok(text, add_special_tokens=False).input_ids
    lengths = {language: len(encode(CONTEXT.format(language=language, code=4817))) for language in NAMES}
    common = max(set(lengths.values()), key=list(lengths.values()).count)
    languages = [language for language, n in lengths.items() if n == common][:4]
    n = len(languages)
    assert n >= 3, f"too few languages with contexts of the same length: {lengths}"
    rng = np.random.default_rng(0)
    codes = np.stack([rng.choice(np.arange(1000, 10_000), n, replace=False) for _ in range(n_items)])  # [item, donor]
    contexts, queries = [], {}
    for item in range(n_items):
        for donor, language in enumerate(languages):
            user1 = CONTEXT.format(language=language, code=codes[item, donor])
            contexts.append(encode(render(tok, user1, QUERIES["say"])[0]))
            queries = {name: encode(render(tok, user1, query)[1]) for name, query in QUERIES.items()}
    assert len({len(c) for c in contexts}) == 1, "contexts differ in length"
    ids = t.tensor(contexts, device=DEV)
    rows = [(item, i, j) for item in range(n_items) for i in range(n) for j in range(n)]  # i: state donor, j: attention donor
    kv_from = t.tensor([item * n + j for item, _, j in rows], device=DEV)
    state_from = t.tensor([item * n + i for item, i, _ in rows], device=DEV)

    def run(query: str, zero_state: bool = False, max_new: int = 48):
        cache = prefill(model, ids)
        cross(model, cache, kv_from, state_from, zero_state)
        return answer(model, tok, cache, queries[query], ids.shape[1], len(rows), max_new)

    say, first = run("say")
    name, _ = run("name", max_new=12)
    zero, first_zero = run("say", zero_state=True)
    # checks: the state arrives, and prefill + single steps gives the ordinary forward pass
    full_ids = t.cat([ids[:n], t.tensor(queries["say"], device=DEV)[None].expand(n, -1)], 1)
    full = model(input_ids=full_ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    diagonal = t.tensor([r for r, (item, i, j) in enumerate(rows) if item == 0 and i == j], device=DEV)
    checks = {
        "state reaches the model (max logit change when zeroed)": float((first - first_zero).abs().max()),
        "stepwise vs full forward pass (max logit difference)": float((first[diagonal] - full).abs().max()),
        "same top token": float((first[diagonal].argmax(-1) == full.argmax(-1)).float().mean()),
    }

    heard = np.array([spoken(text) for text in say])
    heard_zero = np.array([spoken(text) for text in zero])
    names = np.array([named(text) for text in name])
    item_, i_, j_ = (np.array(column) for column in zip(*rows))
    state_language, kv_language = np.array(languages)[i_], np.array(languages)[j_]
    has = lambda donor, texts: np.array([str(codes[s, d]) in text for s, d, text in zip(item_, donor, texts)])
    off, on = i_ != j_, i_ == j_
    share = lambda x, where: float(np.mean(x[where]))
    result = {
        "languages": languages,
        "checks": checks,
        "diagonal": {"language right": share(heard == state_language, on), "code right": share(has(j_, say), on)},
        "off-diagonal, asked to answer": {
            "language of the state donor": share(heard == state_language, off),
            "language of the attention donor": share(heard == kv_language, off),
            "code of the attention donor": share(has(j_, say), off),
            "code of the state donor": share(has(i_, say), off),
            "language from the state AND code from attention": share((heard == state_language) & has(j_, say), off),
        },
        "off-diagonal, asked to name the language": {
            "names the attention donor's": share(names == kv_language, off),
            "names the state donor's": share(names == state_language, off),
        },
        "state zeroed": {"language of the attention donor": share(heard_zero == kv_language, on), "code": share(has(j_, zero), on)},
        "examples": [
            {"state from": state_language[r], "attention from": kv_language[r], "code": int(codes[item_[r], j_[r]]), "say": say[r], "name": name[r]}
            for r in np.flatnonzero(off)[:8]
        ],
    }
    # the figure: the same 4 x 4 replies, coloured by the language they speak (left) and by whose code they give (right)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    who = np.full(len(rows), n)
    for donor in range(n):
        who[has(np.full(len(rows), donor), say)] = donor
    tongue = np.array([languages.index(x) if x in languages else n for x in heard])
    for ax, labels, title in ((axes[0], tongue, "which language does it speak?"), (axes[1], who, "whose code does it give?")):
        counts = np.zeros((n, n, n + 1))
        np.add.at(counts, (i_, j_, labels), 1)
        ax.imshow(counts.argmax(-1), cmap="tab10", vmin=0, vmax=9)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{counts[i, j].max() / n_items:.0%}", ha="center", va="center", color="white")
        ax.set(xticks=range(n), yticks=range(n), xticklabels=languages, yticklabels=languages, title=title)
        ax.set(xlabel="attention cache from the context in ...", ylabel="recurrent state from the context in ...")
    fig.tight_layout()
    fig.savefig(out / f"5.7_grid_{key}.png", dpi=130)
    del model
    t.cuda.empty_cache()
    return result


# ------------------------------------------------------------------------------------------------- the window's edge
@t.no_grad()
def window_arm(out: Path, batch: int = 48) -> dict:
    tok, model = load("griffin")
    encode = lambda text: tok(text, add_special_tokens=False).input_ids
    single = lambda words: [w for w in words if len(encode(" " + w)) == 1]
    animals = single("cat dog horse rabbit snake sheep pig duck goat mouse cow bird".split())[:10]
    people = single("Anna David Clara Peter Laura Frank Maria Henry Karen James Susan Paul Alice Robert Emma Thomas".split())[:12]
    animal_ids = t.tensor([encode(" " + a)[0] for a in animals], device=DEV)
    rng = np.random.default_rng(0)
    days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
    weather = "mild cold wet dry windy cloudy bright grey".split()
    filler = " ".join(f"On {rng.choice(days)} the morning was {rng.choice(weather)} and the road was {rng.choice(weather)}." for _ in range(80))
    filler_ids = encode(" " + filler)
    head, tail = (tok.apply_chat_template([{"role": "user", "content": "@@"}], tokenize=False, add_generation_prompt=True)).split("@@")
    released, results = model.config.attention_window_size, {}
    distances = (56, 96, 120, 136, 192, 248, 264, 320, 448)
    for load_ in (1, len(people)):
        for window in (128, 256):
            model.config.attention_window_size = window
            row = []
            for distance in distances:
                prompts, answers = [], []
                for _ in range(batch):
                    who, what = rng.permutation(len(people))[:load_], rng.integers(len(animals), size=load_)
                    facts = "".join(f" {people[p]} has a {animals[a]}." for p, a in zip(who, what))
                    asked = people[who[-1]]  # the last fact is asked for, so the distance is the same at every load
                    end = encode(f" Which animal does {asked} have?{tail}{asked} has a")
                    assert len(end) <= distance and len(filler_ids) >= distance
                    prompts.append(encode(head + "Notes:" + facts) + filler_ids[: distance - len(end)] + end)
                    answers.append(what[-1])
                logits = model(input_ids=t.tensor(prompts, device=DEV), use_cache=False, logits_to_keep=1).logits[:, -1]
                right = logits[:, animal_ids].argmax(-1).cpu().numpy() == np.array(answers)
                row.append(float(right.mean()))
            results[f"load {load_}, window {window}"] = dict(zip(map(str, distances), row))
    model.config.attention_window_size = released
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, row in results.items():
        ax.plot(distances, list(row.values()), marker="o", linestyle="-" if name.startswith("load 1,") else "--", label=name)
    ax.axhline(1 / len(animals), color="grey", linestyle=":", label="guessing")
    ax.set(xlabel="tokens between the fact and the answer", ylabel="recall", title="RecurrentGemma-2B with its attention window cut to 128 or 256")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "5.7_window.png", dpi=130)
    del model
    t.cuda.empty_cache()
    return results


# ------------------------------------------------------------------------------------------------- the order of two layers
N_KEYS, N_VALUES, D = 64, 16, 64


class Attention(nn.Module):
    """Two heads, causal, rotary positions, no window."""

    def __init__(self):
        super().__init__()
        self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)

    def forward(self, x):
        b, seq, _ = x.shape
        q, k, v = (a.reshape(b, seq, 2, D // 2).transpose(1, 2) for a in self.qkv(x).chunk(3, -1))
        half = D // 4
        angle = t.arange(seq, device=x.device)[:, None] * 100.0 ** (-t.arange(half, device=x.device) / half)
        turn = lambda a: t.cat([a[..., :half] * angle.cos() - a[..., half:] * angle.sin(), a[..., :half] * angle.sin() + a[..., half:] * angle.cos()], -1)
        return self.out(F.scaled_dot_product_attention(turn(q), turn(k), v, is_causal=True).transpose(1, 2).reshape(b, seq, D))


class RGLRU(nn.Module):
    """Griffin's recurrent branch, with its width-4 convolution."""

    def __init__(self):
        super().__init__()
        self.x_in, self.gate, self.out = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.conv = nn.Conv1d(D, D, 4, groups=D, padding=3)
        self.a_gate, self.i_gate = nn.Linear(D, D), nn.Linear(D, D)
        self.Lambda = nn.Parameter(t.log(t.expm1(-t.log(t.linspace(0.9, 0.999, D)) / 4.0)))

    def forward(self, x):
        seq = x.shape[1]
        u = self.conv(self.x_in(x).transpose(1, 2))[..., :seq].transpose(1, 2)
        log_a = -8.0 * F.softplus(self.Lambda) * t.sigmoid(self.a_gate(u))
        writes = t.sqrt(1 - t.exp(2 * log_a) + 1e-6) * t.sigmoid(self.i_gate(u)) * u
        total = log_a.cumsum(1)
        past = t.ones(seq, seq, dtype=t.bool, device=x.device).tril()[None, :, :, None]
        weight = (total[:, :, None] - total[:, None]).masked_fill(~past, -t.inf).exp()
        return self.out(F.gelu(self.gate(x)) * (weight * writes[:, None]).sum(2))


class Shift(nn.Module):
    """The simplest partner: hand every token the one before it."""

    def __init__(self):
        super().__init__()
        self.out = nn.Linear(D, D)

    def forward(self, x):
        return self.out(F.pad(x, (0, 0, 1, 0))[:, :-1])


class Tiny(nn.Module):
    def __init__(self, kinds: str, seed: int):
        super().__init__()
        t.manual_seed(seed)
        self.embed = nn.Embedding(N_KEYS + N_VALUES, D)
        self.mixers = nn.ModuleList({"A": Attention, "R": RGLRU, "S": Shift}[kind]() for kind in kinds)
        self.mlps = nn.ModuleList(nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D)) for _ in kinds)
        self.norms = nn.ModuleList(nn.LayerNorm(D) for _ in kinds)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, N_VALUES))

    def forward(self, tokens):
        x = self.embed(tokens)
        for norm, mixer, mlp in zip(self.norms, self.mixers, self.mlps):
            x = x + mixer(norm(x))
            x = x + mlp(x)
        return self.head(x)


def pairs(batch: int, n_pairs: int, gen: t.Generator) -> tuple[t.Tensor, t.Tensor]:
    """k1 v1 k2 v2 ... then every key once more, in another order; answers only at these last n_pairs positions."""
    keys = t.rand(batch, N_KEYS, generator=gen).argsort(-1)[:, :n_pairs]
    values = t.randint(N_VALUES, (batch, n_pairs), generator=gen)
    order = t.rand(batch, n_pairs, generator=gen).argsort(-1)
    written = t.stack([keys, values + N_KEYS], -1).flatten(1)
    return t.cat([written, keys.gather(1, order)], 1), values.gather(1, order)


def order_arm(steps: int = 1200, n_pairs: int = 24, seeds=(0, 1)) -> dict:
    results = {}
    for kinds in ("RA", "AR", "SA", "RR", "AA"):
        scores = []
        for seed in seeds:
            model, gen = Tiny(kinds, seed).to(DEV), t.Generator().manual_seed(seed)
            opt = t.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            schedule = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.1)
            for _ in range(steps):
                tokens, answers = pairs(64, n_pairs, gen)
                loss = F.cross_entropy(model(tokens.to(DEV))[:, -n_pairs:].flatten(0, 1), answers.to(DEV).flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                schedule.step()
            tokens, answers = pairs(256, n_pairs, t.Generator().manual_seed(10_000))
            with t.no_grad():
                scores.append(float((model(tokens.to(DEV))[:, -n_pairs:].argmax(-1).cpu() == answers).float().mean()))
        results[kinds] = [round(s, 3) for s in scores]
        print(f"  {kinds} (first layer, second layer): {results[kinds]}   guessing {1 / N_VALUES:.3f}", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="grid,window,order")
    parser.add_argument("--models", default="griffin,falcon")
    parser.add_argument("--out", default=str(Path.home() / ".cache/arena-lessons/scratch/5.7"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wrong = {language: spoken(text) for language, text in CLASSIFIER_CHECK.items() if spoken(text) != language}
    assert not wrong, f"the language check fails on known sentences: {wrong}"
    jobs = {f"grid {key}": (lambda key=key: grid_arm(key, out)) for key in args.models.split(",") if "grid" in args.arms}
    jobs |= {"window": lambda: window_arm(out)} if "window" in args.arms else {}
    jobs |= {"order": order_arm} if "order" in args.arms else {}
    report = {}
    for name, job in jobs.items():
        start = time.time()
        if DEV == "cuda":
            t.cuda.reset_peak_memory_stats()
        try:
            report[name] = job()
        except Exception as error:  # keep the other arms (a gated or missing model shouldn't cost the whole run)
            report[name] = {"failed": repr(error)}
        peak = t.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else math.nan
        print(f"\n=== {name}: {time.time() - start:.0f} s, peak {peak:.1f} GiB\n{json.dumps(report[name], indent=1, ensure_ascii=False)}", flush=True)
        (out / "5.7_pilot.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
