"""Loading and plumbing for [7.6] Automated Interpretability Agents.

Nothing in here is part of the method you are learning. It pins and loads the models and data, and wraps the two
kinds of target as tools an agent can call: a planted unit that looks at coloured shapes, and a latent of a GPT-2
sparse autoencoder that reads sentences. Choosing experiments, the prompts, the agent loop and the comparison are
written in the notebook.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download

# Every model and dataset we download is pinned to a revision.
QWEN_NAME, QWEN_REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # openai-community/gpt2
SAE_REPO, SAE_REVISION = "jbloom/GPT2-Small-SAEs-Reformatted", "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"
PILE_REPO, PILE_REVISION = "NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
PILE_FILE = "data/train-00000-of-00001-4746b8785c874cc7.parquet"


def load_gpt2(device):
    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained("gpt2-small", device=device, revision=GPT2_REVISION)
    model.requires_grad_(False)
    return model


def load_sae(layer: int, device):
    """The `gpt2-small-res-jb` SAE for the residual stream before block `layer`, at a pinned revision."""
    from sae_lens import SAE

    hook = f"blocks.{layer}.hook_resid_pre"
    path = snapshot_download(SAE_REPO, revision=SAE_REVISION, allow_patterns=[f"{hook}/*"])
    sae = SAE.load_from_disk(f"{path}/{hook}", device=str(device))
    sae.requires_grad_(False)
    return sae


def load_qwen(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN_NAME, revision=QWEN_REVISION)
    tokenizer.padding_side = "left"
    llm = AutoModelForCausalLM.from_pretrained(QWEN_NAME, revision=QWEN_REVISION, dtype=t.bfloat16).to(device).eval()
    llm.requires_grad_(False)
    return tokenizer, llm


def load_pile_tokens(model, n_sequences: int = 2000, seq_len: int = 64, seed: int = 0) -> t.Tensor:
    """First `seq_len` tokens (with BOS) of `n_sequences` different pile-10k documents."""
    path = hf_hub_download(PILE_REPO, PILE_FILE, repo_type="dataset", revision=PILE_REVISION)
    texts = pd.read_parquet(path)["text"].tolist()
    rng = np.random.default_rng(seed)
    rows = []
    for i in rng.permutation(len(texts)):
        toks = model.to_tokens(texts[i][:2000], truncate=True)[0]
        if len(toks) >= seq_len:
            rows.append(toks[:seq_len])
        if len(rows) == n_sequences:
            break
    return t.stack(rows).cpu()


@t.inference_mode()
def sae_acts(model, sae, tokens: t.Tensor, latents: list[int], batch_size: int = 100) -> t.Tensor:
    """Activations of the chosen SAE latents on `tokens`: (n_seq, seq, n_latents), with position 0 (BOS) zeroed."""
    hook = sae.cfg.metadata.hook_name
    layer = int(hook.split(".")[1])
    out = []
    for batch in tokens.split(batch_size):
        _, cache = model.run_with_cache(batch.to(model.cfg.device), names_filter=hook, stop_at_layer=layer + 1)
        acts = F.relu((cache[hook] - sae.b_dec) @ sae.W_enc[:, latents] + sae.b_enc[latents]).float()
        acts[:, 0] = 0.0
        out.append(acts.cpu())
    return t.cat(out)


@t.inference_mode()
def pick_latents(model, sae, tokens: t.Tensor, n: int, seed: int, min_density: float = 1e-3, max_density: float = 1e-2):
    """`n` random latents that fire on between 0.1% and 1% of tokens."""
    hook = sae.cfg.metadata.hook_name
    layer = int(hook.split(".")[1])
    counts = t.zeros(sae.cfg.d_sae, device=model.cfg.device)
    for batch in tokens.split(100):
        _, cache = model.run_with_cache(batch.to(model.cfg.device), names_filter=hook, stop_at_layer=layer + 1)
        counts += (sae.encode(cache[hook])[:, 1:] > 0).float().sum((0, 1))
    density = (counts / (tokens.shape[0] * (tokens.shape[1] - 1))).cpu()
    candidates = ((density > min_density) & (density < max_density)).nonzero().squeeze(-1)
    order = t.randperm(len(candidates), generator=t.Generator().manual_seed(seed))[:n]
    return candidates[order].tolist()


# ---------------------------------------------------------------------------------------------------
# The two kinds of target, as tools: `tool(action) -> dict(action=..., activation=...)`, ValueError if refused
# ---------------------------------------------------------------------------------------------------


def check_arguments(action: dict, names: set[str]) -> None:
    """The action has exactly the arguments `names` (besides "tool"), and all of them are strings."""
    if set(action) != {"tool"} | names or not all(isinstance(value, str) for value in action.values()):
        raise ValueError(f"the arguments must be exactly {', '.join(sorted(names))}, each a string")


def planted_tool(probes: list[tuple[str, str]], responses: np.ndarray):
    """The tool for a planted unit that gives `responses[p]` on the object `probes[p]` = (color, shape)."""

    def tool(action: dict) -> dict:
        check_arguments(action, {"color", "shape"})
        probe = (action["color"].strip().lower(), action["shape"].strip().lower())
        if probe not in probes:
            raise ValueError(f"there is no object {probe[0]!r} {probe[1]!r}")
        return dict(action=dict(action), activation=float(responses[probes.index(probe)]))

    return tool


def read_choice(reply: str, options: list[str]) -> str | None:
    """The option that the whole reply names, or None (an abstention). "not red circle" does not name "red circle"."""
    text = reply.strip().strip("\"'`*.").strip().lower()
    return next((option for option in options if option.lower() == text), None)


class TextWorld:
    """One SAE latent that can be probed with text. Activations are on a 0 to 10 scale, where 10 means "at least as
    strong as anywhere in the excerpts' 1,000 documents"."""

    MAX_CHARS = 200

    def __init__(self, model, sae, latent: int, scale: float):
        if not scale > 0:
            raise ValueError(f"latent {latent} never fires on the excerpts' documents, so it has no 0 to 10 scale; pick another one")
        self.model, self.sae, self.latent, self.scale = model, sae, latent, scale
        self.hook = sae.cfg.metadata.hook_name
        self.layer = int(self.hook.split(".")[1])

    @t.inference_mode()
    def token_acts(self, text: str) -> tuple[list[str], t.Tensor]:
        """The tokens of `text` and the latent's activation on each, from 0 to 10."""
        toks = self.model.to_tokens(text, truncate=True)[:, :64]
        _, cache = self.model.run_with_cache(toks, names_filter=self.hook, stop_at_layer=self.layer + 1)
        pre = (cache[self.hook][0] - self.sae.b_dec) @ self.sae.W_enc[:, self.latent] + self.sae.b_enc[self.latent]
        acts = (10 * F.relu(pre).float().cpu() / self.scale).clamp(max=10)
        return [self.model.to_string(x) for x in toks[0, 1:]], acts[1:]

    def tool(self, action: dict) -> dict:
        """`{"tool": "activation", "text": ...}` -> the latent's strongest activation on that text, and the token."""
        check_arguments(action, {"text"})
        if not 0 < len(action["text"].strip()) <= self.MAX_CHARS:
            raise ValueError(f"text must have between 1 and {self.MAX_CHARS} characters")
        toks, acts = self.token_acts(action["text"])
        value = round(acts.max().item(), 1)
        return dict(action=dict(action), activation=value, token=toks[int(acts.argmax())] if value > 0 else None)


# ---------------------------------------------------------------------------------------------------
# Edit grids: every context of a latent's top excerpts combined with every word
# ---------------------------------------------------------------------------------------------------


@dataclass
class Grid:
    """Activations (0 to 10) of one latent on the last word of every `context + word`. The first contexts and words come
    from the latent's top excerpts, strongest first; the last ones have nothing to do with the latent."""

    contexts: list[str]
    words: list[str]
    tokens: list[list[str]]  # the string tokens of every cell, row by row
    acts: np.ndarray  # (n_contexts, n_words)
    n_excerpt_contexts: int
    n_excerpt_words: int
    excerpt_cells: list[int]  # the cells that are the excerpts themselves; the first is cell 0


@dataclass
class EditGrids:
    """What we know about one latent: a grid to run experiments on, and a grid of other contexts and words to test on."""

    latent: int
    probe: Grid
    test: Grid
    other_acts: np.ndarray  # what the next latent in the list does on the cells of `probe`


def build_edit_grids(model, sae, tokens: t.Tensor, latents: list[int], n_probe: int = 7, n_test: int = 6) -> list[EditGrids]:
    """Probe grids from excerpts 1 to `n_probe` of each latent, and test grids from excerpt 1 and the `n_test` after that."""
    import part2_feature_verbalizers.solutions as v

    acts = sae_acts(model, sae, tokens, latents)
    scales = [acts[..., j].max().item() for j in range(len(latents))]
    bos = t.tensor([model.tokenizer.bos_token_id])

    def grid(excerpts, extra_contexts, extra_words, columns):
        starts = [v.window_bounds(pos, tokens.shape[1])[0] for _, pos in excerpts]
        contexts = [tokens[seq, start:pos] for (seq, pos), start in zip(excerpts, starts)]
        contexts += [model.to_tokens(text)[0, 1:].cpu() for text in extra_contexts]
        excerpt_words = [int(tokens[seq, pos]) for seq, pos in excerpts]
        own = list(dict.fromkeys(excerpt_words))
        words = own + [w for w in map(model.to_single_token, extra_words) if w not in own]
        rows = []
        for context in contexts:
            batch = t.stack([t.cat([bos, context, t.tensor([word])]) for word in words])
            rows.append(sae_acts(model, sae, batch, [latents[j] for j in columns])[:, -1].numpy())
        values = np.stack(rows)
        values = np.stack([np.minimum(10, 10 * values[..., i] / scales[j]) for i, j in enumerate(columns)], axis=-1)
        strings = [model.to_string(t.tensor([w])) for w in words]
        cells = [[model.to_string(tok) for tok in context] + [word] for context in contexts for word in strings]
        out = Grid(
            contexts=[model.to_string(context) for context in contexts],
            words=strings,
            tokens=cells,
            acts=values[..., 0],
            n_excerpt_contexts=len(excerpts),
            n_excerpt_words=len(own),
            excerpt_cells=[row * len(words) + words.index(word) for row, word in enumerate(excerpt_words)],
        )
        return out, values[..., -1]

    grids = []
    for j, latent in enumerate(latents):
        top = v.top_activating_examples(acts[..., j], n_probe + n_test)
        if len(top) < n_probe + n_test:
            continue
        neighbour = (j + 1) % len(latents)
        probe, other = grid(top[:n_probe], ["He wrote the word"], [" table", " quickly"], [j, neighbour])
        test, _ = grid([top[0], *top[n_probe:]], ["This is a sentence about"], [" river", " because"], [j])
        grids.append(EditGrids(latent, probe, test, other))
    return grids


CONTEXT_NAMES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def show(text: str) -> str:
    return repr(text.replace("\n", "↵"))


def tick(text: str, start: int | None = None, stop: int | None = None) -> str:
    """A short axis label. A bare $ would start a formula in matplotlib."""
    return show(text)[1:-1][start:stop].replace("$", r"\$")


def grid_tool(grid: Grid, acts: np.ndarray):
    """The tool for one edit grid: `{"tool": "activation", "context": "B", "word": "3"}` -> the activation and the cell."""
    n_contexts, n_words = acts.shape

    def tool(action: dict) -> dict:
        check_arguments(action, {"context", "word"})
        context, word = action["context"].strip().upper(), action["word"].strip()
        if context not in list(CONTEXT_NAMES[:n_contexts]):
            raise ValueError(f"there is no context {context!r}")
        if word not in [str(w + 1) for w in range(n_words)]:
            raise ValueError(f"there is no word {word!r}")
        row, column = CONTEXT_NAMES.index(context), int(word) - 1
        return dict(action=dict(action), activation=round(float(acts[row, column]), 1), cell=row * n_words + column)

    return tool


def grid_brief(grid: Grid) -> str:
    """What the agent is told about one latent: the menu of contexts and words, one observation and the tool."""
    contexts = "\n".join(f"{CONTEXT_NAMES[i]}: {show(c)}" for i, c in enumerate(grid.contexts))
    words = "\n".join(f"{i + 1}: {show(w)}" for i, w in enumerate(grid.words))
    return (
        "The unit is one latent of a sparse autoencoder on GPT-2. It reads a context and then one word, and gives an activation "
        f"from 0 to 10 on that word.\nContexts:\n{contexts}\nWords:\n{words}\n"
        f"We have already seen: context A, word 1 -> activation {grid.acts[0, 0]:.1f}.\n"
        "Is it the word that matters, the context, or both together?\n"
        'Tool: {"tool": "activation", "context": "<letter>", "word": "<number>"} returns the activation on that word after that context.'
    )


def text_brief(model, tokens: t.Tensor, acts: t.Tensor, k: int = 5) -> str:
    """What the agent is told when it writes its own sentences: the latent's top `k` excerpts and the tool."""
    import part2_feature_verbalizers.solutions as v

    threshold = 0.25 * acts.max().item()
    excerpts = [v.format_example(*v.get_window(model, tokens, acts, seq, pos), threshold) for seq, pos in v.top_activating_examples(acts, k)]
    lines = "\n".join(f"- {excerpt}" for excerpt in excerpts)
    return (
        "The unit is one latent of a sparse autoencoder on GPT-2. Its strongest-activating text excerpts, with the "
        f"tokens where it fires marked << >>:\n{lines}\n\n"
        'Tool: {"tool": "activation", "text": "<a sentence you write>"} returns the unit\'s strongest activation on that '
        "text, from 0 to 10, and the token where it occurs."
    )
