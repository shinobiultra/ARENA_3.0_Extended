"""Ask Qwen to add up bills, and keep how sure it was of every digit.

A bill is a list of lines, such as `[("lamp", 34), ("chair", 57)]`. We show Qwen one worked bill
first, so that it answers with a number and nothing else, and we begin its reply with "Total: ".
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Iterator, Sequence

import torch
from torch import Tensor

Bill = Sequence[tuple[str, int]]
Hook = Callable[[object, object, Tensor], Tensor]
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SMALLER, LARGER = "HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen3-1.7B"
REVISIONS = {
    MODEL: "7ae557604adf67be50417f59c2c2f167def9a775",
    SMALLER: "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    LARGER: "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}
EXAMPLE = [("spoon", 12), ("glass", 47), ("mat", 25)]
MOST_DIGITS = 5
END = "<|im_end|>"


_KEPT: dict[str, tuple] = {}


def load(name: str = MODEL):
    """The tokenizer and the model. Every caller shares one copy, so a change to its weights counts."""
    if name not in _KEPT:
        _KEPT.clear()  # one model at a time: make room before the next one comes in
        _KEPT[name] = _loaded(name)
    return _KEPT[name]


def _loaded(name: str):
    """Load a pinned checkpoint from the local cache, without touching the network.

    The small models run in full 32-bit precision, on a GPU too: 16-bit scores are so coarse that
    many doubts would tie.
    """
    # Some versions of PyTorch warn here about types that have nothing to do with us.
    logging.getLogger("torch.utils._pytree").setLevel(logging.ERROR)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    options = {"revision": REVISIONS[name], "local_files_only": True}
    dtype = torch.bfloat16 if name == LARGER else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left", **options)
        # On a GPU, transformers would otherwise fetch faster kernels from the Hub.
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=dtype, device_map=device, use_kernels=False, **options
        )
    except OSError as error:
        fetch = f"hf download {name} --revision {REVISIONS[name]}"
        raise OSError(f"{name} isn't on this computer yet. Get it with: {fetch}") from error
    return tokenizer, model.eval().requires_grad_(False)


def written(bill: Bill) -> str:
    return "\n".join(f"{thing}: {price}" for thing, price in bill)


def plain(bill: Bill) -> tuple[str, str, int]:
    """The question about one bill, how the reply begins, and the right number."""
    question = "Add up this bill. Answer with the total only, as a number."
    return f"{question}\n\n{written(bill)}", "Total: ", sum(price for _, price in bill)


Style = Callable[[Bill], tuple[str, str, int]]


def prompt(
    bill: Bill,
    style: Style = plain,
    name: str = MODEL,
    said: str | None = None,
    worked: Bill = EXAMPLE,
) -> str:
    """The conversation up to the point where the total begins.

    With `said`, the total is filled in and the user asks whether it is right. `worked` is the bill
    that is already added up at the start.
    """
    tokenizer, _ = load(name)
    example, begin, right = style(worked)
    turns = [
        {"role": "user", "content": example},
        {"role": "assistant", "content": f"{begin}{right}"},
        {"role": "user", "content": style(bill)[0]},
    ]
    if said is not None:
        turns += [
            {"role": "assistant", "content": f"{begin}{said}"},
            {"role": "user", "content": "Is this total right? Answer Yes or No."},
        ]
    text = tokenizer.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return text if said is not None else text + begin


def shared_start(rows: Sequence[Sequence[int]], spare: int = 1) -> int:
    """How many tokens all the prompts have in common, leaving at least `spare` for each."""
    first, last = min(rows), max(rows)
    limit = min(map(len, rows)) - spare
    return next((i for i in range(limit) if first[i] != last[i]), limit)


def batches(
    texts: Sequence[str], name: str, batch: int, spare: int = 1
) -> Iterator[tuple[Tensor, Tensor, object]]:
    """Tokens, mask and cache for each batch. The start that all texts share runs only once."""
    tokenizer, model = load(name)
    rows = tokenizer(list(texts), add_special_tokens=False).input_ids
    start, pad = shared_start(rows, spare), tokenizer.convert_tokens_to_ids(END)
    shared = model(torch.tensor([rows[0][:start]], device=model.device), use_cache=True)
    for first in range(0, len(rows), batch):
        part = [row[start:] for row in rows[first : first + batch]]
        width = max(map(len, part))
        gaps = [width - len(row) for row in part]
        tokens = [[pad] * gap + row for gap, row in zip(gaps, part, strict=True)]
        mask = [[1] * start + [0] * gap + [1] * (width - gap) for gap in gaps]
        cache = copy.deepcopy(shared.cache)
        cache.batch_repeat_interleave(len(part))
        yield (
            torch.tensor(tokens, device=model.device),
            torch.tensor(mask, device=model.device),
            cache,
        )


def forward(model, tokens: Tensor, mask: Tensor, cache, keep: int = 1) -> Tensor:
    """Log-probabilities after the last `keep` tokens, as [text, keep, vocabulary]."""
    places = (mask.cumsum(1) - 1)[:, -tokens.shape[1] :]
    out = model(tokens, attention_mask=mask, position_ids=places, cache=cache, logits_to_keep=keep)
    return out.logits.float().log_softmax(-1)


@torch.no_grad()
def reply(
    prompts: Sequence[str],
    name: str = MODEL,
    batch: int = 64,
    read: Sequence[int] = (),
    seed: int | None = None,
):
    """Continue every prompt until Qwen ends its turn, always with the most likely digit.

    With a `seed`, each digit is drawn at random instead, with the probability Qwen gives it.
    Returns, for each prompt, the digits it wrote and the log-probability of each token, the end
    of the turn included. With `read`, also the states after those blocks: before the first digit
    and after the last one, as [prompt, block, 2, width].
    """
    tokenizer, model = load(name)
    end = tokenizer.convert_tokens_to_ids(END)
    dice = None if seed is None else torch.Generator(model.device).manual_seed(seed)
    kept: dict[int, list[Tensor]] = {}

    def keeper(block: int):
        def keep(_module, _inputs, out):
            state = out[0] if isinstance(out, tuple) else out
            kept.setdefault(block, []).append(state[:, -1].float().cpu())

        return keep

    hooks = [model.model.layers[b - 1].register_forward_hook(keeper(b)) for b in read]
    answers, states = [], []
    try:
        for tokens, mask, cache in batches(prompts, name, batch):
            kept.clear()
            said, sure = [], []
            for _ in range(MOST_DIGITS + 1):
                logs = forward(model, tokens, mask, cache)[:, -1]
                if dice is None:
                    tokens = logs.argmax(-1, keepdim=True)
                else:
                    tokens = torch.multinomial(logs.exp(), 1, generator=dice)
                said.append(tokens[:, 0])
                sure.append(logs.gather(1, tokens)[:, 0])
                mask = torch.cat([mask, torch.ones_like(tokens)], 1)
                if (torch.stack(said) == end).any(0).all():
                    break
            said, sure = torch.stack(said, 1).tolist(), torch.stack(sure, 1).tolist()
            for row, (ids, logs) in enumerate(zip(said, sure, strict=True)):
                stop = ids.index(end) if end in ids else len(ids) - 1
                answers.append((tokenizer.decode(ids[:stop]), logs[: stop + 1]))
                pair = [torch.stack([kept[b][0][row], kept[b][stop][row]]) for b in read]
                states += [torch.stack(pair)] if read else []
    finally:
        for hook in hooks:
            hook.remove()
    return (answers, torch.stack(states)) if read else answers


@torch.no_grad()
def scores(prompt: str, total: str, name: str = MODEL) -> tuple[Tensor, Tensor]:
    """The model's raw scores just before each token of its total, and the tokens that it wrote.

    The last token ends the turn. The scores are [token, vocabulary].
    """
    tokenizer, model = load(name)
    asked, said = (tokenizer(text, add_special_tokens=False).input_ids for text in (prompt, total))
    said.append(tokenizer.convert_tokens_to_ids(END))
    tokens = torch.tensor([asked + said], device=model.device)
    logits = model(tokens, logits_to_keep=len(said) + 1).logits[0, :-1]
    return logits.float().cpu(), torch.tensor(said)


@torch.no_grad()
def states(prompts: Sequence[str]) -> tuple[Tensor, Tensor, object]:
    """What Qwen's blocks compute for prompts that line up token by token.

    Everything before the first difference runs only once. From there on we return the tokens as
    [prompt, position] and the states as [prompt, block, position, width]. The third result is the
    cache of the shared start.
    """
    tokenizer, model = load()
    rows = tokenizer(list(prompts), add_special_tokens=False).input_ids
    if len(set(map(len, rows))) > 1:
        raise ValueError("These prompts don't have the same number of tokens.")
    start, kept = shared_start(rows), []
    shared = model(torch.tensor([rows[0][:start]], device=model.device), use_cache=True).cache

    def keep(_block, _inputs, out):
        kept.append(out[0] if isinstance(out, tuple) else out)

    hooks = [block.register_forward_hook(keep) for block in model.model.layers]
    tokens = torch.tensor([row[start:] for row in rows], device=model.device)
    cache = copy.deepcopy(shared)
    cache.batch_repeat_interleave(len(rows))
    try:
        model(tokens, cache=cache, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    return tokens, torch.stack(kept, 1), shared


@torch.no_grad()
def with_hook(tokens: Tensor, shared, block: int, hook: Hook, copies: int) -> Tensor:
    """Run several copies of one prompt, and let `hook` change their states after one block.

    `tokens` and `shared` come from `states`. Blocks count from 1. Until the hook, all copies are
    the same, so we compute only one of them. Returns the probabilities of the next token, as
    [copy, vocabulary].
    """
    _, model = load()
    cache = copy.deepcopy(shared)
    for layer in cache.layers[block:]:
        layer.batch_repeat_interleave(copies)

    def change(module, inputs, out):
        states = (out[0] if isinstance(out, tuple) else out).repeat(copies, 1, 1)
        new = hook(module, inputs, states)
        new = states if new is None else new  # a hook may also change the states in place
        return (new, *out[1:]) if isinstance(out, tuple) else new

    handle = model.model.layers[block - 1].register_forward_hook(change)
    try:
        logits = model(tokens[None], cache=cache, logits_to_keep=1).logits[:, -1]
    finally:
        handle.remove()
    return logits.float().softmax(-1)


@torch.no_grad()
def judge(
    prompts: Sequence[str], totals: Sequence[str], name: str = MODEL, batch: int = 64
) -> list[list[float]]:
    """The log-probability of each digit of a given total, and of ending the turn after it."""
    tokenizer, model = load(name)
    texts = [f"{prompt}{total}{END}" for prompt, total in zip(prompts, totals, strict=True)]
    sizes = [len(tokenizer(total).input_ids) + 1 for total in totals]
    keep, rows = max(sizes) + 1, []
    for tokens, mask, cache in batches(texts, name, batch, spare=keep):
        logs = forward(model, tokens, mask, cache, keep)[:, :-1]
        rows += logs.gather(2, tokens[:, 1 - keep :, None])[..., 0].tolist()
    return [row[-size:] for row, size in zip(rows, sizes, strict=True)]


@torch.no_grad()
def says_no(prompts: Sequence[str], name: str = MODEL, batch: int = 64) -> list[float]:
    """How much more likely the reply starts with No than with Yes, in log-odds."""
    tokenizer, model = load(name)
    yes, no = (tokenizer.convert_tokens_to_ids(word) for word in ("Yes", "No"))
    lean = []
    for tokens, mask, cache in batches(prompts, name, batch):
        logs = forward(model, tokens, mask, cache)[:, -1]
        lean += (logs[:, no] - logs[:, yes]).tolist()
    return lean
