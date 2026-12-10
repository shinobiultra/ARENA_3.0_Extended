"""Loading and plumbing for Part 5 of [7.6] Automated Interpretability Agents.

Nothing in here is part of the method you are learning. It pins and loads the models and data, builds the
"text world" (a GPT-2 SAE latent the agent can query with sentences of its own), and turns a Qwen3 chat model
into a `propose(messages) -> reply` function. The prompts, the parsing, the budgeted loop and the scoring are
written in the notebook.
"""

from __future__ import annotations

import json
import re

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


class TextWorld:
    """One SAE latent that an agent can probe with sentences. Observations are on a 0 to 10 scale (10 = the largest
    activation the latent reached anywhere in the explanation split)."""

    MAX_CHARS = 200

    def __init__(self, model, sae, latent: int, scale: float):
        self.model, self.sae, self.latent, self.scale = model, sae, latent, scale
        self.hook = sae.cfg.metadata.hook_name
        self.layer = int(self.hook.split(".")[1])

    @t.inference_mode()
    def token_acts(self, text: str) -> tuple[list[str], t.Tensor]:
        toks = self.model.to_tokens(text, truncate=True)[:, :64]
        _, cache = self.model.run_with_cache(toks, names_filter=self.hook, stop_at_layer=self.layer + 1)
        pre = (cache[self.hook][0] - self.sae.b_dec) @ self.sae.W_enc[:, self.latent] + self.sae.b_enc[self.latent]
        acts = F.relu(pre).float().cpu()
        acts[0] = 0.0
        return [self.model.to_string(x) for x in toks[0]], acts

    def execute(self, action: dict) -> dict:
        """The one tool: `{"tool": "activation", "text": ...}` -> strongest activation of the latent on that text."""
        action = validate_text_action(action)
        toks, acts = self.token_acts(action["text"])
        j = int(acts.argmax())
        value = 10 * float(acts[j]) / self.scale
        return dict(action=action, activation=round(value, 1), token=toks[j] if value > 0 else None)


def validate_text_action(action) -> dict:
    """Exact keys, a known tool, a short non-empty string. Never executes anything."""
    if not isinstance(action, dict) or set(action) != {"tool", "text"} or action["tool"] != "activation":
        raise ValueError("Expected exactly {'tool': 'activation', 'text': ...}")
    if not isinstance(action["text"], str) or not 0 < len(action["text"].strip()) <= TextWorld.MAX_CHARS:
        raise ValueError("text must be a non-empty string of at most 200 characters")
    return dict(action)


def parse_text_action(reply: str) -> dict:
    """The last line of the reply that starts with `{` is the action; it must be one JSON object."""
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip().startswith("{")]
    if not lines:
        raise ValueError("No JSON action in the reply")
    try:
        action = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError("The action is not valid JSON") from exc
    return validate_text_action(action)


def make_propose(tokenizer, llm, max_new_tokens: int = 160):
    """`propose(messages) -> reply`: one greedy chat generation by the loaded Qwen3 model (thinking turned off)."""
    import part2_feature_verbalizers.utils as v

    def propose(messages: list[dict]) -> str:
        return v.generate_chat(tokenizer, llm, [messages], max_new_tokens=max_new_tokens, batch_size=1)[0]

    return propose


def clean_line(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text.splitlines()[0].strip().strip('"').rstrip(".") if text else ""


# ---------------------------------------------------------------------------------------------------
# Several SAE latents as targets, with the explainer and simulator of [7.2]
# ---------------------------------------------------------------------------------------------------

TEXT_TOOL = (
    'Tool: {"tool": "activation", "text": "<a sentence you write>"} returns the unit\'s strongest activation on that '
    "text, from 0 to 10, and the token where it occurs."
)


def text_brief(excerpts: list[str]) -> str:
    """What the agent is told about a text feature: its top excerpts and the one tool."""
    lines = "\n".join(f"- {e}" for e in excerpts)
    return (
        "The unit is one latent of a sparse autoencoder on GPT-2. Its strongest-activating text excerpts, with the "
        f"tokens where it fires marked << >>:\n{lines}\n\n{TEXT_TOOL}"
    )


class TextFeatures:
    """`n` random latents of one GPT-2 SAE, each a target for the agent. Excerpts for the brief come from the explain
    split; every score is computed on windows of the score split, which the agent never sees."""

    def __init__(self, model, sae, explain_tokens, score_tokens, n: int = 6, seed: int = 0):
        import part2_feature_verbalizers.solutions as v

        self.v, self.model, self.sae = v, model, sae
        self.explain_tokens, self.score_tokens = explain_tokens, score_tokens
        self.latents = pick_latents(model, sae, explain_tokens, n, seed)
        self.explain_acts = sae_acts(model, sae, explain_tokens, self.latents)
        self.score_acts = sae_acts(model, sae, score_tokens, self.latents)
        self.examples, self.marked = [], []
        for j in range(n):
            acts = self.explain_acts[..., j]
            threshold = 0.25 * acts.max().item()
            top = v.top_activating_examples(acts, 5)
            self.examples.append([v.format_example(*v.get_window(model, explain_tokens, acts, s, p), threshold) for s, p in top])
            self.marked.append([model.to_string(explain_tokens[s, p]).replace("\n", "↵").strip() for s, p in top])
        gen = lambda j: t.Generator().manual_seed(j)  # noqa: E731
        self.score_examples = [v.scoring_examples(self.score_acts[..., j], gen(j)) for j in range(n)]

    def __len__(self):
        return len(self.latents)

    def brief(self, j: int) -> str:
        return text_brief(self.examples[j])

    def world(self, j: int) -> TextWorld:
        return TextWorld(self.model, self.sae, self.latents[j], self.explain_acts[..., j].max().item())

    def explainer_messages(self, j: int, history: list[dict]) -> list[dict]:
        """The [7.2] explainer prompt for latent j, plus the experiments that were accepted so far."""
        messages = self.v.build_explainer_messages(self.examples[j], self.marked[j])
        ran = [row for row in history if "error" not in row]
        if ran:
            log = "\n".join(
                f"- {row['action']['text']!r} -> {row['activation']:g}" + (f" on {row['token']!r}" if row.get("token") else "")
                for row in ran
            )
            messages[-1]["content"] += (
                f"\n\nExperiments you ran on this feature (text -> strongest activation, 0 to 10):\n{log}\n"
                "Use them: say what the feature responds to, and what it does not respond to."
            )
        return messages

    def heldout_windows(self, j: int) -> list[tuple[list[str], t.Tensor]]:
        acts = self.score_acts[..., j]
        return [self.v.get_window(self.model, self.score_tokens, acts, s, p) for s, p in self.score_examples[j]]


def write_explanations(features: TextFeatures, tokenizer, llm, histories: dict) -> dict:
    """One explanation per (latent, number of experiments used): `histories[j][:k]` is what the explainer may read."""
    import part2_feature_verbalizers.utils as v2

    keys = [(j, k) for j in histories for k in range(len(histories[j]) + 1)]
    conversations = [features.explainer_messages(j, histories[j][:k]) for j, k in keys]
    replies = v2.generate_chat(tokenizer, llm, conversations, max_new_tokens=40)
    return {key: features.v.clean_explanation(reply) for key, reply in zip(keys, replies)}


def make_simulate(tokenizer, llm):
    """`simulate(explanation, list of token lists) -> list of predicted activations`: the [7.2] simulator."""
    import part2_feature_verbalizers.solutions as v

    def simulate(explanation: str, toks: list[list[str]]):
        return v.simulate_activations(tokenizer, llm, [(explanation, x) for x in toks])

    return simulate
