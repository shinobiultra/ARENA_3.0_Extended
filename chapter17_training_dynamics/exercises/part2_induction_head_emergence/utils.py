"""Loading and plotting only. The methods live in the notebook."""

import contextlib
import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = "EleutherAI/pythia-14m"
# The checkpoints used in the lesson are pinned. Any other one is loaded by its branch name.
PINNED = {
    (1, 64_000): "1a13071c00d7e74f0252cac314cfc7872ca3915b",
    (1, 96_000): "c00230d85021e281a69e43e605ea097c06cdc69c",
    (1, 128_000): "5417f52d897a2c910698e06612f2a96ad1ec600e",
    (1, 143_000): "370bf994df50ae0467c1acb7b2df049ac3133658",
}
CONFIG_REVISION = "f1545025bb394553a7f4e547db0874886f05ef9c"
# Four word pieces whose output weights grow far beyond all others in some of the runs.
OVERSIZED = {" behavi", " citiz", " researc", " encoun"}


def finish_figure(fig):
    """Apply layout and show an already constructed figure."""
    fig.tight_layout()
    plt.show()


def load_tokenizer():
    """The tokenizer shared by all Pythia models."""
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    path = hf_hub_download(REPO, "tokenizer.json", revision=CONFIG_REVISION)
    return PreTrainedTokenizerFast(tokenizer_file=path)


def load_pythia(seed, step, device="cpu"):
    """Load one saved checkpoint of a Pythia-14M training run as a hooked model.

    seed=0 is the original run, 1 to 9 are the runs that differ only in their random seed. A checkpoint of the
    original run is a 28 MB download, one of the other runs 53 MB.
    """
    import torch as t
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformer_lens import HookedTransformer
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    config = GPTNeoXConfig.from_pretrained(REPO, revision=CONFIG_REVISION)
    repo = f"{REPO}-seed{seed}" if seed else REPO
    revision = PINNED.get((seed, step), f"step{step}")
    if seed:
        weights = t.load(hf_hub_download(repo, "pytorch_model.bin", revision=revision), weights_only=True)
    else:
        weights = load_file(hf_hub_download(repo, "model.safetensors", revision=revision))
    hf_model = GPTNeoXForCausalLM(config).float()
    names = hf_model.state_dict().keys()
    output = "lm_head.weight" if "lm_head.weight" in names else "embed_out.weight"  # renamed in newer transformers
    weights = {output if k == "embed_out.weight" else k: v.float() for k, v in weights.items()}
    hf_model.load_state_dict({k: v for k, v in weights.items() if k in names})
    with contextlib.redirect_stdout(io.StringIO()):  # TransformerLens announces every model it loads
        model = HookedTransformer.from_pretrained_no_processing(
            "pythia-14m", hf_model=hf_model, tokenizer=load_tokenizer(), device=device, default_prepend_bos=False
        )
    return model.eval()


def word_prompts(tokenizer, seed=1, n=256, block=24, again=12):
    """Prompts of `block` different random words followed by the first `again` of them once more.

    Returns token ids of shape (n, 1 + block + again), starting with the <|endoftext|> token, and the position of the
    word that comes next.
    """
    words = {i: tokenizer.decode([i]) for i in range(10_000)}
    pool = np.array([i for i, w in words.items() if re.fullmatch(r" [a-z]{3,}", w) and w not in OVERSIZED])
    rng = np.random.default_rng(seed)
    prompts = []
    for _ in range(n):
        chosen = rng.choice(pool, block + 1, replace=False)[:block]
        # Our swap measurements also drew a wrong word here. Drawing it again gives you exactly the same prompts.
        rng.choice([i for i in range(1, block) if i not in (again, again - 1)])
        prompts.append(np.r_[0, chosen, chosen[:again]])
    return np.array(prompts), 1 + again


def load_head_costs():
    """Our own measurements of ten Pythia-14M training runs, made with the functions of this lesson.

    Every array has a last axis of 24 heads (layer 0 first). The axis before it holds two separate sets of 256
    prompts. `seed1_...` follows one run through 17 checkpoints, the other arrays hold ten runs at nine checkpoints.
    """
    with np.load(Path(__file__).parent / "head_costs.npz") as f:
        return {k: f[k] for k in f.files}
