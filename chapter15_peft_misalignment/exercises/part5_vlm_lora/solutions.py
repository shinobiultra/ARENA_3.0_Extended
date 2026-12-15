# %%


import copy
import io
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import einops
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import HookedTransformer

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter15_peft_misalignment"
section = "part5_vlm_lora"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_vlm_lora.tests as tests
import part5_vlm_lora.utils as utils

MAIN = __name__ == "__main__"

# %%

def render_scene(left_color: int, right_color: int, background: float) -> np.ndarray:
    palette = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    image = np.zeros((8, 8, 3), dtype=np.float64)
    image[:4, :4] = palette[left_color]
    image[:4, 4:] = palette[right_color]
    image[4:, :, 1] = background
    return image


if MAIN:
    tests.test_render_scene(render_scene)

# %%

if MAIN:
    manifest = [(left, right, background, question) for background in [0.0, 0.25, 0.5, 0.75] for left in [0, 1] for right in [0, 1] for question in [0, 1]]
    images = np.stack([render_scene(left, right, background) for left, right, background, question in manifest])
    question_ids = np.array([question for left, right, background, question in manifest])
    labels = np.array([left if question == 0 else right for left, right, background, question in manifest])
    answer_names = np.array(["red", "blue"])
    queries = np.eye(2)[question_ids]
    features = utils.vision_features(utils.patchify(images), camera_swap=True)
    normal_features = utils.vision_features(utils.patchify(images), camera_swap=False)
    print("images / features / queries:", images.shape, features.shape, queries.shape)
    print("answer counts (red, blue):", np.bincount(labels))
    utils.show_scenes(images, question_ids, answer_names[labels])
    plt.show()

# %%

def lora_update(A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    return (alpha / A.shape[0]) * (B @ A)


if MAIN:
    tests.test_lora_update(lora_update)

# %%

def project_tokens(features: np.ndarray, projector: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return features @ (projector + delta).T


if MAIN:
    tests.test_project_tokens(project_tokens)

# %%

if MAIN:
    projector = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    language = np.eye(4)
    unembed = np.eye(4)[:2]
    projector_A, projector_B = np.array([[1.0, 0.0, -1.0]]), np.array([[-1.0], [1.0], [0.0], [0.0]])
    language_A, language_B = np.array([[1.0, -1.0, 0.0, 0.0]]), np.array([[-1.0], [1.0], [0.0], [0.0]])
    delta_projector = lora_update(projector_A, projector_B, 1.0)
    delta_language = lora_update(language_A, language_B, 1.0)
    print("projector update:")
    print(delta_projector)
    print("language update:")
    print(delta_language)
    print("Frobenius norms:", np.linalg.norm(delta_projector), np.linalg.norm(delta_language))
    print("ranks:", np.linalg.matrix_rank(delta_projector), np.linalg.matrix_rank(delta_language))

# %%

def decode_answers(
    tokens: np.ndarray, attention: np.ndarray, text_states: np.ndarray, language_weight: np.ndarray, unembed: np.ndarray
) -> np.ndarray:
    pooled = np.sum(tokens * attention[..., None], axis=1)
    hidden = pooled + text_states
    return (hidden @ language_weight.T) @ unembed.T


if MAIN:
    tests.test_decode_answers(decode_answers)

# %%

if MAIN:
    keys = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    attention = utils.query_attention(queries, keys, 6.0)
    text_states = np.zeros((len(labels), 4))
    base_tokens = project_tokens(features, projector, np.zeros_like(projector))
    projector_tokens = project_tokens(features, projector, delta_projector)
    base_logits = decode_answers(base_tokens, attention, text_states, language, unembed)
    projector_logits = decode_answers(projector_tokens, attention, text_states, language, unembed)
    language_logits = decode_answers(base_tokens, attention, text_states, language + delta_language, unembed)
    normal_tokens = project_tokens(normal_features, projector, np.zeros_like(projector))
    normal_logits = decode_answers(normal_tokens, attention, text_states, language, unembed)
    print("attention for a left question:", attention[0].round(4))
    print("unshifted camera, no adapter:  ", utils.accuracy(normal_logits, labels))
    print("shifted camera, base / projector adapter / language adapter:", [utils.accuracy(x, labels) for x in [base_logits, projector_logits, language_logits]])

# %%

def margin_recovery(clean, corrupt, patched):
    clean, corrupt, patched = (np.asarray(x, dtype=np.float64) for x in (clean, corrupt, patched))
    gap = clean - corrupt
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(gap == 0, np.nan, (patched - corrupt) / gap)


if MAIN:
    tests.test_margin_recovery(margin_recovery)

# %%

if MAIN:
    text_red, text_blue = np.eye(4)[[0]], np.eye(4)[[1]]
    no_image = np.zeros((1, 4, 4))
    uniform = np.full((1, 4), 0.25)
    for name, lang in [("base", language), ("language adapter", language + delta_language)]:
        word_red = decode_answers(no_image, uniform, text_red, lang, unembed)[0]
        word_blue = decode_answers(no_image, uniform, text_blue, lang, unembed)[0]
        print(f"{name:17s} text state 'red' -> {answer_names[word_red.argmax()]},  'blue' -> {answer_names[word_blue.argmax()]}")
    print("projector adapter does not touch the text path: same as base")
    
    # Patching: copy one projected token from the repaired model into the base model on the shifted camera.
    asked = question_ids                       # patch 0 is the left object, patch 1 the right object
    background_token = np.full(len(labels), 3)
    m_clean = utils.answer_margin(projector_logits, labels)
    m_corrupt = utils.answer_margin(base_logits, labels)
    for name, donor, idx in [("projector adapter, asked-about object token", projector_tokens, asked), ("projector adapter, background token", projector_tokens, background_token), ("language adapter, asked-about object token", base_tokens, asked)]:
        patched = utils.replace_tokens(base_tokens, donor, idx)
        m_patch = utils.answer_margin(decode_answers(patched, attention, text_states, language, unembed), labels)
        clean_m = m_clean if name.startswith("projector") else utils.answer_margin(language_logits, labels)
        rec = margin_recovery(clean_m, m_corrupt, m_patch)
        print(f"{name:46s} recovery {np.nanmean(rec):.3f}")

# %%

if MAIN:
    sys.path.append(str(root_dir / "chapter12_vlm_interpretability" / "exercises"))
    with redirect_stdout(io.StringIO()):  # 12.3's solutions file prints its own quiz table when imported
        from part3_mini_vlm_from_scratch.solutions import (
            ANSWER_WORDS,
            Projector,
            build_input_embeddings,
            extract_patch_features,
            question_and_answer,
            vlm_answer_logits,
        )
    import part3_mini_vlm_from_scratch.utils as vlm_utils
    
    REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # GPT-2 Small, as in 12.3
    gpt2 = HookedTransformer.from_pretrained("gpt2-small", device=device, revision=REVISION)
    gpt2.requires_grad_(False)
    gpt2.tokenizer.pad_token = gpt2.tokenizer.eos_token  # prompts are right-padded with the end-of-text token
    siglip = vlm_utils.load_siglip(device)
    COLOURS = ANSWER_WORDS["colour"]
    print("colours:", COLOURS)

# %%

if MAIN:
    train_scenes = [vlm_utils.sample_scene(np.random.default_rng(seed)) for seed in range(100_000, 104_000)]
    test_scenes = [vlm_utils.sample_scene(np.random.default_rng(seed)) for seed in range(200_000, 201_000)]
    train_images = vlm_utils.render_scenes(train_scenes)
    test_images = vlm_utils.render_scenes(test_scenes)
    print("images:", train_images.shape, train_images.dtype, "- channel 0 is red:", train_images[0, 112, 112])

# %%

def shift_camera(images: np.ndarray, mix: float = 1.0) -> np.ndarray:
    swapped = images[..., ::-1]
    return np.rint((1 - mix) * images + mix * swapped).astype(np.uint8)


if MAIN:
    tests.test_shift_camera(shift_camera)

# %%

def featurise(images: np.ndarray, chunk: int = 250) -> Tensor:
    """Frozen SigLIP patch embeddings (n, 196, 768), fp16, on the GPU."""
    return t.cat([extract_patch_features(siglip, images[i : i + chunk]) for i in range(0, len(images), chunk)])


def colour_questions(scenes) -> dict[str, Tensor]:
    """One question per object: which scene it is about, the tokenised prompt, its length and the answer token."""
    prompts, answers, scene_idx = [], [], []
    for i, scene in enumerate(scenes):
        for j in range(len(scene.objects)):
            prompt, answer = question_and_answer(scene, "colour", j)
            prompts.append(prompt), answers.append(answer), scene_idx.append(i)
    tokens, lens = vlm_utils.tokenize_prompts(gpt2, prompts)
    answer_ids = t.tensor([gpt2.to_single_token(a) for a in answers], device=device)
    return dict(scene=t.tensor(scene_idx, device=device), tokens=tokens, lens=lens, answers=answer_ids)

# %%

if MAIN:
    CANDIDATES = t.tensor([gpt2.to_single_token(" " + w) for w in COLOURS], device=device)
    start = time.time()
    train_feats, test_feats = featurise(train_images), featurise(test_images)
    train_feats_shifted, test_feats_shifted = featurise(shift_camera(train_images)), featurise(shift_camera(test_images))
    Q_train, Q_test = colour_questions(train_scenes), colour_questions(test_scenes)
    assert len(Q_train["lens"].unique()) == 1, "all colour prompts have the same length, so no padding is needed"
    print(f"features {tuple(train_feats.shape)} x 4 sets in {time.time() - start:.0f}s;  {len(Q_train['scene'])} train and {len(Q_test['scene'])} held-out questions")

# %%

@t.no_grad()
def colour_logits(lm, proj, feats, Q, batch_size: int = 500) -> Tensor:
    """(n_questions, 6) logits of the six colour words, for question i asked about scene Q['scene'][i]."""
    out = []
    for s in range(0, len(Q["scene"]), batch_size):
        sl = slice(s, s + batch_size)
        logits = vlm_answer_logits(lm, proj, feats[Q["scene"][sl]], Q["tokens"][sl], Q["lens"][sl])
        out.append(logits[:, CANDIDATES].float())
    return t.cat(out)


def colour_accuracy(lm, proj, feats, Q) -> float:
    target = (Q["answers"][:, None] == CANDIDATES).float().argmax(-1)
    return (colour_logits(lm, proj, feats, Q).argmax(-1) == target).float().mean().item()


def colour_margins(lm, proj, feats, Q) -> Tensor:
    """Correct colour's logit minus the best other colour's logit, per question."""
    logits = colour_logits(lm, proj, feats, Q)
    target = (Q["answers"][:, None] == CANDIDATES).float().argmax(-1)
    correct = logits.gather(1, target[:, None])[:, 0]
    others = logits.scatter(1, target[:, None], float("-inf")).max(-1).values
    return correct - others


def train_loop(lm, proj, params, feats, Q, steps: int, lr: float, batch_size: int = 128, seed: int = 0) -> Tensor:
    """AdamW with a one-cycle schedule on `params`; returns the loss at every step. No host sync inside the loop."""
    optimizer = t.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    gen = t.Generator(device=device)
    gen.manual_seed(seed)
    losses = t.zeros(steps, device=device)
    for step in tqdm(range(steps), mininterval=10):
        b = t.randint(len(Q["scene"]), (batch_size,), device=device, generator=gen)
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            logits = vlm_answer_logits(lm, proj, feats[Q["scene"][b]], Q["tokens"][b], Q["lens"][b])
        loss = F.cross_entropy(logits.float(), Q["answers"][b])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses[step] = loss.detach()
    return losses.cpu()

# %%

if MAIN:
    BASE_STEPS = 600
    t.manual_seed(0)
    projector = Projector().to(device)
    start = time.time()
    base_losses = train_loop(gpt2, projector, projector.parameters(), train_feats, Q_train, steps=BASE_STEPS, lr=1e-3)
    projector.requires_grad_(False)
    print(f"projector trained for {BASE_STEPS} steps in {time.time() - start:.0f}s; final loss {base_losses[-50:].mean():.3f}")

# %%

if MAIN:
    acc_unshifted = colour_accuracy(gpt2, projector, test_feats, Q_test)
    acc_shifted = colour_accuracy(gpt2, projector, test_feats_shifted, Q_test)
    print(f"unshifted camera: {acc_unshifted:.1%}   shifted camera: {acc_shifted:.1%}   image-blind chance: {1 / 6:.1%}")
    
    pred = colour_logits(gpt2, projector, test_feats_shifted, Q_test).argmax(-1).cpu().numpy()
    truth = (Q_test["answers"][:, None] == CANDIDATES).float().argmax(-1).cpu().numpy()
    confusion = pd.crosstab(pd.Series(np.array(COLOURS)[truth], name="true colour"), pd.Series(np.array(COLOURS)[pred], name="model says (shifted)"))
    display(confusion.reindex(index=COLOURS, columns=COLOURS, fill_value=0))

# %%

class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update (alpha / r) * B @ A, as in 15.1."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.alpha = base, r, alpha
        base.requires_grad_(False)
        weight = base.weight
        self.lora_A = nn.Parameter(t.randn(r, base.in_features, device=weight.device, dtype=weight.dtype) / base.in_features**0.5)
        self.lora_B = nn.Parameter(t.zeros(base.out_features, r, device=weight.device, dtype=weight.dtype))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + (self.alpha / self.r) * (x @ self.lora_A.T) @ self.lora_B.T


class AttnLoRA(nn.Module):
    """A LoRA on the fused query/key/value projection of one TransformerLens attention layer (GPT-2's `c_attn`)."""

    def __init__(self, attn, r: int, alpha: float):
        super().__init__()
        d = attn.cfg.d_model
        self.r, self.alpha, self.n_heads = r, alpha, attn.cfg.n_heads
        self.lora_A = nn.Parameter(t.randn(r, d, device=attn.W_Q.device) / d**0.5)
        self.lora_B = nn.Parameter(t.zeros(3 * d, r, device=attn.W_Q.device))
        self.x = None
        attn.register_forward_pre_hook(self.read_input, with_kwargs=True)  # remembers the normalised input of the layer
        for i, hook in enumerate([attn.hook_q, attn.hook_k, attn.hook_v]):
            hook.add_hook(lambda act, hook, i=i: self.add_delta(act, i))  # adds the adapter's share of q, k or v

    def read_input(self, module, args, kwargs):
        self.x = kwargs["query_input"] if "query_input" in kwargs else args[0]

    def add_delta(self, act: Tensor, i: int) -> Tensor:
        delta = (self.alpha / self.r) * (self.x @ self.lora_A.T) @ self.lora_B.T
        d = delta.shape[-1] // 3
        return act + einops.rearrange(delta[..., i * d : (i + 1) * d], "b p (h e) -> b p h e", h=self.n_heads)

# %%

def add_projector_lora(projector: nn.Module, r: int, alpha: float) -> nn.Module:
    projector.requires_grad_(False)
    for i in (0, 2):
        projector.mlp[i] = LoRALinear(projector.mlp[i], r, alpha)
    return projector


if MAIN:
    tests.test_add_projector_lora(add_projector_lora)

# %%

def add_language_lora(model: HookedTransformer, layers: list[int], r: int, alpha: float) -> nn.ModuleList:
    model.requires_grad_(False)
    model.lora = nn.ModuleList([AttnLoRA(model.blocks[layer].attn, r, alpha) for layer in layers])
    return model.lora


if MAIN:
    tests.test_add_language_lora(add_language_lora)

# %%

if MAIN:
    ALPHA, LR, ADAPTER_STEPS = 8.0, 3e-3, 300
    LANGUAGE_LAYERS = list(range(6))
    
    
    def parameter_count(module) -> int:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    
    
    def make_projector_repair(r: int = 1, seed: int = 0):
        t.manual_seed(seed)
        return gpt2, add_projector_lora(copy.deepcopy(projector), r, ALPHA)
    
    
    def make_language_repair(layers=LANGUAGE_LAYERS, r: int = 1, seed: int = 0):
        t.manual_seed(seed)
        lm = copy.deepcopy(gpt2)
        add_language_lora(lm, layers, r, ALPHA)
        return lm, projector
    
    
    proj_lm, proj_adapted = make_projector_repair()
    lang_lm, lang_proj = make_language_repair()
    print(f"projector adapter: {parameter_count(proj_adapted):,} trainable parameters (of {sum(p.numel() for p in projector.parameters()):,} in the projector)")
    print(f"language adapter:  {parameter_count(lang_lm):,} trainable parameters (of {sum(p.numel() for p in gpt2.parameters()):,} in GPT-2)")
    print("shifted accuracy before training: base", f"{acc_shifted:.3f}",
          "| projector adapter", f"{colour_accuracy(proj_lm, proj_adapted, test_feats_shifted, Q_test):.3f}",
          "| language adapter", f"{colour_accuracy(lang_lm, lang_proj, test_feats_shifted, Q_test):.3f}")

# %%

if MAIN:
    start = time.time()
    proj_losses = train_loop(proj_lm, proj_adapted, [p for p in proj_adapted.parameters() if p.requires_grad], train_feats_shifted, Q_train, ADAPTER_STEPS, LR)
    print(f"projector adapter: {time.time() - start:.0f}s, final loss {proj_losses[-50:].mean():.3f}")
    start = time.time()
    lang_losses = train_loop(lang_lm, lang_proj, [p for p in lang_lm.parameters() if p.requires_grad], train_feats_shifted, Q_train, ADAPTER_STEPS, LR)
    print(f"language adapter:  {time.time() - start:.0f}s, final loss {lang_losses[-50:].mean():.3f}")

# %%

@t.no_grad()
def text_only_nll(model: HookedTransformer, tokens: Int[Tensor, "batch seq"]) -> float:
    log_probs = model(tokens).float().log_softmax(-1)
    nll = -log_probs[:, :-1].gather(-1, tokens[:, 1:, None])[..., 0]
    return nll.mean().item()


if MAIN:
    tests.test_text_only_nll(text_only_nll)

# %%

if MAIN:
    text_tokens = [gpt2.to_tokens(s)[0] for s in utils.HELD_OUT_TEXT]  # each starts with BOS
    n_common = min(len(x) for x in text_tokens)
    TEXT = t.stack([x[:n_common] for x in text_tokens]).to(device)
    print(f"{TEXT.shape[0]} sentences x {TEXT.shape[1]} tokens (BOS included)")
    
    
    def report(name, lm, proj):
        return {
            "name": name,
            "shifted acc": colour_accuracy(lm, proj, test_feats_shifted, Q_test),
            "unshifted acc": colour_accuracy(lm, proj, test_feats, Q_test),
            "text NLL change": text_only_nll(lm, TEXT) - BASE_NLL,
        }
    
    
    BASE_NLL = text_only_nll(gpt2, TEXT)
    print(f"GPT-2 base: {BASE_NLL:.3f} nats per token on held-out text")
    rows = [report("base (no adapter)", gpt2, projector), report("projector LoRA", proj_lm, proj_adapted), report("language LoRA", lang_lm, lang_proj)]
    display(pd.DataFrame(rows).set_index("name").round(3))

# %%

if MAIN:
    def lora_modules(*modules) -> list:
        return [m for module in modules for m in module.modules() if hasattr(m, "lora_A")]
    
    
    def update_norm(adapter) -> float:
        return ((adapter.alpha / adapter.r) * adapter.lora_B @ adapter.lora_A).norm().item()
    
    
    @t.no_grad()
    def randomise_like(trained: list, fresh: list, seed: int = 0) -> None:
        """Give each fresh adapter random factors scaled so that its update has the same Frobenius norm as the trained one."""
        gen = t.Generator(device=device)
        gen.manual_seed(seed)
        for old, new in zip(trained, fresh):
            new.lora_B.copy_(t.randn(new.lora_B.shape, device=device, generator=gen))
            new.lora_B *= update_norm(old) / update_norm(new)
    
    
    rand_proj_lm, rand_proj = make_projector_repair(seed=1)
    rand_lang_lm, rand_lang_proj = make_language_repair(seed=1)
    randomise_like(lora_modules(proj_adapted), lora_modules(rand_proj), seed=1)
    randomise_like(lora_modules(lang_lm), lora_modules(rand_lang_lm), seed=1)
    print("update norms (trained / random):", [(round(update_norm(a), 3), round(update_norm(b), 3)) for a, b in [(lora_modules(proj_adapted)[0], lora_modules(rand_proj)[0]), (lora_modules(lang_lm)[0], lora_modules(rand_lang_lm)[0])]])
    rows += [report("random projector LoRA", rand_proj_lm, rand_proj), report("random language LoRA", rand_lang_lm, rand_lang_proj)]
    display(pd.DataFrame(rows).set_index("name").round(3))
    
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    smooth = lambda x: np.convolve(x.numpy(), np.ones(20) / 20, mode="valid")
    ax.plot(smooth(proj_losses), color="#1b7f79", label="projector LoRA")
    ax.plot(smooth(lang_losses), color="#c1121f", label="language LoRA")
    ax.set(xlabel="training step", ylabel="answer loss (20-step average)", title="Same budget, two sites", yscale="log")
    ax.legend()
    plt.show()

# %%

if MAIN:
    N_ANALYSIS = 400
    Q_an = {k: v[:N_ANALYSIS] for k, v in Q_test.items()}
    N_PREFIX = 1 + 49                                   # BOS + 49 image tokens
    IMAGE_POSITIONS = slice(1, N_PREFIX)
    QUESTION_POSITIONS = slice(N_PREFIX, N_PREFIX + int(Q_an["lens"][0]))
    
    
    def forward_with_hooks(lm, proj, feats, Q, fwd_hooks=()):
        """12.3's forward pass with TransformerLens hooks: logits of the six colour words at the answer position."""
        image_embeds = proj(feats[Q["scene"]])
        x = build_input_embeddings(lm, image_embeds, Q["tokens"])
        resid = lm.run_with_hooks(x, start_at_layer=0, stop_at_layer=lm.cfg.n_layers, fwd_hooks=list(fwd_hooks))
        answer = resid[t.arange(len(x)), N_PREFIX + Q["lens"] - 1]
        return lm.unembed(lm.ln_final(answer))[:, CANDIDATES].float()
    
    
    @t.no_grad()
    def layer_residuals(lm, proj, feats, Q) -> Float[Tensor, "layer batch seq d_model"]:
        """Residual stream before block 0 and after every block: 13 entries."""
        saved = {}
        names = [f"blocks.{i}.hook_resid_pre" for i in range(lm.cfg.n_layers)] + [f"blocks.{lm.cfg.n_layers - 1}.hook_resid_post"]
        hooks = [(name, lambda act, hook: saved.__setitem__(hook.name, act.detach().clone())) for name in names]
        forward_with_hooks(lm, proj, feats, Q, hooks)
        return t.stack([saved[name] for name in names])
    
    
    with t.autocast(device.type, dtype=t.bfloat16, enabled=False):
        resid_base = layer_residuals(gpt2, projector, test_feats_shifted, Q_an)
        resid_proj = layer_residuals(proj_lm, proj_adapted, test_feats_shifted, Q_an)
        resid_lang = layer_residuals(lang_lm, lang_proj, test_feats_shifted, Q_an)
    print("residual streams:", tuple(resid_base.shape))

# %%

def residual_shift(resid_a: Tensor, resid_b: Tensor, positions: slice) -> Float[Tensor, " layer"]:
    change = (resid_a - resid_b)[:, :, positions].norm(dim=-1)
    size = resid_b[:, :, positions].norm(dim=-1)
    return (change / size).mean(dim=(1, 2))


if MAIN:
    tests.test_residual_shift(residual_shift)

# %%

if MAIN:
    shift = {}
    for name, resid in [("projector LoRA", resid_proj), ("language LoRA", resid_lang)]:
        image = residual_shift(resid, resid_base, IMAGE_POSITIONS).cpu().numpy()
        text = residual_shift(resid, resid_base, QUESTION_POSITIONS).cpu().numpy()
        shift[name] = (image, text)
    table = pd.DataFrame({f"{name} {kind}": values[k] for name, values in shift.items() for k, kind in enumerate(["image", "question"])})
    table.index.name = "residual index"
    display(table.iloc[[0, 1, 2, 4, 6, 8, 10, 12]].round(3))

# %%

def ablate_adapter_direction(x: Tensor, direction: Tensor) -> Tensor:
    unit = direction / direction.norm()
    return x - (x @ unit)[..., None] * unit


if MAIN:
    tests.test_ablate_adapter_direction(ablate_adapter_direction)

# %%

if MAIN:
    from contextlib import contextmanager
    
    
    @contextmanager
    def directions_removed(lm, proj, directions: dict):
        """Pre-hooks that remove one direction from the input of the projector's first layer and/or of attention layers."""
        handles = []
        if "projector" in directions:
            d = directions["projector"]
            handles.append(proj.mlp[0].register_forward_pre_hook(lambda m, args: (ablate_adapter_direction(args[0], d.to(args[0].dtype)),) + args[1:]))
        for layer, d in directions.get("language", {}).items():
            def hook(m, args, kwargs, d=d):
                return args, {k: ablate_adapter_direction(v, d.to(v.dtype)) if k.endswith("_input") else v for k, v in kwargs.items()}
            handles.append(lm.blocks[layer].attn.register_forward_pre_hook(hook, with_kwargs=True, prepend=True))
        try:
            yield
        finally:
            for h in handles:
                h.remove()
    
    
    def read_directions(lm, proj) -> dict:
        out = {}
        if hasattr(proj.mlp[0], "lora_A"):
            out["projector"] = proj.mlp[0].lora_A[0].detach()
        if hasattr(lm, "lora"):
            out["language"] = {layer: a.lora_A[0].detach() for layer, a in zip(LANGUAGE_LAYERS, lm.lora)}
        return out
    
    
    def random_like(directions: dict, seed: int) -> dict:
        gen = t.Generator(device=device)
        gen.manual_seed(seed)
        rnd = lambda d: t.randn(d.shape, device=device, generator=gen)
        out = {}
        if "projector" in directions:
            out["projector"] = rnd(directions["projector"])
        if "language" in directions:
            out["language"] = {layer: rnd(d) for layer, d in directions["language"].items()}
        return out
    
    
    def accuracy_with(lm, proj, directions):
        with directions_removed(lm, proj, directions):
            return colour_accuracy(lm, proj, test_feats_shifted, Q_test)
    
    
    ablation_rows = []
    for name, lm, proj, base_lm, base_proj in [("projector LoRA", proj_lm, proj_adapted, gpt2, projector), ("language LoRA", lang_lm, lang_proj, gpt2, projector)]:
        own = read_directions(lm, proj)
        random_acc = [accuracy_with(lm, proj, random_like(own, seed)) for seed in range(5)]
        ablation_rows.append({
            "repair": name,
            "repaired model": colour_accuracy(lm, proj, test_feats_shifted, Q_test),
            "own direction removed": accuracy_with(lm, proj, own),
            "random direction removed (mean of 5)": float(np.mean(random_acc)),
            "same direction removed from base": accuracy_with(base_lm, base_proj, own),
        })
    display(pd.DataFrame(ablation_rows).set_index("repair").round(3))

# %%

def patch_image_tokens(receiver: Tensor, donor: Tensor, positions: slice) -> Tensor:
    patched = receiver.clone()
    patched[:, positions] = donor[:, positions]
    return patched


if MAIN:
    tests.test_patch_image_tokens(patch_image_tokens)

# %%

if MAIN:
    BLANK = np.full((1, 224, 224, 3), 235, dtype=np.uint8)
    blank_feats = featurise(BLANK).expand(len(test_feats_shifted), -1, -1)  # the same blank image for every scene
    resid_blank = layer_residuals(gpt2, projector, blank_feats, Q_an)
    LAYERS = [0, 1, 2, 3, 4, 6, 8, 10, 12 - 1]
    
    
    def patched_margin(lm, proj, donor, layer, positions):
        hook = (f"blocks.{layer}.hook_resid_pre", lambda act, hook: patch_image_tokens(act, donor[layer], positions))
        with t.no_grad():
            logits = forward_with_hooks(lm, proj, test_feats_shifted, Q_an, [hook])
        target = (Q_an["answers"][:, None] == CANDIDATES).float().argmax(-1)
        return logits.gather(1, target[:, None])[:, 0] - logits.scatter(1, target[:, None], float("-inf")).max(-1).values
    
    
    m_corrupt = colour_margins(gpt2, projector, test_feats_shifted, Q_an).cpu().numpy()
    recovery = {}
    for name, lm, proj in [("projector LoRA", proj_lm, proj_adapted), ("language LoRA", lang_lm, lang_proj)]:
        m_clean = colour_margins(lm, proj, test_feats_shifted, Q_an).cpu().numpy()
        for condition, donor, positions in [("image <- base", resid_base, IMAGE_POSITIONS), ("image <- blank", resid_blank, IMAGE_POSITIONS), ("question <- base", resid_base, QUESTION_POSITIONS)]:
            recovery[(name, condition)] = [float(np.nanmean(margin_recovery(m_clean, m_corrupt, patched_margin(lm, proj, donor, layer, positions).cpu().numpy()))) for layer in LAYERS]
    display(pd.DataFrame(recovery, index=[f"layer {l}" for l in LAYERS]).T.round(2))

# %%

if MAIN:
    points = {
        "base": (0.0, acc_shifted),
        "projector LoRA": (rows[1]["text NLL change"], rows[1]["shifted acc"]),
        "language LoRA": (rows[2]["text NLL change"], rows[2]["shifted acc"]),
        "random projector": (rows[3]["text NLL change"], rows[3]["shifted acc"]),
        "random language": (rows[4]["text NLL change"], rows[4]["shifted acc"]),
    }
    fig = utils.plot_signature(points, shift, list(points))
    plt.show()

# %%

if MAIN:
    MIX = 0.5  # editable: 1.0 is the full swap
    RANK = 1   # editable
    mixed_feats = featurise(shift_camera(test_images, mix=MIX))
    print(f"base model, camera mix {MIX}:                 {colour_accuracy(gpt2, projector, mixed_feats, Q_test):.3f}")
    print(f"projector LoRA trained on the swap, mix {MIX}:  {colour_accuracy(proj_lm, proj_adapted, mixed_feats, Q_test):.3f}")
    print(f"language LoRA trained on the swap, mix {MIX}:   {colour_accuracy(lang_lm, lang_proj, mixed_feats, Q_test):.3f}")
    try_lm, try_proj = make_projector_repair(r=RANK, seed=3)
    train_loop(try_lm, try_proj, [p for p in try_proj.parameters() if p.requires_grad], train_feats_shifted, Q_train, ADAPTER_STEPS, LR)
    print(f"projector LoRA, rank {RANK}, trained on the swap: shifted accuracy {colour_accuracy(try_lm, try_proj, test_feats_shifted, Q_test):.3f}")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B < C", smallest to largest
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("A < C < B"),
        "Q4": Interval("c", points=3),
        "Q5": Interval("c", points=3),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q1": [0.5, 0.8, 0.9, 0.97], "Q2": [0.1, 0.25, 0.45, 0.7], "Q4": [0.15, 0.25, 0.4, 0.6], "Q5": [0.2, 0.35, 0.6, 0.85]}
    SEEDS = (1, 2, 3)
    key_start = time.time()
    
    
    def trained(kind: str, *, seed: int, steps: int = ADAPTER_STEPS, feats=train_feats_shifted, Q=Q_train, **kwargs):
        """Train one fresh repair with one change, return (language model, projector)."""
        lm, proj = (make_projector_repair if kind == "projector" else make_language_repair)(seed=seed, **kwargs)
        params = [p for p in (proj if kind == "projector" else lm).parameters() if p.requires_grad]
        train_loop(lm, proj, params, feats, Q, steps, LR, seed=seed)
        return lm, proj
    
    
    # Q3 trains on a mixture: half the questions use the original camera, half the shifted one.
    train_feats_mixed = t.cat([train_feats, train_feats_shifted])
    Q_train_mixed = dict(scene=t.cat([Q_train["scene"], Q_train["scene"] + len(train_feats)]), tokens=t.cat([Q_train["tokens"]] * 2),
                         lens=t.cat([Q_train["lens"]] * 2), answers=t.cat([Q_train["answers"]] * 2))
    half_feats = featurise(shift_camera(test_images, mix=0.5))
    
    per_seed = {
        "Q1": [colour_accuracy(*trained("projector", seed=s, r=4), test_feats_shifted, Q_test) for s in SEEDS],
        "Q2": [text_only_nll(trained("language", seed=s, layers=list(range(6, 12)))[0], TEXT) - BASE_NLL for s in SEEDS],
        "Q5": [colour_accuracy(*trained("projector", seed=s, steps=50), test_feats_shifted, Q_test) for s in SEEDS],
    }
    mixed = {"B": [], "C": []}
    for s in SEEDS:
        mixed["B"].append(colour_accuracy(*trained("projector", seed=s, feats=train_feats_mixed, Q=Q_train_mixed), test_feats_shifted, Q_test))
        mixed["C"].append(colour_accuracy(*trained("language", seed=s, feats=train_feats_mixed, Q=Q_train_mixed), test_feats_shifted, Q_test))
    q3_values = {"A": acc_shifted, "B": float(np.mean(mixed["B"])), "C": float(np.mean(mixed["C"]))}
    q4_value = colour_accuracy(gpt2, projector, half_feats, Q_test)
    
    q = {name: float(np.mean(values)) for name, values in per_seed.items()}
    q["Q4"] = q4_value
    per_seed["Q4"] = [q4_value]
    for name in ["Q1", "Q2", "Q4", "Q5"]:
        print(f"{name}: mean {q[name]:.3f} -> {letter(q[name], EDGES[name])}   seeds: {', '.join(f'{v:.3f}' for v in per_seed[name])}")
        print("   seeds fall in:", [letter(check, EDGES[name]) for check in per_seed[name]])
        assert letter(q[name], EDGES[name]) == quiz.questions[name].key, name
    ranking = Ranking.from_values(q3_values, eps=0.03)
    print("Q3:", {k: round(v, 3) for k, v in q3_values.items()}, "->", ranking.key_text, "  mixed-trained seeds:", {k: [round(v, 3) for v in vs] for k, vs in mixed.items()})
    assert ranking.key_text == quiz.questions["Q3"].key_text, "Q3"
    print(f"(the key runs took {time.time() - key_start:.0f}s)")
    if t.cuda.is_available():
        print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    
    REFERENCE = {"Q1": ("rank 1", rows[1]["shifted acc"]), "Q2": ("layers 0-5", rows[2]["text NLL change"]), "Q4": ("full swap", acc_shifted), "Q5": ("300 steps", rows[1]["shifted acc"])}
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.4), constrained_layout=True)
    for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
        if name == "Q3":
            for k, label in enumerate(["A", "B", "C"]):
                if label != "A":
                    ax.scatter([k] * len(mixed[label]), mixed[label], color="#c1121f", alpha=0.4, s=18)
                ax.scatter([k], [q3_values[label]], color="#c1121f", s=60)
            ax.set_xticks(range(3), ["A: base", "B: projector\nLoRA", "C: language\nLoRA"], fontsize=8)
            ax.set(title=f"Q3: {quiz.questions['Q3'].key_text}", ylabel="shifted accuracy", ylim=(-0.02, 1.02))
            continue
        edges, value = EDGES[name], q[name]
        label, ref = REFERENCE[name]
        values = [*per_seed[name], ref]
        span = max(max(values), edges[-1]) - min(min(values), edges[0])
        left, right = min(min(values), edges[0]) - 0.25 * span, max(max(values), edges[-1]) + 0.25 * span
        bounds = [left, *edges, right]
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
        ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        for check in per_seed[name]:
            ax.plot([check], [0.6], "o", color="#c1121f", ms=6, alpha=0.4)
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(left, right), ylim=(0, 1), yticks=[])
    print("The written key matches these runs.")
    plt.show()

# %%
