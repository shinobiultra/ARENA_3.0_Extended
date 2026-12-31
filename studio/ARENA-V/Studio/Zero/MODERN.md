# Lesson 0 · Build the modern pieces

Start here if you can already read a PyTorch training loop, reshape a tensor and explain why a loss needs a reduction. If gradients feel rusty, [the first four labs](BASICS.md) cover the prerequisites. These numbers label this studio's own refresher.

**Short route · about an hour.** Take the first two exercises in each lab. At the end, draw the data path from a token to a similarity matrix, then reverse the arrows. Come back to a complete backward when your research question touches that operation. **Full route · about three hours.** Solve all 17 code cells, including the two optional extensions. Times are estimates. Every notebook starts from a clean CPU kernel and requires only PyTorch and Python's standard library.

| Lab | Predict first | Return with | Key |
|---|---|---|---|
| [04 · Norms, gates and the residual](04-NormGate.ipynb) | Could doubling an activation leave a branch unchanged while moving the whole block? | A hand-written RMSNorm and SwiGLU backward with a custom residual operator | [Solution](04-NormGate-solutions.ipynb) |
| [05 · Attention](05-Attention.ipynb) | Is 99% attention enough for a large score gradient? | A safe masked read, a VJP and a streaming forward pass | [Solution](05-Attention-solutions.ipynb) |
| [06 · Rotary positions and grouped keys](06-Rotary.ipynb) | What happens when queries restart at zero but the cache does not? | Full and suffix equivalence, a compact cache budget and a shared-head backward | [Solution](06-Rotary-solutions.ipynb) |
| [07 · Contrastive objectives](07-Contrastive.ipynb) | Can a loss improve without a single change of rank? | Gradients into both towers, duplicate-aware labels and a sigmoid alternative | [Solution](07-Contrastive-solutions.ipynb) |

## A two-minute derivation habit

Given an operation $Y=f(X)$, draw an imaginary consumer that pays one scalar amount per entry of $Y$. Store those coefficients in $G$. Then $\mathrm dL=\langle G,\mathrm dY\rangle_F$. Move every factor other than $\mathrm dX$ to the opposite side of the inner product. The coefficients multiplying $\mathrm dX$ **are** the input gradient. The subscript $F$ means sum the elementwise products.

Take $Y=XW^\top$. Perturb both operands. The first-order output change is $\mathrm dX W^\top + X\mathrm dW^\top$. Cyclically permuting the trace gives

$$
\langle G,\mathrm dY\rangle_F
=\langle GW,\mathrm dX\rangle_F+\langle G^\top X,\mathrm dW\rangle_F.
$$

Draw a tiny example by hand with two tokens $X=[1,3]^\top$, one weight $W=[2]$ and upstream $G=[4,-1]^\top$. The input gradient is $[8,-2]^\top$. The shared weight sees $4-3=1$. If you copy a variable four times in the forward, its backward must collect contributions from all four consumers. This rule explains both a shared normalization scale and shared KV heads.

| Forward event | First backward question | Catch a silent bug |
|---|---|---|
| Broadcast | Which axes were implicitly copied? | Test unequal sizes, singleton axes and a single unbatched token. |
| Sum of branches | What reaches the input along each path? | Force the nonlinear branch to zero and recover the identity VJP. |
| Softmax | Which axis competes for unit mass? | Shift every valid score in a row by the same constant. The probabilities must remain fixed. |
| Clipped denominator | Which rows are inside the constant region? | Test a small nonzero row, a normal row and a zero row. Avoid exact kinks in gradcheck. |
| Orthogonal rotation | Which frame is the upstream gradient in? | Preserve norms, then verify the adjoint inner product against an independent implementation. |
| Mean loss | Which examples should receive one vote? | Duplicate one semantic class while keeping all unique items fixed. |

## If a check fails

1. **Check the forward contract.** Tiny reference data, exact axes, dtype and mask convention. A gradient test can pass if your custom forward and backward implement the same unintended function.
2. **Check the derivative independently.** Compare a VJP against a separately implemented native reference with an arbitrary unequal upstream tensor. A sum of softmax probabilities has zero derivative, which makes it a weak test.
3. **Run finite differences.** The provided first-order operators wire your backward into PyTorch's [gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html). Use FP64, tiny tensors and disjoint storage. Avoid expanded inputs with aliases and test away from nonsmooth points. Do not expect second derivatives from these teaching wrappers.
4. **Try to falsify your own test.** Drop the residual shortcut, omit the online attention rescaling, mean the shared-head gradients or transpose the wrong score gradient. Your tests should reject each mutation. Explain which shape or symmetry would have hidden it.

## Read the paper efficiently

Choose one row per sitting. Spend three minutes drawing the operation from memory, five minutes checking the cited location, then two minutes writing one equation the reference implementation changed. Come back after two days, nine days and a month with the new setting in the last column.

| Source location | Reconstruct before you look | Transfer |
|---|---|---|
| [RMSNorm, Eq. 4](https://arxiv.org/abs/1910.07467) and [GLU Variants, section 2](https://arxiv.org/abs/2002.05202) | Where did the centering term go? Which matrix controls the elementwise product? | Include epsilon and quantify the scale sensitivity that the ideal formula omits. Inspect an activation patch before and after the shortcut. |
| [Attention, Eq. 1](https://arxiv.org/abs/1706.03762) and [FlashAttention, Algorithm 1](https://arxiv.org/abs/2205.14135) | Which maxima and partial sums survive a chunk boundary? | Test an empty first chunk. Replace the unnormalized running numerator in 05 with an already normalized output and derive its new update. |
| [RoFormer, Eqs. 12–13](https://arxiv.org/abs/2104.09864) and [GQA, Fig. 2](https://arxiv.org/abs/2305.13245) | Which factors encode a position difference? How many readers share a key? | Compare a patch on one expanded copy to a patch on the stored shared tensor. Specify whose positional phase is carried. |
| [CLIP, Fig. 3](https://arxiv.org/abs/2103.00020), [Supervised Contrastive Learning, Eqs. 2–3](https://arxiv.org/abs/2004.11362) and [SigLIP, Algorithm 1](https://arxiv.org/abs/2303.15343) | Find the denominator, the sign convention and the location of the average in each formula. | With three crops sharing a caption, decide whether any valid match or all valid members should be rewarded. Quantify how a scalar bias interacts with batch size. |

### Before moving up to a pretrained model

Keep one tiny FP64 reference. Use the same input IDs, token positions, prompt order and masks when switching precision or backend. Compare full per-token hidden states and signed margins before interpreting rank changes. Disable stochastic paths where appropriate. In PyTorch's functional scaled-dot-product attention, explicitly set dropout probability to zero for evaluation. Hardware kernels may differ from a hand implementation at floating-point precision. Compare tolerances at a fixed scale and report them.

These toy inputs fit on CPU. The cache arithmetic in 06 is a storage estimate for the specified cache only. It excludes weights, workspace, gradients, extra saved activations and allocator overhead. The streaming forward in 05 demonstrates the algebra of the update and makes no speed claim.

Next, use [Binding 02](../Binding/02-Patching.ipynb) for a trained transformer and [Vision V3](../Vision/03-Routing.ipynb) for CLIP. If a probe, activation and derivative disagree, state where the measurements are taken and predict one finite replacement before inspecting its outcome.
