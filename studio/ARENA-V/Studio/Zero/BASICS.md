# Lesson 0 · The PyTorch refresher

Start with [the 15-minute diagnostic](00-Triage.ipynb). The destination is a research question. Your classifier answers both directions of a visual question perfectly on fresh images. Did it actually read the requested side? In the fourth notebook you train two tiny networks and run an intervention to find out.

| Session | Minimum work | Bring to the next lab | Key |
|---|---|---|---|
| [00 · Triage](00-Triage.ipynb) | 15 min, three short repairs | One correctly paired margin, its VJP and a cache that survives a later write | [Worked](00-Triage-solutions.ipynb) |
| [01 · Tensors](01-Tensors.ipynb) | 25 min, first three tasks | A patch tokenizer, repeated-index gradient and safe batched score | [Worked](01-Tensors-solutions.ipynb) |
| [02 · Backward](02-Backward.ipynb) | 30–40 min, first three tasks | The gradient of a projection and a stable masked token loss | [Worked](02-Backward-solutions.ipynb) |
| [03 · Training](03-Training.ipynb) | 40–55 min, first four tasks and test panels | Two learned classifiers, a controlled counterfactual and a mechanistic claim with a limit | [Worked](03-Training-solutions.ipynb) |

**Where to enter.** If the diagnostic was easy, skip to 03. If the backward pass is your main concern, do 02 including the custom operation, then [04 · Norms and gates](04-NormGate.ipynb). If you are new to research code, use all four in order and split 03 into training and checkpoint days. The full route with extensions is about four hours. Estimates are planning aids. Everything in 00–03 runs on CPU without downloads after installing the [studio packages](../requirements.txt). Write your attempt in the exercise notebook. Use a fresh kernel for each worked notebook.

## A five-minute reset before a paper replication

1. **Name axes.** Write `[scene, query, patch, feature]`, then explicitly circle the axes kept in the final answer. A minibatch of length one and a case where two different axes have equal length catch different errors.
2. **Trace one row.** Follow the original scene ID, donor ID, query, supervised token, mask and class order. Identify the first point where a pair could silently come apart.
3. **Choose a scalar.** A first-token logit difference, a complete answer likelihood and a parsed answer have different derivatives and denominators. A positive signed margin does not identify a response without a tie rule and candidate set.
4. **Write an invariant.** All or none of the relevant states swapped, a duplicate index, a missing answer, an exact token permutation or a common logit shift. Test the invariant independently of any task accuracy.
5. **Lock the smallest counterexample.** Save a six-row toy case with a deliberate bug that fails before loading the real model. One valid counterexample to a universal claim can be more useful than a high mean score.

## Autograd and training at a glance

| Task | PyTorch pattern | What to test |
|---|---|---|
| Place data | `x = x.to(device)`, `idx = idx.to(device=device, dtype=torch.long)` | Masks stay Boolean. Derive new constants from the active input, e.g. `x.new_zeros(shape)`. |
| Train | `m.train()` → `opt.zero_grad(set_to_none=True)` → forward → loss → `loss.backward()` → `opt.step()` | Check actual gradient presence separately from a zero derivative. Repeated backward calls normally accumulate. |
| Score deterministically | `m.eval()` with `torch.no_grad()` | Detect stochastic behavior and confirm no evaluation graph. Restore mode for the next update. |
| Attribute a score | `m.eval()` with gradients enabled → `torch.autograd.grad(score, h)` | Use the actual graph node that feeds the score. A copied, detached cache is for replay only. |
| Inspect an internal value | `module.register_forward_hook(fn)` and `handle.remove()` inside cleanup | Count calls and enforce output structure. For fixed donors take a real copy. |
| Audit a new primitive | FP64 oracle, custom VJP, scaled loss, directional difference, `gradcheck` | Include non-unit incoming gradients, shape asymmetries and a failure near a boundary. |
| Resume training | Independent copies of model, optimizer and randomness state plus progress | Require the next update to match. For larger jobs also record scheduler, scaler, sampler, rank, CUDA and data-pipeline state where used. |

### AdamW by hand

Let $g$ be a gradient, $m$ and $v$ the two moving moments. One scalar coordinate follows

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\qquad
\theta_t=(1-\eta\lambda)\theta_{t-1}-
\frac{\eta\,m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}.
$$

With initial parameter 2, gradient −3, learning rate .01, weight decay .1, zero initial moments and ordinary defaults, predict whether the first step moves up or down. Then set the second gradient to zero. Will the next update be pure weight decay?

<details><summary>Derivation and check</summary>

After bias correction, the first moments are −3 and 9. Weight decay takes 2 to 1.998 and the adaptive step adds approximately .01, giving 2.008. On the second step the first moment remains negative even with a zero gradient. A parameter with no gradient at all can instead be skipped by the optimizer. Test on CPU.

```python
import torch
p = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
opt = torch.optim.AdamW([p], lr=.01, weight_decay=.1, foreach=False)
p.grad = p.new_tensor(-3.)
opt.step()
assert abs(p.item() - 2.008) < 1e-8
first = p.item()
p.grad.zero_()
opt.step()
assert p.item() > first
second = p.item()
opt.zero_grad(set_to_none=True)
opt.step()
assert p.item() == second
print(first, second)
```

This is why restoring just the model’s parameters can preserve accuracy immediately after loading and change the next training step. Compare with [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) and [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
</details>

## Predict, repair and transfer

| Concept | Tomorrow · explain aloud | One week · change one assumption | One month · transfer |
|---|---|---|---|
| Gather | Why does a repeated index add gradients? | Include one padding index and test whether it ever receives a derivative. | Audit repeated donors in [CLIP relay](../Vision/02-Relay.ipynb). |
| Masked mean | What does the denominator weight? | Aggregate unequal microbatches. To match a global weighted mean, sum each microbatch’s valid weighted losses divided by the **total** valid weight for that update. | Compare per-question and per-response averaging in [the age audit](../Fairness/Fieldwork.md). |
| Derivative | Why does a row of CE gradients sum to zero? | Add a penalty on mean logit. Predict which invariant fails. | Recover both sides of [a contrastive loss](07-Contrastive.ipynb). |
| Causality | How can a perfect reader use the wrong tile? | Admit same-orientation training scenes. Predict how many will change the gate. | Which edits remain legal in [the binding course](../Binding/README.md)? |

<details><summary>Instructor observations · contains the training outcome</summary>

The four pairs have 16 coding exercises. All reference notebooks ran in fresh CPU kernels with PyTorch 2.16.0 and Python 3.12. The two 1,614-parameter readers each achieved 256/256 original test answers in each of three paired seeds. Under the physical counterfactuals, the aligned initialization achieved 256/256 and the reversed initialization 0/256 on each panel. The hidden edit matched the physical rerender exactly on the first 64 test rows for both seed-zero fits. Architectural independence forces that equality here. The other and target panels reuse scene content and are statistically dependent.

The checkpoint restored the next epoch bit for bit locally. Omitting AdamW state, shuffle state or dropout randomness produced respective maximum absolute parameter deviations of about .155, .046 and .032 in this fixture. Neither these deviations nor the drastic routing contrast are guaranteed on another architecture or initialization. The gradients and absence of an information-theoretic distinction on the original symbolic support are the transferable results.

</details>
