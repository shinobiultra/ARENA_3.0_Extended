# W14 · Should the same neurons survive every token?

*The winner was Alice Neal. The winner was Alice* …

Choose between *Neal* and *Chen*. Now change the first surname to *Chen* and ask again.
Always picking the more familiar name gets you exactly one out of two. Can a language
model still copy the name when we silence 1,888 of the 2,048 MLP activations at **every
token in all six layers**?

**Optional substitution.** Use this in place of one W14 comparison for G7. Keep your
usual short write-up. In W14 a fixed cutoff could trip up a probe. Here we'll change
Pythia‑70M itself. You'll implement two ways to choose what survives, measure how its
next-token probabilities change and ask whether mixing the coordinates changes which
rule works better. You'll need [hooks from 1.2](../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md).

## Choose once or choose again?

Suppose a layer produces `[2, -3]` on one token and `[2, 0]` on the next. With one slot
per token, a **dynamic** rule keeps −3, then 2. A **permanent** rule chooses one coordinate
on training text and uses it forever. We add squared activations across the training
tokens. The totals are 8 and 9, so the second coordinate wins. It gets a slot even
on the token where it's zero. This rule minimizes the sum of squared values discarded
on the training sample. Does it minimize damage to the final prediction?

Take a row of activations $h$ just after GELU. To mix the coordinates, multiply by an
orthogonal matrix $Q$. Before the model reads the result, multiply by $Q^\top$ to undo
the mixing. With every slot kept, $(hQ)Q^\top=h$. With 160 slots, we feed
$((hQ)\odot m)Q^\top$ to the same down projection. Here $m$ is a row of zeros and
ones. Fit a separate permanent mask **in each basis**, once per layer. For dynamic
masks use that run's current activations, including the effects of earlier edits.

## Measure the damage

If Pythia changes its bet from 80:20 to 50:50, what happened to the alternatives
it originally considered likely? Weight each change in log probability by the
**original** probability. That gives $0.8\log(0.8/0.5)+0.2\log(0.2/0.5)=0.193$ nats.
Reversing the weights and the ratio gives 0.223. We'll use
$D_{\rm KL}(p_{\rm clean}\Vert p_{\rm edited})$ over the whole vocabulary at each
position. [Go deeper in 0.7](../../chapter0_fundamentals/instructions/pages/07_[0.7]_Foundations_Toolkit.md).

**Make a prediction first:** draw a line from dynamic to permanent KL in each basis.
Which line slopes up more steeply? Does the better rule in native coordinates also win
on copied names? Predict both the two-choice result and how often the surname beats
**every** other token.

Comparing native dynamic with rotated permanent changes both things at once. Instead
subtract the **slopes**. Suppose native KL goes from 2 to 8 and rotated KL from 3 to 5.
Going permanent costs 6 nats in the first case and 2 in the second. The interaction
is +4. [Yibi Huang's STAT 222, slide 7](https://galton.uchicago.edu/~yibi/teaching/stat222/2022/L11_12.pdf#page=7)
shows why you can get the same answer by comparing the two effects of rotation.

## Exercise - give each token exactly 160 slots

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

**Setup.** Start a fresh Python session from the checkout root in the ARENA environment.
The small checks need no model. The full run took about three minutes on one CPU thread,
with about 2 GB of RAM. You can use the table in the reveal if the model and text
sample aren't cached.

<details>
<summary>Cache Pythia and the text sample before a full run</summary>

The loader works offline. If you need the files, cache these revisions once in a terminal.

```bash
hf download EleutherAI/pythia-70m config.json model.safetensors tokenizer.json --revision a39f36b100fe8a5377810d56c3f4789b9c53ac42
hf download NeelNanda/pile-10k data/train-00000-of-00001-4746b8785c874cc7.parquet --repo-type dataset --revision 127bfedcd5047750df5ccf3a12979a47bfa0bafa
```

</details>

**Your move.** Fill in the three functions and run the small checks.

1. Return a Boolean mask of shape `[batch, position, width]`. If `fixed` is absent,
   keep the `k` largest absolute values in **each row**. For `[4, -4, 0]` with one
   slot, either 4 or −4 can win. For `[0, 0, 0]` any one index can win. If supplied,
   `fixed` is a Boolean vector of length `width` with exactly `k` slots. Reuse it.
2. Return one KL per position of shape `[batch, position]` from the two sets of logits.
3. Return the interaction. The arguments can be numbers or vectors of document scores.

```python
import torch
from research_track.labs import paper_g7 as lab

def select(z, k, fixed=None):
    raise NotImplementedError

def kl(clean, edited):
    # Both inputs are raw logits, [batch, position, vocabulary].
    raise NotImplementedError

def interaction(nd, nf, rd, rf):
    # Native dynamic, native fixed, rotated dynamic, rotated fixed.
    raise NotImplementedError

lab.check(select, kl, interaction)
```

<details>
<summary>Hint</summary>

Use `z.abs().topk(k, dim=-1).indices` and scatter `True` into a Boolean tensor.
Counting slots by comparing with the kth value can keep too many when values tie.
Use `log_softmax` along the vocabulary axis and sum only over that axis. For the
interaction, test `interaction(2, 8, 3, 5)`.

</details>

<details>
<summary>Solution - the three functions</summary>

Replace just the three definitions and rerun the check. The mask remembers **where**
to keep an activation. Multiplying the original tensor by it preserves negative values.

```python
def select(z, k, fixed=None):
    if fixed is not None:
        return fixed.expand_as(z)
    ids = z.abs().topk(k, dim=-1, sorted=False).indices
    return torch.zeros_like(z, dtype=torch.bool).scatter_(-1, ids, True)

def kl(clean, edited):
    log_p = clean.log_softmax(-1)
    log_q = edited.log_softmax(-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1)

def interaction(nd, nf, rd, rf):
    return (nf - nd) - (rf - rd)
```

</details>

## Read the two panels

On the left, check that rotating and immediately undoing the rotation leaves the
predictions unchanged. What will happen if you omit the inverse, even with no pruning?
Then compare slopes. On the right, each surname pair supplies both versions of the
prompt. A tie gets half a point. Compare `pair` with `top1`, which requires the surname
to beat the whole vocabulary. Check that the intact model can do the task.

```python
result = lab.run(select, kl)
lab.describe(result, interaction)
figure = lab.plot(result)
figure.savefig("g7.png", dpi=160)
figure
```

Open `g7.png` if your session doesn't display the figure. The open circles show
individual rotations and the line shows their mean. The random baseline also averages
three seeds.

**Transfer.** Someone argues that deleting a permanent list of neurons is safe for
a rarely used language because per-token pruning barely changed average KL. Which
comparison is missing? Give one example of a language-specific failure your test could catch.

<details>
<summary>Help - how should I interpret this?</summary>

**Check the experiment before the ranking.** If the rotation alone changed the
probabilities, a bad score could come from feeding the projection coordinates it was
never trained to read. The identity and dense rotation followed by its transpose both
gave zero KL on the test documents. Leave out the transpose and KL jumps to 20.019 nats
even though you haven't discarded a single coordinate.

| Basis | Per-token KL (nats) | Permanent KL (nats) | Per-token names | Permanent names |
|---|---:|---:|---:|---:|
| Native | 2.742 | 4.324 | 82.81% | 64.06% |
| Rotated | 7.205 | 8.585 | 76.04% | 60.42% |

The surname columns are two-choice accuracy on 64 prompts. Random selection at exactly
160 slots gives 8.842 nats and 57.81% on names. The intact model scored 64/64. Show
*Alice Smith* for both trials of every pair and it's back to 50%.

**The gap and the slope answer different questions.** On the left panel, look up from
the native per-token point. Mixing the coordinates costs 4.462 nats. Now follow each
line across. Switching to a permanent list costs 1.582 nats in the native basis and
1.381 after rotation. The slopes differ by only 0.201 nats. The paired 95% interval
runs from −0.010 to 0.417. We can't tell which slope is steeper.

Native per-token masks retained 91.5% of the squared activation along their run. The
rotated ones kept only 37.7%. Later layers now see different inputs. Equal slot counts
leave room for very different amounts of damage. On ordinary text the best sparse cell
by KL got only 187 of 1,536 next tokens right, down from 522.

**Can it still copy Neal?** On *Neal* versus *Chen*, both native rules pick whichever
surname we showed. Across all pairs, the dynamic rule got 13 trials right that the
permanent rule missed, and lost one in return. That's 53/64 versus 41/64, an advantage
of 18.75 percentage points [9.375, 28.125]. One rotation even scored 58/64 under dynamic
masking, so the native advantage on KL doesn't settle the name ranking for every seed.

Now read the last count column. Asked to put the surname first among **all** tokens,
the intact model got 62/64 and both sparse native runs got **0/64**. Choosing between
two supplied names and completing the sentence are very different achievements. Among
the 821 ordinary text targets absent from our training windows, the intact model got
174 right. Native dynamic got eight and permanent got three. Our experiment gives
little reason to call either rule safe.

**Transfer.** Hold out whole passages in the language and matched passages in a frequent
language. Fit the fixed mask without those passages. Keep tokenization and slot count
fixed within each comparison. Compare each language's increase in errors from dynamic
to permanent masking on, for example, plural verb endings. A unit that helps choose a
particular suffix might exceed the threshold only on that language's verbs. Compare
the two error increases before attributing the damage to language. A shared failure
on both panels could just be ordinary damage.

</details>

<details>
<summary>Where G7 differs, how we chose the inputs and how to reproduce the plot</summary>

In [Tigges et al., Neurons as an Interpretable Basis, Table 1](https://www.goodfire.com/research/neurons-as-an-interpretable-basis),
Qwen3.6‑35B‑A3B kept 320 of 4,096 routed activations per layer and token, ranked by
absolute activation after router weighting. The shared expert stayed intact. On 8.4
million web-text tokens they report a loss increase of 0.054 and KL of 0.140. Pythia
keeps the same 7.8125% in a dense GELU MLP. Its mean next-token loss rises from 4.001
to 6.916 nats under native dynamic masking. We changed model, text and context length.
This is an analogue of the intervention. The permanent masks, rotations and surname
task are our additions. We didn't train for recovery or evaluate neuron descriptions.

We fixed the inputs, controls and comparisons before looking at test results.

- **TRAIN.** Take the first 100 Pile sample documents with at least 33 tokens and
  distinct first 16 tokens, in file order. Use the first 33 tokens without a special
  prefix. The first 48 documents fit permanent masks from clean activations at positions
  0–31. Rotate with one matrix per seed shared across all six layers, using seeds
  11, 29 and 47. Fit each basis separately.
- **DEV.** Four more documents check the implementation. Our first FP32 rotation
  changed some logits by more than our 0.01 tolerance even when we undid the rotation.
  Tiny errors can grow over six layers. We kept the original random draws and performed
  QR, the rotation and its inverse in **FP64**, casting back to FP32 before each down
  projection. This gave zero maximum logit error for all three seeds. The model stays
  in FP32. We also required absolute mean KL at most 0.00001 on each round trip and
  at least 0.001 KL when omitting the inverse.
- **TEST.** Score 32 next tokens per remaining document on the same prefixes in every
  condition. Pair the first 64 distinct eligible surnames from the supplied list in
  order. Each surname with its leading space occupies one token absent from all
  48 × 33 TRAIN tokens. That's what *rare* means here. Pretraining could have included
  these names or texts. We kept all trials and required the intact model to exceed
  60% on the paired task before interpreting a drop.
- **Uncertainty.** Average seeds per item first. Resample the 48 documents jointly
  across conditions for KL, or the 32 whole name pairs for accuracy. Use the middle
  95% of 4,096 resampled means, with seeds 20261227 and 20261228 respectively.
  The intervals hold the model, rotations and prompt template fixed.

To run the worked comparison from the repository root, save the local plot and raw
measurements with the first command. The second redraws the plot without loading Pythia.

```bash
uv run --offline --no-sync python -m research_track.labs.paper_g7 --json g7.json --plot g7.png
uv run --offline --no-sync python -m research_track.labs.paper_g7 --read g7.json --plot g7.png
```

</details>

## Try it yourself

Suppose you recorded only the native dynamic and rotated permanent scores. Could you
tell which line was steeper? Keep those two numbers fixed and change one unseen score.

```python
for nf, rd in [(8, 3), (3, 3)]:
    print(interaction(2, nf, rd, 5))
```

You get +4 and −1 while the comparison between 2 and 5 never changes. A different
permanent rule could change the interaction too. Ours has a useful guarantee on TRAIN,
but it never sees the direction in which each neuron writes or the cost of a wrong name.

**Takeaway.** We tested which coordinates are economical for this model to use under
a particular edit. To claim a neuron means “surname”, we'd also have to predict its
behavior on new names and on equally repetitive text without names, and test its
contribution directly.
