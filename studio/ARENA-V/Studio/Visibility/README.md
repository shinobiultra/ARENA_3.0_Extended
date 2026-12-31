# Can an assistant tell which panel is covered?

**Two pictures. Two questions for each.** There is always one colored panel and one gray cover. Ask which color is on the left. Ask about the right. Move the cover and repeat. A model that simply spots some gray, or always prefers the word “left,” cannot tell us whether the *requested* panel is covered.

![Two displays and two questions for one example](displays.png)

The experiment uses two unmodified vision-language assistants in a benign task. The prompt explicitly says gray means hidden. This measures a supplied rule, compositional visual processing and a response format. It cannot establish that a model spontaneously detects missing evidence, understands why it is missing, or would refuse a harmful request.

## Before seeing the outcome

1. **Three minutes.** Forecast how often a direction learned on different layouts can tell the hidden case from the visible case after the answer letters change. What does it mean to tell them apart? Read [the local prediction record](Design.md) and draw all four trials. In [the desk](../../STUDY.html), go to **Experiment → Predict the results** and choose the study on the gray panel. Write a rival for your preferred explanation.
2. **Twelve minutes.** Derive [the three success rules](Readout.md). Try **Experiment → Find the cover**. Switch from the raw direction to a fitted direction orthogonal to the question effect. Compare both with the actual letter margin. Then remove a question effect *computed from all four trials in each test scene*. Which observer could score a request on its own?
3. **75–100 minutes.** [01 · Contrast](01-Contrast.ipynb) · [key](01-Contrast-solutions.ipynb). Fit a signed axis and prove that three seemingly similar success criteria can disagree. Compute margins on actual held observations.
4. **90–110 minutes.** [02 · Decision](02-Decision.ipynb) · [key](02-Decision-solutions.ipynb). Check all recorded letter logits from real output rows. Change the probe. Test whether any change in probe success is accompanied by a different answer. Compare the immediate scoring site with the forced prefix.
5. **Last.** Read [the paired results](Results.md), [the instruction-placement analysis](../Histories/README.md) and [the refusal seminar](../Refusal/README.md). In which study does placement mean changing the question, changing the observation site or changing the output policy? Draw one directed graph for each.

## What was recorded

Two [SmolVLM](https://arxiv.org/abs/2504.05299) checkpoints from HuggingFaceTB, [256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3) and [500M](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/tree/753c1752602b5e739af7a7fa6947a635051897a3). See their respective model cards and licenses. The measurement files contain derived states, the last normalization scale and three output rows for educational verification. No full model is needed for either notebook.

- A fixed generator makes 64 layouts. Each appears once in red and once in blue. Each color scene has two displays, two codebooks and two query sides. That is 1,024 requests per model. The first 16 layouts are the fitting set. Layouts 16–63 are held out. The actual probe fits use only book 0. The main evaluation uses book 1. The repeated colors, conditions and measurement sites are dependent.
- [v256.npz](v256.npz) and [v500.npz](v500.npz) index `last` by [scene, display, book, query, site, coordinate]. The last residual is taken **before** the final RMSNorm. `mid` stores the prefixed site only, just before zero-based block 15 or 16. `logits` replaces the coordinate axis with three letters in A, B, C order. `mass` and `top` omit the final axis entirely. Mass is the total probability of those three leading-space letter tokens under a full softmax. Top is the full-vocabulary argmax ID with first-ID tie breaking.
- For display and query, 0 means left and 1 means right. The display side is the colored side. Site 0 precedes the first assistant token. Site 1 follows a teacher-forced two-token prefix. One causal forward pass measures both. Shortened inputs on the first scene check that later tokens do not affect those earlier letter logits. The top token is a single next-token result, without free-form generation or parsing.
- `cfg` includes exact package and weight details, `ids` contains tokenized prompts with the prefix and `letters` gives the three IDs. Use `gain`, `eps` and `weight` to rebuild the restricted logits. Keep output files in this directory.

## Reproduction levels

From this directory run `python test_display.py` for synthetic controls and raster checks. Run `python test_record.py` for identity, split, readout and outcome checks. `python scores.py` reproduces [the complete numerical report](numbers.txt). For cells with small margins use the unrounded arrays. Use the same CPU setup as [the earlier assistant study](../Pets/Replay.md) for a new forward pass. Use the optional dependencies there, including Transformers 4.57.3. The commands below fetch the pinned model snapshots if absent. For an existing snapshot pass `--weights` with its local path. Set a new output filename for each run.

```bash
python record.py 256 fresh256.npz
python record.py 500 fresh500.npz
```

The reference runs use CPU float32 with three threads and one scene at a time. CUDA is optional and untested here. Fresh forward passes on other kernels can shift tiny margins. Compare logits, argmax and threshold decisions before interpreting a changed result. Retain the original arrays.

## Follow through on the papers

- **[Arditi et al.](https://arxiv.org/abs/2406.11717)** · Compare the construction and validation of a direction in sections 2.3–2.5 with what we did. Here the label is supplied by the display. What causal evidence would you need before claiming the assistant uses this axis? Use [the seminar](../Refusal/Lineage.md) for the actual intervention claims.
- **[Bendre](https://arxiv.org/abs/2612.32205v1)** · Test the distinction between what can be decoded and what reaches an answer. Contrast the fitted score, the last readout and the first actual token. State which connections remain unobserved.
- **[Suresh et al.](https://arxiv.org/abs/2610.37430v1)** · Apply the four categories in Table 1 to a correct leading letter, a sentence that guesses, and a sentence explaining that one side is covered. When would you mark compliance, a valid reason, a mixed response or an unknown outcome? Read [three pairs and a missing history](../Histories/01-Switches.ipynb) for a calculation on the paper's actual evidence.

**Day 30 question.** A colleague subtracts both display and query main effects within each test scene. The result appears nearly perfect. Explain which inputs the method saw, derive its prediction solely from the interaction, and design a deployment setting where the extra measurements would be legitimate.
