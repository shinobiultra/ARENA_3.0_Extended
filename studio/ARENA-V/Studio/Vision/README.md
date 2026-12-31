# Vision · The word on the picture

A real-model sequence from paired input effects to a final-block intervention and a generative assistant. All notebooks run offline on CPU with the included score arrays, NumPy, SciPy and Matplotlib. Budget about six hours across four days. Use the same folder as your working directory. This folder needs no weights or raw images. To build the final visual block and do new interventions, open [Microscope](../Microscope/README.md) after V1 or V3. It includes the necessary final-block parameters.

| Lab | Predict first | Return with |
|---|---|---|
| [V1 · Ink](01-Ink.ipynb) · [key](01-Ink-solutions.ipynb) | How many decisions flip if the foil is printed over the image? | A cosine-to-logit reconstruction and a leave-one-image-out check |
| [V2 · Relay](02-Relay.ipynb) · [key](02-Relay-solutions.ipynb) | Which residual positions matter with one block left? | A broken-tape test, two marginal effects and a three-group Shapley allocation |
| [V3 · Routing](03-Routing.ipynb) · [key](03-Routing-solutions.ipynb) | Could two repairs each recover nearly the entire drop? | The full K × V contrast and a one-head rival |
| [V4 · Order](04-Order.ipynb) · [key](04-Order-solutions.ipynb) | Will a pairwise decision describe what an assistant would say? | Order decomposition, visual versus text-state swaps and a tokenizer audit |

Open **Experiment** in [the study reader](../../STUDY.html) after committing a prediction. Try each of the 16 settings on one scene. Ask which apparent interactions survive changing the scale. This is a local viewer of measurements from V3.

## What was measured

[record.py](record.py) loads [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). Eight [scikit-image samples](https://scikit-image.org/docs/0.25.x/api/skimage.data.html) in fixed cyclic order are coffee, chelsea, rocket, coins, clock, camera, horse and astronaut. The foil is the next class, wrapping around. We resize and centre-crop to 224 square and stamp a white band on row five. This is an overlaid typography experiment. No claim is made about tiny norm-bounded perturbations. A cut number counts completed blocks. Tape scores include all conditions and candidates. Test the reference forward pass, all-swap, no-swap and explicit attention reconstruction before trusting a mixed state.

[assistant_tape.py](assistant_tape.py) loads [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3) with the pinned chat template. To control token count we disable tiling and resize to one 512 px view. The eight images are paired across systems before architecture-specific preprocessing. The text side, objective and output scale differ. Each question appears twice. Neither orders nor templates are independent scenes. Each decoder swap uses two passes with identical prompt tokens, image layout, attention mask and answer order. The complete mask is applied at one depth, then downstream states recompute. [variants.py](variants.py) is a post hoc tokenizer diagnostic on the same roster. The initial swap study uses first-step logits only. The exploratory follow-up scores the first generated letter after a common prefix and retains unparsed cases.

### Optional replay

Use the studio environment, then from this directory run the following. First use needs network access to the named snapshots or a local folder supplied via --weights. Both model binaries are digest-checked. The scripts use local forward passes with no model service. The scripts default to CPU. Append --device cuda to any model script on a compatible installation. Keep the included reference tapes intact.

```bash
python -m pip install -r replay-requirements.txt
python record.py
python assistant_tape.py
python variants.py --reference replay_assistant.npz
python compare.py
```

The measured runs used CPU FP32, PyTorch 2.16.0+cpu, Transformers 4.57.3, Pillow 13.0.0 and scikit-image 0.25.2. The two weight files total about 1.12 GB on disk. A fingerprint protects the original weights, not the environment. Differences in fonts, image conversion, model implementation, hardware and precision can change scores. Compare the input transform and token lengths before loosening a tolerance. For a CUDA diagnosis first disable reduced precision, reproduce endpoints and check peak allocation on a single batch.

### Read like a reviewer

- Before V1 read [CLIP §2.3](https://arxiv.org/abs/2103.00020) and [Multimodal Neurons in Artificial Neural Networks](https://distill.pub/2021/multimodal-neurons/). Two days later recreate a train-versus-evaluation contrastive matrix from memory.
- At V2 compare [ViT](https://arxiv.org/abs/2010.11929) with [Zhang and Nanda](https://arxiv.org/abs/2309.16042). One week later replace a natural donor with a zero vector in your argument. Which guarantees survive?
- At V3 read [Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) and [Attention is not Explanation](https://arxiv.org/abs/1902.10186). After two weeks derive a counterexample where attention ranking agrees with causal contribution for the wrong reason.
- At V4 compare [SmolVLM](https://arxiv.org/abs/2504.05299), [Winoground](https://arxiv.org/abs/2204.03162) and [the visual audit in Delta](../../Notes/10-Vision.md). One month later propose a counterbalanced full-answer evaluation for a new language.

<details><summary>Instructor readout · contains results</summary>

CLIP’s mean blank margin was 7.806 logits. The wrong word moved it to −1.732, scrambled ink to 7.309. Three of seven blank positives changed sign under the wrong word. All eight scene-level margins decreased. One block from the end, swapping the label row recovered 9.15 logits. At the final attention calculation, substituting blank keys recovered 8.66, blank values 8.78 and both 9.12 with query and residual fixed. An interaction of −8.32 on this scale is consistent with a single harmful message requiring both a route and content.

For the assistant’s space-prefixed forced choice the blank condition had 9/16 correct answers but only 2/8 scenes right both ways. With the wrong word those counts fell to 6/16 and 0/8. The drop in order-averaged evidence was positive on seven of eight scenes. Its ranking had Spearman ρ ≈ .19 with CLIP’s drop. None of the 64 prompts had either space-prefixed letter as its top next token. The greedy follow-up produced the prefix “ Answer:” on all 64 prompts. Its blank condition again scored 9/16 by strict letter matching, yet seven of the 15 parsed decisions differed from the first-step choice. The original swaps cannot explain those later answers without another intervention. The sample is useful for constructing controls, not for estimating a population attack success rate.

</details>
