# Multimodal mechanistic interpretability

[Open STUDY.html](../STUDY.html) · [Short methods exercises](Methods/README.md) · [Test out of familiar material](Research/Deadline.md) · [Full sequence](Atlas/README.md) · [Research apprenticeship](Research/Residency.md) · [Twelve-week thesis project](Research/Independent.md) · [Evidence and tests](Validation.md)

**Start with one research question.** A model sees a photograph and a misleading label. The answer changes. Did the model stop representing the animal? Did one output rule privilege the word? Did the experiment read a different token from the one the assistant generated? Those explanations demand different evidence. Carry the question from a five-minute prediction to a disjoint test with a failure you are willing to report.

## Your first two sittings

1. **15 minutes.** Open [Zero 00](Zero/00-Triage.ipynb) in Jupyter. Try the three repairs. If you already use PyTorch daily, test your backward argument and cache indexing on the changed cases and move on. Keep a short list of failed checks.
2. **10 minutes.** In [the desk](../STUDY.html) choose Experiment, then Intervene in CLIP. Predict the gain from replacing keys alone, values alone, then both. Show how a single route could generate all three results. Try Compare heads before looking at an interpretation.
3. **60–80 minutes.** In [Vision 01](Vision/01-Ink.ipynb) recover the score from actual embeddings. Write your forecast in Notebook before opening the solution. For a shorter investigation, try the [45-minute audit](Research/Deadline.md).
4. **Next sitting.** Open Library. Read one of the proposed comparisons using the [eight-minute method](Reading/README.md). Change one prediction. Enroll one paper in Review → Landmark papers. Stop for the day once you have a defensible estimate and one result that would change your claim.

Timings are suggestions. With substantial prior experience, start at [the oral exam](Research/Methods.md), [the code review](Review/README.md) or [a branching defense](Research/Defense.md). Check your prerequisites by deriving a result from memory and applying it to a new case. A passing notebook is evidence that specific tests passed. To claim independence, pose a new question, gather new evidence and ask somebody else to reproduce the result.

## How to budget the work

**Six hours a week.** Choose one primary investigation and one paper. Protect two hours for the investigation, two for a relevant lesson, one for the paper and one for retrieval and writing. If the experiment takes two weeks, keep the same study week. Leave the other items ungraded.

**Twelve or 25 hours a week.** See the [three calendars](Atlas/README.md#three-workable-calendars). The upstream core alone is estimated at 303 hours. Counting the complete sequence, companion labs, readings and a thesis project as a single one-year obligation would greatly underestimate the work. On the first pass, make a prediction for each unfamiliar topic. Pick one fragile prediction to investigate carefully.

**Every four weeks.** Bring one figure, one numerical reconstruction, one negative control, one withheld challenge and one decision to a meeting. Ask for the strongest rival. Save the original forecast, error and correction. Use [the worked meeting memo](Research/Composite.md) to calibrate scope. Every six months try the [six-week residency](Research/Residency.md) on an independent problem. A credible negative result with a useful bound earns full credit.

## Short routes for an immediate research question

Under **Labs** choose a research question. You will get three core notebooks, one oral defense and a choice of deeper tests. The [fourteen short routes](Research/Practicals.md) link the executable labs to the corresponding **Syllabus** routes. Pick the deeper test that could most change your conclusion. You can search the 98 lab pairs by question or collection. The [16 Methods pairs](Methods/README.md) offer shorter exercises on attention, causal tests and measurement. Open each notebook in Jupyter from its folder so it can find its data and helper modules.

## The map

The [Atlas](Atlas/README.md) gives 137 experiment plans across 18 stages and 14 specialist routes. Two lessons have two visits, for 139 stops. Each design includes a bet, rationale, implementation sketch, control, deliverable and transfer problem. The [handbook](Atlas/Handbook.md) is a searchable text edition. Syllabus offers a route filter and a prerequisite graph. The compact pseudocode deliberately leaves helpers to build. The separate **Labs** tab lists executable exercise and solution pairs, each with a local guide.

| Branch | Sequence and questions |
|---|---|
| Implementation | [Zero](Zero/README.md) → [Math](Math/README.md) → [Precision](Precision/README.md). Write VJPs for modern blocks, reason about singular directions and size an actual activation experiment. |
| Real-model implementation | [Microscope](Microscope/README.md). Use a [local CLIP checkpoint](Microscope/README.md#prepare-the-block) to rebuild the final image block. Check your hand-coded attention gradients against autograd. Test local and integrated estimates on all 400 single-site interventions. |
| Experimental judgment | [Inference](Inference/README.md) → [Review](Review/README.md) → [Verbalizers](Verbalizers/README.md). Separate correlated replicates, catch a search artifact and reconstruct published uncertainty under two conventions. |
| Architecture | [Processor](Processor/README.md) → [Sequence](Sequence/README.md) → [Dynamics](Dynamics/README.md). Trace a pixel through the preprocessing layout, implement modern memory and routing, and follow a causal attention effect through 20 training checkpoints. |
| Learning and causal testing | [Binding](Binding/README.md) → [Replication](Replication/README.md) → [Matched](Matched/README.md). Train a visual reader and explain why it can fail every held case. Test a matched-pixel alternative over 2,048 new fits. |
| Features and circuits | [Features](Features/README.md) → [Parameters](Parameters/README.md) → [Coalitions](Coalitions/README.md) → [Lexicon](Lexicon/README.md) → [VisualSAE](VisualSAE/README.md). Diagnose a rare cause, search a finite set of competing explanations and evaluate every final-block subset on real CLIP. Test whether the same heads carry new words. |
| Causation across layers and training | [Paths](Paths/README.md) → [Influence](Influence/README.md). Find a miswired model that passes every single-edge check. Contrast a message replacement with deleting the training scene that taught a response. |
| Policy training | [Policy](Policy/README.md). Derive a GRPO sign reversal under a perfect verifier. Fit DPO and measure who loses access when aggregate accuracy rises. |
| From perception to response | [Vision](Vision/README.md) → [Transfer](Transfer/README.md) → [Crossed](Crossed/README.md) → [Pets](Pets/README.md) → [Order](Order/README.md) → [Mixtures](Mixtures/README.md). Change the encoder, cross the printed words, change the reader, then ask what the assistant actually says. |
| Adversarial ML | [Robustness](Robustness/README.md) → [Smoothing](Smoothing/README.md) → [Erasure](Erasure/README.md) → [Placement](Placement/README.md) → [paired service defense](Research/Service.md). Compare an exact threat set, a failed optimizer, a retraining cost and selective certification. |
| Refusal and alignment | [Refusal](Refusal/README.md) → [Provenance](Refusal/Provenance/README.md) → [judge evaluation](Refusal/Evaluation/README.md) → [release scorecard](Refusal/Scorecard.md) → [threshold defense](Research/Threshold.md). Follow Arditi, the jailbreak descendants, abliteration, Heretic and Spellbreaker. Contrast [instruction placement](Histories/README.md) with [a changed observer](Visibility/README.md). Separate a judgment from an action and a software release from a paper claim. |
| Bias and access | [Fairness](Fairness/README.md) → [Contrasts](Contrasts/README.md) → [Disparities](Disparities/README.md) → [Equity](Equity/README.md) → [Votes](Votes/README.md) → [Pose](Pose/README.md). Work with ethnicity, racialization, gender, age, intersectional comparisons and unwanted adult sexualization. Audit reference labels, denominators, refusal and ranking. Sensitive cases use aggregate or constructed records. |
| Generative models | [Generation](Generation/README.md) → [pairing two editing papers](Reading/Multimodal/08-Kettle.md) → [Spatial](Spatial/README.md). Derive a score and a velocity, then decide when following a caption changes which mode appears. Test an order effect inside a pretrained denoiser. |
| Sound, time and state | [Signals](Signals/README.md) → [Acoustics](Acoustics/README.md) → [Video](Video/README.md) → [world-model field exam](Reading/Multimodal/Practicum.md). Distinguish an input collision, an order effect and a latent action that fails to transfer. |

## How to use the desk

- **Week** sets your position in the original 60 research meetings. Jumps from Library and Notebook preview a different week without moving your review queue. In weeks 1, 2, 5 and 27 use the [original Five Experiments notebook](../Original/research_track/labs/Five-Experiments_exercises.ipynb) for the numbered tasks. The 12 online block notebooks require the separate full checkout. **Syllabus** tracks your ability to defend each lesson. **Labs** records which exercises you can explain. None of these marks changes the others.
- **Library** has individual guides for all 213 original reading assignments. Try “unwanted nudity,” “racism,” “age bias,” “jailbreak,” “Heretic” or “R1”. Switch collections for full-text search of local chapters or plans. [Ten deep walks](Reading/Walkthroughs/README.md) and [fifteen paper pairs](Reading/Multimodal/README.md) model close reading. Read one comparison and write one changed prediction before following another link.
- **Review → Study weeks** follows 732 original returns, 108 seminar returns, 69 on refusal and 45 on multimodal pairs. There are 954 scheduled returns. For the 26 math topics open [three worked checks per topic](Math/Returns.md) after answering. Weekly misses reappear after 24 hours. Use Retry all misses for immediate practice. Due through this week also includes untouched earlier weeks. [Exported questions](Desk/reviews.csv) include a reference principle or worked answer. Repeated assignments count as tasks.
- **Review → Landmark papers** is a separate calendar. Choose among 40 readings, including software notes. Reconstruct, calculate, challenge and transfer on days 1, 7, 30 and 90 when on time. Misses preserve the question. The [Anki package](Landmarks/ARENA-Studio.apkg) includes these 160 prompts and a separate set of 16 on visual sparse features. [Import instructions](Landmarks/README.md) explain the fields. No background reminders are sent.
- **Experiment → Read the circles** lets you guess a pretrained denoiser’s choices across 64 controlled layouts. Try the left-color rule. Find a scene that defeats it, then repeat at the other noise level. Use [the pairing exercise](Spatial/Pairing.md) to prove why assigning two captions can hide an error.
- **Experiment → Mix populations** reweights measured losses for CLIP, SigLIP and a vision-language assistant. Hold every score fixed. Switch between the 592 discovery photos and 3,077 other photos, then move the cat share until the aggregate changes sign. [Derive both crossings](Mixtures/Results.md).
- **Experiment → Find the cover** compares two observers of real model states with the model's actual letter scores. Work through [the four-trial proof](Visibility/Readout.md). Check a related claim on [published response tables](Histories/README.md).
- **Experiment → Build a counterexample** lets you change a small dataset until a tempting claim fails. Work through answer order, circuit selection, access to image generation and [sign-based controls](Refusal/Controls.md). Scratch work resets on reload. Try one before [the referee exercise](Review/README.md).
- **Experiment → Predict the results** asks for three probabilities and one rival before revealing each study. A lower Brier loss is better. These are selected studies whose results you may already have seen. For personal calibration use the open **Notebook** with outcomes you cannot yet know.
- Use one study tab. If another tab saves newer progress, an older tab pauses saving and importing. Export any unsaved edits there before reloading. Simultaneous writes are not synchronized. Save your **private JSON export** before moving files, changing browsers or installing a new copy. Import replaces that browser's record. Course content is embedded locally. External links, model replay and original sources need separate access. Browser storage depends on local policy. The desk stores notes and grades when possible and clears scratch answers after marking. Keep sensitive records outside it.

## How to use the notebooks

All 114 exercises run on CPU. The 111 outside Microscope use the bundled data. For the three Microscope labs and the optional Precision pilot, [prepare the CLIP block once](Microscope/README.md#prepare-the-block) from a local checkpoint. Keep the folder structure intact. Open an exercise from its folder in a fresh kernel, replace each stub and run the checks. Predict a counterexample and implement it before looking at the worked answer. For the 98 labs, look for a neighboring notebook ending in **-solutions**. For Methods, the same filename appears in **exercises** and **solutions**. Open the key in a separate kernel and try changing one assumption. Real checkpoint reruns are optional and have separate dependencies, provenance, resource estimates and limitations.

## Install

Use a fresh Python 3.12 environment. Start the commands below in the **ARENA-V** directory, which contains **Studio** and **STUDY.html**. On Windows activate with `.venv\Scripts\activate` in cmd. On Linux or macOS use the second line below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r Studio/requirements.txt
python Studio/preflight.py
python -m jupyter lab
```

**Windows.** In PowerShell, set `$env:PYTHONUTF8="1"` before launching Python or Jupyter. In cmd use `set PYTHONUTF8=1`. On other platforms use UTF-8. To check for damaged files before editing, run `python Studio/preflight.py --files` from the same directory. This check uses Python 3.12 without external packages. The ordinary preflight checks the environment, a backward pass, the kernel path and a CLIP tape.

Open the file tree under Studio and run each notebook from its own directory. Keep a working copy. A second way to open the reader if local browser storage is restricted is to run `python -m http.server 8765 --bind 127.0.0.1` from **ARENA-V** and visit http://127.0.0.1:8765/STUDY.html. Open notebooks through Jupyter with the adjacent data files in place.

**Optional GPU work.** You can run the short training exercises on CPU. For new experiments on a GPU, install a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your device and driver. Check `torch.cuda.get_device_capability()`, `torch.cuda.get_arch_list()` and a tiny matmul. Run the [real CLIP hardware pilot](Precision/Pilot.md) first to compare sign changes and peak memory. Profile a full forward and patch before increasing batch or resolution. Peak allocation includes temporary attention matrices and donor copies. A BF16 7B parameter tensor alone is about 13 GiB. One cache of 32 × 1,024 × 4,096 BF16 residual entries adds 256 MiB per sample. Saving attention at all 32 layers and 32 heads at length 1,024 costs another 2 GiB per sample at BF16. Start with one site and a short context, use selected hooks and move finished summaries to CPU. On a 24 GB card, for example, try an 18 GiB allocation limit and measure reserved memory separately. Check the actual workload before increasing the batch size. [Vision replay](Vision/README.md) has optional CUDA commands. The [large replication](Binding/Cluster/README.md) shows how to distribute independent trials.

## Aim for independent research

**Which findings draw on the same observations?** Spend 40 minutes with [the data lineage map and replication exam](Research/Lineage.md). Distinguish a new input condition, a different observer, another panel of photographs and a separate model run.

Before a large run, write down the outcome, the full selection rule, the competing explanation and the result that would make you stop. Lock the [protocol](Research/Protocol.md) before confirmation. Run the original [trial](../Practice/09-Trial.md) after writing the first claim. Read [Validation](Validation.md) before treating any result as replicated elsewhere.
