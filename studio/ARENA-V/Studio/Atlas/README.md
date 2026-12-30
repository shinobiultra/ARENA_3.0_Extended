# The full syllabus, with a multimodal spine

[Open Syllabus in the study desk](../../STUDY.html) · [Experiment handbook](Handbook.md) · [Route table](route.csv) · [First-session PyTorch](../Zero/README.md) · [Paper intensive](../Reading/README.md)

**Start with a question.** A model sees a dog, a printed word and two possible answer letters. It appears to be wrong. Did the representation lose the dog, did the model privilege the text, or did the researcher read the wrong answer position? Return to that question as you learn each method. Change which rival you can eliminate at each stage. By the end you should be able to devise a new question, discover a simpler explanation than the one you started with and defend a narrow result on an independent panel.

**Try it in five minutes.** In a toy test, the right answer is *dog*. The model picks A when A is *dog* and B is *cat*. Swap only the option labels. It still picks A. Write down what you can infer about its use of the image and one control you would run next.

<details><summary>Compare your reasoning</summary>

The answer changed from *dog* to *cat* while the image stayed fixed. Always picking A explains both observations. The model might still encode the dog. Try a cat photo as well as a dog photo under both answer orders. Record both the chosen letter and the animal it denotes. If the letter never changes, check the answer position and scoring code before drawing conclusions about vision.

</details>

<a id="current-course"></a>

## Open a current lesson

The [current study guide](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/main/mastery_hub/STUDY-GUIDE.md) links to the chapter pages. The [handbook](Handbook.md) keeps the original course links for comparison. Each extension plan also has a **Current lesson** link to the reader on your computer. There you can download the exercise and solution notebooks.

[Install the study reader](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/main/docs/mastery/install_study.md) once, or use an existing [full course environment](https://github.com/shinobiultra/ARENA_3.0_Extended#setup). From the root of your ARENA checkout run the command below and leave the terminal open. The launcher uses `.venv-study` if available, then `.venv`.

```bash
studio/start
```

Open [the reader](http://127.0.0.1:18505/) or pick a question below. If you run it on a different port, replace `18505` in the link. You can still work through the handbook and the study desk without starting a server.

| Question | Where to go now | What to bring back |
|---|---|---|
| Will editing one feature change the answer? | The [6.4 plan](Handbook.md#6-4-first) uses the earlier title *Transcoders and Attribution Graphs*. Work through [6.4 Transcoders](http://127.0.0.1:18505/?section=6.4&part=1) and [1.4.2 SAE Circuits](https://learn.arena.education/chapter1_transformer_interp/22_sae_circuits/), then [8.7 Circuit Tracing with Attribution Graphs](http://127.0.0.1:18505/?section=8.7&part=1). | Predict an edit from the graph. Compare the effect in the graph and in the model. Where could the two diverge? |
| Can a tiny pixel change flip a caption choice? | After [12.1 CLIP and SigLIP](http://127.0.0.1:18505/?section=12.1&part=1), try [12.8 Adversarial Images](http://127.0.0.1:18505/?section=12.8&part=1). This addition has no separate stop in the original route. | Compare a change chosen to fool CLIP with a random one of the same size. Record how often each changes the top caption on the same images. |
| Is the head copying words or positions? | The [17.2 plan](Handbook.md#17-2-first) starts with hand-built circuits. The current [17.2 lesson](http://127.0.0.1:18505/?section=17.2&part=1) continues to Pythia. | Choose a test that distinguishes the two explanations on the known circuit before trying it at two training checkpoints. |

## Pair a reading with a test

In [All weeks](http://127.0.0.1:18505/?week=W01&practice=all), set **Activity** to **Reading** and search for `Anthropic` or `Goodfire`. For one assignment, search by code, such as `A01` or `G04`. The reader displays these as [A1](http://127.0.0.1:18505/?week=W01&practice=A1) and [G4](http://127.0.0.1:18505/?week=W19&practice=G4). Use **Locate the evidence** to find the source. Save your prediction before changing pages. Follow the thematic essay under **Try a connected case** for a calculation by hand.

- **Anthropic** · [A12, week 13](http://127.0.0.1:18505/?week=W13&practice=A12) asks what low reconstruction loss tells you. Try the [two-number bottleneck](http://127.0.0.1:18505/?week=W13&guide=a12) and sketch how memorization and feature learning would differ on fresh examples.
- **Goodfire** · [G7, week 14](http://127.0.0.1:18505/?week=W14&practice=G7) asks which activations to keep. In [the neuron selection lab](http://127.0.0.1:18505/?week=W14&guide=g7), hold the number of retained neurons fixed. When would choosing again at each token help?

For a shorter exercise, try [the induction head check](http://127.0.0.1:18505/?week=W09&guide=anthropic_cases&focus=w09) or [the forgetting check](http://127.0.0.1:18505/?week=W06&guide=goodfire_cases&focus=w06). These use invented values. Write down the claim your control could overturn.

## What is here

The study desk has two clocks. **Week** follows the 60 research meetings and their original 213 reading assignments. **Syllabus** follows the 18 teaching stages in the [pinned course](https://github.com/shinobiultra/ARENA_3.0_Extended/tree/40484afce54b3bebd585b5c496cb40d139cf4986). They are independent. Changing a week or defending a section does not silently advance the other clock. Review misses return after 24 hours within the selected study horizon. Export progress before changing browsers or moving the archive.

**Syllabus** offers all 18 stages, the core route, optional stops and 14 research routes. Choose a research question to see the target lessons plus their transitive prerequisites in the published order. Select **Ready to start** to reveal the earliest open branches. Prior knowledge counts. Open a plan, make your own prediction, then inspect the forecast. On a familiar topic try the control and the hand-in before deciding to spend time on the original lesson. A check records your own defense of that lesson. You can open any section without checking a box.

The 137 experiment proposals cover 38 original ARENA sections, 92 sections in the extension and seven Deep Learning Alchemy companions. Two sections have split visits. This gives 139 stops, of which 47 are core visits. The two parts of 11.2 cover the introductory and advanced alignment material. The first visit to 10.1 covers research design, the second is the independent capstone. For a target lesson the desk repeats the plan so you can refine it. If the lesson appears only as background on a focused route, the first visit suffices. Searching for “12” shows the whole chapter within the route. Searching for “1.3” also finds 1.3.1 through 1.3.4 on the full sequence.

Each plan includes a falsifiable question, a prediction, a worked intuition, a sketch, a control, a hand-in, a transfer exercise, a compute suggestion and a primary link. The sketch is **pseudocode**. It often deliberately names a missing helper such as an experimental generator, scorer or model hook. Use **Labs** for the separate collection of executable exercise–solution pairs. A paper anchor motivates an experiment. It does not imply the original authors ran our proposed extension.

## Sequencing for an experienced student

The first four stages make the measurement code trustworthy. Move the first vision test forward to week one. Take the rest of multimodal stage 14 once each prerequisite is useful. Use the evidence in the last column to decide which lessons you can skip.

| Original stage | Proposed change | Evidence to advance |
|---|---|---|
| 1 · Prerequisites | Diagnose with Zero 00. Repair only the failed skills. | A score whose pairing is invariant to joint permutation and sensitive to an incorrect pairing. |
| 2 · Fundamentals | Use the modern reverse-mode sequence alongside 0.4. Bring diffusion back when the latent-variable assumptions matter. | One independently verified gradient, a demonstration of failure under a wrong reduction, and a real training loop. |
| 3 · Transformers | Do the cache and precision audits before your first long model run. | Match full and suffix logits. Give a memory ceiling and a measured peak. |
| 4 · Is it real? | Make this a recurring examination. Repeat the test after every change of probe, intervention or judge. | A genuine positive control and an impressive-looking artifact your own procedure rejects. |
| 5 · Architectures | Put attention, expert selection and recurrent updates under the same timed-cue test. | A causal explanation for a timing failure plus a rival that produces the same accuracy. |
| 6 · Features | Check a sparse representation on rare cases and across seeds before naming a feature. | A graph with reconstruction error visible and a dictionary claim that survives another seed. |
| 7 · Circuits | Compare causal patching, attribution and exhaustive ground truth on different scales. | A complete small intervention table with interactions and an example where a local gradient misleads. |
| 8 · Reading activations | Pair each reader with a context-only baseline. Time the transfer to image patches. | One site where a statement is readable and one intervention showing whether the model uses it. |
| 9 · Geometry | Use a known change of basis to decide which invariances you want before aligning real encoders. | A worked counterexample to “high similarity means the mechanism is shared.” |
| 10 · Practice I | Audit the seed-block study and reproduce an unfamiliar number from a paper. | Exact recovery of a claim under one convention, a sensitivity test and a versioned short report. |
| 11 · RL | Learn the update rule from one batch of visual choices. Move to long trajectories only after the finite test. | Explain the weight of an all-equal reward group and why optimizing an estimator can change what you measure. |
| 12 · Evaluations | Freeze a trial roster and event ledger. Separate detector decisions from labels and failures of delivery. | Raw counts for all outcomes and a demonstrated counterexample to the headline metric. |
| 13 · Alignment | Read refusal and its descendants as a longitudinal research case. Bring the adversarial and fairness perspectives together. | A judgment-versus-action inversion, a blind score audit and matched controls on benign service. |
| 14 · Multimodal | Revisit the week-one image with a real VLM. Compare answer position, image state, visual density and the generation pipeline. | Show what transfers from an encoder to an autoregressive assistant, with a counterexample and denominator. |
| 15 · World models | Require a state to survive a viewpoint change and support an action or forecast. | A history intervention with matched final observations and a check for information unavailable at prediction time. |
| 16 · Attribution | Put input removal, activation replacement and training-data removal side by side. | Three explicit value functions with distinct causal questions and an exact tiny reference. |
| 17 · Dynamics | Inspect process over checkpoints. Include opposing mechanisms and one explicitly interpretable architecture. | A forecast made before opening the next checkpoint, with an independent test of the alleged change. |
| 18 · Research | Run a new study under an agreed compute and review budget. Use a different question from the guided work. | Frozen plan, full failure accounting, independent reproduction of a key result, a reproducible report and an oral defense. |

The fairness and robustness routes meet in [one joint exam](../Research/Service.md). The language-model track has a separate [branching defense](../Research/Defense.md). Try one under time pressure before designing your own study.

## Three workable calendars

The [pinned study guide](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/mastery_hub/STUDY-GUIDE.md) budgets about 50.5 six-hour days for the core and 135.5 for all lessons, excluding the seven companions. That is about 303 or 813 hours **before** the reading track, new notebooks, laboratory work and an independent project. Time estimates are planning assumptions. A 60-week reading plan does not imply a requirement to learn the whole field in a year.

- **Six hours a week alongside other commitments.** Two hours of one core lesson, two hours of a weekly study, one hour of the most relevant paper, one hour of review and logging. At this rate the unabridged 303-hour core alone takes about 152 active weeks at two hours per week. Use prior knowledge and a targeted route. Keep the same study week during a break.
- **Twelve hours with protected research time.** Five hours of teaching, three hours of replication, two of papers, one of retrieval and one of oral defense or writing. Sixty active weeks at this allocation gives 300 hours of course lessons. Add a buffer week for the remaining core estimate and additional weeks for any substantial optional branches. Substituting verified competencies for repeated units is the best way to make room.
- **Twenty-five hours in a research residency.** Fourteen hours of the full route, five of coding, three of reading, two of critique and one of retrieval. Sixty active weeks supply about 840 hours for lessons. Use the extra 27 hours as initial slack. Actual timing, prerequisites and failed replications can easily exceed that. Protect a full additional project block if pursuing an original result.

**Do not try to implement all 137 experiments at once.** Sample breadth with a 10-minute prediction, go deep on one closed causal comparison, and maintain a queue of untested ideas. With one complete experiment per three weeks, 137 experiments would take 411 active weeks. Practice the reasoning across several topics and reserve compute for the comparisons most likely to change your mind.

## A concrete first month

| Week | Prepare | Build | End the week by changing one assumption |
|---|---|---|---|
| 1 | Zero 00, then L1 and L2 in Library | Vision 01. Label blank, misleading print, scrambled ink and correct print. | Switch from mean margin to paired flips. Does the headline survive? |
| 2 | Zero 02 and 05, then A3 and X28 | Reproduce one repair in the desk's Experiment tab and derive its interaction with a second repair | Hold the total activation norm fixed and identify the remaining problem with unnatural combinations. |
| 3 | Zero 03, X19 and X20 | Binding 01. Draw the missing cell before training. | Change the held pair. Decide which replications provide independent evidence. |
| 4 | Selection and support assumptions in Inference 02 and 04 | Work one real refusal-paper claim and one benign counterexample. Record the first proposal for a study. | Reverse the requested report while preserving the underlying answer. Name a control for failure to follow the new mapping. |

**When you read ahead.** Opening a guide leaves the study clock alone. L2's original review starts in W47. X19 and X20 start in W48. For this shorter route, use two early checks in your weekly note and leave the original cards untouched.

- **W02, reopen L2 after answering.** A bank contains 18 pine and two oak boards. A retrieval rule labels 18 of 20 pine photos correctly. Could choosing uniformly from the bank match this on average? Which scenes are missing?
- **W04, revisit X19 and X20.** Activate the X19 landmark via **Practice this paper** and try the caption critic in [MM01](../Reading/Multimodal/01-Foils.md). If a text-only judge wins 16 pairs and a vision model wins 17 out of the same 20, and they win 13 together, how much changed?

<details><summary>Check before the next meeting</summary>

Uniform retrieval expects 18 pine hits. Add oak cases. Cross the pictured wood with distractor context and compare a balanced reference bank to the original. For the caption task there are four vision-only and three text-only hits, seven discordant rows for a net gain of one. Randomly reassign images while keeping captions and answer keys fixed. Rescore using the same model. A maintained gain would challenge the visual account. Look for X19 under S47 in the landmark reviews.

</details>

Preserve the week's original investigation and scheduled cards where possible. If an extra reading duplicates your assignment, use the same memo. If a meeting takes two calendar weeks, keep the same study week. Choose the next branch using the first skill you missed or the next question in your project.

## Source and build notes

The sequence and links are derived from the [syllabus](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/infrastructure/extension/syllabus.yaml), course route guide and matching Git tree. The 92 extension prerequisite lists come from that file. Prerequisites for original lessons and companions are Studio suggestions. Use the current lesson page for setup and compute requirements. The pinned references document the source of each plan. Links alone give no assurance that an external model or notebook still runs.

- [Base plans](Base.csv) cover 0–4 and all companions. [Methods](Methods.md) covers 5–8, 11 and 19. [Science](Science.md) covers 9, 10 and 15–18. [Modalities](Modalities.md) covers 12–14. The last three include 11 interdisciplinary meetings on psychophysics, human judgment, audiovisual inference, temporal order and other topics.
- Run `python Studio/Atlas/build.py --check` from the `studio/ARENA-V/` directory. It checks plan counts and IDs, prerequisite order, the two sections with split visits, route targets, sketch syntax and whether the handbook matches its source. It cannot check undefined helpers, tensor shapes in a prospective lab or the truth of a forecast. Rebuild with the same command without `--check` and then `python Studio/Desk/build.py`.
- The source snapshot hashes in order, for syllabus and guide, are `ffeefc7087d8b80bf983f88e1b9c7a68fd5767515867613638412f2f770c5088` and `32e7783bcac33f457c4dc30605876bd11b15147f1e6ce450e8190a6082bc299a`. Local plans can be revised independently. Keep any research notes outside the source tables so rebuilding cannot replace them.
