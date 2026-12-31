# Research practice

A model sees 6 and 15 and chooses 6. A badge points to the first number. The model says it compared their sizes. Would you trust the explanation if a probe could recover the correct answer? Change the badge, then swap one attention head. Those measurements answer different questions.

[Open week 1 in the study reader](http://127.0.0.1:18505/?week=W01) or start with [the first five CPU experiments](labs/Five-Experiments_exercises.ipynb). The optional track fits alongside [ARENA's Study Route](../mastery_hub/STUDY-GUIDE.md). Pick a week by name, or follow the twelve blocks in order. Bookmarks such as `?week=W28` work independently of lesson bookmarks.

Does the model follow a repeated word more as training progresses? In [the week 2 checkpoint exercise](labs/pythia/README.md), predict the next word on one prompt, then compare your conclusion with 128 sets of prompts. Use the saved logits offline or run three Pythia checkpoints on CPU.

Want to implement the control yourself? [Write the comparison](blocks/README.md) offers one short coding exercise per block, with a check and a worked solution. Try [W48](http://127.0.0.1:18505/?week=W48&guide=exercise) to distinguish a fixed answer letter from a fixed object on six real model responses.

The [skills and paper finder](http://127.0.0.1:18505/?week=W01&guide=mastery) connects each reading to its weekly exercises. Try the [block checks](guides/skills.md) from memory. Each notebook has a starting question and a second case that changes an assumption. If the second case surprises you, take the disagreement to the linked paper.

For a harder comparison, substitute one of the [seven Anthropic](guides/anthropic_practicum.md), [eight Goodfire](guides/goodfire_practicum.md) or [six course exercises](guides/course_cases.md). Use the same weekly write-up. For example, in W36 compare amplifying a model difference with tracing it back to individual training records.

Have 20 minutes and NumPy? Try [rare-task retention in W06](guides/goodfire_practicum.md#w06), [a reader on a new donor in W31](guides/course_cases.md#w31), [matched photos in W48](guides/course_cases.md#w48) or [a one-feature replacement in W51](guides/anthropic_practicum.md#w51). Each fits in place of one comparison and runs offline on a CPU.

## Choose one practice question

Use **Take it further → Choose a practice question** in any week. Search all weeks by topic or reading ID, for example [L1](http://127.0.0.1:18505/?week=W01&practice=L1). Make a prediction, then open a worked step. Copy your notes before leaving the page. A comparison can replace one weekly exercise.

- [W14 · Silence two fact probes](http://127.0.0.1:18505/?week=W14&practice=comparison-W14-projections) asks whether two small scores mean you're close to the state that zeros both.
- [W17 · PCA at a tie](http://127.0.0.1:18505/?week=W17&practice=browse) asks which signals a rank limit can preserve.
- [W18 · Match features across dictionaries](http://127.0.0.1:18505/?week=W18&practice=comparison-W18-hall) asks whether every feature having a match is enough for one-to-one coverage.
- [W54 · Count changed answers](http://127.0.0.1:18505/?week=W54&practice=browse) lets you move the overlap between two runs.
- [W56 · Compare paired outcomes](http://127.0.0.1:18505/?week=W56&practice=comparison-W56-mcnemar) asks how two pairs of runs with the same totals can support different conclusions.

## Start locally

Use the [study environment](../docs/mastery/install_study.md) and run this from the repository root.

```bash
python -m streamlit run mastery_hub/read.py --server.address=127.0.0.1 --server.port=18505 --server.headless=true --browser.gatherUsageStats=false
```

The [Studio](../studio/README.md) is part of the checkout. Use `studio/start` as a shortcut after installation. Try [a forecast in W01](http://127.0.0.1:18505/?week=W01&practice=first-01), [the first Alchemy pilot in W03](http://127.0.0.1:18505/?week=W03&practice=u01) or [a ranking experiment in W45](http://127.0.0.1:18505/?week=W45&practice=frontier-gallery). In **All weeks**, search for **Anthropic**, **Goodfire** or a reading ID such as **G04**.

If you maintain a different trusted pack for yourself, you can still put `.arena-studio/library.json` and its supporting folders beside `mastery_hub`. Prefix the Python launch command with `ARENA_LOCAL_STUDIO=1` and bind explicitly to `127.0.0.1` or `::1`. This replaces the included pack for that process. Keep that port private. The shortcut always selects the published library.

Open **60 weeks of research practice** under **Start here**. Forecast the effect, turn on **Run the comparison**, then inspect the calculation. Every week has a small local CPU test, a change to try and worked feedback. In W02, W10, W28, W34 and W37 you can also train the two-head model on demand and compare rewards. The reader saves no answers and needs no account or model weights. Follow the links to papers when online. Some full investigations need a particular model, more compute or another person.

For an editable copy, run the comparison and choose **Edit W01 in Jupyter** (or your current week). Choose **Download all 60 notebooks** for an offline pack with an index and checksums. Each notebook contains the two conditions, the code to change, worked checks and the larger investigation. The weekly notebook runs on its own with Python and NumPy. The separate five-experiment notebook uses the checkout.

Open **From memory** at the end of each notebook for that week's review questions. Try the changed example while reading, the transfer question before the lab and the first recall on another day. Check the principles after you answer. Optional history, paper cases and writing prompts can stay closed unless you chose them.

Six reviews offer a choice of examples. Use one in the same time slot. Before opening the check, write a prediction and one reason it might fail. Score your forecast and your reasoning separately. For example, a numerical miss can still identify the right control.

| Week | Review | Alternative question |
|---|---|---|
| W12 | X23 | Does removing a probe direction remove a publisher label? |
| W18 | M10 | Which change in scale can wake up a silent feature? |
| W35 | M20 | When does reward grouping reverse the expected update? |
| W52 | X16 | What state survives a change of adapter? |
| W53 | G44 | How many extra alerts deserve a review? |
| W58 | A70 | Can two equally good rankings send different reports to the front of the queue? |

Choose **Open the extended experiment** below a week's investigation to work through a longer study. For example, [W13](http://127.0.0.1:18505/?week=W13&guide=block) changes the scale of a feature while keeping the examples fixed. [W20](http://127.0.0.1:18505/?week=W20&guide=block) lets a second person judge captions without seeing the activation labels. The link appears when that week's guide is installed. Run its commands from the checkout and check the guide for optional dependencies.

## A week with one question

In W05 you also choose a question of your own, and you [take it through the year](guides/thesis.md). Most steps take the place of a bonus.

1. **Start with a prediction, 30 minutes.** Draw the comparison and give the cheapest rival. Include the five-minute statistics problem.
2. **Read twice for 45 minutes each.** Pick the focus item first. A paper, a demo and its implementation can all serve the same question. Use an older idea under a changed assumption.
3. **Run one investigation, two hours.** Derive a tiny case, inspect both conditions and change one assumption. Keep the cases paired. A replication requires the stated method, model and evaluation. Label a smaller calculation as an example and carry unfinished work forward.
4. **Close on a later day, 20 minutes.** Explain the principle and control from memory before opening the answer. Save one corrected sentence or figure caption in [your existing notes](guides/note.md). Try one unfamiliar case.

On a busy week, pause the count or keep just one old idea and one forecast. Retry a miss on a different day with changed numbers. The review slots are opportunities, never marks of completion. The first is later in the same active week, the next is usually two active weeks later and the third is usually eight weeks later. Late assignments have shorter gaps so all three fit. Optional history and paper returns apply only when you chose that reading. If reviews take over 20 minutes, slow new intake.

## Choose a question

Open [Methods from other courses](http://127.0.0.1:18505/?week=W01&guide=courses) for 15 optional comparisons adapted from the [16 teaching sources](experiments/courses.md). In W06, forecast a sixth run from five toy losses. In W43, construct a cue that separates two explanations. In W54 and W55, challenge a review and rebuild one measurement. Each substitution uses the same weekly write-up. After the W33 Stanford forecast, try [changing the photo mix](http://127.0.0.1:18505/?week=W33&practice=C02), a separate ARENA question inspired by MIT’s prediction format.

Choose a [math workshop](guides/math_studio.md) to replace 20–35 minutes of a matching week's investigation. Derive a result by hand, run the NumPy check from the checkout and keep the same weekly write-up.

Every week offers at least one optional comparison. In [these thirty-three exercises](guides/comparisons.md),
make a prediction, implement one function and check whether your conclusion survives a new control.

Want to work inside your notebook? [Six math experiments](guides/math_cases.md) include all the code you need to get started. Try [W03](guides/math_cases.md#w03) to bound what a head attends to, or [W50](guides/math_cases.md#w50) to find which noise level makes an edit matter most.

[Review and transfer](guides/note.md) follows two ideas across fields. After a miss, try a changed example on a later day. If reviews are piling up, take on less new material.

| Start | Experiment | Carry forward |
|---|---|---|
| [W01–05](http://127.0.0.1:18505/?week=W01) | [Read a clock, then try the sky](guides/README.md) | Separate retrieval, reliance and reporting. Try the 0.6 Bonus for sampling bias. |
| [W06–10](http://127.0.0.1:18505/?week=W06) | [Train the model](guides/dynamics.md) | Change the corpus while holding later demonstrations fixed. |
| [W11–15](http://127.0.0.1:18505/?week=W11) | [Geometry and interference](guides/anthropic.md) | Keep the function fixed and vary the basis or feature frequency. |
| [W16–20](http://127.0.0.1:18505/?week=W16) | [Test a feature explanation](guides/goodfire.md) | Keep a reproducible negative result under a new topic. |
| [W21–25](http://127.0.0.1:18505/?week=W21) | [Distinguish two circuits](experiments/experiments.md) | Predict the sign of a repair and measure damage elsewhere. |
| [W26–30](http://127.0.0.1:18505/?week=W26) | [Read a hidden state](guides/lenses.md) | Compare readers using the same target, site and information. |
| [W31–35](http://127.0.0.1:18505/?week=W31) | [Alter the grader](guides/shaping.md) | Check for a policy that always picks one side. |
| [W36–40](http://127.0.0.1:18505/?week=W36) | [Find where behavior changed](guides/monitoring.md) | Compare every change with what a second run of the same setup gives. |
| [W41–45](http://127.0.0.1:18505/?week=W41) | [Recover an alternative](guides/thesis.md#project-a--what-remains-of-the-runner-up) | Find out whether a network uses what a reader can find in it. Then take an alarm to questions it wasn't tuned on. Try the 11.3 Bonus. |
| [W46–50](http://127.0.0.1:18505/?week=W46) | [Test visual reliance](vision/README.md) | Change an object, the text and the prior separately. Group by scene. |
| [W51–55](http://127.0.0.1:18505/?week=W51) | [Review and reproduce a claim](experiments/reviews.md) | Rebuild one result and write down every choice that its write-up left out. |
| [W56–60](http://127.0.0.1:18505/?week=W56) | [Defend the evidence](guides/viva.md) | Ask a second analyst to recover one figure. Defend the narrowest surviving claim. |

## Further practice

- [Released checkpoint experiments](checkpoints/README.md) with pinned model files, matched controls and a CPU figure reproduction
- [Whiteboard mathematics](guides/math.md) and [eight historical experiments](guides/lineage.md)
- [Measurement quiz](experiments/quiz.md), [mechanism quiz](guides/quiz.md) and [worked oral exam](guides/viva.md)
- [Would you trust a bias score of zero?](labs/bias_score.md): score the published answers of four models and choose the one table you'd show (about an hour, any week)
- [CPU lab commands](labs/README.md), [released-model extensions](guides/frontier.md) and [visual interventions](guides/scenes.md)
- [Research exercises](experiments/README.md), [twenty more questions](experiments/ideas.md) and [three thesis projects](guides/thesis.md#three-projects-to-start-from)

The reader places 213 assignments across 60 weeks, with six revisits in the final two weeks. Three source pairs share a return while preserving both reading tasks. The 210 source targets and 26 mathematical ideas give 708 core returns. Eight optional historical readings add 24 returns. The four optional paper cases have their own conditional slots.
